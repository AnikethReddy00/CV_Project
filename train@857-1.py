"""
ustring_fixed.py — UString: corrected training + evaluation.

Run order:
    python make_split.py --features_dir vgg16_features   # generates train.txt + test.txt
    python ustring_fixed.py --mode train
    python ustring_fixed.py --mode test --model_path ustring_best.pth

HOW IDs IN train.txt / test.txt ARE RESOLVED
─────────────────────────────────────────────
Each line is a numeric stem, e.g. "000004".
load_split() checks BOTH folders for that stem:
    → positive/000004.npz  added if it exists
    → negative/000004.npz  added if it exists
So one stem can contribute 0, 1, or 2 files.

LABELS:
    Files from negative/ → labels forced to all-zeros (no annotation lookup)
    Files from positive/ → labels from Crash-1500.txt annotation
"""

import os
import math
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from sklearn.metrics import precision_recall_curve, auc

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ─────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────
def norm_id(name: str) -> str:
    """'000285' -> '285'."""
    try:
        return str(int(name))
    except ValueError:
        return name


def is_pos(path: str) -> bool:
    return '/positive/' in path.replace('\\', '/')


def is_neg(path: str) -> bool:
    return '/negative/' in path.replace('\\', '/')


# ─────────────────────────────────────────────────────────────
# ANNOTATIONS
# ─────────────────────────────────────────────────────────────
def load_annotations(path: str) -> dict:
    """
    CCD annotation format per line:
        vid_id,[frame_labels],youtube_id,attributes,time,weather,ego

    Example:
        000001,[0,0,...,1,1],000285,0000,Day,Normal,Yes

    Fields after ']':
        [0] youtube_id  e.g. '000285'
        [1] attributes  e.g. '0000' or '0010' (4-digit binary flag)
        [2] time        e.g. 'Day' / 'Night'
        [3] weather     e.g. 'Normal' / 'Snowy' / 'Rainy'
        [4] ego         e.g. 'Yes' / 'No'
    """
    ann = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                bs = line.index('[')
                be = line.index(']')
            except ValueError:
                continue
            vid    = norm_id(line[:bs].strip().rstrip(','))
            labels = [int(x.strip()) for x in line[bs+1:be].split(',') if x.strip()]
            if len(labels) != 50:
                continue
            ones  = [i for i, v in enumerate(labels) if v == 1]
            y     = ones[0] if ones else 50
            rest  = line[be+1:].strip().lstrip(',')
            parts = [p.strip() for p in rest.split(',')]
            # parts: [youtube_id, attributes, time, weather, ego]
            ann[vid] = {
                'labels'    : labels,
                'y'         : y,
                'time'      : parts[2] if len(parts) > 2 else 'Unknown',
                'weather'   : parts[3] if len(parts) > 3 else 'Unknown',
                'ego'       : (parts[4].lower() == 'yes') if len(parts) > 4 else False,
                'attributes': parts[1] if len(parts) > 1 else '0000',
            }
    return ann


# ─────────────────────────────────────────────────────────────
# SPLIT LOADER
# ─────────────────────────────────────────────────────────────
def load_split(txt_path: str, base_path: str, label: str = '') -> list:
    """
    For every stem in txt_path, check BOTH positive/ and negative/ folders.
    Uses a seen-set to prevent duplicates.

    Why both folders?
    - The txt file just contains numeric IDs (e.g. "000004")
    - The same ID may exist in positive/ AND negative/ as different clips
    - Both should be loaded when present
    - Files from negative/ will get all-zero labels (no annotation needed)
    - Files from positive/ get labels from the annotation dict
    """
    files   = []
    seen    = set()
    missing = 0
    n_pos   = 0
    n_neg   = 0

    with open(txt_path) as f:
        names = [l.strip() for l in f if l.strip()]

    for name in names:
        try:
            n = int(name)
        except ValueError:
            continue

        # All zero-pad variants of this ID to try as filename
        candidates = list(dict.fromkeys(
            [name] + [str(n).zfill(k) for k in (4, 5, 6, 7)]
        ))

        found_any = False
        for folder in ('positive', 'negative'):
            found_folder = False
            for c in candidates:
                p = os.path.abspath(os.path.join(base_path, folder, c + '.npz'))
                if os.path.exists(p) and p not in seen:
                    files.append(p)
                    seen.add(p)
                    found_any = True
                    found_folder = True
                    if folder == 'positive':
                        n_pos += 1
                    else:
                        n_neg += 1
                    break   # found this folder — stop trying other paddings

        if not found_any:
            missing += 1

    tag = f" [{label}]" if label else ""
    print(f"  Loaded{tag}: {len(files)} files "
          f"({n_pos} pos + {n_neg} neg, {missing} stems not found in either folder)")
    return files


# ─────────────────────────────────────────────────────────────
# DATASET
# ─────────────────────────────────────────────────────────────
class CarCrashDataset(Dataset):
    def __init__(self, files: list, annotations: dict):
        self.files = files
        self.ann   = annotations

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        path = self.files[idx]
        data = np.load(path, allow_pickle=True)
        features = data['data']   # [T, N, 4096]
        det      = data['det']    # [T, N, 4]

        vid = norm_id(os.path.basename(path).replace('.npz', ''))

        if is_neg(path):
            # Negative folder → all-zero labels, no annotation lookup needed
            raw_labels = [0] * 50
            y          = 50
        else:
            # Positive folder → get from annotation
            a = self.ann.get(vid)
            if a is not None:
                raw_labels = a['labels']
                y          = a['y']
            else:
                # Positive file with no annotation — treat as unlabelled negative
                raw_labels = [0] * 50
                y          = 50

        lt     = torch.tensor(raw_labels, dtype=torch.float32)
        labels = torch.stack([1 - lt, lt], dim=1)   # [T, 2]

        return (
            torch.tensor(features, dtype=torch.float32),
            torch.tensor(det,      dtype=torch.float32),
            labels,
            y,
            vid,
        )


# ─────────────────────────────────────────────────────────────
# MODEL
# ─────────────────────────────────────────────────────────────
class FeatureEmbedding(nn.Module):
    def __init__(self, in_dim=4096, out_dim=512):
        super().__init__()
        self.phi = nn.Linear(in_dim, out_dim)

    def forward(self, obj, frm):
        return torch.cat([self.phi(obj),
                          self.phi(frm).expand(obj.size(0), -1)], dim=1)


class GCNLayer(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.fc = nn.Linear(in_dim, out_dim)

    def forward(self, X, A):
        return F.relu(self.fc(torch.bmm(A, X)))


class BayesByBackpropLinear(nn.Module):
    def __init__(self, in_f, out_f, pi=0.5,
                 s1=1.0, s2=math.exp(-6), rho_init=-1.0):
        super().__init__()
        self.pi = pi; self.s1 = s1; self.s2 = s2
        self.wmu  = nn.Parameter(torch.zeros(out_f, in_f).normal_(0, 0.1))
        self.wrho = nn.Parameter(torch.full((out_f, in_f), rho_init))
        self.bmu  = nn.Parameter(torch.zeros(out_f))
        self.brho = nn.Parameter(torch.full((out_f,), rho_init))

    def _sig(self, r): return F.softplus(r)

    def forward(self, x):
        ws = self._sig(self.wrho); bs = self._sig(self.brho)
        return F.linear(x,
                        self.wmu + ws * torch.randn_like(self.wmu),
                        self.bmu + bs * torch.randn_like(self.bmu))

    def kl_loss(self):
        ws = self._sig(self.wrho); bs = self._sig(self.brho)
        w  = self.wmu + ws * torch.randn_like(self.wmu)
        b  = self.bmu + bs * torch.randn_like(self.bmu)

        def lq(x, mu, s):
            return (-0.5*((x-mu)/(s+1e-8))**2
                    - torch.log(s+1e-8)
                    - 0.5*math.log(2*math.pi)).sum()

        def lp(x):
            p1 = self.pi*(-(x/self.s1)**2/2).exp()/(self.s1*math.sqrt(2*math.pi))
            p2 = (1-self.pi)*(-(x/self.s2)**2/2).exp()/(self.s2*math.sqrt(2*math.pi))
            return torch.log(p1+p2+1e-10).sum()

        return lq(w,self.wmu,ws)-lp(w) + lq(b,self.bmu,bs)-lp(b)


class BNNModule(nn.Module):
    def __init__(self, in_d=256, out_d=2, pi=0.5,
                 s1=1.0, s2=math.exp(-6), rho_init=-1.0):
        super().__init__()
        self.b1 = BayesByBackpropLinear(in_d, 128, pi, s1, s2, rho_init)
        self.b2 = BayesByBackpropLinear(128, out_d, pi, s1, s2, rho_init)

    def forward(self, x): return self.b2(F.relu(self.b1(x)))
    def kl_loss(self):    return self.b1.kl_loss() + self.b2.kl_loss()


class SAALayer(nn.Module):
    def __init__(self, hd=256, T=50):
        super().__init__()
        self.d = hd
        self.agg = nn.Linear(T, 1)
        self.fc1 = nn.Linear(2*hd, hd)
        self.fc2 = nn.Linear(hd, 2)

    def forward(self, h):   # [T, N, d]
        p   = torch.cat([h.max(1).values, h.mean(1)], -1)   # [T, 2d]
        att = torch.softmax(p.t() @ p / math.sqrt(2*self.d), -1)  # wrong shape fixed below
        # att should be [T,T], p is [T,2d], p.t() is [2d,T]
        # correct: att = softmax(p @ p.t() / sqrt(2d))  [T,T]
        att = torch.softmax(p @ p.t() / math.sqrt(2*self.d), -1)
        agg = self.agg((att @ p).t()).squeeze(-1)   # [2d]
        return torch.softmax(self.fc2(F.relu(self.fc1(agg))), -1)


class UString(nn.Module):
    def __init__(self, feat_dim=4096, embed_dim=512, hd=256, T=50,
                 pi=0.5, s1=1.0, s2=math.exp(-6), rho_init=-1.0,
                 img_w=1280.0, img_h=720.0):
        super().__init__()
        nd         = embed_dim * 2
        self.emb   = FeatureEmbedding(feat_dim, embed_dim)
        self.gcn1  = GCNLayer(nd,     hd)
        self.gcn2  = GCNLayer(hd*2,   hd)
        self.gru   = nn.GRUCell(hd+nd, hd)
        self.bnn   = BNNModule(hd, 2, pi, s1, s2, rho_init)
        self.saa   = SAALayer(hd, T)
        self.hd    = hd
        self.T     = T
        # Image dimensions for normalising pixel-coordinate bboxes.
        # CCD frames are 1280x720. Without normalisation, raw pixel distances
        # (e.g. 400px) make exp(-dist) ≈ 0 for all off-diagonal entries,
        # collapsing the adjacency matrix to near-identity and killing the GCN.
        self.register_buffer('wh',
            torch.tensor([img_w, img_h, img_w, img_h], dtype=torch.float32))

    def _once(self, features, det):
        B, T, Nf, _ = features.shape
        Nd  = det.shape[2]
        No  = Nf - 1
        off = 1 if Nd == Nf else 0

        ff_all = features[:, :, 0:1]
        of_all = features[:, :, 1:]
        # Use only first 4 bbox columns [x1,y1,x2,y2] — cols 4,5 are zero padding
        od_all = det[:, :, off:off+No, :4]

        h = torch.zeros(B, self.hd, device=features.device)
        sc, hi = [], []

        for t in range(T):
            ff = ff_all[:, t]
            of = of_all[:, t]
            od = od_all[:, t]   # [B, No, 4]  pixel coords

            BN = B * No
            of_f = of.reshape(BN, -1)
            ff_f = ff.expand(B, No, -1).reshape(BN, -1)
            X    = torch.cat([self.emb.phi(of_f),
                               self.emb.phi(ff_f)], -1).view(B, No, -1)

            # Normalise bbox coords to [0,1] before computing distances.
            # Raw pixel distances (e.g. 400px) make exp(-400)≈0 everywhere,
            # turning A into near-identity and making GCN useless.
            od_norm = od / self.wh.to(od.device)          # [B, No, 4] in [0,1]
            ctr     = (od_norm[:,:,:2] + od_norm[:,:,2:4]) / 2  # [B, No, 2]
            dist    = (ctr.unsqueeze(2)-ctr.unsqueeze(1)).pow(2).sum(-1).clamp(0).sqrt()
            A       = torch.exp(-dist)
            A       = A / (A.sum(-1, keepdim=True) + 1e-6)

            Z1  = F.relu(self.gcn1.fc(torch.bmm(A, X)))
            Zh  = torch.cat([Z1, h.unsqueeze(1).expand(-1,No,-1)], -1)
            Zt  = F.relu(self.gcn2.fc(torch.bmm(A, Zh)))

            h   = self.gru(torch.cat([Zt.mean(1), X.mean(1)], -1), h)
            at  = torch.softmax(self.bnn(h), -1)
            sc.append(at)
            hi.append(Zt)

        return torch.stack(sc, 1), torch.stack(hi, 1)

    def forward(self, features, det, M=10, training=False):
        self.bnn.train()
        preds, h0 = [], None
        for m in range(M):
            p, h = self._once(features, det)
            preds.append(p)
            if m == 0: h0 = h

        P    = torch.stack(preds)         # [M, B, T, 2]
        abar = P.mean(0)                  # [B, T, 2]

        diag  = torch.diag_embed(P)
        outer = P.unsqueeze(-1)*P.unsqueeze(-2)
        aleat = (diag-outer).mean(0)
        diff  = P - abar.unsqueeze(0)
        epist = (diff.unsqueeze(-1)*diff.unsqueeze(-2)).mean(0)

        vs = None
        if training:
            vs = torch.stack([self.saa(h0[b]) for b in range(features.shape[0])])

        return abar, aleat, epist, vs

    def kl_loss(self): return self.bnn.kl_loss()


# ─────────────────────────────────────────────────────────────
# LOSSES
# ─────────────────────────────────────────────────────────────
def exp_loss(pred, labels, y_list):
    """
    LEXP (Eq. 6).

    Exponent denominator = T (50 frames), NOT fps (20).
    With fps=20: weight at frame 0, y=40 → exp(-40/20)=0.13
    With T=50:   weight at frame 0, y=40 → exp(-40/50)=0.45
    The fps version gives almost no gradient on early frames, causing
    mTTA to freeze because the model learns to fire late trivially.

    Weights are sum-normalised per video so accident position
    doesn't create a loss scale difference between samples.
    """
    B, T, _ = pred.shape
    tidx = torch.arange(T, device=pred.device).float()
    tot  = torch.tensor(0.0, device=pred.device)

    for b in range(B):
        y = float(y_list[b])
        if labels[b, :, 1].sum() > 0:
            exp_ = torch.clamp((y - tidx) / T, min=0.0)
            w    = torch.exp(-exp_)
            w    = w / (w.sum() + 1e-8)
            tot += (w * (-torch.log(pred[b, :, 1] + 1e-10))).sum()
        else:
            tot += (-torch.log(pred[b, :, 0] + 1e-10)).mean()

    return tot / B


def rank_loss(epist):
    """
    LRANK (Eq. 8): penalise drops in epistemic uncertainty over time.
    Previous code had the sign wrong (was penalising rises).
    """
    tr   = epist.diagonal(dim1=-2, dim2=-1).sum(-1)   # [B, T]
    diff = tr[:, 1:] - tr[:, :-1]                     # [B, T-1]
    return torch.relu(-diff).mean()                    # penalise drops


def bce_loss(vs, labels):
    vl   = (labels[:, :, 1].sum(1) > 0).float()
    loss = -vl*(torch.log(vs[:,1]+1e-10)) - (1-vl)*(torch.log(vs[:,0]+1e-10))
    return loss.mean()


def kl_term(model, nb):
    """
    KL / (num_batches * num_bnn_params).
    Normalising per-parameter makes the raw KL value ~1e-4 instead of ~200,
    so w1=1.0 means 'KL contributes equally to one frame of exp_loss'.
    Without per-param normalisation, kl(w1) >> exp_loss and the model
    learns nothing about accidents.
    """
    n_params = sum(p.numel() for p in model.bnn.parameters())
    return model.kl_loss() / (nb * max(n_params, 1))


def kl_w(epoch, warmup=15, w1max=1.0):
    """
    Linear warm-up from 0 to w1max.
    With per-param KL normalisation, raw KL/batch/param ~ 1e-4,
    so w1=1.0 gives KL contribution ~ exp_loss scale.
    """
    return w1max * min(1.0, (epoch+1) / max(warmup, 1))


def total_loss(pred, aleat, epist, vs, labels, y_list,
               model, nb, w1=1.0, w2=0.1, w3=0.1):
    """
    L = Lexp + w1*KL_per_param + w2*Lrank + w3*Lbce

    Target balance (check in training logs):
        exp        ~ 0.05-0.15   dominant signal
        kl(w1)     ~ 0.001-0.01  small regulariser
        rank       ~ 0.0001-0.001
        bce        ~ 0.0001-0.001

    If kl(w1) > exp: reduce w1_max.
    If exp < 0.01 and not decreasing: model has collapsed, reduce lr or restart.
    """
    Le = exp_loss(pred, labels, y_list)
    Lk = kl_term(model, nb)
    Lr = rank_loss(epist)
    Lb = bce_loss(vs, labels)
    L  = Le + w1*Lk + w2*Lr + w3*Lb
    return L, {'exp': Le.item(), 'kl': (w1*Lk).item(),
               'rank': Lr.item(), 'bce': Lb.item()}


# ─────────────────────────────────────────────────────────────
# COLLATE
# ─────────────────────────────────────────────────────────────
def collate_fn(batch):
    return (torch.stack([b[0] for b in batch]),
            torch.stack([b[1] for b in batch]),
            torch.stack([b[2] for b in batch]),
            [b[3] for b in batch],
            [b[4] for b in batch])


# ─────────────────────────────────────────────────────────────
# INFERENCE
# ─────────────────────────────────────────────────────────────
def collect(model, loader, M, desc='Eval'):
    model.eval()
    recs = []
    with torch.no_grad():
        for feat, det, labels, yl, vids in tqdm(loader, desc=f'  {desc}'):
            feat, det = feat.to(device), det.to(device)
            pred, al, ep, _ = model(feat, det, M=M, training=False)
            au = al.diagonal(dim1=-2, dim2=-1).sum(-1)
            eu = ep.diagonal(dim1=-2, dim2=-1).sum(-1)
            for b in range(feat.shape[0]):
                recs.append({
                    'vid'   : vids[b],
                    'scores': pred[b,:,1].cpu().numpy(),
                    'labels': labels[b,:,1].cpu().numpy(),
                    'y'     : int(yl[b]),
                    'au'    : au[b].cpu().numpy(),
                    'eu'    : eu[b].cpu().numpy(),
                })
    return recs


# ─────────────────────────────────────────────────────────────
# METRICS
# ─────────────────────────────────────────────────────────────
def best_thresh(recs):
    pos = [r for r in recs if r['labels'].sum() > 0]
    neg = [r for r in recs if r['labels'].sum() == 0]
    if not pos or not neg: return 0.5
    bt, bf = 0.5, 0.0
    for t in np.linspace(0.05, 0.95, 91):
        tp = sum(1 for r in pos if (r['scores']>t).any())
        fp = sum(1 for r in neg if (r['scores']>t).any())
        fn = len(pos)-tp
        p  = tp/(tp+fp+1e-9); r = tp/(tp+fn+1e-9)
        f1 = 2*p*r/(p+r+1e-9)
        if f1 > bf: bf, bt = f1, float(t)
    return bt


def calc_metrics(recs, thresh=0.5, fps=10.0):
    sc = np.concatenate([r['scores'] for r in recs])
    lb = np.concatenate([r['labels'] for r in recs])
    pr, rc, _ = precision_recall_curve(lb, sc)
    ap_frame = auc(rc, pr)

    # Video-level AP: one score per video = max frame score
    vid_scores = np.array([r['scores'].max() for r in recs])
    vid_labels = np.array([1 if r['labels'].sum() > 0 else 0 for r in recs])
    pr_v, rc_v, _ = precision_recall_curve(vid_labels, vid_scores)
    ap_video = auc(rc_v, pr_v)

    mAU = float(np.mean([r['au'].mean() for r in recs]))
    mEU = float(np.mean([r['eu'].mean() for r in recs]))

    pos = [r for r in recs if r['labels'].sum() > 0]
    neg = [r for r in recs if r['labels'].sum() == 0]

    ttas = []
    for r in pos:
        fired = np.where(r['scores'] > thresh)[0]
        if len(fired) == 0:
            ttas.append(0.0)
        else:
            first = fired[0]
            if first < r['y']:
                ttas.append((r['y'] - first) / fps)
            else:
                ttas.append(0.0)
    mTTA = float(np.mean(ttas)) if ttas else 0.0

    tp = sum(1 for r in pos if (r['scores']>thresh).any())
    fp = sum(1 for r in neg if (r['scores']>thresh).any())
    fn = len(pos)-tp; tn = len(neg)-fp
    pv = tp/(tp+fp+1e-9); rv = tp/(tp+fn+1e-9)
    f1 = 2*pv*rv/(pv+rv+1e-9)

    return dict(AP=ap_frame, AP_video=ap_video,
                mTTA=mTTA, mAU=mAU, mEU=mEU,
                pv=pv, rv=rv, f1=f1,
                tp=tp, fp=fp, tn=tn, fn=fn,
                n_pos=len(pos), n_neg=len(neg), thresh=thresh)


def sub_ap(recs, ann, key):
    groups = {}
    for r in recs:
        a = ann.get(r['vid']) or ann.get(norm_id(r['vid']))
        v = str(int(a[key])) if a and isinstance(a[key], bool) \
            else (a[key] if a else 'Unknown')
        groups.setdefault(v, []).append(r)
    out = {}
    for v, rs in groups.items():
        s = np.concatenate([r['scores'] for r in rs])
        l = np.concatenate([r['labels'] for r in rs])
        if 0 < l.sum() < len(l):
            p, r_, _ = precision_recall_curve(l, s)
            out[v] = auc(r_, p)
        else:
            out[v] = float('nan')
    return out


def print_metrics(m):
    sep = '─'*52
    w   = 28
    print(f"\n{sep}")
    print(f"  {'AP (video-level)':<{w}}  {m['AP_video']*100:.2f}%")
    print(f"  {'AP (frame-level)':<{w}}  {m['AP']*100:.2f}%")
    print(f"  {'mTTA (s)':<{w}}  {m['mTTA']:.4f}")
    print(f"  {'mAU':<{w}}  {m['mAU']:.6f}")
    print(f"  {'mEU':<{w}}  {m['mEU']:.6f}")
    print(sep)
    print(f"  {'Threshold':<{w}}  {m['thresh']:.3f}")
    print(f"  {'Video precision':<{w}}  {m['pv']:.4f}")
    print(f"  {'Video recall':<{w}}  {m['rv']:.4f}")
    print(f"  {'Video F1':<{w}}  {m['f1']:.4f}")
    print(sep)
    print(f"  TP={m['tp']}  FP={m['fp']}  TN={m['tn']}  FN={m['fn']}")
    print(f"  Positive: {m['n_pos']}  Negative: {m['n_neg']}")
    print(sep)


# ─────────────────────────────────────────────────────────────
# TRAIN EPOCH
# ─────────────────────────────────────────────────────────────
def train_epoch(model, loader, opt, epoch, w1, w2, w3, M=2):
    model.train()
    tot = 0.0
    ps  = {'exp':0.,'kl':0.,'rank':0.,'bce':0.}
    nb  = len(loader)

    for feat, det, labels, yl, _ in tqdm(loader, desc=f'  e{epoch+1}'):
        feat = feat.to(device); det = det.to(device); labels = labels.to(device)
        pred, al, ep, vs = model(feat, det, M=M, training=True)
        loss, parts = total_loss(pred, al, ep, vs, labels, yl,
                                 model, nb, w1=w1, w2=w2, w3=w3)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        tot += loss.item()
        for k in ps: ps[k] += parts[k]

    print(f"    loss={tot/nb:.4f}  exp={ps['exp']/nb:.4f}  "
          f"kl(w1)={ps['kl']/nb:.5f}  rank={ps['rank']/nb:.5f}  "
          f"bce={ps['bce']/nb:.5f}")
    return tot / nb


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode',         default='train', choices=['train','test'])
    p.add_argument('--model_path',   default='ustring_best.pth')
    p.add_argument('--annotations',  default='videos/Crash-1500.txt')
    p.add_argument('--features_dir', default='vgg16_features')
    p.add_argument('--train_split',  default='vgg16_features/train.txt')
    p.add_argument('--test_split',   default='vgg16_features/test.txt')
    p.add_argument('--val_fraction', type=float, default=0.1)
    p.add_argument('--batch_size',   type=int,   default=10)
    p.add_argument('--epochs',       type=int,   default=70)
    p.add_argument('--lr',           type=float, default=5e-4)
    p.add_argument('--M_train',      type=int,   default=2)
    p.add_argument('--M_test',       type=int,   default=10)
    p.add_argument('--w1_max',       type=float, default=1.0,
                        help='KL weight. KL is per-param normalised so 1.0 ~ exp_loss scale.')
    p.add_argument('--w1_warmup',    type=int,   default=15)
    p.add_argument('--w2',           type=float, default=0.1,
                        help='Rank loss weight. Keep small so exp_loss dominates.')
    p.add_argument('--w3',           type=float, default=0.1,
                        help='BCE loss weight. Keep small so exp_loss dominates.')
    p.add_argument('--rho_init',     type=float, default=-1.0)
    p.add_argument('--pi',           type=float, default=0.5)
    p.add_argument('--sigma1',       type=float, default=1.0)
    p.add_argument('--sigma2',       type=float, default=math.exp(-6))
    p.add_argument('--feat_dim',     type=int,   default=4096)
    p.add_argument('--embed_dim',    type=int,   default=512)
    p.add_argument('--hidden_dim',   type=int,   default=256)
    p.add_argument('--T',            type=int,   default=50)
    p.add_argument('--img_w',        type=float, default=1280.0,
                        help='Frame width in pixels for bbox normalisation (CCD=1280)')
    p.add_argument('--img_h',        type=float, default=720.0,
                        help='Frame height in pixels for bbox normalisation (CCD=720)')
    p.add_argument('--fps',          type=float, default=10.0,
                        help='FPS for mTTA. CCD=10fps.')
    p.add_argument('--save_scores',  action='store_true')
    p.add_argument('--output_dir',   default='results')
    args = p.parse_args()

    print(f"\n{'='*52}")
    print(f"  UString  mode={args.mode}  device={device}")
    print(f"  rho_init={args.rho_init}  "
          f"sigma={F.softplus(torch.tensor(args.rho_init)).item():.3f}")
    print(f"  w1_max={args.w1_max}  warmup={args.w1_warmup}  "
          f"w2={args.w2}  w3={args.w3}")
    print(f"{'='*52}\n")

    ann = load_annotations(args.annotations)
    print(f"  Annotations: {len(ann)} positive videos\n")

    model = UString(
        feat_dim=args.feat_dim, embed_dim=args.embed_dim,
        hd=args.hidden_dim, T=args.T,
        pi=args.pi, s1=args.sigma1, s2=args.sigma2,
        rho_init=args.rho_init,
        img_w=args.img_w, img_h=args.img_h,
    ).to(device)
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"  BBox normalisation: {args.img_w}x{args.img_h} pixels\n")

    # num_workers=0 prevents worker processes from reprinting "Using device: cuda"
    lkw = dict(batch_size=args.batch_size, collate_fn=collate_fn, num_workers=0)

    # ── TEST ──────────────────────────────────────────────────
    if args.mode == 'test':
        model.load_state_dict(torch.load(args.model_path, map_location=device))
        print(f"  Loaded: {args.model_path}\n")

        test_files  = load_split(args.test_split,  args.features_dir, 'test')
        train_files = load_split(args.train_split, args.features_dir, 'train')

        vp = [f for f in train_files if is_pos(f)]
        vn = [f for f in train_files if is_neg(f)]
        nv = max(1, int(min(len(vp), len(vn)) * args.val_fraction))
        vf = vp[:nv] + vn[:nv]
        print(f"\n  Val for threshold: {len(vf)} ({nv} pos + {nv} neg)")

        vldr = DataLoader(CarCrashDataset(vf,         ann), shuffle=False, **lkw)
        tldr = DataLoader(CarCrashDataset(test_files, ann), shuffle=False, **lkw)

        thresh = best_thresh(collect(model, vldr, M=args.M_test, desc='Val'))
        print(f"  Best threshold: {thresh:.3f}\n")

        tr = collect(model, tldr, M=args.M_test, desc='Test')
        m  = calc_metrics(tr, thresh=thresh, fps=args.fps)
        print_metrics(m)

        for key in ('time', 'weather', 'ego'):
            s = sub_ap(tr, ann, key)
            print(f"\n  AP by {key}:")
            for v, av in sorted(s.items(), key=lambda x: str(x[0])):
                print(f"    {str(v):<16} {'N/A' if math.isnan(av) else f'{av:.4f}'}")

        if args.save_scores:
            os.makedirs(args.output_dir, exist_ok=True)
            out = os.path.join(args.output_dir, 'frame_scores.npz')
            np.savez(out,
                vids  =np.array([r['vid']    for r in tr]),
                scores=np.array([r['scores'] for r in tr]),
                labels=np.array([r['labels'] for r in tr]),
                y     =np.array([r['y']      for r in tr]),
                au    =np.array([r['au']     for r in tr]),
                eu    =np.array([r['eu']     for r in tr]))
            print(f"\n  Saved: {out}")
        return

    # ── TRAIN ─────────────────────────────────────────────────
    all_files = load_split(args.train_split, args.features_dir, 'all-train')

    pos = [f for f in all_files if is_pos(f)]
    neg = [f for f in all_files if is_neg(f)]
    nv  = max(1, int(min(len(pos), len(neg)) * args.val_fraction))

    val_f   = pos[:nv] + neg[:nv]
    train_f = pos[nv:] + neg[nv:]

    print(f"  Train: {len(train_f)}  ({len(pos)-nv} pos + {len(neg)-nv} neg)")
    print(f"  Val  : {len(val_f)}  ({nv} pos + {nv} neg)\n")

    tldr = DataLoader(CarCrashDataset(train_f, ann), shuffle=True,  **lkw)
    vldr = DataLoader(CarCrashDataset(val_f,   ann), shuffle=False, **lkw)

    opt   = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode='max', patience=5, factor=0.5, verbose=True)

    best_ap = 0.0
    for epoch in range(args.epochs):
        w1 = kl_w(epoch, args.w1_warmup, args.w1_max)
        print(f"\nEpoch {epoch+1}/{args.epochs}  w1={w1:.2e}")

        train_epoch(model, tldr, opt,
                    epoch=epoch, w1=w1, w2=args.w2, w3=args.w3, M=args.M_train)

        vr     = collect(model, vldr, M=5, desc='Val')
        thresh = best_thresh(vr)
        m      = calc_metrics(vr, thresh=thresh, fps=args.fps)
        sched.step(m['AP_video'])

        print(f"  Val AP(vid)={m['AP_video']*100:.2f}%  AP(frm)={m['AP']*100:.2f}%  "
              f"mTTA={m['mTTA']:.2f}s  F1={m['f1']:.4f}  thresh={thresh:.3f}")

        if m['AP_video'] > best_ap:
            best_ap = m['AP_video']
            torch.save(model.state_dict(), args.model_path)
            print(f"  *** saved (video AP={best_ap*100:.2f}%) ***")

    print(f"\nDone. Best val video AP={best_ap*100:.2f}%")
    print(f"Test: python ustring_fixed.py --mode test --model_path {args.model_path}")


if __name__ == '__main__':
    main()