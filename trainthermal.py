"""
ustring_rgbt.py — UString with dual-stream RGB-Thermal fusion.

Drop-in extension of ustring_fixed.py.  Everything downstream of
FeatureEmbedding (GCN, GRU, BNN, SAA, losses) is UNCHANGED.

New command-line flags
──────────────────────
  --thermal_dir       features_thm          # dir with positive/ negative/ .npz
                                            # same layout as vgg16_features/
  --fusion            concat | crossattn    # fusion strategy
  --thm_feat_dim      4096                  # thermal feature dim (match extractor)
  --thm_embed_dim     512                   # can differ from RGB embed_dim

Data layout assumption
──────────────────────
Each .npz in thermal_dir must contain:
    data : [T, N, thm_feat_dim]   (frame + object features, same ordering as RGB)
    det  : [T, N, 4]              (same bboxes as RGB; can be the same det array)

If you only have frame-level thermal (no per-object), replicate the frame
feature across N objects before saving — the model handles it identically.

Fusion strategies
─────────────────
  concat    : X = cat([X_rgb, X_thm], dim=-1)   → GCN input dim doubles
  crossattn : X = CrossAttn(Q=X_rgb, K=V=X_thm) → GCN input dim unchanged

Run order
─────────
    python make_split.py --features_dir vgg16_features
    python ustring_rgbt.py --mode train \\
        --features_dir vgg16_features \\
        --thermal_dir  features_thm   \\
        --fusion crossattn
    python ustring_rgbt.py --mode test \\
        --model_path ustring_rgbt_best.pth \\
        --thermal_dir features_thm \\
        --fusion crossattn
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
    ann = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                bs = line.index('['); be = line.index(']')
            except ValueError:
                continue
            vid    = norm_id(line[:bs].strip().rstrip(','))
            labels = [int(x.strip()) for x in line[bs+1:be].split(',') if x.strip()]
            if len(labels) != 50:
                continue
            ones = [i for i, v in enumerate(labels) if v == 1]
            y    = ones[0] if ones else 50
            rest = line[be+1:].strip().lstrip(',')
            parts = [p.strip() for p in rest.split(',')]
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
        candidates = list(dict.fromkeys(
            [name] + [str(n).zfill(k) for k in (4, 5, 6, 7)]
        ))
        found_any = False
        for folder in ('positive', 'negative'):
            for c in candidates:
                p = os.path.abspath(os.path.join(base_path, folder, c + '.npz'))
                if os.path.exists(p) and p not in seen:
                    files.append(p)
                    seen.add(p)
                    found_any = True
                    if folder == 'positive': n_pos += 1
                    else:                   n_neg += 1
                    break
        if not found_any:
            missing += 1

    tag = f" [{label}]" if label else ""
    print(f"  Loaded{tag}: {len(files)} files "
          f"({n_pos} pos + {n_neg} neg, {missing} stems not found)")
    return files


# ─────────────────────────────────────────────────────────────
# DATASET — loads both RGB and thermal .npz
# ─────────────────────────────────────────────────────────────
class CarCrashDatasetRGBT(Dataset):
    """
    Loads a paired RGB + thermal .npz for every file in `files`.

    thermal_dir layout mirrors features_dir:
        thermal_dir/positive/000001.npz
        thermal_dir/negative/000001.npz
        ...

    If a thermal file is missing for a given RGB file the loader falls
    back to returning a zero tensor of shape [T, N, thm_feat_dim].
    This lets you start training even before all thermal features are
    extracted — the zero tensor is a valid (uninformative) input.
    """
    def __init__(self, files: list, annotations: dict,
                 thermal_dir: str, thm_feat_dim: int = 4096):
        self.files        = files
        self.ann          = annotations
        self.thermal_dir  = thermal_dir
        self.thm_feat_dim = thm_feat_dim

    def _thm_path(self, rgb_path: str) -> str:
        """Rewrite the features_dir prefix with thermal_dir."""
        rel   = None
        for folder in ('positive', 'negative'):
            token = os.sep + folder + os.sep
            if token in rgb_path:
                fname = os.path.basename(rgb_path)
                rel   = os.path.join(folder, fname)
                break
        if rel is None:
            return ''
        return os.path.join(self.thermal_dir, rel)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        rgb_path = self.files[idx]
        rgb_data = np.load(rgb_path, allow_pickle=True)
        features = rgb_data['data'].astype(np.float32)   # [T, N, feat_dim]
        det      = rgb_data['det'].astype(np.float32)    # [T, N, 4]

        # FIX: sanitise RGB features — replace NaN/Inf with 0
        features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
        det      = np.nan_to_num(det,      nan=0.0, posinf=0.0, neginf=0.0)

        # ── Thermal features ─────────────────────────────────
        thm_path = self._thm_path(rgb_path)
        T, N, _  = features.shape
        if thm_path and os.path.exists(thm_path):
            thm_data     = np.load(thm_path, allow_pickle=True)
            thm_features = thm_data['data'].astype(np.float32)
        else:
            # Graceful fallback: zero thermal — model still runs
            thm_features = np.zeros((T, N, self.thm_feat_dim), dtype=np.float32)

        # FIX: sanitise thermal features — replace NaN/Inf with 0
        thm_features = np.nan_to_num(thm_features, nan=0.0, posinf=0.0, neginf=0.0)

        # ── Labels (identical logic to ustring_fixed) ────────
        vid = norm_id(os.path.basename(rgb_path).replace('.npz', ''))
        if is_neg(rgb_path):
            raw_labels = [0] * 50
            y          = 50
        else:
            a = self.ann.get(vid)
            if a is not None:
                raw_labels = a['labels']
                y          = a['y']
            else:
                raw_labels = [0] * 50
                y          = 50

        lt     = torch.tensor(raw_labels, dtype=torch.float32)
        labels = torch.stack([1 - lt, lt], dim=1)   # [T, 2]

        return (
            torch.tensor(features,     dtype=torch.float32),
            torch.tensor(thm_features, dtype=torch.float32),
            torch.tensor(det,          dtype=torch.float32),
            labels,
            y,
            vid,
        )


# ─────────────────────────────────────────────────────────────
# FUSION MODULES
# ─────────────────────────────────────────────────────────────
class CrossModalAttention(nn.Module):
    """
    Single-head cross-attention: RGB queries attend to thermal keys/values.

    Query  = X_rgb  [*, N, d]
    Key    = X_thm  [*, N, d]
    Value  = X_thm  [*, N, d]
    Output = same shape as query [*, N, d]

    Why this beats concat:
    - Keeps GCN input dimension fixed (no downstream changes).
    - Learns WHICH thermal signals are relevant to each RGB object.
    - At night: X_rgb is near-zero → attention weight spreads uniformly
      over thermal → thermal signal dominates automatically.
    - In daylight: X_rgb is informative → model learns to gate thermal.
    """
    def __init__(self, dim: int):
        super().__init__()
        self.Wq = nn.Linear(dim, dim, bias=False)
        self.Wk = nn.Linear(dim, dim, bias=False)
        self.Wv = nn.Linear(dim, dim, bias=False)
        self.Wo = nn.Linear(dim, dim, bias=False)
        self.scale = math.sqrt(dim)

    def forward(self, X_rgb, X_thm):
        """
        X_rgb, X_thm : [B, N, d]
        Returns       : [B, N, d]   fused representation
        """
        Q = self.Wq(X_rgb)                              # [B, N, d]
        K = self.Wk(X_thm)                              # [B, N, d]
        V = self.Wv(X_thm)                              # [B, N, d]
        A = torch.softmax(
            torch.bmm(Q, K.transpose(1, 2)) / self.scale, dim=-1)  # [B, N, N]
        return self.Wo(torch.bmm(A, V))                 # [B, N, d]


class DualStreamFusion(nn.Module):
    """
    Wraps both FeatureEmbedding projections and the chosen fusion strategy.

    concat   → output_dim = 2 * embed_dim
    crossattn → output_dim = embed_dim   (RGB dim; thermal must match)
    """
    def __init__(self, rgb_feat_dim: int, thm_feat_dim: int,
                 embed_dim: int, thm_embed_dim: int, fusion: str):
        super().__init__()
        assert fusion in ('concat', 'crossattn'), \
            "fusion must be 'concat' or 'crossattn'"
        self.fusion = fusion

        # RGB stream: project object feat + frame feat each to embed_dim
        self.phi_rgb = nn.Linear(rgb_feat_dim, embed_dim)
        # Thermal stream: project object feat + frame feat each to thm_embed_dim
        self.phi_thm = nn.Linear(thm_feat_dim, thm_embed_dim)

        if fusion == 'crossattn':
            assert embed_dim == thm_embed_dim, (
                "crossattn requires embed_dim == thm_embed_dim "
                f"(got {embed_dim} vs {thm_embed_dim}). "
                "Set --thm_embed_dim equal to --embed_dim."
            )
            # Cross-attention operates on the *combined* representation
            # after concatenating object+frame projections (dim = 2*embed_dim).
            self.crossattn = CrossModalAttention(2 * embed_dim)

        self.rgb_embed_dim = embed_dim
        self.thm_embed_dim = thm_embed_dim

    @property
    def output_dim(self) -> int:
        if self.fusion == 'concat':
            return 2 * (self.rgb_embed_dim + self.thm_embed_dim)
        else:  # crossattn
            return 2 * self.rgb_embed_dim   # same as single-stream

    def forward(self, obj_rgb, frm_rgb, obj_thm, frm_thm):
        """
        obj_rgb : [BN, rgb_feat_dim]   object feature, RGB
        frm_rgb : [BN, rgb_feat_dim]   frame feature, RGB  (already expanded)
        obj_thm : [BN, thm_feat_dim]   object feature, thermal
        frm_thm : [BN, thm_feat_dim]   frame feature, thermal

        Returns X : [B, N, output_dim]
        """
        # Project each stream: cat(obj_proj, frame_proj) → [BN, 2*embed_dim]
        X_rgb = torch.cat([self.phi_rgb(obj_rgb), self.phi_rgb(frm_rgb)], dim=-1)
        X_thm = torch.cat([self.phi_thm(obj_thm), self.phi_thm(frm_thm)], dim=-1)

        if self.fusion == 'concat':
            return torch.cat([X_rgb, X_thm], dim=-1)   # [BN, 2*(e_r+e_t)]

        else:  # crossattn — needs [B, N, d] shape
            # Return a tuple so the caller can reshape before cross-attn.
            return X_rgb, X_thm   # caller handles reshape + cross-attn


# ─────────────────────────────────────────────────────────────
# UNCHANGED BUILDING BLOCKS FROM ustring_fixed
# ─────────────────────────────────────────────────────────────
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
        self.d   = hd
        self.agg = nn.Linear(T, 1)
        self.fc1 = nn.Linear(2*hd, hd)
        self.fc2 = nn.Linear(hd, 2)

    def forward(self, h):   # [T, N, d]
        p   = torch.cat([h.max(1).values, h.mean(1)], -1)
        att = torch.softmax(p @ p.t() / math.sqrt(2*self.d), -1)
        agg = self.agg((att @ p).t()).squeeze(-1)
        return torch.softmax(self.fc2(F.relu(self.fc1(agg))), -1)


# ─────────────────────────────────────────────────────────────
# USTRING-RGBT
# ─────────────────────────────────────────────────────────────
class UStringRGBT(nn.Module):
    """
    UString with dual-stream RGB + Thermal input.

    Changes vs UString
    ──────────────────
    • DualStreamFusion replaces FeatureEmbedding.
    • GCN input dim = fusion.output_dim  (auto-computed).
    • GCN hidden dim hd is preserved.
    • Everything else (GRU, BNN, SAA, forward loop) is identical.

    Concat  path: GCN1 input = 2*(embed_dim + thm_embed_dim)
    CrossAttn path: GCN1 input = 2*embed_dim   (unchanged vs baseline)
    """
    def __init__(self,
                 rgb_feat_dim : int   = 4096,
                 thm_feat_dim : int   = 4096,
                 embed_dim    : int   = 512,
                 thm_embed_dim: int   = 512,
                 hd           : int   = 256,
                 T            : int   = 50,
                 fusion       : str   = 'crossattn',
                 pi           : float = 0.5,
                 s1           : float = 1.0,
                 s2           : float = math.exp(-6),
                 rho_init     : float = -1.0,
                 img_w        : float = 1280.0,
                 img_h        : float = 720.0):
        super().__init__()

        self.fusion_mod = DualStreamFusion(
            rgb_feat_dim, thm_feat_dim, embed_dim, thm_embed_dim, fusion)
        self.fusion_type = fusion

        nd = self.fusion_mod.output_dim   # GCN input dim

        self.gcn1 = GCNLayer(nd,   hd)
        self.gcn2 = GCNLayer(hd*2, hd)
        self.gru  = nn.GRUCell(hd + nd, hd)
        self.bnn  = BNNModule(hd, 2, pi, s1, s2, rho_init)
        self.saa  = SAALayer(hd, T)
        self.hd   = hd
        self.T    = T

        self.register_buffer('wh',
            torch.tensor([img_w, img_h, img_w, img_h], dtype=torch.float32))

    # ── single forward pass through time ─────────────────────
    def _once(self, features, thm_features, det):
        B, T, Nf, _ = features.shape
        Nd  = det.shape[2]
        No  = Nf - 1
        off = 1 if Nd == Nf else 0

        ff_rgb_all = features[:, :, 0:1]
        of_rgb_all = features[:, :, 1:]
        ff_thm_all = thm_features[:, :, 0:1]
        of_thm_all = thm_features[:, :, 1:]
        od_all     = det[:, :, off:off+No, :4]

        h = torch.zeros(B, self.hd, device=features.device)
        sc, hi = [], []

        for t in range(T):
            ff_rgb = ff_rgb_all[:, t]   # [B, 1, rgb_feat_dim]
            of_rgb = of_rgb_all[:, t]   # [B, No, rgb_feat_dim]
            ff_thm = ff_thm_all[:, t]
            of_thm = of_thm_all[:, t]
            od     = od_all[:, t]       # [B, No, 4]

            BN = B * No
            of_rgb_f = of_rgb.reshape(BN, -1)
            ff_rgb_f = ff_rgb.expand(B, No, -1).reshape(BN, -1)
            of_thm_f = of_thm.reshape(BN, -1)
            ff_thm_f = ff_thm.expand(B, No, -1).reshape(BN, -1)

            # ── Dual-stream fusion ────────────────────────────
            if self.fusion_type == 'concat':
                X = self.fusion_mod(
                    of_rgb_f, ff_rgb_f, of_thm_f, ff_thm_f
                ).view(B, No, -1)   # [B, No, 2*(e_r+e_t)]

            else:  # crossattn
                X_rgb_flat, X_thm_flat = self.fusion_mod(
                    of_rgb_f, ff_rgb_f, of_thm_f, ff_thm_f)
                X_rgb = X_rgb_flat.view(B, No, -1)   # [B, No, 2*embed_dim]
                X_thm = X_thm_flat.view(B, No, -1)
                # Cross-attention: RGB attends to thermal
                X = self.fusion_mod.crossattn(X_rgb, X_thm)   # [B, No, 2*embed_dim]

            # ── Adjacency from normalised bboxes ─────────────
            od_norm = od / self.wh.to(od.device)
            ctr     = (od_norm[:,:,:2] + od_norm[:,:,2:4]) / 2
            dist    = (ctr.unsqueeze(2)-ctr.unsqueeze(1)).pow(2).sum(-1).clamp(0).sqrt()
            A       = torch.exp(-dist)
            # FIX: bumped epsilon from 1e-6 → 1e-4 to prevent near-zero division
            A       = A / (A.sum(-1, keepdim=True) + 1e-4)

            # ── GCN + GRU (identical to baseline) ────────────
            Z1  = F.relu(self.gcn1.fc(torch.bmm(A, X)))
            Zh  = torch.cat([Z1, h.unsqueeze(1).expand(-1, No, -1)], -1)
            Zt  = F.relu(self.gcn2.fc(torch.bmm(A, Zh)))
            h   = self.gru(torch.cat([Zt.mean(1), X.mean(1)], -1), h)
            at  = torch.softmax(self.bnn(h), -1)
            sc.append(at)
            hi.append(Zt)

        return torch.stack(sc, 1), torch.stack(hi, 1)

    def forward(self, features, thm_features, det, M=10, training=False):
        self.bnn.train()
        preds, h0 = [], None
        for m in range(M):
            p, h = self._once(features, thm_features, det)
            preds.append(p)
            if m == 0: h0 = h

        P    = torch.stack(preds)
        abar = P.mean(0)

        diag  = torch.diag_embed(P)
        outer = P.unsqueeze(-1) * P.unsqueeze(-2)
        aleat = (diag - outer).mean(0)
        diff  = P - abar.unsqueeze(0)
        epist = (diff.unsqueeze(-1) * diff.unsqueeze(-2)).mean(0)

        vs = None
        if training:
            vs = torch.stack([self.saa(h0[b]) for b in range(features.shape[0])])

        return abar, aleat, epist, vs

    def kl_loss(self): return self.bnn.kl_loss()


# ─────────────────────────────────────────────────────────────
# LOSSES
# ─────────────────────────────────────────────────────────────
def exp_loss(pred, labels, y_list):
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
    tr   = epist.diagonal(dim1=-2, dim2=-1).sum(-1)
    diff = tr[:, 1:] - tr[:, :-1]
    return torch.relu(-diff).mean()


def bce_loss(vs, labels):
    vl   = (labels[:, :, 1].sum(1) > 0).float()
    loss = -vl*(torch.log(vs[:,1]+1e-10)) - (1-vl)*(torch.log(vs[:,0]+1e-10))
    return loss.mean()


def kl_term(model, nb):
    n_params = sum(p.numel() for p in model.bnn.parameters())
    return model.kl_loss() / (nb * max(n_params, 1))


def kl_w(epoch, warmup=15, w1max=1.0):
    return w1max * min(1.0, (epoch+1) / max(warmup, 1))


def total_loss(pred, aleat, epist, vs, labels, y_list,
               model, nb, w1=1.0, w2=0.1, w3=0.1):
    Le = exp_loss(pred, labels, y_list)
    Lk = kl_term(model, nb)
    Lr = rank_loss(epist)
    Lb = bce_loss(vs, labels)
    L  = Le + w1*Lk + w2*Lr + w3*Lb
    return L, {'exp': Le.item(), 'kl': (w1*Lk).item(),
               'rank': Lr.item(), 'bce': Lb.item()}


# ─────────────────────────────────────────────────────────────
# COLLATE  (updated for 6-tuple batch)
# ─────────────────────────────────────────────────────────────
def collate_fn(batch):
    return (
        torch.stack([b[0] for b in batch]),   # rgb features
        torch.stack([b[1] for b in batch]),   # thm features
        torch.stack([b[2] for b in batch]),   # det
        torch.stack([b[3] for b in batch]),   # labels
        [b[4] for b in batch],                # y
        [b[5] for b in batch],                # vid
    )


# ─────────────────────────────────────────────────────────────
# INFERENCE  (updated for extra thm tensor)
# ─────────────────────────────────────────────────────────────
def collect(model, loader, M, desc='Eval'):
    model.eval()
    recs = []
    with torch.no_grad():
        for feat, thm, det, labels, yl, vids in tqdm(loader, desc=f'  {desc}'):
            feat = feat.to(device)
            thm  = thm.to(device)
            det  = det.to(device)
            pred, al, ep, _ = model(feat, thm, det, M=M, training=False)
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

    # FIX: filter NaN/Inf from BOTH sc and lb using the same mask
    mask = ~(np.isnan(sc) | np.isinf(sc))
    sc   = sc[mask]
    lb   = lb[mask]

    # FIX: guard against empty or degenerate arrays after filtering
    if len(sc) == 0:
        print("  Warning: no valid scores after NaN/Inf filtering.")
        return dict(AP=0., AP_video=0., mTTA=0., mAU=0., mEU=0.,
                    pv=0., rv=0., f1=0., tp=0, fp=0, tn=0, fn=0,
                    n_pos=0, n_neg=0, thresh=thresh)

    if lb.sum() == 0 or lb.sum() == len(lb):
        print("  Warning: labels are all one class — AP undefined.")
        return dict(AP=0., AP_video=0., mTTA=0., mAU=0., mEU=0.,
                    pv=0., rv=0., f1=0., tp=0, fp=0, tn=0, fn=0,
                    n_pos=int(lb.sum()), n_neg=int((1-lb).sum()), thresh=thresh)

    pr, rc, _ = precision_recall_curve(lb, sc)
    ap_frame   = auc(rc, pr)

    vid_scores = np.array([r['scores'].max() for r in recs])
    vid_labels = np.array([1 if r['labels'].sum() > 0 else 0 for r in recs])

    # FIX: also filter video-level scores
    vmask      = ~(np.isnan(vid_scores) | np.isinf(vid_scores))
    vid_scores = vid_scores[vmask]
    vid_labels = vid_labels[vmask]

    if vid_labels.sum() == 0 or vid_labels.sum() == len(vid_labels):
        ap_video = 0.0
    else:
        pr_v, rc_v, _ = precision_recall_curve(vid_labels, vid_scores)
        ap_video       = auc(rc_v, pr_v)

    mAU = float(np.mean([r['au'].mean() for r in recs]))
    mEU = float(np.mean([r['eu'].mean() for r in recs]))

    pos  = [r for r in recs if r['labels'].sum() > 0]
    neg  = [r for r in recs if r['labels'].sum() == 0]
    ttas = []
    for r in pos:
        fired = np.where(r['scores'] > thresh)[0]
        if len(fired) == 0:
            ttas.append(0.0)
        else:
            first = fired[0]
            ttas.append((r['y'] - first) / fps if first < r['y'] else 0.0)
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
    ps  = {'exp':0., 'kl':0., 'rank':0., 'bce':0.}
    nb  = len(loader)

    for feat, thm, det, labels, yl, _ in tqdm(loader, desc=f'  e{epoch+1}'):
        feat   = feat.to(device)
        thm    = thm.to(device)
        det    = det.to(device)
        labels = labels.to(device)
        pred, al, ep, vs = model(feat, thm, det, M=M, training=True)
        loss, parts = total_loss(pred, al, ep, vs, labels, yl,
                                 model, nb, w1=w1, w2=w2, w3=w3)

        # FIX: skip batch if loss is NaN (prevents corrupting model weights)
        if torch.isnan(loss) or torch.isinf(loss):
            print(f"  Warning: NaN/Inf loss detected at epoch {epoch+1}, skipping batch.")
            opt.zero_grad()
            continue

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
    p.add_argument('--mode',          default='train', choices=['train', 'test'])
    p.add_argument('--model_path',    default='ustring_rgbt_best.pth')
    p.add_argument('--annotations',   default='videos/Crash-1500.txt')
    p.add_argument('--features_dir',  default='vgg16_features')
    p.add_argument('--thermal_dir',   default='features_thm',
                        help='Root dir for thermal .npz files (same layout as features_dir)')
    p.add_argument('--train_split',   default='vgg16_features/train.txt')
    p.add_argument('--test_split',    default='vgg16_features/test.txt')
    p.add_argument('--val_fraction',  type=float, default=0.1)
    p.add_argument('--batch_size',    type=int,   default=10)
    p.add_argument('--epochs',        type=int,   default=70)
    p.add_argument('--lr',            type=float, default=5e-4)
    p.add_argument('--M_train',       type=int,   default=2)
    p.add_argument('--M_test',        type=int,   default=10)
    p.add_argument('--fusion',        default='crossattn',
                        choices=['concat', 'crossattn'],
                        help='Fusion strategy: concat or crossattn')
    p.add_argument('--feat_dim',      type=int,   default=4096,
                        help='RGB feature dimension')
    p.add_argument('--thm_feat_dim',  type=int,   default=4096,
                        help='Thermal feature dimension')
    p.add_argument('--embed_dim',     type=int,   default=512)
    p.add_argument('--thm_embed_dim', type=int,   default=512,
                        help='Must equal embed_dim when --fusion crossattn')
    p.add_argument('--hidden_dim',    type=int,   default=256)
    p.add_argument('--T',             type=int,   default=50)
    p.add_argument('--w1_max',        type=float, default=1.0)
    p.add_argument('--w1_warmup',     type=int,   default=15)
    p.add_argument('--w2',            type=float, default=0.1)
    p.add_argument('--w3',            type=float, default=0.1)
    p.add_argument('--rho_init',      type=float, default=-1.0)
    p.add_argument('--pi',            type=float, default=0.5)
    p.add_argument('--sigma1',        type=float, default=1.0)
    p.add_argument('--sigma2',        type=float, default=math.exp(-6))
    p.add_argument('--img_w',         type=float, default=1280.0)
    p.add_argument('--img_h',         type=float, default=720.0)
    p.add_argument('--fps',           type=float, default=10.0)
    p.add_argument('--save_scores',   action='store_true')
    p.add_argument('--output_dir',    default='results')
    args = p.parse_args()

    print(f"\n{'='*52}")
    print(f"  UString-RGBT  mode={args.mode}  device={device}")
    print(f"  fusion={args.fusion}  "
          f"rgb_feat={args.feat_dim}  thm_feat={args.thm_feat_dim}")
    print(f"  embed={args.embed_dim}  thm_embed={args.thm_embed_dim}  "
          f"hidden={args.hidden_dim}")
    print(f"  thermal_dir={args.thermal_dir}")
    print(f"{'='*52}\n")

    ann = load_annotations(args.annotations)
    print(f"  Annotations: {len(ann)} positive videos\n")

    model = UStringRGBT(
        rgb_feat_dim  = args.feat_dim,
        thm_feat_dim  = args.thm_feat_dim,
        embed_dim     = args.embed_dim,
        thm_embed_dim = args.thm_embed_dim,
        hd            = args.hidden_dim,
        T             = args.T,
        fusion        = args.fusion,
        pi            = args.pi,
        s1            = args.sigma1,
        s2            = args.sigma2,
        rho_init      = args.rho_init,
        img_w         = args.img_w,
        img_h         = args.img_h,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {n_params:,}")
    if args.fusion == 'crossattn':
        gcn_in = 2 * args.embed_dim
    else:
        gcn_in = 2 * (args.embed_dim + args.thm_embed_dim)
    print(f"  GCN input dim: {gcn_in}  (fusion={args.fusion})\n")

    dkw = dict(thermal_dir=args.thermal_dir, thm_feat_dim=args.thm_feat_dim)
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

        vldr = DataLoader(CarCrashDatasetRGBT(vf,         ann, **dkw), shuffle=False, **lkw)
        tldr = DataLoader(CarCrashDatasetRGBT(test_files, ann, **dkw), shuffle=False, **lkw)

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
            out = os.path.join(args.output_dir, 'frame_scores_rgbt.npz')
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

    tldr = DataLoader(CarCrashDatasetRGBT(train_f, ann, **dkw), shuffle=True,  **lkw)
    vldr = DataLoader(CarCrashDatasetRGBT(val_f,   ann, **dkw), shuffle=False, **lkw)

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
    print(f"Test: python ustring_rgbt.py --mode test "
          f"--model_path {args.model_path} --fusion {args.fusion}")


if __name__ == '__main__':
    main()