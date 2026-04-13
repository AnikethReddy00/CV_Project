"""
test_ustring.py — Standalone evaluation script for the UString model.

Usage:
    python test_ustring.py \
        --model_path ustring_best.pth \
        --annotations videos/Crash-1500.txt \
        --features_dir vgg16_features \
        --test_split vgg16_features/test.txt \
        [--batch_size 10] [--M 10] [--threshold 0.5] [--fps 20.0] \
        [--save_scores] [--output_dir results]
"""
import random
import os
import math
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from sklearn.metrics import precision_recall_curve, auc, average_precision_score


# ──────────────────────────────────────────────
# DEVICE
# ──────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ──────────────────────────────────────────────
# ANNOTATIONS & SPLIT LOADER  (identical to train.py)
# ──────────────────────────────────────────────
def load_annotations(path):
    ann = {}
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            bracket_start = line.index('[')
            bracket_end   = line.index(']')
            vid            = line[:bracket_start].strip().rstrip(',')
            labels_str     = line[bracket_start + 1 : bracket_end]
            labels         = [int(x.strip()) for x in labels_str.split(',') if x.strip()]
            if len(labels) != 50:
                continue
            ones    = [i for i, v in enumerate(labels) if v == 1]
            y       = ones[0] if ones else 50
            rest    = line[bracket_end + 1:].strip().lstrip(',')
            parts   = [p.strip() for p in rest.split(',')]
            time    = parts[2] if len(parts) > 2 else 'Unknown'
            weather = parts[3] if len(parts) > 3 else 'Unknown'
            ego     = (parts[4].lower() == 'yes') if len(parts) > 4 else False
            ann[vid] = {
                'labels': labels, 'y': y,
                'time': time, 'weather': weather, 'ego': ego,
            }
    return ann
import os

def normalize_id(name):
    return str(int(name))  # remove leading zeros


def load_split(txt_path, base_path, limit=300):
    files = []

    count = 0

    with open(txt_path, "r") as f:
        for line in f:
            if count >= limit:
                break

            name = line.strip()

            try:
                norm_name = normalize_id(name)
            except:
                print(f"⚠️ Invalid ID: {name}")
                continue

            # try multiple zero formats (important!)
            possible_names = [
                name,
                norm_name,
                norm_name.zfill(5),
                norm_name.zfill(6),
                norm_name.zfill(7)
            ]

            pos_path = None
            neg_path = None

            for n in possible_names:
                p = os.path.join(base_path, "positive", n + ".npz")
                n_path = os.path.join(base_path, "negative", n + ".npz")

                if pos_path is None and os.path.exists(p):
                    pos_path = p

                if neg_path is None and os.path.exists(n_path):
                    neg_path = n_path

            if pos_path and neg_path:
                files.append(pos_path)
                files.append(neg_path)
                count += 1
            else:
                print(f"⚠️ Missing pair for: {name}")

    print(f"\n  ✅ Loaded {count} IDs → {len(files)} files (pos + neg)")
    return files
# ──────────────────────────────────────────────
# DATASET
# ──────────────────────────────────────────────
class CarCrashDataset(Dataset):
    def __init__(self, files, annotations):
        self.files       = files
        self.annotations = annotations

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        path = self.files[idx]
        data = np.load(path, allow_pickle=True)
        features = data['data']   # [T, N, 4096]
        det      = data['det']    # [T, N, 4]
        vid = os.path.basename(path).replace(".npz", "")

# 🔥 FORCE LABEL FROM FOLDER
        if "negative" in path.lower():
            raw_labels = [0] * 50
            y = 50

        else:  # positive folder
            ann = self.annotations.get(vid, None)
            if ann is not None:
                raw_labels = ann['labels']
                y = ann['y']
            else:
                raw_labels = [0] * 50
                y = 50

        label_tensor = torch.tensor(raw_labels, dtype=torch.float32)
        labels       = torch.stack([1 - label_tensor, label_tensor], dim=1)  # [T, 2]

        return (
            torch.tensor(features, dtype=torch.float32),
            torch.tensor(det,      dtype=torch.float32),
            labels,
            y,
            vid,
        )


# ──────────────────────────────────────────────
# MODEL COMPONENTS  (exact copies from train.py)
# ──────────────────────────────────────────────
class FeatureEmbedding(nn.Module):
    def __init__(self, in_dim=4096, out_dim=512):
        super().__init__()
        self.phi = nn.Linear(in_dim, out_dim)

    def forward(self, obj_feats, frame_feat):
        obj_emb   = self.phi(obj_feats)
        frame_emb = self.phi(frame_feat).expand(obj_feats.size(0), -1)
        return torch.cat([obj_emb, frame_emb], dim=1)


class GCNLayer(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.fc = nn.Linear(in_dim, out_dim)

    def forward(self, X, A):
        return F.relu(self.fc(A @ X))


class BayesByBackpropLinear(nn.Module):
    def __init__(self, in_features, out_features,
                 pi=0.5, sigma1=1.0, sigma2=math.exp(-6)):
        super().__init__()
        self.in_features  = in_features
        self.out_features = out_features
        self.pi     = pi
        self.sigma1 = sigma1
        self.sigma2 = sigma2
        self.weight_mu  = nn.Parameter(torch.zeros(out_features, in_features).normal_(0, 0.1))
        self.weight_rho = nn.Parameter(torch.zeros(out_features, in_features).fill_(-3.0))
        self.bias_mu    = nn.Parameter(torch.zeros(out_features))
        self.bias_rho   = nn.Parameter(torch.zeros(out_features).fill_(-3.0))

    def _sigma(self, rho):
        return F.softplus(rho)

    def forward(self, x):
        weight_sigma = self._sigma(self.weight_rho)
        bias_sigma   = self._sigma(self.bias_rho)
        weight = self.weight_mu + weight_sigma * torch.randn_like(self.weight_mu)
        bias   = self.bias_mu   + bias_sigma   * torch.randn_like(self.bias_mu)
        return F.linear(x, weight, bias)

    def kl_loss(self):
        weight_sigma = self._sigma(self.weight_rho)
        bias_sigma   = self._sigma(self.bias_rho)
        w = self.weight_mu + weight_sigma * torch.randn_like(self.weight_mu)
        b = self.bias_mu   + bias_sigma   * torch.randn_like(self.bias_mu)

        def log_q(x, mu, sigma):
            return (-0.5 * ((x - mu) / (sigma + 1e-8)) ** 2
                    - torch.log(sigma + 1e-8)
                    - 0.5 * math.log(2 * math.pi)).sum()

        def log_prior(x):
            p1 = self.pi       * (-0.5 * (x / self.sigma1) ** 2).exp() / (self.sigma1 * math.sqrt(2 * math.pi))
            p2 = (1 - self.pi) * (-0.5 * (x / self.sigma2) ** 2).exp() / (self.sigma2 * math.sqrt(2 * math.pi))
            return torch.log(p1 + p2 + 1e-10).sum()

        kl  = log_q(w, self.weight_mu, weight_sigma) - log_prior(w)
        kl += log_q(b, self.bias_mu,   bias_sigma)   - log_prior(b)
        return kl


class BNNModule(nn.Module):
    def __init__(self, in_dim=256, out_dim=2, pi=0.5, sigma1=1.0, sigma2=math.exp(-6)):
        super().__init__()
        self.bnn1 = BayesByBackpropLinear(in_dim, 128, pi, sigma1, sigma2)
        self.bnn2 = BayesByBackpropLinear(128, out_dim, pi, sigma1, sigma2)

    def forward(self, x):
        return self.bnn2(F.relu(self.bnn1(x)))

    def kl_loss(self):
        return self.bnn1.kl_loss() + self.bnn2.kl_loss()


class SAALayer(nn.Module):
    def __init__(self, hidden_dim=256, T=50):
        super().__init__()
        self.T      = T
        self.d      = hidden_dim
        self.agg_fc = nn.Linear(T, 1)
        self.fc1    = nn.Linear(2 * hidden_dim, hidden_dim)
        self.fc2    = nn.Linear(hidden_dim, 2)

    def forward(self, hidden_states):
        T, N, d  = hidden_states.shape
        max_pool = hidden_states.max(dim=1).values
        avg_pool = hidden_states.mean(dim=1)
        pooled   = torch.cat([max_pool, avg_pool], dim=1)
        P        = pooled.t()
        attn     = torch.softmax(P.t() @ P / math.sqrt(2 * d), dim=-1)
        attended = attn @ pooled
        agg      = self.agg_fc(attended.t()).squeeze(-1)
        out      = F.relu(self.fc1(agg))
        return torch.softmax(self.fc2(out), dim=-1)


class UString(nn.Module):
    def __init__(self, feat_dim=4096, embed_dim=512,
                 hidden_dim=256, T=50,
                 pi=0.5, sigma1=1.0, sigma2=math.exp(-6)):
        super().__init__()
        node_dim    = embed_dim * 2
        self.embed  = FeatureEmbedding(feat_dim, embed_dim)
        self.gcn1   = GCNLayer(node_dim,              hidden_dim)
        self.gcn2   = GCNLayer(hidden_dim + hidden_dim, hidden_dim)
        self.gru    = nn.GRUCell(hidden_dim + node_dim, hidden_dim)
        self.bnn    = BNNModule(hidden_dim, 2, pi, sigma1, sigma2)
        self.saa    = SAALayer(hidden_dim, T)
        self.hidden_dim = hidden_dim
        self.T          = T

    def _forward_once(self, features, det):
        B, T, N_feat, _ = features.shape
        N_det   = det.shape[2]
        N_obj   = N_feat - 1
        det_off = 1 if N_det == N_feat else 0

        frame_feats = features[:, :, 0:1, :]
        obj_feats   = features[:, :, 1:,  :]
        obj_det     = det[:, :, det_off:det_off + N_obj, :]

        h = torch.zeros(B, self.hidden_dim, device=features.device)
        seq_scores, seq_hidden = [], []

        for t in range(T):
            ff = frame_feats[:, t, :, :]
            of = obj_feats[:,   t, :, :]
            od = obj_det[:,     t, :, :]
            B_No    = B * N_obj
            of_flat = of.reshape(B_No, -1)
            ff_exp  = ff.expand(B, N_obj, -1).reshape(B_No, -1)
            obj_emb = self.embed.phi(of_flat)
            frm_emb = self.embed.phi(ff_exp)
            X_flat  = torch.cat([obj_emb, frm_emb], dim=1)
            X       = X_flat.view(B, N_obj, 1024)

            centers = (od[:, :, :2] + od[:, :, 2:4]) / 2
            diff_c  = centers.unsqueeze(2) - centers.unsqueeze(1)
            dist    = diff_c.pow(2).sum(dim=-1).clamp(min=0).sqrt()
            A       = torch.exp(-dist)
            A       = A / (A.sum(dim=-1, keepdim=True) + 1e-6)

            Z1      = F.relu(self.gcn1.fc(torch.bmm(A, X)))
            h_tiled = h.unsqueeze(1).expand(-1, N_obj, -1)
            Z1h     = torch.cat([Z1, h_tiled], dim=2)
            Zt      = F.relu(self.gcn2.fc(torch.bmm(A, Z1h)))

            Zt_pool = Zt.mean(dim=1)
            Xt_pool = X.mean(dim=1)
            gru_in  = torch.cat([Zt_pool, Xt_pool], dim=1)
            h       = self.gru(gru_in, h)
            at      = torch.softmax(self.bnn(h), dim=-1)

            seq_scores.append(at)
            seq_hidden.append(Zt)

        frame_scores = torch.stack(seq_scores, dim=1)
        all_hidden   = torch.stack(seq_hidden,  dim=1)
        return frame_scores, all_hidden

    def forward(self, features, det, M=10, training=False):
        self.bnn.train()
        all_preds       = []
        all_hidden_last = None

        for m in range(M):
            preds, hidden = self._forward_once(features, det)
            all_preds.append(preds)
            if m == 0:
                all_hidden_last = hidden

        all_preds = torch.stack(all_preds)
        a_bar     = all_preds.mean(dim=0)

        diag_a    = torch.diag_embed(all_preds)
        outer_a   = all_preds.unsqueeze(-1) * all_preds.unsqueeze(-2)
        aleatoric = (diag_a - outer_a).mean(dim=0)
        diff      = all_preds - a_bar.unsqueeze(0)
        epistemic = (diff.unsqueeze(-1) * diff.unsqueeze(-2)).mean(dim=0)

        video_score = None
        if training:
            video_score = torch.stack([
                self.saa(all_hidden_last[b]) for b in range(features.shape[0])
            ])

        return a_bar, aleatoric, epistemic, video_score

    def kl_loss(self):
        return self.bnn.kl_loss()


# ──────────────────────────────────────────────
# PER-VIDEO RESULT COLLECTOR
# ──────────────────────────────────────────────
def collect_results(model, loader, M, fps):
    """
    Run inference on every video and collect:
      - per-frame accident probability
      - ground-truth frame labels
      - accident start frame y
      - aleatoric / epistemic uncertainty traces
      - video id
    """
    model.eval()

    records = []

    with torch.no_grad():
        for features, det, labels, y_list, vids in tqdm(loader, desc="Inference"):
            features, det = features.to(device), det.to(device)

            pred, aleatoric, epistemic, _ = model(
                features, det, M=M, training=False
            )

            au = aleatoric.diagonal(dim1=-2, dim2=-1).sum(dim=-1)  # [B, T]
            eu = epistemic.diagonal(dim1=-2, dim2=-1).sum(dim=-1)  # [B, T]

            B = features.shape[0]
            for b in range(B):
                records.append({
                    'vid'      : vids[b],
                    'scores'   : pred[b, :, 1].cpu().numpy(),   # [T]  P(accident)
                    'labels'   : labels[b, :, 1].cpu().numpy(), # [T]
                    'y'        : int(y_list[b]),
                    'au'       : au[b].cpu().numpy(),            # [T]
                    'eu'       : eu[b].cpu().numpy(),            # [T]
                })

    return records


# ──────────────────────────────────────────────
# METRICS
# ──────────────────────────────────────────────
def compute_metrics(records, threshold=0.5, fps=20.0):
    all_scores = np.concatenate([r['scores'] for r in records])
    all_labels = np.concatenate([r['labels'] for r in records])

    # ── Average Precision (AP) ──────────────────
    precision, recall, _ = precision_recall_curve(all_labels, all_scores)
    ap = auc(recall, precision)

    # ── mTTA ───────────────────────────────────
    ttas = []
    for r in records:
        if r['labels'].sum() == 0:          # negative video — skip
            continue
        y     = r['y']
        fired = np.where(r['scores'] > threshold)[0]
        if len(fired) > 0 and fired[0] < y:
            ttas.append((y - fired[0]) / fps)
        else:
            ttas.append(0.0)
    mTTA = float(np.mean(ttas)) if ttas else 0.0

    # ── Uncertainty ─────────────────────────────
    mAU = float(np.mean([r['au'].mean() for r in records]))
    mEU = float(np.mean([r['eu'].mean() for r in records]))

    # ── Per-video detection rate ─────────────────
    positives  = [r for r in records if r['labels'].sum() > 0]
    negatives  = [r for r in records if r['labels'].sum() == 0]

    tp = sum(1 for r in positives if (r['scores'] > threshold).any())
    fp = sum(1 for r in negatives if (r['scores'] > threshold).any())
    fn = len(positives) - tp
    tn = len(negatives) - fp

    precision_vid = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall_vid    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1_vid        = (2 * precision_vid * recall_vid / (precision_vid + recall_vid)
                     if (precision_vid + recall_vid) > 0 else 0.0)

    return {
        'AP'              : ap,
        'mTTA'            : mTTA,
        'mAU'             : mAU,
        'mEU'             : mEU,
        'precision_vid'   : precision_vid,
        'recall_vid'      : recall_vid,
        'f1_vid'          : f1_vid,
        'TP'              : tp,
        'FP'              : fp,
        'TN'              : tn,
        'FN'              : fn,
        'n_positive_vids' : len(positives),
        'n_negative_vids' : len(negatives),
    }


# ──────────────────────────────────────────────
# SUBGROUP ANALYSIS (time / weather / ego)
# ──────────────────────────────────────────────
def subgroup_ap(records, annotations, key):
    """Compute AP broken down by a metadata key ('time', 'weather', 'ego')."""
    groups = {}
    for r in records:
        ann   = annotations.get(r['vid'])
        value = ann[key] if ann else 'Unknown'
        groups.setdefault(value, []).append(r)

    results = {}
    for v, recs in groups.items():
        scores = np.concatenate([r['scores'] for r in recs])
        labels = np.concatenate([r['labels'] for r in recs])
        if labels.sum() == 0 or labels.sum() == len(labels):
            results[v] = float('nan')
        else:
            p, r_, _ = precision_recall_curve(labels, scores)
            results[v] = auc(r_, p)

    return results


# ──────────────────────────────────────────────
# SAVE SCORES
# ──────────────────────────────────────────────
def save_scores(records, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, "frame_scores.npz")
    np.savez(
        out_path,
        vids   = np.array([r['vid']    for r in records]),
        scores = np.array([r['scores'] for r in records]),  # [N, T]
        labels = np.array([r['labels'] for r in records]),  # [N, T]
        y      = np.array([r['y']      for r in records]),
        au     = np.array([r['au']     for r in records]),  # [N, T]
        eu     = np.array([r['eu']     for r in records]),  # [N, T]
    )
    print(f"\n  Scores saved → {out_path}")


# ──────────────────────────────────────────────
# COLLATE (handles the extra 'vid' string field)
# ──────────────────────────────────────────────
def collate_fn(batch):
    features = torch.stack([b[0] for b in batch])
    det      = torch.stack([b[1] for b in batch])
    labels   = torch.stack([b[2] for b in batch])
    y_list   = [b[3] for b in batch]
    vids     = [b[4] for b in batch]
    return features, det, labels, y_list, vids


# ──────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="UString — test-time evaluation")
    parser.add_argument("--model_path",   default="ustring_best.pth",
                        help="Path to saved .pth checkpoint")
    parser.add_argument("--annotations",  default="videos/Crash-1500.txt",
                        help="Path to Crash-1500 annotation file")
    parser.add_argument("--features_dir", default="vgg16_features",
                        help="Root directory of .npz feature files")
    parser.add_argument("--test_split",   default="vgg16_features/test.txt",
                        help="Text file listing test video IDs")
    parser.add_argument("--batch_size",   type=int,   default=10)
    parser.add_argument("--M",            type=int,   default=10,
                        help="MC forward passes (paper uses 10 at test time)")
    parser.add_argument("--threshold",    type=float, default=0.5,
                        help="Decision threshold for TTA / video-level detection")
    parser.add_argument("--fps",          type=float, default=20.0)
    parser.add_argument("--save_scores",  action="store_true",
                        help="Dump per-frame scores to results/frame_scores.npz")
    parser.add_argument("--output_dir",   default="results")

    # Model architecture (must match training)
    parser.add_argument("--feat_dim",   type=int,   default=4096)
    parser.add_argument("--embed_dim",  type=int,   default=512)
    parser.add_argument("--hidden_dim", type=int,   default=256)
    parser.add_argument("--T",          type=int,   default=50)
    parser.add_argument("--pi",         type=float, default=0.5)
    parser.add_argument("--sigma1",     type=float, default=1.0)
    parser.add_argument("--sigma2",     type=float, default=math.exp(-6))

    args = parser.parse_args()

    print(f"\n{'='*55}")
    print(f"  UString — Test Evaluation")
    print(f"{'='*55}")
    print(f"  Device      : {device}")
    print(f"  Checkpoint  : {args.model_path}")
    print(f"  MC samples  : {args.M}")
    print(f"  Threshold   : {args.threshold}")
    print(f"  FPS         : {args.fps}")

    # ── Load annotations ─────────────────────────
    annotations = load_annotations(args.annotations)
    print(f"  Annotations : {len(annotations)} videos loaded")

    # ── Load test split ──────────────────────────
    test_files = load_split(args.test_split, args.features_dir, limit=300)
    print(f"  Test videos : {len(test_files)}")

    test_dataset = CarCrashDataset(test_files, annotations)
    test_loader  = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        collate_fn=collate_fn,
    )

    # ── Build & load model ───────────────────────
    model = UString(
        feat_dim   = args.feat_dim,
        embed_dim  = args.embed_dim,
        hidden_dim = args.hidden_dim,
        T          = args.T,
        pi         = args.pi,
        sigma1     = args.sigma1,
        sigma2     = args.sigma2,
    ).to(device)

    checkpoint = torch.load(args.model_path, map_location=device)
    model.load_state_dict(checkpoint)
    print(f"\n  Checkpoint loaded from '{args.model_path}'")

    # ── Inference ────────────────────────────────
    print(f"\n  Running inference (M={args.M} forward passes per video)…")
    records = collect_results(model, test_loader, M=args.M, fps=args.fps)

    # ── Metrics ──────────────────────────────────
    metrics = compute_metrics(records, threshold=args.threshold, fps=args.fps)

    print(f"\n{'─'*55}")
    print(f"  {'Metric':<28}  Value")
    print(f"{'─'*55}")
    print(f"  {'AP (frame-level)':<28}  {metrics['AP']:.4f}")
    print(f"  {'mTTA (s)':<28}  {metrics['mTTA']:.4f}")
    print(f"  {'mAU':<28}  {metrics['mAU']:.6f}")
    print(f"  {'mEU':<28}  {metrics['mEU']:.6f}")
    print(f"{'─'*55}")
    print(f"  {'Video-level precision':<28}  {metrics['precision_vid']:.4f}")
    print(f"  {'Video-level recall':<28}  {metrics['recall_vid']:.4f}")
    print(f"  {'Video-level F1':<28}  {metrics['f1_vid']:.4f}")
    print(f"{'─'*55}")
    print(f"  TP={metrics['TP']}  FP={metrics['FP']}  "
          f"TN={metrics['TN']}  FN={metrics['FN']}")
    print(f"  Positive videos: {metrics['n_positive_vids']}  "
          f"Negative videos: {metrics['n_negative_vids']}")
    print(f"{'─'*55}")

    # ── Subgroup analysis ─────────────────────────
    for key in ('time', 'weather', 'ego'):
        sub = subgroup_ap(records, annotations, key)
        print(f"\n  AP by {key}:")
        for v, ap in sorted(sub.items(), key=lambda x: str(x[0])):
            tag = f"{ap:.4f}" if not math.isnan(ap) else "  N/A "
            print(f"    {v:<16} {tag}")

    # ── Save scores ───────────────────────────────
    if args.save_scores:
        save_scores(records, args.output_dir)

    print(f"\n{'='*55}\n")


if __name__ == "__main__":
    main()