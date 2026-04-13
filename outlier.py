"""
outlier_analysis.py — Comprehensive failure analysis of the trained UString model.

Answers:
  1. Which videos does the model get completely wrong? (outliers)
  2. Where in the video does it fail? (temporal failure patterns)
  3. What scene conditions cause failure? (day/night/weather/ego)
  4. Is the failure from spatial reasoning (GCN) or temporal memory (GRU)?
  5. Where is VGG16 likely the bottleneck vs the architecture?

Run:
    python outlier_analysis.py --model_path ustring_best.pth
"""

import os, math, argparse
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.metrics import precision_recall_curve, auc
import warnings
warnings.filterwarnings('ignore')

# ── reuse everything from ustring_fixed ──────────────────────
import importlib.util, sys
spec = importlib.util.spec_from_file_location("uf", "train@857-1.py")
mod  = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

device = mod.device


# ─────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────
def load_everything(args):
    ann        = mod.load_annotations(args.annotations)
    test_files = mod.load_split(args.test_split, args.features_dir, 'test')
    model      = mod.UString(img_w=args.img_w, img_h=args.img_h).to(device)
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model.eval()
    loader = DataLoader(
        mod.CarCrashDataset(test_files, ann),
        batch_size=10, collate_fn=mod.collate_fn, num_workers=0, shuffle=False
    )
    return ann, test_files, model, loader


def run_inference(model, loader, M=10):
    """Full inference with per-frame scores, uncertainty, and raw hidden states."""
    records = []
    model.eval()
    with torch.no_grad():
        for feat, det, labels, y_list, vids in tqdm(loader, desc='  Inference'):
            feat, det = feat.to(device), det.to(device)
            pred, al, ep, _ = model(feat, det, M=M, training=False)
            au = al.diagonal(dim1=-2, dim2=-1).sum(-1)   # [B, T]
            eu = ep.diagonal(dim1=-2, dim2=-1).sum(-1)   # [B, T]
            for b in range(feat.shape[0]):
                records.append({
                    'vid'       : vids[b],
                    'scores'    : pred[b,:,1].cpu().numpy(),      # [T]
                    'labels'    : labels[b,:,1].cpu().numpy(),    # [T]
                    'y'         : int(y_list[b]),
                    'au'        : au[b].cpu().numpy(),            # [T]
                    'eu'        : eu[b].cpu().numpy(),            # [T]
                    'is_pos'    : labels[b,:,1].sum().item() > 0,
                    'max_score' : pred[b,:,1].max().item(),
                    'mean_score': pred[b,:,1].mean().item(),
                })
    return records


def classify_outcome(r, thresh):
    """Classify each video into one of 5 outcome categories."""
    fired  = np.where(r['scores'] > thresh)[0]
    is_pos = r['is_pos']

    if is_pos:
        if len(fired) == 0:
            return 'FN_never_fired'          # missed entirely
        elif fired[0] >= r['y']:
            return 'FN_too_late'             # fired after accident started
        else:
            advance = r['y'] - fired[0]
            if advance >= 10:
                return 'TP_early'            # fired 1s+ before accident
            else:
                return 'TP_late'             # fired < 1s before accident
    else:
        if len(fired) > 0:
            return 'FP'                      # false alarm on safe video
        else:
            return 'TN'


# ─────────────────────────────────────────────────────────────
# ANALYSIS FUNCTIONS
# ─────────────────────────────────────────────────────────────

def section(title):
    print(f"\n{'═'*60}")
    print(f"  {title}")
    print(f"{'═'*60}")


def analyse_outcomes(records, thresh, fps=10.0):
    section("1. OUTCOME DISTRIBUTION")
    counts = {}
    for r in records:
        o = classify_outcome(r, thresh)
        counts[o] = counts.get(o, 0) + 1

    total = len(records)
    order = ['TP_early','TP_late','FN_never_fired','FN_too_late','FP','TN']
    desc  = {
        'TP_early'       : 'Detected ≥1s before accident  ← ideal',
        'TP_late'        : 'Detected <1s before accident   ← acceptable',
        'FN_never_fired' : 'Never fired on crash video     ← worst failure',
        'FN_too_late'    : 'Fired after accident started   ← timing failure',
        'FP'             : 'False alarm on safe video      ← false positive',
        'TN'             : 'Correctly silent on safe video ← ideal',
    }
    for o in order:
        c = counts.get(o, 0)
        bar = '█' * int(c/total*40)
        print(f"  {o:<22} {c:4d} ({c/total*100:5.1f}%)  {bar}")
        print(f"    {desc[o]}")

    return counts


def analyse_score_distributions(records, thresh):
    section("2. SCORE DISTRIBUTIONS — where VGG16 might be failing")

    pos = [r for r in records if r['is_pos']]
    neg = [r for r in records if not r['is_pos']]

    pos_max = np.array([r['max_score'] for r in pos])
    neg_max = np.array([r['max_score'] for r in neg])

    print(f"\n  Max score per video (higher = more confident):")
    print(f"  Positive: mean={pos_max.mean():.3f}  std={pos_max.std():.3f}  "
          f"min={pos_max.min():.3f}  max={pos_max.max():.3f}")
    print(f"  Negative: mean={neg_max.mean():.3f}  std={neg_max.std():.3f}  "
          f"min={neg_max.min():.3f}  max={neg_max.max():.3f}")

    # Separation = ability to distinguish pos from neg
    overlap_zone_pos = (pos_max < thresh).sum()
    overlap_zone_neg = (neg_max > thresh).sum()
    print(f"\n  Positive videos scoring BELOW threshold {thresh:.2f}: "
          f"{overlap_zone_pos} ({overlap_zone_pos/len(pos)*100:.1f}%)")
    print(f"  Negative videos scoring ABOVE threshold {thresh:.2f}: "
          f"{overlap_zone_neg} ({overlap_zone_neg/len(neg)*100:.1f}%)")

    # Score distribution histogram
    print(f"\n  Positive max-score histogram:")
    bins = np.arange(0, 1.1, 0.1)
    hist, _ = np.histogram(pos_max, bins=bins)
    for i, c in enumerate(hist):
        bar = '█' * int(c/len(pos)*50)
        flag = ' ← below threshold (missed)' if bins[i+1] <= thresh else ''
        print(f"    [{bins[i]:.1f}-{bins[i+1]:.1f}): {c:4d}  {bar}{flag}")

    print(f"\n  Negative max-score histogram:")
    hist, _ = np.histogram(neg_max, bins=bins)
    for i, c in enumerate(hist):
        bar = '█' * int(c/len(neg)*50)
        flag = ' ← above threshold (false alarm)' if bins[i] >= thresh else ''
        print(f"    [{bins[i]:.1f}-{bins[i+1]:.1f}): {c:4d}  {bar}{flag}")

    # Confusion zone: positive videos with low scores
    hard_pos = sorted(pos, key=lambda r: r['max_score'])[:10]
    print(f"\n  10 HARDEST positive videos (lowest max score — VGG16 bottleneck candidates):")
    print(f"  {'vid':<10} {'max_sc':>7} {'y':>5} {'outcome':<22}")
    for r in hard_pos:
        print(f"  {r['vid']:<10} {r['max_score']:>7.3f} {r['y']:>5}  "
              f"{classify_outcome(r, thresh)}")


def analyse_temporal_failures(records, thresh, fps=10.0):
    section("3. TEMPORAL FAILURE PATTERNS")

    pos = [r for r in records if r['is_pos']]

    # When does the model fire relative to y?
    fire_frames = []
    for r in pos:
        fired = np.where(r['scores'] > thresh)[0]
        if len(fired) and fired[0] < r['y']:
            fire_frames.append(fired[0] - r['y'])   # negative = early

    fire_frames = np.array(fire_frames)
    print(f"\n  Positive videos that fire before accident: {len(fire_frames)}/{len(pos)}")
    if len(fire_frames):
        print(f"  Mean frames before accident: {-fire_frames.mean():.1f}  "
              f"({-fire_frames.mean()/fps:.2f}s)")
        print(f"  Std: {fire_frames.std():.1f} frames")
        print(f"\n  Distribution of firing time relative to accident (y):")
        bins = [(-50,-30),(-30,-20),(-20,-10),(-10,-5),(-5,-1),(-1,0)]
        for lo,hi in bins:
            c = ((fire_frames>=lo)&(fire_frames<hi)).sum()
            bar = '█'*int(c/max(len(fire_frames),1)*40)
            print(f"    [{lo:4d} to {hi:3d} frames]: {c:4d}  {bar}  "
                  f"({-hi/fps:.1f}s–{-lo/fps:.1f}s before crash)")

    # Score curve shape analysis — does it rise smoothly or spike suddenly?
    smooth_count = 0
    spike_count  = 0
    for r in pos:
        sc = r['scores']
        # Smooth: score rises gradually (gradient is small and consistent)
        # Spike: score jumps suddenly (large gradient at one frame)
        grad = np.diff(sc)
        if grad.max() > 0.3:   # sudden jump > 0.3 in one frame
            spike_count += 1
        else:
            smooth_count += 1

    print(f"\n  Score curve shape (positive videos):")
    print(f"  Gradual rise (smooth):  {smooth_count} ({smooth_count/len(pos)*100:.1f}%)")
    print(f"  Sudden spike:           {spike_count}  ({spike_count/len(pos)*100:.1f}%)")
    print(f"  → Spike-dominant means VGG16 only sees the crash at the moment of impact,")
    print(f"    not the pre-crash buildup. A temporal feature extractor (R3D, SlowFast)")
    print(f"    would provide smoother pre-crash signal.")


def analyse_uncertainty(records, thresh):
    section("4. UNCERTAINTY ANALYSIS — BNN quality")

    pos = [r for r in records if r['is_pos']]
    neg = [r for r in records if not r['is_pos']]
    fn  = [r for r in pos if classify_outcome(r, thresh).startswith('FN')]
    tp  = [r for r in pos if classify_outcome(r, thresh).startswith('TP')]

    def mean_eu(group):
        return np.mean([r['eu'].mean() for r in group]) if group else 0

    def mean_au(group):
        return np.mean([r['au'].mean() for r in group]) if group else 0

    print(f"\n  Mean epistemic uncertainty (mEU) by group:")
    print(f"  TP (correct detections):  {mean_eu(tp):.6f}")
    print(f"  FN (missed crashes):      {mean_eu(fn):.6f}  "
          + ("← higher EU on failures = BNN is uncertain where VGG16 fails"
             if fn and mean_eu(fn) > mean_eu(tp) else
             "← EU not higher on failures = uncertainty not well-calibrated"))
    print(f"  Negative videos:          {mean_eu(neg):.6f}")

    print(f"\n  Mean aleatoric uncertainty (mAU) by group:")
    print(f"  TP: {mean_au(tp):.6f}  FN: {mean_au(fn):.6f}  TN/FP: {mean_au(neg):.6f}")

    # Does EU increase before the accident? (Paper's ranking loss target)
    eu_before, eu_after = [], []
    for r in pos:
        y = r['y']
        if y > 5 and y < 45:
            eu_before.append(r['eu'][:y].mean())
            eu_after.append(r['eu'][y:].mean() if y < 50 else r['eu'][-1])

    if eu_before:
        print(f"\n  EU before accident: {np.mean(eu_before):.6f}")
        print(f"  EU after  accident: {np.mean(eu_after):.6f}")
        if np.mean(eu_after) > np.mean(eu_before):
            print(f"  ✓ EU increases during accident — ranking loss working")
        else:
            print(f"  ✗ EU does not increase during accident — ranking loss not working")


def analyse_metadata_failures(records, thresh, ann):
    section("5. FAILURE BREAKDOWN BY SCENE CONDITIONS")

    outcomes = {o: {'count':0,'fail':0} for o in
                ['Day','Night','Normal','Rainy','Snowy','ego_yes','ego_no']}

    for r in records:
        if not r['is_pos']:
            continue
        a   = ann.get(r['vid']) or ann.get(mod.norm_id(r['vid']))
        out = classify_outcome(r, thresh)
        ok  = out.startswith('TP')

        if a:
            for key in ('time','weather'):
                v = a.get(key,'Unknown')
                if v in outcomes:
                    outcomes[v]['count'] += 1
                    if not ok: outcomes[v]['fail'] += 1
            ego_key = 'ego_yes' if a.get('ego') else 'ego_no'
            outcomes[ego_key]['count'] += 1
            if not ok: outcomes[ego_key]['fail'] += 1

    print(f"\n  {'Condition':<12} {'Total':>6} {'Failed':>7} {'Fail%':>7}  Bar")
    for k, v in outcomes.items():
        if v['count'] == 0: continue
        pct = v['fail']/v['count']*100
        bar = '█'*int(pct/100*30)
        print(f"  {k:<12} {v['count']:>6} {v['fail']:>7} {pct:>6.1f}%  {bar}")

    print(f"\n  → Highest failure rate condition = where VGG16 features are weakest.")
    print(f"    Night/Rainy/Snowy failures suggest VGG16 ImageNet pretraining")
    print(f"    does not generalise to low-light or weather-degraded dashcam frames.")


def analyse_vgg16_bottleneck(records, test_files, thresh):
    section("6. VGG16 FEATURE QUALITY INDICATORS")

    pos = [r for r in records if r['is_pos']]

    # Indicator 1: Do hard examples (low max score) cluster in certain y ranges?
    hard  = [r for r in pos if r['max_score'] < 0.7]
    easy  = [r for r in pos if r['max_score'] >= 0.7]
    hard_y = np.array([r['y'] for r in hard]) if hard else np.array([])
    easy_y = np.array([r['y'] for r in easy]) if easy else np.array([])

    print(f"\n  Easy positives (max_score≥0.7): {len(easy)}  "
          f"mean y={easy_y.mean():.1f}" if len(easy_y) else "")
    print(f"  Hard positives (max_score<0.7): {len(hard)}  "
          f"mean y={hard_y.mean():.1f}" if len(hard_y) else "")

    if len(hard_y) and len(easy_y):
        if hard_y.mean() < easy_y.mean():
            print(f"  → Hard examples have EARLIER accidents (y={hard_y.mean():.1f} vs {easy_y.mean():.1f})")
            print(f"    VGG16 struggles with subtle pre-crash patterns far from impact.")
            print(f"    A video backbone (R3D-18, SlowFast) would capture motion cues earlier.")
        else:
            print(f"  → Hard examples have LATER accidents (y={hard_y.mean():.1f} vs {easy_y.mean():.1f})")
            print(f"    Suggests VGG16 features are good at early detection but miss fast crashes.")

    # Indicator 2: Score variance — high variance = unstable features
    pos_var = np.array([r['scores'].var() for r in pos])
    neg_var = np.array([r['scores'].var() for r in records if not r['is_pos']])
    print(f"\n  Score variance (instability indicator):")
    print(f"  Positive videos: mean={pos_var.mean():.4f}  std={pos_var.std():.4f}")
    print(f"  Negative videos: mean={neg_var.mean():.4f}  std={neg_var.std():.4f}")
    if neg_var.mean() > 0.01:
        print(f"  → High variance on negatives suggests VGG16 activates on irrelevant")
        print(f"    textures (road markings, shadows) that trigger false alarms.")

    # Indicator 3: Frame-level score monotonicity
    non_mono = 0
    for r in pos:
        sc = r['scores']
        y  = r['y']
        if y > 5:
            # Score should generally increase toward y, not oscillate
            pre = sc[:y]
            drops = (np.diff(pre) < -0.1).sum()
            if drops > 3:
                non_mono += 1
    print(f"\n  Positive videos with oscillating pre-crash scores: "
          f"{non_mono}/{len(pos)} ({non_mono/len(pos)*100:.1f}%)")
    print(f"  → High oscillation = VGG16 frame features are noisy/inconsistent.")
    print(f"    Temporal feature extractors (TSM, TDN) reduce this by aggregating")
    print(f"    motion across frames rather than treating each frame independently.")


def feature_extractor_recommendations(records, thresh):
    section("7. FEATURE EXTRACTOR RECOMMENDATIONS")

    pos = [r for r in records if r['is_pos']]

    # Measure spike vs smooth
    spike_pct = sum(1 for r in pos
                    if np.diff(r['scores']).max() > 0.3) / len(pos) * 100

    # Measure missed early
    missed_early = sum(1 for r in pos
                       if r['y'] > 10 and
                       np.where(r['scores']>thresh)[0].size == 0) / len(pos) * 100

    print(f"""
  Current setup: VGG16 per-frame features → UString GCN+GRU

  Measured weaknesses:
    Spike-only detections:    {spike_pct:.1f}%  (model only sees crash at impact)
    Missed early accidents:   {missed_early:.1f}%  (fails when crash is far away)

  Recommended replacements by impact:

  ┌─────────────────────────────────────────────────────────┐
  │ 1. ResNet-50 (ImageNet)  — drop-in replacement          │
  │    Same frame-level setup, better features              │
  │    Expected AP gain: +2-5%  Training: same speed        │
  │    Best for: fixing texture/appearance failures          │
  ├─────────────────────────────────────────────────────────┤
  │ 2. TSM (Temporal Shift Module)  ← RECOMMENDED           │
  │    Shifts feature channels across frames — captures      │
  │    motion without 3D convolutions                        │
  │    Expected AP gain: +5-10%  Training: 1.5x slower      │
  │    Best for: fixing oscillating scores & spike detection │
  ├─────────────────────────────────────────────────────────┤
  │ 3. R3D-18 / R(2+1)D  — 3D CNN                          │
  │    Extracts spatio-temporal features from clip segments  │
  │    Expected AP gain: +8-15%  Training: 3x slower        │
  │    Best for: pre-crash motion patterns (swerving, brake) │
  ├─────────────────────────────────────────────────────────┤
  │ 4. SlowFast (Feichtenhofer et al.)  — highest ceiling   │
  │    Dual-pathway: slow (appearance) + fast (motion)       │
  │    Expected AP gain: +10-20%  Training: 4x slower       │
  │    Best for: matching paper's reported AP on CCD         │
  └─────────────────────────────────────────────────────────┘

  For your research: the key finding is that VGG16 treats each
  frame independently. The GRU in UString compensates partially,
  but pre-crash motion cues (vehicles accelerating, lane changes)
  are invisible to VGG16 since they span multiple frames.
  A temporal extractor would give the GCN richer input features
  that already encode motion, reducing the burden on the GRU.
    """)


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model_path',   default='ustring_best.pth')
    p.add_argument('--annotations',  default='videos/Crash-1500.txt')
    p.add_argument('--features_dir', default='vgg16_features')
    p.add_argument('--test_split',   default='vgg16_features/test.txt')
    p.add_argument('--img_w',        type=float, default=1280.0)
    p.add_argument('--img_h',        type=float, default=720.0)
    p.add_argument('--fps',          type=float, default=10.0)
    p.add_argument('--M',            type=int,   default=10)
    args = p.parse_args()

    print(f"\n{'═'*60}")
    print(f"  UString Outlier & Feature Analysis")
    print(f"  Model: {args.model_path}")
    print(f"{'═'*60}")

    ann, test_files, model, loader = load_everything(args)

    print(f"\n  Running inference (M={args.M})...")
    records = run_inference(model, loader, M=args.M)

    # Find best threshold from records themselves
    thresh = mod.best_thresh(records)
    m      = mod.calc_metrics(records, thresh=thresh, fps=args.fps)

    print(f"\n  Overall: video AP={m['AP_video']*100:.2f}%  "
          f"frame AP={m['AP']*100:.2f}%  mTTA={m['mTTA']:.2f}s  "
          f"threshold={thresh:.3f}")

    analyse_outcomes(records, thresh, args.fps)
    analyse_score_distributions(records, thresh)
    analyse_temporal_failures(records, thresh, args.fps)
    analyse_uncertainty(records, thresh)
    analyse_metadata_failures(records, thresh, ann)
    analyse_vgg16_bottleneck(records, test_files, thresh)
    feature_extractor_recommendations(records, thresh)

    # Save failure cases for manual inspection
    failures = [r for r in records
                if classify_outcome(r, thresh) in
                ('FN_never_fired','FN_too_late','FP')]
    out = 'results/failure_cases.txt'
    os.makedirs('results', exist_ok=True)
    with open(out, 'w') as f:
        f.write(f"vid,outcome,max_score,y,mean_eu\n")
        for r in sorted(failures, key=lambda x: x['max_score']):
            f.write(f"{r['vid']},{classify_outcome(r,thresh)},"
                    f"{r['max_score']:.4f},{r['y']},{r['eu'].mean():.6f}\n")
    print(f"\n  Failure cases saved → {out}  ({len(failures)} videos)")


if __name__ == '__main__':
    main()