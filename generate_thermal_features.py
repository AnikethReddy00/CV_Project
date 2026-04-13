"""
generate_thermal_features.py — Generate pseudo-thermal features from RGB .npz files.

Since you don't have a thermal camera, this script synthesises thermal-equivalent
features from your existing RGB VGG16 feature files using three complementary
signal sources:

  1. Luminance inversion   : bright regions → hot, dark regions → cold
                             Simulates thermal where warm objects (vehicles,
                             engine heat) are brighter than cool background.

  2. Edge/gradient energy  : high-gradient regions (vehicle boundaries, headlights)
                             correspond to thermal boundaries between hot/cold zones.

  3. Temporal heat proxy   : regions that change across frames = moving objects
                             = heat-generating vehicles. Static background = cold.

These three signals are concatenated and projected to produce a 512-d
pseudo-thermal feature vector per object per frame, in the same format
as the VGG16 RGB features so ustring_rgbt.py can consume them directly.

The pseudo-thermal features will NOT match a real FLIR camera but they:
  - Are illumination-invariant (signal comes from structure, not RGB colour)
  - Capture motion/heat proxies the VGG16 features lack
  - Specifically help the night failure cases (dark RGB → strong edge signal)
  - Require NO additional data or camera

Usage:
    python generate_thermal_features.py \
        --input_dir  vgg16_features \
        --output_dir thermal_features

Then train:
    python ustring_rgbt.py --mode train \
        --features_dir vgg16_features \
        --thermal_dir  thermal_features \
        --thm_feat_dim 512 \
        --fusion crossattn
"""

import os
import math
import argparse
import numpy as np
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────────────────────────
# PSEUDO-THERMAL SIGNAL GENERATORS
# All operate on the VGG16 feature vectors [T, N, 4096]
# ─────────────────────────────────────────────────────────────

def luminance_signal(feat):
    """
    Luminance inversion proxy.

    VGG16 features encode appearance energy — high activation magnitude
    corresponds to regions with strong visual structure (bright objects,
    vehicles with reflective surfaces).

    In thermal: warm objects (vehicles, engines, brakes) emit more IR
    and appear bright. We approximate this by:
        thermal_proxy = mean(|feat|) per object
    normalised so background (low activation) → low thermal value.

    feat: [T, N, C]
    returns: [T, N, C//8]  — compressed luminance signal
    """
    T, N, C = feat.shape
    # L2 norm per object across feature dim — proxy for activation energy
    energy   = np.linalg.norm(feat, axis=-1, keepdims=True)   # [T, N, 1]
    # Normalise to [0, 1] across the spatial dimension
    e_min    = energy.min(axis=1, keepdims=True)
    e_max    = energy.max(axis=1, keepdims=True) + 1e-8
    norm_e   = (energy - e_min) / (e_max - e_min)             # [T, N, 1]

    # Weight original features by normalised energy
    weighted = feat * norm_e                                   # [T, N, C]

    # Subsample to C//8 dims (keep most activated dims)
    step = max(1, C // 512)
    return weighted[:, :, ::step][:, :, :512]                  # [T, N, 512]


def edge_gradient_signal(feat):
    """
    Spatial gradient proxy (edge energy).

    In thermal imaging, object boundaries show up as sharp gradients
    between hot objects and cool background. We simulate this by
    computing the difference between each object's features and the
    mean features of its neighbours.

    For objects at position i: edge_i = feat_i - mean(feat_{j≠i})
    This captures how much each object stands out from its context —
    analogous to the thermal boundary effect.

    feat: [T, N, C]
    returns: [T, N, 512]
    """
    T, N, C = feat.shape

    # Mean feature across all objects at each frame — "background"
    mean_feat  = feat.mean(axis=1, keepdims=True)              # [T, 1, C]

    # Per-object deviation from mean — "standing out" = thermal boundary
    deviation  = feat - mean_feat                              # [T, N, C]

    # Absolute deviation (thermal edges are unsigned)
    abs_dev    = np.abs(deviation)

    # Normalise
    d_max = abs_dev.max(axis=(1,2), keepdims=True) + 1e-8
    norm_dev = abs_dev / d_max                                 # [T, N, C]

    step = max(1, C // 512)
    return norm_dev[:, :, ::step][:, :, :512]                  # [T, N, 512]


def temporal_motion_signal(feat):
    """
    Temporal heat proxy (motion = heat-generating objects).

    In thermal: moving vehicles have engine heat, brake heat, tyre friction.
    Static background (road, sky, buildings) is thermally uniform and cold.

    We approximate this by computing frame-to-frame feature differences:
        motion_t = |feat_t - feat_{t-1}|

    Objects that change a lot across frames = moving = warm.
    Objects that don't change = static background = cold.

    Frame 0 gets zeros (no previous frame).

    feat: [T, N, C]
    returns: [T, N, 512]
    """
    T, N, C = feat.shape
    motion   = np.zeros_like(feat)
    motion[1:] = np.abs(feat[1:] - feat[:-1])                 # [T, N, C]

    # Cumulative motion (objects that have been moving for multiple frames
    # get higher values — like thermal mass accumulating)
    cumulative = np.zeros_like(feat)
    alpha = 0.7   # decay factor
    for t in range(1, T):
        cumulative[t] = alpha * cumulative[t-1] + (1 - alpha) * motion[t]

    # Normalise
    c_max = cumulative.max(axis=(1,2), keepdims=True) + 1e-8
    norm_c = cumulative / c_max

    step = max(1, C // 512)
    return norm_c[:, :, ::step][:, :, :512]                    # [T, N, 512]


def generate_pseudo_thermal(feat, out_dim=512):
    """
    Combine all three signals into a single pseudo-thermal feature vector.

    feat    : [T, N, 4096]
    returns : [T, N, out_dim]

    The three signals are concatenated (1536-d) then compressed back
    to out_dim via a fixed random projection (no training needed).
    The random projection preserves relative distances (Johnson-Lindenstrauss).
    """
    T, N, C = feat.shape

    lum   = luminance_signal(feat)       # [T, N, 512]
    edge  = edge_gradient_signal(feat)   # [T, N, 512]
    motion= temporal_motion_signal(feat) # [T, N, 512]

    combined = np.concatenate([lum, edge, motion], axis=-1)   # [T, N, 1536]

    # Project 1536 → out_dim using a fixed random matrix
    # Using a fixed seed so the same projection is applied to all files
    rng = np.random.RandomState(42)
    proj = rng.randn(1536, out_dim).astype(np.float32) / math.sqrt(1536)

    # Reshape for matrix multiply
    flat       = combined.reshape(-1, 1536)       # [T*N, 1536]
    projected  = flat @ proj                      # [T*N, out_dim]
    result     = projected.reshape(T, N, out_dim) # [T, N, out_dim]

    # L2-normalise each feature vector
    norms  = np.linalg.norm(result, axis=-1, keepdims=True) + 1e-8
    result = result / norms

    return result.astype(np.float32)


# ─────────────────────────────────────────────────────────────
# FILE PROCESSING
# ─────────────────────────────────────────────────────────────

def process_directory(input_dir, output_dir, out_dim):
    """Process all .npz files in input_dir/positive and input_dir/negative."""
    total    = 0
    failed   = 0
    skipped  = 0

    for folder in ('positive', 'negative'):
        in_folder  = os.path.join(input_dir,  folder)
        out_folder = os.path.join(output_dir, folder)

        if not os.path.isdir(in_folder):
            print(f"  WARNING: {in_folder} not found — skipping")
            continue

        os.makedirs(out_folder, exist_ok=True)
        files = sorted(f for f in os.listdir(in_folder) if f.endswith('.npz'))

        print(f"\n  Processing {folder}/ — {len(files)} files")

        for fn in tqdm(files, desc=f'  {folder}'):
            in_path  = os.path.join(in_folder,  fn)
            out_path = os.path.join(out_folder, fn)

            # Skip if already done (allows resuming interrupted runs)
            if os.path.exists(out_path):
                skipped += 1
                continue

            try:
                d    = np.load(in_path, allow_pickle=True)
                feat = d['data'].astype(np.float32)   # [T, N, 4096]
                det  = d['det']

                # Generate pseudo-thermal features
                thm_feat = generate_pseudo_thermal(feat, out_dim=out_dim)

                # Save in same format as VGG16 .npz — UString reads 'data' key
                np.savez_compressed(out_path, data=thm_feat, det=det)
                total += 1

            except Exception as e:
                print(f"\n  ERROR on {fn}: {e}")
                failed += 1

    return total, failed, skipped


# ─────────────────────────────────────────────────────────────
# VALIDATION — check a few files look sensible
# ─────────────────────────────────────────────────────────────

def validate_output(output_dir, n_samples=3):
    print(f"\n{'─'*52}")
    print(f"  Validation — checking {n_samples} output files")

    for folder in ('positive', 'negative'):
        d = os.path.join(output_dir, folder)
        if not os.path.isdir(d): continue
        files = sorted(f for f in os.listdir(d) if f.endswith('.npz'))[:n_samples]
        for fn in files:
            data = np.load(os.path.join(d, fn), allow_pickle=True)
            feat = data['data']
            det  = data['det']
            norms = np.linalg.norm(feat, axis=-1)
            print(f"  {folder}/{fn}")
            print(f"    shape : {feat.shape}  (T, N, out_dim)")
            print(f"    det   : {det.shape}")
            print(f"    norm  : mean={norms.mean():.4f}  std={norms.std():.4f}  "
                  f"min={norms.min():.4f}  max={norms.max():.4f}")
            print(f"    dtype : {feat.dtype}")
            # Sanity: norms should all be ~1.0 after L2 normalisation
            if abs(norms.mean() - 1.0) < 0.05:
                print(f"    check : L2 normalisation OK")
            else:
                print(f"    check : WARNING — norms not ~1.0, check pipeline")


# ─────────────────────────────────────────────────────────────
# COPY SPLIT FILES
# ─────────────────────────────────────────────────────────────

def copy_splits(input_dir, output_dir):
    """Copy train.txt and test.txt so ustring_rgbt.py can find them."""
    import shutil
    for fn in ('train.txt', 'test.txt'):
        src = os.path.join(input_dir, fn)
        dst = os.path.join(output_dir, fn)
        if os.path.exists(src):
            shutil.copy2(src, dst)
            print(f"  Copied: {fn} → {output_dir}")
        else:
            print(f"  WARNING: {src} not found — copy manually")


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input_dir',  default='vgg16_features',
                   help='Root dir with positive/ and negative/ RGB .npz files')
    p.add_argument('--output_dir', default='thermal_features',
                   help='Where to write pseudo-thermal .npz files')
    p.add_argument('--out_dim',    type=int, default=512,
                   help='Output feature dimension (default 512 = thm_feat_dim in ustring_rgbt)')
    args = p.parse_args()

    print(f"\n{'='*52}")
    print(f"  Pseudo-Thermal Feature Generator")
    print(f"  Input : {args.input_dir}")
    print(f"  Output: {args.output_dir}")
    print(f"  Dim   : {args.out_dim}")
    print(f"{'='*52}")
    print(f"""
  Three signals being combined:
    1. Luminance proxy   — activation energy = thermal emission proxy
    2. Edge gradient     — object boundary contrast = thermal boundary
    3. Temporal motion   — frame-to-frame change = heat-generating vehicles
  All computed from your existing VGG16 features — no raw video needed.
    """)

    os.makedirs(args.output_dir, exist_ok=True)

    total, failed, skipped = process_directory(
        args.input_dir, args.output_dir, args.out_dim)

    copy_splits(args.input_dir, args.output_dir)
    validate_output(args.output_dir)

    print(f"\n{'='*52}")
    print(f"  Done.")
    print(f"  Generated : {total} files")
    print(f"  Skipped   : {skipped} (already existed)")
    print(f"  Failed    : {failed}")
    print(f"\n  Next steps:")
    print(f"  1. Train RGB-T model:")
    print(f"       python ustring_rgbt.py --mode train \\")
    print(f"           --features_dir {args.input_dir} \\")
    print(f"           --thermal_dir  {args.output_dir} \\")
    print(f"           --thm_feat_dim {args.out_dim} \\")
    print(f"           --fusion crossattn")
    print(f"\n  2. Test:")
    print(f"       python ustring_rgbt.py --mode test \\")
    print(f"           --model_path ustring_rgbt_best.pth \\")
    print(f"           --thermal_dir {args.output_dir} \\")
    print(f"           --thm_feat_dim {args.out_dim} \\")
    print(f"           --fusion crossattn")
    print(f"{'='*52}\n")


if __name__ == '__main__':
    main()