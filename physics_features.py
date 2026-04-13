"""
physics_features.py — Augment existing .npz files with physics-grounded signals.

Computes from bbox trajectories (det array) — no raw video needed:

  1. Relative velocity   : how fast each object is moving (px/frame normalised)
  2. Time-to-collision   : TTC = distance / closing_speed for each object pair
  3. Object danger score : combines velocity + TTC + size into one danger value
  4. Ego compensation    : subtracts dominant motion to isolate object movement

These are appended to the 'det' array as extra columns OR saved as a
separate 'physics' array [T, N, physics_dim] that ustring_physics.py reads.

Usage:
    python physics_features.py \
        --input_dir vgg16_features \
        --output_dir physics_features

Then train with physics-augmented model:
    python ustring_physics.py --mode train \
        --features_dir vgg16_features \
        --physics_dir  physics_features
"""

import os
import argparse
import numpy as np
from tqdm import tqdm


# ─────────────────────────────────────────────────────────────
# PHYSICS COMPUTATIONS  (all from bbox trajectories)
# ─────────────────────────────────────────────────────────────

def bbox_centers_sizes(det):
    """
    det: [T, N, 6]  — [x1, y1, x2, y2, *, *] in pixels
    returns:
        centers : [T, N, 2]  normalised (0-1)
        sizes   : [T, N, 1]  area normalised by frame area
        widths  : [T, N, 1]
        heights : [T, N, 1]
    """
    x1, y1, x2, y2 = det[:,:,0], det[:,:,1], det[:,:,2], det[:,:,3]

    # Normalise to [0,1] using actual bbox range (robust to different resolutions)
    img_w = det[:,:,2].max() + 1e-8
    img_h = det[:,:,3].max() + 1e-8

    cx = ((x1 + x2) / 2) / img_w          # [T, N]
    cy = ((y1 + y2) / 2) / img_h
    w  = (x2 - x1).clip(0) / img_w
    h  = (y2 - y1).clip(0) / img_h
    area = (w * h).clip(0)                 # [T, N]

    centers = np.stack([cx, cy], axis=-1)  # [T, N, 2]
    sizes   = area[:, :, None]            # [T, N, 1]
    widths  = w[:, :, None]
    heights = h[:, :, None]

    return centers, sizes, widths, heights


def compute_velocity(centers, sizes):
    """
    Per-object velocity from bbox center displacement.

    velocity_t = center_t - center_{t-1}
    Frame 0 gets zeros.

    Also computes size_change (growing bbox = object approaching camera).

    centers: [T, N, 2]
    sizes  : [T, N, 1]
    returns: [T, N, 4]  — [vx, vy, speed, size_change]
    """
    T, N, _ = centers.shape

    vel = np.zeros((T, N, 2), dtype=np.float32)
    vel[1:] = centers[1:] - centers[:-1]          # [T, N, 2]

    speed       = np.linalg.norm(vel, axis=-1, keepdims=True)  # [T, N, 1]
    size_change = np.zeros((T, N, 1), dtype=np.float32)
    size_change[1:] = sizes[1:] - sizes[:-1]      # positive = growing = approaching

    return np.concatenate([vel, speed, size_change], axis=-1)   # [T, N, 4]


def compute_ttc(centers, sizes, velocities):
    """
    Time-to-collision for each object relative to the ego vehicle (camera).

    TTC = distance / closing_speed

    We treat the camera position as (0.5, 0.8) in normalised coords
    (bottom-centre of frame — where the dashcam sits).

    For each object:
        distance      = distance from camera to object center
        closing_speed = rate at which distance is decreasing (positive = approaching)
        TTC           = distance / closing_speed

    TTC is clipped to [0, 1] after normalisation (0 = imminent, 1 = far/safe).

    centers   : [T, N, 2]
    sizes     : [T, N, 1]
    velocities: [T, N, 4]
    returns   : [T, N, 3]  — [distance, closing_speed, ttc_normalised]
    """
    T, N, _ = centers.shape
    ego_pos  = np.array([0.5, 0.8], dtype=np.float32)  # camera position

    # Distance from each object to camera
    diff     = centers - ego_pos[None, None, :]           # [T, N, 2]
    dist     = np.linalg.norm(diff, axis=-1)              # [T, N]

    # Closing speed = negative rate of change of distance
    dist_change = np.zeros((T, N), dtype=np.float32)
    dist_change[1:] = dist[:-1] - dist[1:]               # positive = approaching

    # Size-based closing: larger bbox = closer to camera
    # velocities[:,:,3] is already [T, N] — no squeeze needed
    size_rate = velocities[:, :, 3]                        # [T, N]

    # Combined closing speed
    closing = (dist_change + size_rate * 5).clip(0)       # [T, N]

    # TTC: smaller = more dangerous
    ttc = np.where(closing > 1e-4,
                   dist / (closing + 1e-6),
                   np.full_like(dist, 10.0))              # [T, N]

    # Normalise TTC to [0, 1]: 0 = imminent collision, 1 = safe
    ttc_norm = 1.0 - (ttc / (ttc.max() + 1e-8)).clip(0, 1)  # [T, N]

    return np.stack([dist, closing, ttc_norm], axis=-1).astype(np.float32)  # [T,N,3]


def compute_danger_score(velocity, ttc_feats, sizes):
    """
    Per-object scalar danger score combining:
        - Speed          (fast objects = dangerous)
        - TTC            (low TTC = imminent = dangerous)
        - Size change    (growing bbox = approaching)
        - Absolute size  (large object in frame = close = dangerous)

    Returns [T, N, 1] normalised danger score in [0, 1].
    0 = safe background object, 1 = imminent collision target.
    """
    speed       = velocity[:, :, 2:3].clip(0)   # [T, N, 1]
    size_change = velocity[:, :, 3:4].clip(0)   # positive = approaching
    ttc_danger  = ttc_feats[:, :, 2:3]          # already in [0,1], higher = dangerous
    size        = sizes                          # [T, N, 1]

    # Weighted combination
    danger = (0.3 * speed / (speed.max() + 1e-8)
            + 0.4 * ttc_danger
            + 0.2 * size_change / (size_change.max() + 1e-8)
            + 0.1 * size / (size.max() + 1e-8))

    # Normalise
    d_max  = danger.max(axis=(0,1), keepdims=True) + 1e-8
    return (danger / d_max).astype(np.float32)   # [T, N, 1]


def compute_ego_compensation(centers, velocities):
    """
    Subtract estimated ego (camera) motion from each object's velocity.

    The dominant motion across all background objects = ego motion.
    We estimate this as the median velocity across all N objects at each frame.
    Objects that deviate strongly from median = actually moving = dangerous.

    Returns [T, N, 3]:
        [ego_compensated_vx, ego_compensated_vy, relative_speed]
    """
    T, N, _ = centers.shape

    vel_xy   = velocities[:, :, :2]             # [T, N, 2]

    # Median velocity = ego motion estimate (robust to outliers)
    ego_vel  = np.median(vel_xy, axis=1, keepdims=True)  # [T, 1, 2]

    # Relative velocity (object motion minus ego motion)
    rel_vel  = vel_xy - ego_vel                  # [T, N, 2]
    rel_speed= np.linalg.norm(rel_vel, axis=-1, keepdims=True)  # [T, N, 1]

    return np.concatenate([rel_vel, rel_speed], axis=-1).astype(np.float32)  # [T,N,3]


def compute_pairwise_risk(centers, velocities, det):
    """
    Pairwise risk between all object pairs.

    For each object i, compute the maximum risk posed by any other object j:
        risk_ij = closing_speed_ij / distance_ij

    Then take max over j to get per-object risk score.

    Returns [T, N, 1] — per-object pairwise collision risk.
    """
    T, N, _ = centers.shape

    # Pairwise distances
    ci = centers[:, :, None, :]        # [T, N, 1, 2]
    cj = centers[:, None, :, :]        # [T, 1, N, 2]
    dist_ij = np.linalg.norm(ci - cj + 1e-8, axis=-1)  # [T, N, N]

    # Pairwise relative velocity
    vi  = velocities[:, :, None, :2]   # [T, N, 1, 2]
    vj  = velocities[:, None, :, :2]   # [T, 1, N, 2]
    rel = vi - vj                       # [T, N, N, 2]

    # Closing speed: rate at which objects approach each other
    direction    = (cj - ci) / (np.linalg.norm(ci - cj, axis=-1, keepdims=True) + 1e-8)
    closing      = -(rel * direction).sum(axis=-1).clip(0)   # [T, N, N]

    # Risk = closing_speed / distance
    risk_ij = closing / (dist_ij + 1e-4)                     # [T, N, N]

    # Zero out self-pairs using diagonal indexing
    for n in range(N):
        risk_ij[:, n, n] = 0

    # Per-object risk = max risk with any other object
    max_risk = risk_ij.max(axis=-1, keepdims=True)           # [T, N, 1]

    # Normalise
    r_max = max_risk.max() + 1e-8
    return (max_risk / r_max).astype(np.float32)


def generate_physics_features(det, physics_dim=16):
    """
    Master function: compute all physics signals from det boxes.

    det    : [T, N, 6]
    returns: [T, N, physics_dim]

    Breakdown of physics_dim=16:
        4 — velocity (vx, vy, speed, size_change)
        3 — TTC features (distance, closing_speed, ttc_norm)
        1 — danger score
        3 — ego-compensated velocity (rel_vx, rel_vy, rel_speed)
        1 — pairwise collision risk
        2 — bbox size (width, height)
        1 — bbox area
        1 — aspect ratio (width/height)
    Total = 16
    """
    centers, sizes, widths, heights = bbox_centers_sizes(det)

    vel    = compute_velocity(centers, sizes)           # [T, N, 4]
    ttc    = compute_ttc(centers, sizes, vel)           # [T, N, 3]
    danger = compute_danger_score(vel, ttc, sizes)      # [T, N, 1]
    ego    = compute_ego_compensation(centers, vel)     # [T, N, 3]
    risk   = compute_pairwise_risk(centers, vel, det)   # [T, N, 1]

    # Additional geometric features
    aspect = (widths / (heights + 1e-8)).clip(0.1, 10)  # [T, N, 1]

    physics = np.concatenate([
        vel,       # 4
        ttc,       # 3
        danger,    # 1
        ego,       # 3
        risk,      # 1
        widths,    # 1
        heights,   # 1
        sizes,     # 1
        aspect,    # 1
    ], axis=-1)                                         # [T, N, 16]

    # Clip any NaN/Inf that might arise from degenerate bboxes
    physics = np.nan_to_num(physics, nan=0.0, posinf=1.0, neginf=0.0)

    # Final normalisation per feature dimension across time
    p_mean = physics.mean(axis=(0,1), keepdims=True)
    p_std  = physics.std(axis=(0,1),  keepdims=True) + 1e-8
    physics = ((physics - p_mean) / p_std).clip(-3, 3)

    return physics.astype(np.float32)


# ─────────────────────────────────────────────────────────────
# FILE PROCESSING
# ─────────────────────────────────────────────────────────────

def process_all(input_dir, output_dir, physics_dim=16):
    total = 0; failed = 0; skipped = 0

    for folder in ('positive', 'negative'):
        in_d  = os.path.join(input_dir,  folder)
        out_d = os.path.join(output_dir, folder)
        if not os.path.isdir(in_d):
            continue
        os.makedirs(out_d, exist_ok=True)

        files = sorted(f for f in os.listdir(in_d) if f.endswith('.npz'))
        print(f"\n  {folder}/ — {len(files)} files")

        for fn in tqdm(files, desc=f'  {folder}'):
            out_path = os.path.join(out_d, fn)
            if os.path.exists(out_path):
                skipped += 1; continue

            try:
                d       = np.load(os.path.join(in_d, fn), allow_pickle=True)
                feat    = d['data']    # [T, N, C]
                det     = d['det']    # [T, N, 6]
                physics = generate_physics_features(det, physics_dim)
                # Save: original data + det + new physics features
                np.savez_compressed(out_path,
                                    data=feat,
                                    det=det,
                                    physics=physics)
                total += 1
            except Exception as e:
                print(f"\n  ERROR {fn}: {e}")
                failed += 1

    return total, failed, skipped


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input_dir',    default='vgg16_features')
    p.add_argument('--output_dir',   default='physics_features')
    p.add_argument('--physics_dim',  type=int, default=16)
    args = p.parse_args()

    print(f"\n{'='*52}")
    print(f"  Physics Feature Generator")
    print(f"  Input : {args.input_dir}")
    print(f"  Output: {args.output_dir}")
    print(f"  Dim   : {args.physics_dim} features per object per frame")
    print(f"{'='*52}")
    print(f"""
  Physics signals (from det boxes only, no raw video):
    velocity    : bbox displacement per frame (vx, vy, speed, size_change)
    TTC         : time-to-collision with ego vehicle
    danger      : combined danger score per object
    ego-comp    : motion relative to camera motion (removes ego sway)
    pairwise    : collision risk between every pair of objects
    geometry    : width, height, area, aspect ratio
    """)

    os.makedirs(args.output_dir, exist_ok=True)

    # Copy split files
    import shutil
    for fn in ('train.txt', 'test.txt'):
        src = os.path.join(args.input_dir, fn)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(args.output_dir, fn))

    total, failed, skipped = process_all(
        args.input_dir, args.output_dir, args.physics_dim)

    print(f"\n{'='*52}")
    print(f"  Done: {total} generated, {skipped} skipped, {failed} failed")
    print(f"\n  Next — train with physics-augmented model:")
    print(f"    python ustring_physics.py --mode train \\")
    print(f"      --features_dir {args.output_dir}")
    print(f"{'='*52}")


if __name__ == '__main__':
    main()