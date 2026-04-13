"""
verify_data.py — Verify CCD .npz structure and annotation coverage.
Run: python verify_data.py
"""
import numpy as np
import os

def norm_id(name):
    try: return str(int(name))
    except: return name

# ── Load annotations ──────────────────────────────────────────
ann = {}
with open('videos/Crash-1500.txt') as f:
    for line in f:
        line = line.strip()
        if not line: continue
        try: bs=line.index('['); be=line.index(']')
        except: continue
        vid    = norm_id(line[:bs].strip().rstrip(','))
        labels = [int(x.strip()) for x in line[bs+1:be].split(',') if x.strip()]
        if len(labels)==50: ann[vid] = labels

print(f"Annotations loaded: {len(ann)}")
print(f"Sample keys: {list(ann.keys())[:8]}")

# ── Check a few .npz files ────────────────────────────────────
base = 'vgg16_features'
for folder in ('positive', 'negative'):
    d = os.path.join(base, folder)
    files = sorted(f for f in os.listdir(d) if f.endswith('.npz'))[:3]
    print(f"\n── {folder}/ ──")
    for fn in files:
        path = os.path.join(d, fn)
        data = np.load(path, allow_pickle=True)
        stem = os.path.splitext(fn)[0]
        vid  = norm_id(stem)
        feat = data['data']
        det  = data['det']
        has_ann = vid in ann
        y = [i for i,v in enumerate(ann.get(vid,[])) if v==1]
        y_val = y[0] if y else 'N/A'
        print(f"  {fn}  features={feat.shape}  det={det.shape}  "
              f"ann={'YES y='+str(y_val) if has_ann else 'NO'}")
        print(f"    det[0,0] = {det[0,0]}  ← [x1,y1,x2,y2,?,?]")

# ── Check det value range to understand column meaning ─────────
print(f"\n── Det column statistics (positive/000001.npz) ──")
data = np.load(os.path.join(base,'positive','000001.npz'), allow_pickle=True)
det  = data['det']   # [50, 19, 6]
for col in range(det.shape[2]):
    vals = det[:,:,col].flatten()
    print(f"  col {col}: min={vals.min():.3f}  max={vals.max():.3f}  "
          f"mean={vals.mean():.3f}  — "
          + ('x1/x2 (0-1 norm)' if 0<=vals.mean()<=1 and vals.max()<=1 else
             'x1/x2 (pixels)'   if vals.max()>1 else
             'score (0-1)'      if col==4 else
             'class id'         if col==5 else '?'))

# ── fps cross-check ────────────────────────────────────────────
print(f"\n── Y distribution across all positive files ──")
y_vals = [([i for i,v in enumerate(ann[norm_id(os.path.splitext(f)[0])]) if v==1] or [50])[0]
          for f in os.listdir(os.path.join(base,'positive'))
          if f.endswith('.npz') and norm_id(os.path.splitext(f)[0]) in ann]
y_vals = np.array(y_vals)
print(f"  Count: {len(y_vals)}  min={y_vals.min()}  max={y_vals.max()}  "
      f"mean={y_vals.mean():.1f}  median={np.median(y_vals):.1f}")
print(f"\n  With fps=10: paper mTTA=4.74s → fires at frame y - 4.74*10 = y-47")
print(f"  Mean y={y_vals.mean():.1f}, so fires at frame {y_vals.mean():.1f}-47 = {y_vals.mean()-47:.1f}")
print(f"  Negative frame → impossible with fps=10")
print(f"\n  With fps=20: paper mTTA=4.74s → fires at frame y - 4.74*20 = y-95")
print(f"  Also impossible.")
print(f"\n  CONCLUSION: CCD mTTA is measured as (y - fired_frame) / fps")
print(f"  and fps must be such that fired_frame >= 0.")
print(f"  If fired_frame=2 (very early): fps = (y-2)/4.74 = {(y_vals.mean()-2)/4.74:.1f}")
print(f"  → fps ≈ {round((y_vals.mean()-2)/4.74)} for CCD")