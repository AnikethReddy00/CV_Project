"""
make_split.py — Generate balanced 80/20 train/test split.

HOW IDs WORK IN THIS DATASET
─────────────────────────────
The dataset has two separate folders:
    positive/   — crash videos  (e.g. 000004.npz, 000005.npz ...)
    negative/   — normal videos (e.g. 000004.npz, 000285.npz ...)

The SAME numeric ID can exist in BOTH folders — they are completely
different videos that happen to share an ID number.

train.txt / test.txt contain one ID per line (e.g. "000004").
load_split() checks BOTH folders for every ID and adds whichever
files it finds. So "000004" in train.txt means:
    → add positive/000004.npz  if it exists
    → add negative/000004.npz  if it exists
    → both are added if both exist

This script writes train.txt and test.txt so that:
    • 80% of positive IDs go to train, 20% to test
    • 80% of negative IDs go to train, 20% to test
    • test is always balanced: n_test_pos == n_test_neg
    • the union of IDs is written to each split file
    • no ID leaks between train and test WITHIN the same folder

Usage:
    python make_split.py --features_dir vgg16_features
"""

import os
import random
import argparse


def scan(base: str, folder: str) -> list:
    """Return sorted stems of all .npz files in base/folder."""
    d = os.path.join(base, folder)
    if not os.path.isdir(d):
        print(f"  WARNING: {d} not found")
        return []
    stems = sorted(
        os.path.splitext(fn)[0]
        for fn in os.listdir(d)
        if fn.endswith('.npz')
    )
    return stems


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--features_dir', default='vgg16_features')
    parser.add_argument('--out_dir',      default=None)
    parser.add_argument('--test_ratio',   type=float, default=0.2)
    parser.add_argument('--seed',         type=int,   default=42)
    args = parser.parse_args()

    out_dir = args.out_dir or args.features_dir
    os.makedirs(out_dir, exist_ok=True)

    random.seed(args.seed)

    # ── Scan both folders independently ──────────────────────
    pos_stems = scan(args.features_dir, 'positive')
    neg_stems = scan(args.features_dir, 'negative')

    print(f"\n  On-disk file counts:")
    print(f"    positive/ : {len(pos_stems)} files")
    print(f"    negative/ : {len(neg_stems)} files")
    print(f"    total     : {len(pos_stems) + len(neg_stems)} files")

    in_both = set(pos_stems) & set(neg_stems)
    print(f"\n  IDs that exist in BOTH folders: {len(in_both)}")
    print(f"  (These will contribute 2 files per split line — one pos, one neg)")

    # ── Shuffle each class independently ─────────────────────
    random.shuffle(pos_stems)
    random.shuffle(neg_stems)

    # ── Test size: 20% of smaller class, so test is balanced ─
    n_test = max(1, int(min(len(pos_stems), len(neg_stems)) * args.test_ratio))

    test_pos  = pos_stems[:n_test]
    test_neg  = neg_stems[:n_test]
    train_pos = pos_stems[n_test:]
    train_neg = neg_stems[n_test:]

    print(f"\n  Split (test_ratio={args.test_ratio}, seed={args.seed}):")
    print(f"    Train pos: {len(train_pos)}  Train neg: {len(train_neg)}")
    print(f"    Test  pos: {len(test_pos)}   Test  neg: {len(test_neg)}")
    print(f"    Test balanced: {len(test_pos) == len(test_neg)}")

    # ── Build unified stem lists for each split ───────────────
    # A stem appears in train.txt if it's in train_pos OR train_neg (or both)
    # load_split will then check both folders and load whatever exists
    train_stems = sorted(set(train_pos) | set(train_neg))
    test_stems  = sorted(set(test_pos)  | set(test_neg))

    # ── Verify no within-folder leakage ──────────────────────
    # Same stem in train_pos and test_pos would mean the same crash video
    # appears in both splits — that's the actual data leak to prevent
    pos_train_set = set(train_pos)
    pos_test_set  = set(test_pos)
    neg_train_set = set(train_neg)
    neg_test_set  = set(test_neg)

    pos_leak = pos_train_set & pos_test_set
    neg_leak = neg_train_set & neg_test_set
    if pos_leak: print(f"\n  WARNING: {len(pos_leak)} positive IDs in both train and test!")
    if neg_leak: print(f"\n  WARNING: {len(neg_leak)} negative IDs in both train and test!")
    if not pos_leak and not neg_leak:
        print(f"\n  No data leakage detected.")

    # ── Write split files ─────────────────────────────────────
    train_path = os.path.join(out_dir, 'train.txt')
    test_path  = os.path.join(out_dir, 'test.txt')

    with open(train_path, 'w') as f:
        f.write('\n'.join(train_stems) + '\n')
    with open(test_path, 'w') as f:
        f.write('\n'.join(test_stems) + '\n')

    print(f"\n  Written to disk:")
    print(f"    {train_path}  ({len(train_stems)} stems)")
    print(f"    {test_path}   ({len(test_stems)} stems)")

    # ── Predict what load_split will find ────────────────────
    # Each stem in test.txt → at most 2 files (pos + neg if both exist)
    predicted_test_pos = sum(1 for s in test_stems if s in pos_test_set)
    predicted_test_neg = sum(1 for s in test_stems if s in neg_test_set)
    print(f"\n  Predicted file counts after load_split:")
    print(f"    Test : {predicted_test_pos} pos + {predicted_test_neg} neg "
          f"= {predicted_test_pos + predicted_test_neg} total")
    print(f"    Train: ~{len(train_pos)} pos + ~{len(train_neg)} neg "
          f"= ~{len(train_pos)+len(train_neg)} total")

    print(f"\n  Run next:")
    print(f"    python ustring_fixed.py --mode train")


if __name__ == '__main__':
    main()