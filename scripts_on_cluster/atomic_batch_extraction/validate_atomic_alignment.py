#!/usr/bin/env python3
"""Standalone check for the prestride image/label misalignment bug.

For each atomic batch it measures whether the rendered LEGS sit on the
SEGMENTATION legs (both live in the same .h5 / .mp4, no source data needed).
A clean batch has high leg IoU (~0.9); a misaligned batch (image strided but
labels not) drops to ~0.5 because the image is a different time point than the
label. Pure imageio + h5py + numpy + scipy -> login-node safe.

Usage:
    python validate_atomic_alignment.py /path/to/atomic_batches_dir [--max-batches 20]
Flags CONTAMINATED if the median leg IoU across sampled batches < 0.7.
"""
import argparse, glob, os
import numpy as np, h5py, imageio.v2 as imageio
from scipy import ndimage

def leg_iou_for_batch(labels_h5, frames_mp4, tile=None):
    with h5py.File(labels_h5, "r") as f:
        seg = f["body_seg_maps"][:]
    H = seg.shape[1]; tile = tile or H
    rd = imageio.get_reader(frames_mp4)
    ious = []
    for i, fr in enumerate(rd.iter_data()):
        if i >= seg.shape[0]: break
        g = (fr[:tile, :tile, 0] if fr.ndim == 3 else fr[:tile, :tile]).astype(float)
        s = seg[i]
        leg = s >= 23; body = (s >= 2) & (s < 23); ren = g > max(15, g[body].mean()*0.3 if body.sum() else 15)
        band = ndimage.binary_dilation(leg, iterations=6) & (~ndimage.binary_dilation(body, iterations=2))
        a = leg & band; b = ren & band; u = (a | b).sum()
        if u: ious.append((a & b).sum() / u)
    rd.close()
    return float(np.median(ious)) if ious else float("nan")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("atomic_dir")
    ap.add_argument("--max-batches", type=int, default=20)
    args = ap.parse_args()
    h5s = sorted(glob.glob(os.path.join(args.atomic_dir, "**", "*_labels.h5"), recursive=True))
    if not h5s:
        print("No *_labels.h5 found under", args.atomic_dir); return
    step = max(1, len(h5s) // args.max_batches)
    sample = h5s[::step][:args.max_batches]
    print(f"{len(h5s)} batches found; checking {len(sample)}")
    vals = []
    for h in sample:
        mp4 = h[:-len("_labels.h5")] + "_frames.mp4"
        if not os.path.isfile(mp4): continue
        iou = leg_iou_for_batch(h, mp4)
        vals.append(iou)
        print(f"  leg IoU {iou:.2f}  {os.path.basename(os.path.dirname(h))}/{os.path.basename(h)}")
    med = float(np.nanmedian(vals)) if vals else float("nan")
    verdict = "CONTAMINATED (image/label misaligned)" if med < 0.7 else "OK (image and labels aligned)"
    print(f"\nMEDIAN leg IoU = {med:.2f}  ->  {verdict}")

if __name__ == "__main__":
    main()
