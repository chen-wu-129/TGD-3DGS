# -*- coding: utf-8 -*-
"""人为制造 ROI 容量匮乏：删除目标区内一定比例的高斯，用来做"欠拟合程度→TPS增益"的因果实验。

用法：
  python make_deficit.py --ply runs/rubble_base_s0/mini_trained.ply ^
      --h3 1.935177,0.984222,-0.106135 --r_unit 0.06 --frac 0.9 ^
      --out runs/deficit_90.ply
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ply_utils import load_ply_splats_fixed  # noqa: E402
from gsplat import export_splats  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ply", required=True)
    ap.add_argument("--h3", required=True)
    ap.add_argument("--r_unit", type=float, required=True)
    ap.add_argument("--frac", type=float, required=True, help="删除 ROI 内高斯的比例 0~1")
    ap.add_argument("--sh_degree", type=int, default=2)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    H3 = torch.tensor([float(x) for x in args.h3.split(",")], dtype=torch.float32, device=dev)

    s = load_ply_splats_fixed(args.ply, args.sh_degree, dev)
    means = s["means"]
    K = len(means)

    d = torch.linalg.norm(means - H3[None], dim=1)
    in_roi = d < args.r_unit
    n_roi = int(in_roi.sum())
    n_del = int(round(n_roi * args.frac))
    print(f"总高斯 {K:,}  ROI 内 {n_roi:,}  计划删除 {n_del:,} ({args.frac*100:.0f}%)")

    g = torch.Generator(device="cpu").manual_seed(args.seed)
    idx = torch.where(in_roi)[0].cpu()
    perm = torch.randperm(len(idx), generator=g)[:n_del]
    del_idx = idx[perm].to(dev)

    keep = torch.ones(K, dtype=torch.bool, device=dev)
    keep[del_idx] = False
    n_keep = int(keep.sum())

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    export_splats(means=means[keep], scales=s["scales"][keep], quats=s["quats"][keep],
                  opacities=s["opacities"][keep], sh0=s["sh0"][keep], shN=s["shN"][keep],
                  format="ply", save_to=args.out)

    d2 = torch.linalg.norm(means[keep] - H3[None], dim=1)
    print(f"保留 {n_keep:,} 高斯；ROI 内剩余 {int((d2 < args.r_unit).sum()):,}")
    print("->", args.out)


if __name__ == "__main__":
    main()