# -*- coding: utf-8 -*-
"""Fixed-topology control: load a checkpoint, freeze all densification,
continue training with either plain L1/D-SSIM or ROI-weighted loss.

Usage:
  python train_freeze.py --data_dir /path/to/scene --resume_ply ckpt_15000.ply \
      --steps 5000 --loss_mode roi --h3 "x,y,z" --r_unit 0.06 --w_hi 3 \
      --out results/freeze_roi_s0
"""
import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mini_train import load_scene, make_window, psnr, ssim  # noqa: E402
from gsplat import rasterization, export_splats  # noqa: E402
from ply_utils import load_ply_splats_fixed  # noqa: E402


def roi_weight_map(c2w, K, w, h, H3, r_unit, w_hi, device):
    viewmat = torch.linalg.inv(c2w)[0].detach().cpu().numpy()
    pc = viewmat @ np.array([H3[0], H3[1], H3[2], 1.0])
    Wt = torch.ones((h, w), device=device)
    if pc[2] <= 0:
        return Wt
    Kn = K[0].detach().cpu().numpy()
    q = Kn @ pc[:3]
    u, v = q[0] / q[2], q[1] / q[2]
    rpx = Kn[0, 0] * r_unit / pc[2]
    if rpx < 1 or u < -rpx or u > w + rpx or v < -rpx or v > h + rpx:
        return Wt
    yy, xx = torch.meshgrid(torch.arange(h, device=device).float(),
                            torch.arange(w, device=device).float(), indexing="ij")
    d2 = (xx - u) ** 2 + (yy - v) ** 2
    sigma = max(rpx, 1.0)
    return 1.0 + (w_hi - 1.0) * torch.exp(-d2 / (2.0 * sigma ** 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--resume_ply", required=True)
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--loss_mode", choices=["none", "roi"], default="roi")
    ap.add_argument("--h3", default="",
                    help="归一化坐标 'x,y,z'（训练坐标；与 --target_json 二选一）")
    ap.add_argument("--target_json", default="",
                    help="locate_target_generic.py 输出的 JSON，内部经 T1/T2 映射到训练坐标")
    ap.add_argument("--r_unit", type=float, default=0.06)
    ap.add_argument("--w_hi", type=float, default=3.0)
    ap.add_argument("--factor", type=int, default=4)
    ap.add_argument("--max_images", type=int, default=0,
                    help="0 = use every image (default); non-zero thins uniformly and must match training")
    ap.add_argument("--sh_degree", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val_every", type=int, default=8,
                    help="每 val_every 张留 1 张作 held-out（与训练/评测端一致）")
    ap.add_argument("--val_offset", type=int, default=7)
    ap.add_argument("--views_file", default="",
                    help="显式视角名单（每行一个 images.txt 文件名）")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    dev = "cuda"
    data = load_scene(args.data_dir, args.factor, args.max_images, args.views_file)
    n = len(data["pixels"])
    train_ids = [i for i in range(n) if i not in set(range(args.val_offset, n, max(args.val_every, 2)))]
    if args.target_json:
        from h3_util import h3_from_target_json
        H3, _ = h3_from_target_json(args.target_json, data["T1"], data["T2"])
    else:
        if not args.h3:
            print("需要 --h3 或 --target_json 指定目标中心（无内置默认值）")
            return 2
        H3 = np.array([float(x) for x in args.h3.split(",")])

    s0 = load_ply_splats_fixed(args.resume_ply, args.sh_degree, dev)
    splats = torch.nn.ParameterDict({k: torch.nn.Parameter(v) for k, v in s0.items()})
    n0 = len(splats["means"])
    print(f"载入 {args.resume_ply}: {n0:,} 高斯（拓扑冻结）")

    opt = {k: torch.optim.Adam([{"params": splats[k], "lr": lr}], eps=1e-15)
           for k, lr in zip(["means", "scales", "quats", "opacities", "sh0", "shN"],
                            [1.6e-4, 5e-3, 1e-3, 5e-2, 2.5e-3, 2.5e-3 / 20])}
    sched = torch.optim.lr_scheduler.ExponentialLR(opt["means"], gamma=0.01 ** (1.0 / args.steps))
    window = make_window(dev)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()

    for step in range(args.steps):
        idx = train_ids[np.random.randint(len(train_ids))]
        gt = data["pixels"][idx].to(dev)
        w, h = data["wh"][idx]
        c2w = data["camtoworlds"][idx:idx + 1].to(dev)
        K = data["Ks"][idx:idx + 1].to(dev)

        colors = torch.cat([splats["sh0"], splats["shN"]], 1)
        renders, _, _ = rasterization(
            means=splats["means"], quats=splats["quats"],
            scales=torch.exp(splats["scales"]),
            opacities=torch.sigmoid(splats["opacities"]),
            colors=colors, viewmats=torch.linalg.inv(c2w), Ks=K,
            width=w, height=h, sh_degree=args.sh_degree, absgrad=False, packed=False)
        pred = renders[0].clamp(0, 1)
        diff = (pred - gt).abs().mean(dim=2)
        if args.loss_mode == "roi":
            Wt = roi_weight_map(c2w, K, w, h, H3, args.r_unit, args.w_hi, dev)
            l1 = 0.8 * (Wt * diff).sum() / Wt.sum()
        else:
            l1 = 0.8 * diff.mean()
        l_ssim = 0.2 * (1 - ssim(pred.permute(2, 0, 1)[None],
                                 gt.permute(2, 0, 1)[None], window).mean())
        loss = l1 + l_ssim
        loss.backward()
        for o in opt.values():
            o.step()
            o.zero_grad(set_to_none=True)
        sched.step()

        if step % 1000 == 0 or step == args.steps - 1:
            it = (step + 1) / max(time.time() - t0, 1)
            print(f"  step {step:5d} | loss {loss.item():.4f} | PSNR {psnr(pred, gt).item():.2f} "
                  f"| 高斯 {len(splats['means']):,} | {it:.1f} it/s", flush=True)

    out_ply = os.path.join(args.out, "mini_trained.ply")
    export_splats(means=splats["means"], scales=splats["scales"],
                  quats=splats["quats"], opacities=splats["opacities"],
                  sh0=splats["sh0"], shN=splats["shN"], format="ply", save_to=out_ply)
    print(f"保存 {out_ply}（{len(splats['means']):,} 高斯）；起始 {n0:,}")


if __name__ == "__main__":
    main()