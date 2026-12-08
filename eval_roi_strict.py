# -*- coding: utf-8 -*-
"""eval_roi_strict.py —— 严格版 ROI/全图评测（修正 kit eval_rubble 的边缘裁剪问题）。

与 kit eval_rubble.py 的区别：
  * ROI 圆盘必须完整落在画面内（含 2px 边距、圆盘覆盖率 >=97%），否则该留出视角跳过
    —— kit 版本会把只有几十个像素的「画面边缘残片」也算进来，导致 ROI 数字失效。
  * 输出格式与 kit 一致（含 rows），可直接被 multi_scene.py / compare_rubble.py 使用。

用法:
  python eval_roi_strict.py --data_dir datasets/ds_mc3 --ply runs/x/mini_trained.ply \
    --factor 2 --max_images 185 --h3 x,y,z --r_unit 0.02 --tag base --out runs/mc3_strict_base.json
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mini_train import load_scene, make_window, ssim  # noqa: E402
from ply_utils import load_ply_splats_fixed, render_view  # noqa: E402


def fix_neg(argv):
    out, i = [], 0
    while i < len(argv):
        a = argv[i]
        if (a.startswith("--") and "=" not in a and i + 1 < len(argv)
                and argv[i + 1].startswith("-") and "," in argv[i + 1]):
            out.append(a + "=" + argv[i + 1])
            i += 2
        else:
            out.append(a)
            i += 1
    return out


def psnr(pred, gt):
    mse = F.mse_loss(pred, gt)
    return float(-10 * torch.log10(torch.clamp(mse, min=1e-12)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--ply", required=True)
    ap.add_argument("--factor", type=int, default=4)
    ap.add_argument("--max_images", type=int, default=0,
                    help="0=加载全部视角（默认）；给了 --split_json 时按名字挑留出视角，"
                         "不要再靠索引对齐训练端")
    ap.add_argument("--sh_degree", type=int, default=2)
    ap.add_argument("--h3", default="",
                    help="归一化坐标 'x,y,z'（训练坐标，与 --target_json 二选一）")
    ap.add_argument("--target_json", default="",
                    help="locate_target_generic.py 输出的 JSON，内部经 T1/T2 映射到训练坐标")
    ap.add_argument("--split_json", default="",
                    help="训练输出目录里的 split.json，用它锁定同一批 held-out 视角")
    ap.add_argument("--r_unit", type=float, required=True)
    ap.add_argument("--tag", default="run")
    ap.add_argument("--min_inside_frac", type=float, default=0.97)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(fix_neg(sys.argv[1:]))

    dev = "cuda"
    data = load_scene(args.data_dir, args.factor, args.max_images)
    n = len(data["pixels"])
    name2idx = {nm: i for i, nm in enumerate(data["names"])}
    if args.split_json:
        sp = json.load(open(args.split_json, "r", encoding="utf-8"))
        missing = [nm for nm in sp["val_names"] if nm not in name2idx]
        if missing:
            print(f"[strict] split.json 里 {len(missing)} 个留出视角不在当前加载的场景中，"
                  f"请让 --factor / --max_images 与训练端保持一致")
            return 2
        val_ids = [name2idx[nm] for nm in sp["val_names"]]
        split_src = os.path.basename(os.path.dirname(args.split_json)) + "/split.json"
    else:
        val_ids = list(range(7, n, 8))
        split_src = "index-rule(range(7,n,8))"
        print("[strict] 未提供 --split_json：按索引规则取留出视角，"
              "请确保 --factor/--max_images 与训练端完全一致")
    if args.target_json:
        from h3_util import h3_from_target_json
        H3, _ = h3_from_target_json(args.target_json, data["T1"], data["T2"])
    else:
        if not args.h3:
            print("[strict] 需要 --h3 或 --target_json 提供目标中心")
            return 2
        H3 = np.array([float(x) for x in args.h3.lstrip("=").split(",")])
    s = load_ply_splats_fixed(args.ply, args.sh_degree, dev)
    win = make_window(dev)

    rows, skipped = [], []
    with torch.no_grad():
        for idx in val_ids:
            gt = data["pixels"][idx].to(dev).permute(2, 0, 1)[None]
            w, h = data["wh"][idx]
            c2w = data["camtoworlds"][idx:idx + 1].to(dev)
            K = data["Ks"][idx:idx + 1].to(dev)
            pred, _ = render_view(s, c2w, K, w, h, args.sh_degree)
            w2c = torch.linalg.inv(c2w)[0]
            Pc = w2c[:3, :3] @ torch.tensor(H3, dtype=torch.float32, device=dev) + w2c[:3, 3]
            if float(Pc[2]) <= 1e-6:
                skipped.append((idx, "behind")); continue
            fx, fy = float(K[0, 0, 0]), float(K[0, 1, 1])
            rpx = fx * args.r_unit / float(Pc[2])
            if rpx < 4:
                skipped.append((idx, f"rpx{rpx:.1f}")); continue
            u = fx * float(Pc[0]) / float(Pc[2]) + float(K[0, 0, 2])
            v = fy * float(Pc[1]) / float(Pc[2]) + float(K[0, 1, 2])
            yy, xx = torch.meshgrid(torch.arange(h, device=dev),
                                    torch.arange(w, device=dev), indexing="ij")
            mask = ((xx - u) ** 2 + (yy - v) ** 2) <= rpx ** 2
            npix = int(mask.sum())
            frac = float(npix) / max(math.pi * rpx * rpx, 1.0)
            if frac < args.min_inside_frac:
                skipped.append((idx, f"frac{frac:.2f}")); continue
            if npix < 16:
                skipped.append((idx, "tiny")); continue
            mf = mask.reshape(-1)
            p_roi = pred.reshape(-1, 3)[mf]
            g_roi = gt[0].permute(1, 2, 0).reshape(-1, 3)[mf]
            rows.append(dict(
                view=idx, name=data["names"][idx], r_px=round(rpx, 2),
                area_pct=round(100.0 * float(mask.sum()) / (w * h), 4),
                full_psnr=psnr(pred.permute(2, 0, 1)[None], gt),
                roi_psnr=psnr(p_roi, g_roi),
                full_ssim=float(ssim(pred.permute(2, 0, 1)[None], gt, win).mean())))

    if not rows:
        print("没有任何「ROI 完整落在画面内」的留出视角"); return 2
    means = torch.as_tensor(s["means"])
    d3 = torch.linalg.norm(means - torch.tensor(H3, dtype=torch.float32, device=dev), dim=1)
    res = dict(tag=args.tag, ply=args.ply, n_views=len(rows), n_val=len(val_ids),
               split=split_src, factor=args.factor, max_images=args.max_images,
               r_unit=args.r_unit, h3=[float(x) for x in H3],
               val_names=[data["names"][i] for i in val_ids],
               skipped=[dict(view=a, why=b) for a, b in skipped],
               full_psnr_mean=float(np.mean([r["full_psnr"] for r in rows])),
               full_psnr_std=float(np.std([r["full_psnr"] for r in rows])),
               roi_psnr_mean=float(np.mean([r["roi_psnr"] for r in rows])),
               roi_psnr_std=float(np.std([r["roi_psnr"] for r in rows])),
               full_ssim_mean=float(np.mean([r["full_ssim"] for r in rows])),
               roi_area_pct_mean=float(np.mean([r["area_pct"] for r in rows])),
               n_gauss=int(len(means)),
               n_gauss_roi=int((d3 <= args.r_unit).sum()),
               rows=rows)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(res, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"[strict] {args.tag}: 用 {len(rows)}/{len(val_ids)} 个留出视角（跳过 {len(skipped)}）"
          f" 全图 {res['full_psnr_mean']:.3f} ROI {res['roi_psnr_mean']:.3f} "
          f"area {res['roi_area_pct_mean']:.3f}% rpx {rows[0]['r_px']} "
          f"gauss {res['n_gauss']} ROI高斯 {res['n_gauss_roi']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())