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


def _mean_or_none(rows, key):
    """某列可能整列缺值（例如未装 lpips），均值只用有值的行。"""
    vals = [r[key] for r in rows if r.get(key) is not None]
    return float(np.mean(vals)) if vals else None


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
    ap.add_argument("--views_file", default="",
                    help="显式视角名单（与训练端同一个文件），先于索引规则生效")
    ap.add_argument("--gate_json", default="",
                    help="二阶段筛选名单：可以是 --gate_out 写出的名单文件（原样复用，"
                         "三个种子共用），也可以是 baseline 的原始评测 JSON（按逐视角 "
                         "roi_psnr 现场解析）")
    ap.add_argument("--gate_out", default="",
                    help="把本次解析出的筛选名单写到这个文件（每个场景只生成一次）")
    ap.add_argument("--gate_min_psnr", type=float, default=15.0,
                    help="gate 阈值（dB）：baseline 逐视角 ROI PSNR 低于它的视角被剔除")
    ap.add_argument("--no_lpips", action="store_true",
                    help="跳过 LPIPS（默认计算，缺少 lpips 包时自动跳过）")
    ap.add_argument("--lpips_net", default="alex", choices=["alex", "vgg"])
    ap.add_argument("--out", required=True)
    args = ap.parse_args(fix_neg(sys.argv[1:]))

    # 归一化坐标系由 factor / max_images / views_file 共同决定（T1 来自这批相机位姿），
    # 评测必须与训练完全一致，否则同一份 H3 落在不同坐标系里。以 split.json 为准。
    split = None
    if args.split_json:
        split = json.load(open(args.split_json, "r", encoding="utf-8"))
        for k in ("factor", "max_images", "views_file"):
            v = split.get(k)
            if v in (None, ""):
                continue
            cur = getattr(args, k)
            if cur not in (None, "", 0) and cur != v:
                print(f"[strict] --{k} {cur} 与 split.json 的 {v} 冲突，按 split.json 执行")
            setattr(args, k, v)

    dev = "cuda"
    data = load_scene(args.data_dir, args.factor, args.max_images, args.views_file)
    n = len(data["pixels"])
    name2idx = {nm: i for i, nm in enumerate(data["names"])}
    if split is not None:
        sp = split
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
    pool_names = [data["names"][i] for i in val_ids]
    gate_removed, gate_src, gate_shared = [], "", False
    if args.gate_json:
        gj = json.load(open(args.gate_json, "r", encoding="utf-8"))
        if "removed" in gj and "criterion" in gj:
            # --gate_out 写出的名单文件：原样复用，不再按阈值重算，
            # 这样同场景三个种子看到的是同一批视角
            gate_removed = list(gj["removed"])
            gate_min = gj.get("min_psnr", args.gate_min_psnr)
            gate_shared = True
            gate_src = os.path.basename(args.gate_json)
        else:
            # 原始评测结果：按逐视角 ROI PSNR 现场解析
            g = {r["name"]: r.get("roi_psnr", -1e9) for r in gj.get("rows", [])}
            gate_removed = [data["names"][i] for i in val_ids
                            if data["names"][i] in g and g[data["names"][i]] < args.gate_min_psnr]
            gate_min = args.gate_min_psnr
            gate_src = os.path.basename(args.gate_json)
        drop = set(gate_removed)
        val_ids = [i for i in val_ids if data["names"][i] not in drop]
        print(f"[strict] 二阶段筛选（baseline 逐视角 ROI PSNR < {gate_min} dB）："
              f"剔除 {len(gate_removed)} 个 {gate_removed[:5]}，剩 {len(val_ids)} 个"
              + ("（复用已有名单）" if gate_shared else ""))
        if not val_ids:
            print("[strict] 二阶段筛选后没有视角了，检查 --gate_min_psnr")
            return 2

    gate_min_used = args.gate_min_psnr if not args.gate_json else gate_min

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
    lp = None
    if not args.no_lpips:
        try:
            import lpips as _lp
            lp = _lp.LPIPS(net=args.lpips_net, verbose=False).to(dev).eval()
        except Exception as e:  # 没装 lpips 时不阻断评测
            print(f"[strict] LPIPS 跳过：{type(e).__name__}: {e}")

    def _lpips(x, y):
        """x, y: (3,h,w) in [0,1] -> float"""
        return float(lp((x * 2 - 1)[None], (y * 2 - 1)[None]).item())

    rows, full_rows, skipped = [], [], []
    pad = 2.0  # ROI 圆盘之外再留 2 px，避免贴边裁切
    with torch.no_grad():
        for idx in val_ids:
            gt = data["pixels"][idx].to(dev).permute(2, 0, 1)[None]
            w, h = data["wh"][idx]
            c2w = data["camtoworlds"][idx:idx + 1].to(dev)
            K = data["Ks"][idx:idx + 1].to(dev)
            pred, _ = render_view(s, c2w, K, w, h, args.sh_degree)
            pred_chw = pred.permute(2, 0, 1)
            # 全图指标：论文规定对全部测试视角统计，与 ROI 是否入框无关
            full_lps = _lpips(pred_chw, gt[0]) if lp is not None else None
            full_rows.append(dict(
                view=idx, name=data["names"][idx],
                full_psnr=psnr(pred_chw[None], gt),
                full_ssim=float(ssim(pred_chw[None], gt, win).mean()),
                full_lpips=full_lps))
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
            if not (u - rpx >= pad and u + rpx <= w - 1 - pad and
                    v - rpx >= pad and v + rpx <= h - 1 - pad):
                skipped.append((idx, "edge2px")); continue
            yy, xx = torch.meshgrid(torch.arange(h, device=dev),
                                    torch.arange(w, device=dev), indexing="ij")
            mask = ((xx - u) ** 2 + (yy - v) ** 2) <= rpx ** 2
            npix = int(mask.sum())
            frac = float(npix) / max(math.pi * rpx * rpx, 1.0)
            if frac < args.min_inside_frac:
                skipped.append((idx, f"frac{frac:.2f}")); continue
            mf = mask.reshape(-1)
            p_roi = pred.reshape(-1, 3)[mf]
            g_roi = gt[0].permute(1, 2, 0).reshape(-1, 3)[mf]
            roi_lps = roi_ss = None
            # ROI 的 LPIPS / SSIM 用外接方框裁切（两者都需要矩形输入），PSNR 仍按圆盘
            x0 = int(max(0, math.floor(u - rpx)))
            x1 = int(min(w, math.ceil(u + rpx) + 1))
            y0 = int(max(0, math.floor(v - rpx)))
            y1 = int(min(h, math.ceil(v + rpx) + 1))
            crop_ok = (x1 - x0) >= 16 and (y1 - y0) >= 16
            if crop_ok:
                pc = pred_chw[:, y0:y1, x0:x1][None]
                gc = gt[0, :, y0:y1, x0:x1][None]
                roi_ss = float(ssim(pc, gc, win).mean())
                if lp is not None:
                    roi_lps = _lpips(pred_chw[:, y0:y1, x0:x1], gt[0, :, y0:y1, x0:x1])
            rows.append(dict(
                view=idx, name=data["names"][idx], r_px=round(rpx, 2),
                area_pct=round(100.0 * float(mask.sum()) / (w * h), 4),
                full_psnr=full_rows[-1]["full_psnr"], roi_psnr=psnr(p_roi, g_roi),
                roi_ssim=roi_ss, full_ssim=full_rows[-1]["full_ssim"],
                full_lpips=full_lps, roi_lpips=roi_lps))

    if not full_rows:
        print("留出视角一个都没渲染出来"); return 2
    if not rows:
        print("没有任何「ROI 完整落在画面内」的留出视角：ROI 指标无法统计，"
              "但全图指标仍写盘")
    means = torch.as_tensor(s["means"])
    d3 = torch.linalg.norm(means - torch.tensor(H3, dtype=torch.float32, device=dev), dim=1)
    def _m(lst, k, fn):
        vals = [r[k] for r in lst if r.get(k) is not None]
        return float(fn(vals)) if vals else None

    res = dict(tag=args.tag, ply=args.ply,
               n_views=len(rows), n_views_full=len(full_rows), n_val=len(val_ids),
               split=split_src, factor=args.factor, max_images=args.max_images,
               r_unit=args.r_unit, h3=[float(x) for x in H3],
               val_names=[data["names"][i] for i in val_ids],
               gate=dict(source=gate_src, min_psnr=gate_min_used,
                         shared=gate_shared, removed=gate_removed) if gate_src else None,
               lpips_net=(args.lpips_net if lp is not None else None),
               roi_screen=dict(min_rpx=4.0, pad_px=pad,
                               min_inside_frac=args.min_inside_frac),
               skipped=[dict(view=a, why=b) for a, b in skipped],
               # 全图指标：全部测试视角
               full_psnr_mean=_m(full_rows, "full_psnr", np.mean),
               full_psnr_std=_m(full_rows, "full_psnr", np.std),
               full_ssim_mean=_m(full_rows, "full_ssim", np.mean),
               full_lpips_mean=_m(full_rows, "full_lpips", np.mean),
               # ROI 指标：只对 ROI 完整入框的视角
               roi_psnr_mean=_m(rows, "roi_psnr", np.mean),
               roi_psnr_std=_m(rows, "roi_psnr", np.std),
               roi_ssim_mean=_m(rows, "roi_ssim", np.mean),
               roi_area_pct_mean=_m(rows, "area_pct", np.mean),
               roi_lpips_mean=_m(rows, "roi_lpips", np.mean),
               n_gauss=int(len(means)),
               n_gauss_roi=int((d3 <= args.r_unit).sum()),
               rows=rows, full_rows=full_rows)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(res, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    if args.gate_out:
        # 名单只生成一次、写盘、之后所有种子共用；不做逐种子重挑
        removed = gate_removed
        if not removed:
            removed = [r["name"] for r in rows if r["roi_psnr"] < gate_min_used]
        if not rows and not gate_removed:
            print("[strict] 没有可用于筛选的 ROI 视角，不写 gate 文件（避免覆盖已有名单）")
        else:
            os.makedirs(os.path.dirname(args.gate_out) or ".", exist_ok=True)
            json.dump(dict(scene=os.path.basename(os.path.normpath(args.data_dir)),
                           criterion="roi_psnr", min_psnr=float(gate_min_used),
                           source=(gate_src or os.path.basename(args.out)),
                           view_pool=len(pool_names), kept=len(pool_names) - len(removed),
                           removed=removed),
                      open(args.gate_out, "w", encoding="utf-8"),
                      ensure_ascii=False, indent=1)
            print(f"[strict] 二阶段筛选名单写入 {args.gate_out}：剔除 {len(removed)} 个，"
                  f"保留 {len(pool_names) - len(removed)} 个（同场景其余种子请复用这份名单）")
    def _f(x, nd=3):
        return "n/a" if x is None else f"{x:.{nd}f}"

    print(f"[strict] {args.tag}: 全图用 {len(full_rows)}/{len(val_ids)} 个测试视角，"
          f"ROI 用 {len(rows)} 个（跳过 {len(skipped)}）"
          f" 全图PSNR {_f(res['full_psnr_mean'])} ROI-PSNR {_f(res['roi_psnr_mean'])}"
          f" ROI-SSIM {_f(res['roi_ssim_mean'], 4)}"
          f" ROI-LPIPS {_f(res['roi_lpips_mean'], 4)}"
          f" area {_f(res['roi_area_pct_mean'])}%"
          f" gauss {res['n_gauss']} ROI高斯 {res['n_gauss_roi']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())