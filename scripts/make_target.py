# -*- coding: utf-8 -*-
"""make_target.py —— 一次点击生成可复现的目标定义文件 targets/<scene>.json。

流程：在参考图上点一个像素 -> COLMAP 反投影得到三维点簇中心 -> 用与训练完全相同的
T1/T2 归一化映射到训练坐标 -> 逐留出视角检查投影是否落在画面内、屏幕半径多少 ->
写 target JSON（含 normalized_h3、r_unit 建议值和逐视角检查表）。

用法:
  python scripts/make_target.py --scene stump --data_dir /path/to/stump \
      --sparse /path/to/stump/sparse/0 --factor 4 \
      --image 00042.jpg --uv 812,455 --r_unit 0.06 --out targets/stump.json

  # 只检查已有文件（不反投影）
  python scripts/make_target.py --scene stump --data_dir /path/to/stump \
      --target_json targets/stump.json --check_only
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from mini_train import load_scene  # noqa: E402
from h3_util import h3_from_target_json, infer_vax  # noqa: E402


def project_views(data, H3, r_unit):
    """返回逐视角投影表：是否入框、屏幕半径、ROI 面积占比。"""
    rows = []
    for i, nm in enumerate(data["names"]):
        w, h = data["wh"][i]
        c2w = data["camtoworlds"][i].numpy().astype(np.float64)
        K = data["Ks"][i].numpy().astype(np.float64)
        w2c = np.linalg.inv(c2w)
        Pc = w2c[:3, :3] @ H3 + w2c[:3, 3]
        if Pc[2] <= 1e-6:
            rows.append(dict(name=nm, visible=False, why="behind")); continue
        u = K[0, 0] * Pc[0] / Pc[2] + K[0, 2]
        v = K[1, 1] * Pc[1] / Pc[2] + K[1, 2]
        rpx = K[0, 0] * r_unit / Pc[2]
        inside = (u - rpx >= 0) and (u + rpx <= w) and (v - rpx >= 0) and (v + rpx <= h)
        rows.append(dict(name=nm, visible=bool(inside), u=round(float(u), 1),
                         v=round(float(v), 1), r_px=round(float(rpx), 2),
                         area_pct=round(100.0 * np.pi * rpx ** 2 / (w * h), 4)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--factor", type=int, default=4)
    ap.add_argument("--max_images", type=int, default=0)
    ap.add_argument("--views_file", default="")
    ap.add_argument("--sparse", default="")
    ap.add_argument("--image", default="", help="参考图文件名（images.txt 里的名字）")
    ap.add_argument("--uv", default="", help="像素坐标 u,v（原图分辨率）")
    ap.add_argument("--tol", type=float, default=12.0)
    ap.add_argument("--r_unit", type=float, default=0.0)
    ap.add_argument("--target_json", default="", help="已有 target 文件，仅做投影检查")
    ap.add_argument("--check_only", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    data = load_scene(args.data_dir, args.factor, args.max_images, args.views_file)

    if args.target_json or args.check_only:
        tj = args.target_json or args.out
        if not tj:
            print("--check_only 需要同时给 --target_json（或 --out）"); return 2
        H3, r_hint = h3_from_target_json(tj, data["T1"], data["T2"])
        obj = json.load(open(tj, encoding="utf-8"))
        r_unit = float(obj.get("r_unit", args.r_unit or r_hint))
    else:
        if not (args.image and args.uv):
            print("需要 --image 和 --uv（或 --target_json 做检查）"); return 2
        if not args.sparse:
            args.sparse = os.path.join(args.data_dir, "sparse", "0")
        tmp = os.path.join(os.path.dirname(args.out or "target.json"), "_raw_target.json")
        cmd = [sys.executable, os.path.join(ROOT, "locate_target_generic.py"),
               "--sparse", args.sparse, "--image", args.image, "--uv", args.uv,
               "--tol", str(args.tol), "--out", tmp]
        import subprocess
        subprocess.run(cmd, check=True)
        H3, r_hint = h3_from_target_json(tmp, data["T1"], data["T2"])
        os.remove(tmp)
        r_unit = float(args.r_unit or r_hint)

    if not args.r_unit and r_hint and abs(r_unit - r_hint) > 1e-9:
        print(f"[target] 未显式给 --r_unit，采用点簇外接框估计值 {r_hint:.4f}")

    rows = project_views(data, H3, r_unit)
    vis = [r for r in rows if r["visible"]]
    print(f"[target] {args.scene}: {len(vis)}/{len(rows)} 个视角 ROI 完整入框；"
          f"中位屏幕半径 {np.median([r['r_px'] for r in vis]) if vis else 0:.1f}px，"
          f"中位面积占比 {np.median([r['area_pct'] for r in vis]) if vis else 0:.3f}%")
    if len(vis) < 3:
        print("[target] 警告：入框视角不足 3 个，中心或半径可能不对")

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        out = dict(scene=args.scene, factor=args.factor, max_images=args.max_images,
                   views_file=args.views_file or None, normalized_h3=[float(x) for x in H3],
                   r_unit=float(r_unit), vax=int(infer_vax(data["camtoworlds"].numpy())),
                   n_views=len(rows), n_views_inframe=len(vis),
                   reference=dict(image=args.image or None, uv=args.uv or None),
                   views=rows)
        json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"-> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())