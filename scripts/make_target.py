# -*- coding: utf-8 -*-
"""make_target.py —— 生成/解析 targets/<scene>.json。

两种用法：

1) 从一次点击生成（没有现成参考像素时）
   python scripts/make_target.py --scene stump --data_dir /path/to/stump \
       --image _DSC9252.JPG --uv 713,444 --factor 4 --max_images 125 \
       --out targets/stump.json

2) 解析仓库里已有的参考像素（推荐：targets/*.json 已记录图件包中的参考图与 UV）
   python scripts/make_target.py --resolve targets/stump.json \
       --data_dir /path/to/stump --out targets/stump.json

   第 2 种会：把参考像素按 ref_width 缩放到 COLMAP 模型的实际分辨率 -> 反投影 ->
   过训练同款 T1/T2 -> 由 roi-1x 框反推 r_unit -> 逐视角审计入框情况 ->
   可选 --views_out 导出「ROI 完整入框」的视角名单（rubble 的 186 张即由它生成）。
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from mini_train import load_scene, read_colmap_txt  # noqa: E402
from h3_util import h3_from_target_json, infer_vax  # noqa: E402


def project_views(data, H3, r_unit):
    """逐视角投影审计：是否完整入框、屏幕半径、ROI 面积占比。"""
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


def _sparse_dir(data_dir):
    p = os.path.join(data_dir, "sparse", "0")
    return p if os.path.isdir(p) else os.path.join(data_dir, "sparse")


def back_project(data_dir, image, uv, tol):
    """调 locate_target_generic.py，返回原始 COLMAP 坐标 C。"""
    tmp = os.path.join(os.environ.get("TEMP", "."), "_tgd_raw_target.json")
    subprocess.run([sys.executable, os.path.join(ROOT, "locate_target_generic.py"),
                    "--sparse", _sparse_dir(data_dir), "--image", image,
                    "--uv", f"{uv[0]:.2f},{uv[1]:.2f}", "--tol", str(tol),
                    "--out", tmp], check=True)
    return json.load(open(tmp, encoding="utf-8"))


def model_image_size(data_dir, image):
    cams, imgs, _, _ = read_colmap_txt(_sparse_dir(data_dir))
    for im in imgs:
        if im["name"] == image:
            c = cams[im["cam_id"]]
            return float(c["w"]), float(c["h"])
    raise SystemExit(f"{image} 不在 COLMAP 模型里")


def resolve(args, src):
    """把 src 里的 reference.uv 解析成 normalized_h3 / r_unit，并写回。"""
    ref = src.get("reference") or {}
    if not (ref.get("image") and ref.get("uv")):
        raise SystemExit("该 target 文件没有 reference.image / uv，无法解析")
    factor = int(src.get("factor") or args.factor)
    max_images = int(src.get("max_images") or 0)
    views_file = src.get("views_file") or ""

    mw, mh = model_image_size(args.data_dir, ref["image"])
    scale = mw / float(ref.get("ref_width") or mw)
    uv = [float(ref["uv"][0]) * scale, float(ref["uv"][1]) * scale]
    print(f"[target] 参考像素 {ref['uv']} @ {ref.get('ref_width')}px "
          f"-> 模型 {mw:.0f}px 口径 {[round(x, 1) for x in uv]}")

    raw = back_project(args.data_dir, ref["image"], uv, args.tol)
    data = load_scene(args.data_dir, factor, max_images, views_file or None)
    H3, _ = h3_from_target_json_from_raw(raw, data)

    # r_unit：由 roi-1x 裁剪框的半宽在参考视角处的深度反推
    r_unit = float(src.get("r_unit") or 0.06)
    box = ref.get("crop_box")
    if box and len(box) == 4:
        r_px_model = (float(box[2]) - float(box[0])) / 2.0 * scale
        idx = data["names"].index(ref["image"])
        c2w = data["camtoworlds"][idx].numpy().astype(np.float64)
        K = data["Ks"][idx].numpy().astype(np.float64)
        w2c = np.linalg.inv(c2w)
        z = float((w2c[:3, :3] @ H3 + w2c[:3, 3])[2])
        r_unit = r_px_model * z / float(K[0, 0])
        print(f"[target] 由 roi-1x 半宽 {r_px_model:.1f}px、深度 {z:.4f} 反推 "
              f"r_unit={r_unit:.5f}")

    rows = project_views(data, H3, r_unit)
    vis = [r for r in rows if r["visible"]]
    print(f"[target] {src.get('scene')}: {len(vis)}/{len(rows)} 个视角 ROI 完整入框")
    if len(vis) < 3:
        print("[target] 警告：入框视角不足 3 个，中心或半径可能有误")

    if args.views_out:
        os.makedirs(os.path.dirname(args.views_out) or ".", exist_ok=True)
        with open(args.views_out, "w", encoding="utf-8") as f:
            f.write("\n".join(r["name"] for r in vis) + "\n")
        print(f"[target] 入框视角名单 -> {args.views_out}（{len(vis)} 行）")

    src.update(normalized_h3=[float(x) for x in H3], r_unit=float(r_unit),
               vax=int(infer_vax(data["camtoworlds"].numpy())),
               n_views=len(rows), n_views_inframe=len(vis),
               resolution_required=False, views=rows)
    out = args.out or args.resolve
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    json.dump(src, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"-> {out}")
    return 0


def h3_from_target_json_from_raw(raw, data):
    """把 locate_target_generic 的原始 C 映射到训练坐标（复用 h3_util 的映射规则）。"""
    import tempfile
    if "C" not in raw:
        raise SystemExit("反投影没有返回 C（该像素附近没有足够的 SfM 点）")
    p = os.path.join(tempfile.gettempdir(), "_tgd_raw_target_map.json")
    json.dump(raw, open(p, "w", encoding="utf-8"))
    return h3_from_target_json(p, data["T1"], data["T2"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="")
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--factor", type=int, default=4)
    ap.add_argument("--max_images", type=int, default=0)
    ap.add_argument("--views_file", default="")
    ap.add_argument("--image", default="", help="参考图文件名（images.txt 里的名字）")
    ap.add_argument("--uv", default="", help="像素坐标 u,v（与 --image 同一分辨率）")
    ap.add_argument("--tol", type=float, default=12.0)
    ap.add_argument("--r_unit", type=float, default=0.0)
    ap.add_argument("--resolve", default="", help="解析已有 target 文件里的 reference")
    ap.add_argument("--check_only", action="store_true")
    ap.add_argument("--views_out", default="", help="导出 ROI 完整入框的视角名单")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    if args.resolve:
        return resolve(args, json.load(open(args.resolve, encoding="utf-8")))

    if not args.scene or not args.data_dir:
        print("需要 --scene 和 --data_dir"); return 2

    data = load_scene(args.data_dir, args.factor, args.max_images, args.views_file or None)

    if args.check_only:
        tj = args.out
        if not tj:
            print("--check_only 需要 --out 指向要检查的 target 文件"); return 2
        H3, r_hint = h3_from_target_json(tj, data["T1"], data["T2"])
        obj = json.load(open(tj, encoding="utf-8"))
        r_unit = float(obj.get("r_unit", args.r_unit or r_hint))
    else:
        if not (args.image and args.uv):
            print("需要 --image 和 --uv（或用 --resolve）"); return 2
        uv = [float(x) for x in args.uv.split(",")]
        raw = back_project(args.data_dir, args.image, uv, args.tol)
        H3, r_hint = h3_from_target_json_from_raw(raw, data)
        r_unit = float(args.r_unit or r_hint)

    rows = project_views(data, H3, r_unit)
    vis = [r for r in rows if r["visible"]]
    print(f"[target] {args.scene}: {len(vis)}/{len(rows)} 个视角 ROI 完整入框；"
          f"中位屏幕半径 {np.median([r['r_px'] for r in vis]) if vis else 0:.1f}px，"
          f"中位面积占比 {np.median([r['area_pct'] for r in vis]) if vis else 0:.3f}%")
    if len(vis) < 3:
        print("[target] 警告：入框视角不足 3 个，中心或半径可能不对")

    if args.views_out:
        with open(args.views_out, "w", encoding="utf-8") as f:
            f.write("\n".join(r["name"] for r in vis) + "\n")

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        out = dict(scene=args.scene, factor=args.factor, max_images=args.max_images,
                   views_file=args.views_file or None,
                   normalized_h3=[float(x) for x in H3], r_unit=float(r_unit),
                   vax=int(infer_vax(data["camtoworlds"].numpy())),
                   n_views=len(rows), n_views_inframe=len(vis),
                   reference=dict(image=args.image or None, uv=args.uv or None),
                   resolution_required=False, views=rows)
        json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(f"-> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())