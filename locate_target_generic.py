# -*- coding: utf-8 -*-
"""Generic: click a pixel in a named image -> back-project to 3D via COLMAP text model.

Works on COLMAP text format (cameras.txt / images.txt / points3D.txt).
"""
import argparse
import os
import json
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mini_train import read_colmap_txt  # noqa: E402



def _fix_neg(argv):
    """把 "--opt -1.2,3,4" 这种以负号开头的数值参数改成 "--opt=-1.2,3,4"。"""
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

def q2R(q):
    qw, qx, qy, qz = q
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sparse", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--uv", required=True, help="u,v in original image pixels")
    ap.add_argument("--tol", type=float, default=12.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(_fix_neg(sys.argv[1:]))

    cams, imgs, pts, rgb = read_colmap_txt(args.sparse)
    im = [i for i in imgs if i["name"] == args.image]
    if not im:
        print("找不到图像", args.image)
        print("样例:", [i["name"] for i in imgs[:3]])
        sys.exit(1)
    im = im[0]
    c = cams[im["cam_id"]]
    u0, v0 = [float(x) for x in args.uv.split(",")]

    w2c = im["w2c"]
    R, t = w2c[:3, :3], w2c[:3, 3]
    Xc = (R @ pts.T).T + t
    front = Xc[:, 2] > 1e-6
    u = np.full(len(pts), -1e9)
    v = np.full(len(pts), -1e9)
    u[front] = c["fx"] * Xc[front, 0] / Xc[front, 2] + c["cx"]
    v[front] = c["fy"] * Xc[front, 1] / Xc[front, 2] + c["cy"]
    d = np.hypot(u - u0, v - v0)
    sel = front & (d < args.tol)
    print(f"命中 3D 点 {int(sel.sum())} 个（容差 {args.tol}px）")
    if sel.sum() < 3:
        sys.exit(1)
    idx = np.argsort(d[sel])[:300]
    P = pts[sel][idx]
    C = np.median(P, axis=0)
    ext = P.max(0) - P.min(0)
    print("3D 中心:", np.round(C, 4))
    print("点簇范围:", np.round(P.min(0), 3), "->", np.round(P.max(0), 3), " 跨度", np.round(ext, 3))
    print("平均色:", np.round(rgb[sel][idx].mean(0), 0))

    out = dict(C=C.tolist(), extent=ext.tolist(), n_points=int(sel.sum()),
               image=args.image, uv=[u0, v0], cam=dict(fx=c["fx"], fy=c["fy"],
                                                       cx=c["cx"], cy=c["cy"], w=c["w"], h=c["h"]))
    json.dump(out, open(args.out, "w"), indent=1)
    print("->", args.out)


if __name__ == "__main__":
    main()