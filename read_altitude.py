# -*- coding: utf-8 -*-
"""read_altitude.py —— 从 DJI 照片 XMP 元数据读取真实飞行高度（相对起飞点，米）"""
import glob
import re
import sys
import numpy as np

PAT_REL = re.compile(rb"RelativeAltitude[^0-9+-]*([+-]?\d+\.?\d*)")
PAT_ABS = re.compile(rb"AbsoluteAltitude[^0-9+-]*([+-]?\d+\.?\d*)")


def read_xmp(path):
    with open(path, "rb") as f:
        raw = f.read(200000)  # XMP 在文件头部
    rel = PAT_REL.search(raw)
    ab = PAT_ABS.search(raw)
    return (float(rel.group(1)) if rel else None,
            float(ab.group(1)) if ab else None,
            b"RelativeAltitude" in raw)


def scan(folder, pattern, n=10):
    files = sorted(glob.glob(folder + "/" + pattern))
    print(f"\n=== {folder}（共 {len(files)} 张，抽样 {min(n,len(files))}）===")
    sample = files[:n]
    found = 0
    for fp in sample:
        rel, ab, has = read_xmp(fp)
        if rel is not None:
            found += 1
        print(f"  {fp.split(chr(92))[-1][:40]:40s} 相对高度={rel}  海拔={ab}  含XMP={has}")
    # 若抽到，再全量统计相对高度
    if found > 0:
        rels = []
        for fp in files:
            rel, _, _ = read_xmp(fp)
            if rel is not None:
                rels.append(rel)
        rels = np.array(rels)
        print(f"  >> 全量 {len(rels)} 张相对高度(m): "
              f"min={rels.min():.1f}  中位={np.median(rels):.1f}  "
              f"max={rels.max():.1f}  跨度={rels.max()-rels.min():.1f}")
    else:
        print("  >> 前几张没读到高度（可能是视频抽帧，EXIF 已丢失）")
    return files


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Read DJI XMP flight altitude metadata.")
    ap.add_argument("--dir", required=True, help="Directory containing drone images")
    ap.add_argument("--pattern", default="*.jpg", help="Filename glob pattern (default: *.jpg)")
    ap.add_argument("--n", type=int, default=10, help="Number of sample files to print")
    args = ap.parse_args()
    scan(args.dir, args.pattern, n=args.n)
