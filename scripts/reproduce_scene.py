# -*- coding: utf-8 -*-
"""reproduce_scene.py —— 单场景端到端复现：baseline -> TGD -> 同批留出视角评测 -> 差值表。

一次跑完 README 的 1-4 步，并保证训练与评测用的是**同一批 held-out 视角**
（评测端读取训练输出目录里的 split.json），同时把命令、依赖版本、git 提交、
时间戳写进 run_manifest.json，便于论文表格逐行追溯。

用法:
  python scripts/reproduce_scene.py --scene stump \
      --data_dir /data/mipnerf360/stump --factor 4 --max_images 125 \
      --target_json results/target_h3_stump.json --r_unit 0.06 \
      --seeds 0 1 2 --out_root results/stump
"""
import argparse
import datetime as _dt
import json
import os
import platform
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run(cmd, log_path):
    os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write("$ " + " ".join(cmd) + "\n")
        f.flush()
        p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=ROOT)
    if p.returncode != 0:
        raise SystemExit(f"[fail] {cmd[0]} {cmd[1]} 退出码 {p.returncode}，见 {log_path}")


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def pkg_version(name):
    try:
        from importlib.metadata import version
        return version(name)
    except Exception:
        return "unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True, help="场景名（只用于命名输出目录）")
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--factor", type=int, default=4)
    ap.add_argument("--max_images", type=int, default=0, help="0=不截断（与训练端一致）")
    ap.add_argument("--target_json", required=True,
                    help="locate_target_generic.py 的输出（原始 COLMAP 坐标）")
    ap.add_argument("--r_unit", type=float, required=True, help="ROI 半径（归一化单位）")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--skip_baseline", action="store_true")
    args = ap.parse_args()

    results = {}
    cmds = []
    for seed in args.seeds:
        base_dir = os.path.join(args.out_root, f"baseline_s{seed}")
        tgd_dir = os.path.join(args.out_root, f"tgd_s{seed}")
        common = ["--data_dir", args.data_dir, "--factor", str(args.factor),
                  "--max_steps", "30000", "--sh_degree", "2", "--refine_stop", "12000",
                  "--max_gaussians", "3000000", "--seed", str(seed)]
        if args.max_images:
            common += ["--max_images", str(args.max_images)]

        if not args.skip_baseline:
            c = [args.python, "mini_train.py"] + common + ["--out", base_dir]
            run(c, os.path.join(base_dir, "train.log")); cmds.append(c)

        c = ([args.python, "train_tgd.py"] + common +
             ["--salience_strength", "3.0", "--salience_radius_m", "8.0",
              "--target_json", args.target_json, "--out", tgd_dir])
        run(c, os.path.join(tgd_dir, "train.log")); cmds.append(c)
        # TGD 的 split.json 作为唯一划分来源，baseline 必须与它一致
        split_json = os.path.join(tgd_dir, "split.json")

        evals = {}
        for tag, ply_dir in (("baseline", base_dir), ("tgd", tgd_dir)):
            if tag == "baseline" and args.skip_baseline:
                continue
            ply = os.path.join(ply_dir, "mini_trained.ply")
            out = os.path.join(ply_dir, f"eval_{tag}.json")
            c = [args.python, "eval_roi_strict.py",
                 "--data_dir", args.data_dir, "--ply", ply,
                 "--factor", str(args.factor), "--sh_degree", "2",
                 "--target_json", args.target_json, "--r_unit", str(args.r_unit),
                 "--split_json", split_json, "--tag", f"{tag}_s{seed}", "--out", out]
            run(c, os.path.join(ply_dir, "eval.log")); cmds.append(c)
            evals[tag] = json.load(open(out, encoding="utf-8"))

        row = dict(seed=seed)
        for tag in evals:
            row[f"{tag}_roi_psnr"] = round(evals[tag]["roi_psnr_mean"], 3)
            row[f"{tag}_full_psnr"] = round(evals[tag]["full_psnr_mean"], 3)
        if "baseline" in evals and "tgd" in evals:
            row["delta_roi_db"] = round(row["tgd_roi_psnr"] - row["baseline_roi_psnr"], 3)
            row["delta_full_db"] = round(row["tgd_full_psnr"] - row["baseline_full_psnr"], 3)
        results[seed] = row

    manifest = dict(
        scene=args.scene, data_dir=args.data_dir, factor=args.factor,
        max_images=args.max_images, r_unit=args.r_unit,
        target_json=args.target_json, seeds=args.seeds,
        git_commit=git_commit(),
        created=_dt.datetime.now().isoformat(timespec="seconds"),
        platform=platform.platform(), python=platform.python_version(),
        packages={k: pkg_version(k) for k in ("torch", "gsplat", "numpy", "opencv-python")},
        commands=[" ".join(c) for c in cmds], results=results,
    )
    os.makedirs(args.out_root, exist_ok=True)
    mp = os.path.join(args.out_root, "run_manifest.json")
    json.dump(manifest, open(mp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    print("\n seed | baseline ROI | TGD ROI | dROI  | baseline full | TGD full | dFull")
    for seed, r in results.items():
        print(f" {seed:4d} | {r.get('baseline_roi_psnr', float('nan')):12.3f} |"
              f" {r['tgd_roi_psnr']:7.3f} |"
              f" {r.get('delta_roi_db', float('nan')):+5.3f} |"
              f" {r.get('baseline_full_psnr', float('nan')):13.3f} |"
              f" {r['tgd_full_psnr']:8.3f} |"
              f" {r.get('delta_full_db', float('nan')):+5.3f}")
    print(f"\nmanifest -> {mp}")


if __name__ == "__main__":
    main()