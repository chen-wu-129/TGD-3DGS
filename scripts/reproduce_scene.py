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
    ap.add_argument("--views_file", default="",
                    help="显式视角名单（例如 rubble 的 ROI 可见子集）")
    ap.add_argument("--gate_min_psnr", type=float, default=15.0,
                    help="二阶段视角筛选阈值：baseline 逐视角 ROI PSNR 低于它即剔除")
    ap.add_argument("--gate_seed", type=int, default=None,
                    help="用哪个种子的 baseline 生成筛选名单（默认第一个 seed）；"
                         "名单只生成一次，其余种子直接复用")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--skip_baseline", action="store_true")
    args = ap.parse_args()

    # 目标文件里的中心是「这批相机子集」归一化后的坐标：factor / max_images /
    # views_file 一变，坐标系就变，H3 会整体偏移。这里直接拦住。
    tj = json.load(open(args.target_json, encoding="utf-8")) if args.target_json else {}
    for k, mine in (("factor", args.factor), ("max_images", args.max_images),
                    ("views_file", args.views_file or None)):
        theirs = tj.get(k)
        if theirs in (None, "", 0) or mine in (None, "", 0):
            continue
        if theirs != mine:
            raise SystemExit(f"[target] {args.target_json} 是在 {k}={theirs} 下生成的，"
                             f"与本次 {k}={mine} 不一致；请用同一组参数重新生成目标文件")

    seeds = list(args.seeds)
    gate_seed = args.gate_seed if args.gate_seed is not None else seeds[0]
    if not args.skip_baseline and gate_seed not in seeds:
        raise SystemExit(f"[gate] --gate_seed {gate_seed} 不在 --seeds {seeds} 里")
    # 名单是"每场景一份"，由 gate_seed 的 baseline 生成一次，其余种子复用
    order = ([gate_seed] + [s for s in seeds if s != gate_seed]
             if not args.skip_baseline else seeds)
    gate_path = os.path.join(args.out_root, "gate.json")
    if os.path.isfile(gate_path):
        gv = json.load(open(gate_path, encoding="utf-8"))
        print(f"[gate] 复用已有名单 {gate_path}：剔除 {len(gv.get('removed', []))} 个视角"
              f"（{gv.get('criterion')} < {gv.get('min_psnr')} dB，来源 {gv.get('source')}）")
    else:
        gv = None

    results = {}
    cmds = []
    for seed in order:
        base_dir = os.path.join(args.out_root, f"baseline_s{seed}")
        tgd_dir = os.path.join(args.out_root, f"tgd_s{seed}")
        common = ["--data_dir", args.data_dir, "--factor", str(args.factor),
                  "--max_steps", "30000", "--sh_degree", "2", "--refine_stop", "12000",
                  "--max_gaussians", "3000000", "--seed", str(seed)]
        if args.max_images:
            common += ["--max_images", str(args.max_images)]
        if args.views_file:
            common += ["--views_file", args.views_file]

        if not args.skip_baseline:
            c = [args.python, "mini_train.py"] + common + ["--out", base_dir]
            run(c, os.path.join(base_dir, "train.log")); cmds.append(c)

        c = ([args.python, "train_tgd.py"] + common +
             ["--salience_strength", "3.0", "--salience_radius_m", "8.0",
              "--target_json", args.target_json, "--out", tgd_dir])
        run(c, os.path.join(tgd_dir, "train.log")); cmds.append(c)
        # TGD 的 split.json 作为唯一划分来源，baseline 必须与它一致
        split_json = os.path.join(tgd_dir, "split.json")

        eval_base = [args.python, "eval_roi_strict.py",
                     "--data_dir", args.data_dir, "--factor", str(args.factor),
                     "--sh_degree", "2", "--target_json", args.target_json,
                     "--r_unit", str(args.r_unit), "--split_json", split_json]
        if args.views_file:
            eval_base += ["--views_file", args.views_file]

        gate, evals = (gate_path if gv else None), {}
        if not args.skip_baseline and not gv:
            # 一阶段：baseline 原样评测（不加任何筛选），顺带把二阶段名单写盘
            raw = os.path.join(base_dir, "eval_baseline_raw.json")
            c = eval_base + ["--tag", f"baseline_s{seed}_raw", "--out", raw,
                             "--gate_out", gate_path,
                             "--gate_min_psnr", str(args.gate_min_psnr),
                             "--ply", os.path.join(base_dir, "mini_trained.ply")]
            run(c, os.path.join(base_dir, "eval.log")); cmds.append(c)
            gate = gate_path
            if os.path.isfile(gate_path):
                gv = json.load(open(gate_path, encoding="utf-8"))

        for tag, ply_dir in (("baseline", base_dir), ("tgd", tgd_dir)):
            if tag == "baseline" and args.skip_baseline:
                continue
            ply = os.path.join(ply_dir, "mini_trained.ply")
            out = os.path.join(ply_dir, f"eval_{tag}.json")
            c = eval_base + ["--tag", f"{tag}_s{seed}", "--ply", ply, "--out", out]
            if gate:
                # 两种方法用同一份 gate：视角集合完全一致，差值才有意义
                c += ["--gate_json", gate, "--gate_min_psnr", str(args.gate_min_psnr)]
            run(c, os.path.join(ply_dir, "eval.log")); cmds.append(c)
            evals[tag] = json.load(open(out, encoding="utf-8"))

        row = dict(seed=seed, n_views=evals.get("tgd", {}).get("n_views"))
        for tag in evals:
            row[f"{tag}_roi_psnr"] = round(evals[tag]["roi_psnr_mean"], 3)
            row[f"{tag}_full_psnr"] = round(evals[tag]["full_psnr_mean"], 3)
            lp = evals[tag].get("roi_lpips_mean")
            row[f"{tag}_roi_lpips"] = None if lp is None else round(lp, 4)
        if "baseline" in evals and "tgd" in evals:
            row["delta_roi_db"] = round(row["tgd_roi_psnr"] - row["baseline_roi_psnr"], 3)
            row["delta_full_db"] = round(row["tgd_full_psnr"] - row["baseline_full_psnr"], 3)
        results[seed] = row

    results = {s: results[s] for s in seeds if s in results}
    manifest = dict(
        scene=args.scene, data_dir=args.data_dir, factor=args.factor,
        max_images=args.max_images, r_unit=args.r_unit,
        views_file=args.views_file or None,
        gate=dict(criterion="roi_psnr", min_psnr=args.gate_min_psnr,
                  gate_seed=gate_seed, path=gate_path,
                  removed=len(gv.get("removed", [])) if gv else 0,
                  note="one list per scene, generated from gate_seed's baseline and "
                       "reused by every seed"),
        target_json=args.target_json, seeds=seeds,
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