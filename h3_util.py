# -*- coding: utf-8 -*-
"""h3_util.py —— 权威的目标中心（H3）估计。

水平位置：相机光心水平坐标均值（环绕轨迹质心，已逐视角验证落在 H 正上方）。
竖直位置：H 水平邻域内 SfM 点云的地面高度（多半径直方图主峰的中位）。

严禁改用全局点云低分位数（np.percentile(pts,5)）：看台/树/噪声等高于地面的
点会把它拉偏到地面上方约 7m，导致屏幕 ROI / 标签框整体漂移到目标远侧。
该 bug 已于 2026-10-24 用真实航拍照片逐视角确认并修正。
"""
import numpy as np

# 本场景（fieldH）经全视角验证的权威常量；仅用于不加载场景数据的离线脚本。
SCALE_M = 99.433
H3_FIXED = np.array([0.06973587, 0.04483227, 0.00587415])


def infer_vax(camtoworlds, default=2, min_abs=0.5):
    """从归一化相机姿态推断竖直轴（相机 y 向下，世界 up = -R[:,1]）。

    公开数据没有 XMP，不能靠 read_xmp 拟合高度；归一化后相机 up 的主方向
    仍然可用，用于给 SalienceStrategy / ROI 选择两个水平轴。
    """
    R = np.asarray(camtoworlds, dtype=np.float64)[:, :3, :3]
    up = np.mean(-R[:, :, 1], axis=0)
    if not np.all(np.isfinite(up)) or np.linalg.norm(up) < 1e-9:
        return int(default)
    ax = int(np.argmax(np.abs(up)))
    return ax if abs(up[ax]) >= float(min_abs) else int(default)


def metric_scale_from_T1(T1):
    """归一化变换 T1 的缩放列 -> 1 归一化单位对应的米数。"""
    T1 = np.asarray(T1, dtype=np.float64)
    return 1.0 / max(float(np.linalg.norm(T1[:3, 0])), 1e-12)


def estimate_h3_public(data, verbose=True):
    """无 XMP 元数据时的 H3 估计（公开数据集：Mip-NeRF 360 / Mill-19 等）。

    竖直轴：由相机 up 方向推断（公开数据没有海拔 XMP，无法拟合相关性）；
    水平位置：相机光心水平均值；
    竖直位置：H 水平邻域内 SfM 点云地面高度主峰（与 correct_h3 同一规则）。
    返回 (H3, vax, scale)，scale 为 1 个归一化单位对应的米数。
    """
    cam = np.asarray(data["camtoworlds"].numpy(), dtype=np.float64)[:, :3, 3]
    pts = np.asarray(data["points"].numpy(), dtype=np.float64)
    vax = infer_vax(data["camtoworlds"].numpy())
    hax = [a for a in range(3) if a != vax]
    scale = float(data.get("metric_scale", 0.0) or 0.0)
    if scale <= 0:
        scale = metric_scale_from_T1(data["T1"])
    H3 = correct_h3(cam, pts, hax=(hax[0], hax[1]), b_axis=vax, scale=scale)
    if verbose:
        print(f"  [h3:auto] 无 XMP，竖直轴=axis{vax}，"
              f"1 归一化单位≈{scale:.3f} m，H3={np.round(H3, 6)}")
    return H3, vax, scale


def h3_from_target_json(path, T1, T2, verbose=True):
    """把 locate_target_generic.py 输出的原始 COLMAP 坐标 C 映射到训练坐标。

    load_scene 会对场景做 T1（相似变换到单位尺度）与 T2（主轴对齐），
    训练/评测里的 H3 必须用同一组变换，否则目标中心会整体偏移。
    返回 (H3, r_unit_hint)：r_unit_hint 为目标水平半跨度的归一化半径建议值。
    """
    import json

    obj = json.load(open(path, "r", encoding="utf-8"))
    T1 = np.asarray(T1, dtype=np.float64)
    T2 = np.asarray(T2, dtype=np.float64)
    if obj.get("normalized_h3"):
        # targets/<scene>.json 直接给出训练坐标下的中心（已人工核验过投影）
        H3 = np.asarray(obj["normalized_h3"], dtype=np.float64)
        r_hint = float(obj.get("r_unit", 0.0) or 0.0)
        if verbose:
            print(f"  [h3:json] 使用 {path} 内的 normalized_h3={np.round(H3, 6)}"
                  f"（r_unit={r_hint or '未给出'}）")
        return H3, r_hint
    C = np.asarray(obj["C"], dtype=np.float64)
    P = T2 @ (T1 @ np.array([C[0], C[1], C[2], 1.0]))
    H3 = P[:3]
    s = max(float(np.linalg.norm(T1[:3, 0])), 1e-12)
    ext = np.asarray(obj.get("extent", [0.0, 0.0, 0.0]), dtype=np.float64) * s
    r_hint = float(np.max(np.sort(ext)[:2]) * 0.5) if ext.any() else 0.0
    if verbose:
        print(f"  [h3:json] {path} -> C(原始)={np.round(C, 4)} -> "
              f"H3(归一化)={np.round(H3, 6)}；水平半跨度≈{r_hint:.4f}（r_unit 参考）")
    return H3, r_hint


def correct_h3(cam, pts, hax=(0, 1), b_axis=2, scale=SCALE_M):
    """相机位姿 cam(N,3)、SfM 点云 pts(M,3) -> 修正后的 H3(3,)。

    hax：两个水平轴；b_axis：竖直轴。本场景 b_axis=2、hax=(0,1)。
    """
    cam = np.asarray(cam, dtype=np.float64)
    pts = np.asarray(pts, dtype=np.float64)
    hx = float(cam[:, hax[0]].mean())
    hy = float(cam[:, hax[1]].mean())
    d0 = pts[:, hax[0]] - hx
    d1 = pts[:, hax[1]] - hy
    dist = np.sqrt(d0 * d0 + d1 * d1)
    zgs = []
    for R in (4.0, 6.0, 8.0, 10.0):
        zv = pts[dist <= R / scale, b_axis]
        if len(zv) < 20:
            continue
        hist, edges = np.histogram(zv, bins=40)
        pk = edges[int(np.argmax(hist))]
        band = zv[(zv >= pk - 0.005) & (zv <= pk + 0.005)]
        zgs.append(float(np.median(band)) if len(band) else float(np.median(zv)))
    if not zgs:
        z_g = float(np.median(pts[:, b_axis]))
    else:
        z_g = float(np.median(zgs))
    H3 = np.zeros(3, dtype=np.float64)
    H3[hax[0]] = hx
    H3[hax[1]] = hy
    H3[b_axis] = z_g
    return H3
