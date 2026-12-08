# -*- coding: utf-8 -*-
"""Camera and point-cloud normalization utilities (aligned with gsplat)."""
import numpy as np


def similarity_from_cameras(c2ws: np.ndarray, strict_scaling: bool = False, center_method: str = "focus") -> np.ndarray:
    """Compute a similarity transform aligning camera up-axis to +Z and centering/scaling the scene."""
    t = c2ws[:, :3, 3]
    R = c2ws[:, :3, :3]

    # Align average camera up (-Y in OpenCV convention) to +Z
    ups = np.sum(R * np.array([0.0, -1.0, 0.0]), axis=-1)
    world_up = np.mean(ups, axis=0)
    world_up /= max(float(np.linalg.norm(world_up)), 1e-12)

    up_camspace = np.array([0.0, 0.0, 1.0])
    v = np.cross(world_up, up_camspace)
    c = float(np.dot(world_up, up_camspace))
    if np.linalg.norm(v) < 1e-8:
        R_align = np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    else:
        vx = np.array([
            [0.0, -v[2], v[1]],
            [v[2], 0.0, -v[0]],
            [-v[1], v[0], 0.0],
        ])
        R_align = np.eye(3) + vx + vx @ vx / (1.0 + c)

    R_rot = R_align @ R
    t_rot = (R_align @ t.T).T

    if center_method == "focus":
        # Closest point to optical axes
        dirs = R_rot[:, :, 2]
        eye = np.eye(3)[None] - dirs[:, :, None] * dirs[:, None, :]
        A = np.sum(eye, axis=0)
        b = np.sum(eye @ t_rot[:, :, None], axis=0)[:, 0]
        try:
            center = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            center = np.mean(t_rot, axis=0)
    else:
        center = np.mean(t_rot, axis=0)

    t_centered = t_rot - center
    if strict_scaling:
        scale = 1.0 / max(float(np.max(np.linalg.norm(t_centered, axis=-1))), 1e-12)
    else:
        scale = 1.0 / max(float(np.median(np.linalg.norm(t_centered, axis=-1))), 1e-12)

    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = scale * R_align
    T[:3, 3] = -scale * center
    return T


def align_principal_axes(point_cloud: np.ndarray) -> np.ndarray:
    """Center the point cloud and align its principal axes via PCA."""
    centroid = np.mean(point_cloud, axis=0)
    centered = point_cloud - centroid
    cov = np.cov(centered.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    idx = np.argsort(eigvals)[::-1]
    eigvecs = eigvecs[:, idx]
    if np.linalg.det(eigvecs) < 0:
        eigvecs[:, -1] *= -1.0

    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = eigvecs.T
    T[:3, 3] = -eigvecs.T @ centroid
    return T


def transform_points(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Apply a 4x4 affine/similarity transform to (N, 3) points."""
    pts_h = np.concatenate([points, np.ones((points.shape[0], 1), dtype=points.dtype)], axis=-1)
    return (matrix @ pts_h.T).T[:, :3]


def transform_cameras(matrix: np.ndarray, camtoworlds: np.ndarray) -> np.ndarray:
    """Apply a 4x4 similarity transform to (M, 4, 4) camera-to-world matrices."""
    scale = float(np.linalg.norm(matrix[:3, 0]))
    out = matrix[None] @ camtoworlds
    # Re-orthonormalize rotation part by dividing out uniform scale
    out[:, :3, :3] /= max(scale, 1e-12)
    return out
