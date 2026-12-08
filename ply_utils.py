# -*- coding: utf-8 -*-
"""Shared PLY loading and single-view rendering helpers for TGD-3DGS."""
import struct
import numpy as np
import torch
from gsplat import rasterization


_PLY_TYPE_MAP = {
    "float": ("f", 4),
    "float32": ("f", 4),
    "double": ("d", 8),
    "float64": ("d", 8),
    "uchar": ("B", 1),
    "uint8": ("B", 1),
    "int": ("i", 4),
    "int32": ("i", 4),
    "uint": ("I", 4),
    "uint32": ("I", 4),
    "short": ("h", 2),
    "ushort": ("H", 2),
}


def load_ply_splats_fixed(ply_path: str, sh_degree: int = 2, device: str = "cuda"):
    """Load Gaussian splats from a binary little-endian PLY exported by gsplat."""
    props = []
    n_verts = 0
    with open(ply_path, "rb") as f:
        while True:
            line = f.readline().decode("ascii", errors="ignore").strip()
            if line.startswith("element vertex"):
                n_verts = int(line.split()[-1])
            elif line.startswith("property"):
                parts = line.split()
                props.append((parts[2], parts[1]))
            elif line == "end_header":
                break
        fmt = "<" + "".join(_PLY_TYPE_MAP[t][0] for _, t in props)
        dt = np.dtype([(name, _PLY_TYPE_MAP[t][0]) for name, t in props])
        data = np.fromfile(f, dtype=dt, count=n_verts)

    def _col(name):
        return torch.from_numpy(np.asarray(data[name], dtype=np.float32)).to(device)

    means = torch.stack([_col("x"), _col("y"), _col("z")], dim=-1)
    scales = torch.stack([_col("scale_0"), _col("scale_1"), _col("scale_2")], dim=-1)
    quats = torch.stack([_col("rot_0"), _col("rot_1"), _col("rot_2"), _col("rot_3")], dim=-1)
    opacities = _col("opacity")
    sh0 = torch.stack([_col("f_dc_0"), _col("f_dc_1"), _col("f_dc_2")], dim=-1).unsqueeze(1)

    n_rest_expected = ((sh_degree + 1) ** 2 - 1) * 3
    rest_names = [f"f_rest_{i}" for i in range(n_rest_expected) if f"f_rest_{i}" in data.dtype.names]
    if rest_names:
        rest = torch.stack([_col(n) for n in rest_names], dim=-1)
        # gsplat exports f_rest in channel-major order (N, 3, K) -> transpose to (N, K, 3)
        k = len(rest_names) // 3
        shN = rest.view(n_verts, 3, k).transpose(1, 2).contiguous()
    else:
        shN = torch.zeros((n_verts, (sh_degree + 1) ** 2 - 1, 3), dtype=torch.float32, device=device)

    return {
        "means": means,
        "scales": scales,
        "quats": quats,
        "opacities": opacities,
        "sh0": sh0,
        "shN": shN,
    }


def render_view(splats: dict, c2w: torch.Tensor, K: torch.Tensor, width: int, height: int, sh_degree: int = 2):
    """Render a single camera view using gsplat.rasterization."""
    colors = torch.cat([splats["sh0"], splats["shN"]], dim=1)
    renders, _, meta = rasterization(
        means=splats["means"],
        quats=splats["quats"],
        scales=torch.exp(splats["scales"]),
        opacities=torch.sigmoid(splats["opacities"]),
        colors=colors,
        viewmats=torch.linalg.inv(c2w),
        Ks=K,
        width=width,
        height=height,
        sh_degree=sh_degree,
        absgrad=False,
        packed=False,
    )
    return renders[0].clamp(0.0, 1.0), meta
