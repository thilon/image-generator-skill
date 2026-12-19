#!/usr/bin/env python3
"""内容驱动确定性 seed 的 2K 16:9 流体矿石视觉系统（image_generator 背景层）。

严格按算法规范实现，全程 numpy float32 向量化、全分辨率计算（不做低频降采样柔焦）：
1. seed：由 render.py 把 title / eyebrow / 主标题各行 / argument / subtitle / footer
   strip 后以 | 拼接，取 SHA-256 前 8 字节大端无符号整数；rng = default_rng(seed)
   派生 flow_angle / warp_strength / vein_freq / slope_tilt 四个构图参数。
2. 坐标：xs = linspace(0, width/height, width)，ys = linspace(0, 1, height)，
   nx = gx/(width/height)；各向异性旋转压缩 px = (gx cos - gy sin)*1.9、
   py = (gx sin + gy cos)*1.25。
3. 噪声：五次平滑随机单位圆梯度 2D Perlin；qx/qy 4 octaves FBM、
   rx/ry 5 octaves FBM（p + warp*q + 偏移）、fine 5 octaves FBM（p*2.8 + 2.3*r）、
   ridge 4 octaves Ridged FBM（(1-|n|)^2，p*1.5 + 1.9*r）。
4. 色带：非单调 12 段 obsidian_gold 色带（0.78 处深色折痕反转），
   dark_cut / sharp_vein / dust_vein 正弦高斯雕刻，金属闪粉、np.gradient 浮雕光照，
   流场扰动的 smoothstep 左遮罩与全图标准差 0.007 胶片颗粒。

对外唯一入口 generate_background(width, height, seed, ...) 返回 Background；
全程内存计算，不落盘任何中间 PNG。相同入参必得逐像素一致的背景数据。
"""

from __future__ import annotations

import hashlib
import math
import secrets
import sys
from dataclasses import dataclass
from typing import Any

try:
    import numpy as np
    import numpy.typing as npt
    from PIL import Image
except Exception as exc:  # pragma: no cover - 运行环境缺依赖时给出可读错误
    print(
        f"TEXTURE_ERROR: 无法导入 Pillow / numpy（{exc}）；当前解释器：{sys.executable}。"
        "请按执行模板使用随应用提供的内置 Python 绝对路径，不要改用系统 python3 或自行安装依赖。",
        file=sys.stderr,
    )
    raise SystemExit(1)


ASPECT_W, ASPECT_H = 16, 9
ASPECT_VALUE = ASPECT_H / ASPECT_W
DEFAULT_SIZE = (2560, 1440)
MAX_SEED = 2**64 - 1

# seed 调制的四个窄区间（严格按规范）
FLOW_ANGLE_RANGE = (0.38, 0.72)
WARP_STRENGTH_RANGE = (1.65, 2.05)
VEIN_FREQ_RANGE = (11.0, 14.5)
SLOPE_TILT_RANGE = (0.14, 0.34)

# FBM / Ridged FBM 常量（严格按规范）
FBM_OCTAVES_Q = 4
FBM_OCTAVES_R = 5
FBM_OCTAVES_FINE = 5
RIDGED_OCTAVES = 4
FBM_LACUNARITY = 2.05
FBM_GAIN = 0.5
RIDGED_LACUNARITY = 2.15
RIDGED_GAIN = 0.52

# 各向异性旋转压缩系数 / 遮罩口径 / 胶片颗粒
ANISO_X = 1.9
ANISO_Y = 1.25
_MASK_CENTER = 0.26
_MASK_SPAN = 0.32
_MASK_WARP = 0.05
FILM_GRAIN_STD = 0.007
PERM_SIZE = 256
PALETTE_STOPS = 12

# obsidian_gold 12 段非单调色带（位置, RGB）；0.78 处深色折痕反转，禁止改成单调渐变。
OBSIDIAN_GOLD_STOPS: tuple[tuple[float, tuple[int, int, int]], ...] = (
    (0.00, (9, 12, 20)),
    (0.28, (13, 17, 27)),
    (0.43, (23, 27, 37)),
    (0.52, (42, 33, 24)),
    (0.59, (86, 58, 27)),
    (0.66, (138, 95, 41)),
    (0.73, (186, 136, 63)),
    (0.78, (108, 72, 32)),
    (0.83, (172, 125, 55)),
    (0.89, (220, 178, 102)),
    (0.95, (240, 210, 146)),
    (1.00, (248, 228, 180)),
)
# 其余主题沿用同一套非单调位置表，只替换 RGB（保持锐利折痕，不做单调柔化）。
_POSITIONS = tuple(item[0] for item in OBSIDIAN_GOLD_STOPS)


def _themed_stops(colors: tuple[tuple[int, int, int], ...]) -> tuple[tuple[float, tuple[int, int, int]], ...]:
    return tuple(zip(_POSITIONS, colors))


@dataclass(frozen=True)
class Theme:
    """一套 12 段非单调色带 + 雕刻 / 闪粉 / 遮罩颜色。"""

    id: str
    label: str
    stops: tuple[tuple[float, tuple[int, int, int]], ...]
    cut_color: tuple[int, int, int]
    vein_color: tuple[int, int, int]
    glitter_color: tuple[int, int, int]
    mask_from: tuple[int, int, int]
    mask_to: tuple[int, int, int]


THEMES: dict[str, Theme] = {
    "obsidian_gold": Theme(
        id="obsidian_gold", label="黑曜石流金", stops=OBSIDIAN_GOLD_STOPS,
        cut_color=(15, 18, 26), vein_color=(235, 194, 118), glitter_color=(252, 228, 172),
        mask_from=(9, 12, 20), mask_to=(12, 16, 26),
    ),
    "emerald_jade": Theme(
        id="emerald_jade", label="翡翠玉",
        stops=_themed_stops((
            (4, 18, 13), (8, 35, 26), (14, 58, 42), (21, 84, 60),
            (30, 116, 80), (47, 154, 105), (79, 185, 134), (121, 210, 165),
            (168, 230, 194), (210, 242, 217), (234, 248, 232), (246, 252, 243),
        )),
        cut_color=(8, 26, 18), vein_color=(120, 205, 150), glitter_color=(240, 252, 244),
        mask_from=(4, 18, 13), mask_to=(8, 35, 26),
    ),
    "sapphire_silver": Theme(
        id="sapphire_silver", label="深海铂银",
        stops=_themed_stops((
            (6, 10, 24), (10, 20, 48), (16, 32, 72), (24, 50, 100),
            (36, 71, 137), (53, 99, 172), (91, 135, 199), (136, 174, 221),
            (182, 205, 235), (214, 226, 242), (232, 238, 248), (245, 248, 252),
        )),
        cut_color=(8, 16, 36), vein_color=(160, 195, 235), glitter_color=(248, 250, 255),
        mask_from=(6, 10, 24), mask_to=(10, 20, 48),
    ),
    "crimson_rosegold": Theme(
        id="crimson_rosegold", label="赤铜玫瑰金",
        stops=_themed_stops((
            (20, 6, 8), (42, 11, 16), (67, 19, 24), (102, 35, 34),
            (138, 58, 48), (176, 87, 69), (208, 124, 99), (228, 158, 133),
            (240, 186, 164), (247, 211, 194), (251, 232, 222), (255, 245, 239),
        )),
        cut_color=(30, 8, 14), vein_color=(240, 180, 150), glitter_color=(255, 246, 240),
        mask_from=(20, 6, 8), mask_to=(42, 11, 16),
    ),
    "amethyst_pearl": Theme(
        id="amethyst_pearl", label="幽紫珠光",
        stops=_themed_stops((
            (13, 8, 20), (27, 16, 41), (44, 25, 66), (66, 38, 96),
            (93, 55, 130), (124, 81, 160), (156, 113, 188), (188, 148, 210),
            (214, 183, 228), (233, 213, 240), (244, 234, 247), (251, 247, 252),
        )),
        cut_color=(20, 10, 34), vein_color=(205, 165, 230), glitter_color=(252, 248, 255),
        mask_from=(13, 8, 20), mask_to=(27, 16, 41),
    ),
}
THEME_ORDER = tuple(THEMES)


class TextureError(RuntimeError):
    """可读的生成失败：render.py 统一转成 TEXTURE_ERROR 与退出码 1。"""


@dataclass(frozen=True)
class Background:
    """``generate_background`` 的返回数据：uint8 像素 + 图像 + 算法回执 + 质检。"""

    width: int
    height: int
    seed: int
    rgb: npt.NDArray[np.uint8]
    image: Image.Image
    profile: dict[str, Any]
    quality: dict[str, Any]


def _smoothstep(value: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """Hermite 平滑阶跃 3r² - 2r³。"""
    clipped = np.clip(value, np.float32(0.0), np.float32(1.0))
    return (clipped * clipped * (np.float32(3.0) - np.float32(2.0) * clipped)).astype(np.float32)


def _fade(t: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """五次平滑曲线 t³( t(6t-15)+10 ) = 6t⁵-15t⁴+10t³。"""
    return (t * t * t * (t * (np.float32(6.0) * t - np.float32(15.0)) + np.float32(10.0))).astype(np.float32)


def _lerp(a: npt.NDArray[np.float32], b: npt.NDArray[np.float32], t: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """逐元素线性插值，全程 float32。"""
    return (a + t * (b - a)).astype(np.float32)


def perlin_noise_2d(
    x: npt.NDArray[np.float32],
    y: npt.NDArray[np.float32],
    perm: npt.NDArray[np.int32],
    grad_x: npt.NDArray[np.float32],
    grad_y: npt.NDArray[np.float32],
) -> npt.NDArray[np.float32]:
    """向量化 2D Perlin 梯度噪声：随机置换表 + 单位圆梯度 + 五次平滑双线性插值。"""
    floor_x = np.floor(x)
    floor_y = np.floor(y)
    xi = floor_x.astype(np.int32) & np.int32(PERM_SIZE - 1)
    yi = floor_y.astype(np.int32) & np.int32(PERM_SIZE - 1)
    xf = (x - floor_x).astype(np.float32)
    yf = (y - floor_y).astype(np.float32)
    del floor_x, floor_y
    u = _fade(xf)
    v = _fade(yf)

    aa = perm[perm[xi] + yi]
    ab = perm[perm[xi] + yi + np.int32(1)]
    ba = perm[perm[xi + np.int32(1)] + yi]
    bb = perm[perm[xi + np.int32(1)] + yi + np.int32(1)]
    one = np.float32(1.0)

    lower = _lerp(
        (grad_x[aa] * xf + grad_y[aa] * yf).astype(np.float32),
        (grad_x[ba] * (xf - one) + grad_y[ba] * yf).astype(np.float32),
        u,
    )
    upper = _lerp(
        (grad_x[ab] * xf + grad_y[ab] * (yf - one)).astype(np.float32),
        (grad_x[bb] * (xf - one) + grad_y[bb] * (yf - one)).astype(np.float32),
        u,
    )
    return _lerp(lower, upper, v)


class _PerlinField:
    """持有置换表与单位圆梯度的 Perlin 场工厂。"""

    __slots__ = ("perm", "grad_x", "grad_y")

    def __init__(self, rng: np.random.Generator) -> None:
        base = rng.permutation(PERM_SIZE).astype(np.int32)
        self.perm = np.concatenate((base, base)).astype(np.int32)
        angles = rng.uniform(np.float32(0.0), np.float32(2.0 * math.pi), size=PERM_SIZE).astype(np.float32)
        self.grad_x = np.cos(angles).astype(np.float32)
        self.grad_y = np.sin(angles).astype(np.float32)

    def noise(self, x: npt.NDArray[np.float32], y: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
        return perlin_noise_2d(x, y, self.perm, self.grad_x, self.grad_y)


def fbm_2d(
    field: _PerlinField,
    x: npt.NDArray[np.float32],
    y: npt.NDArray[np.float32],
    octaves: int,
    lacunarity: float = FBM_LACUNARITY,
    gain: float = FBM_GAIN,
) -> npt.NDArray[np.float32]:
    """多八度 FBM：频率倍增 lacunarity、振幅衰减 gain。"""
    total = np.zeros_like(x, dtype=np.float32)
    amplitude = np.float32(1.0)
    frequency = np.float32(1.0)
    norm = np.float32(0.0)
    for _ in range(int(octaves)):
        total += amplitude * field.noise(x * frequency, y * frequency)
        norm += amplitude
        amplitude *= np.float32(gain)
        frequency *= np.float32(lacunarity)
    return (total / max(float(norm), 1e-6)).astype(np.float32)


def ridged_fbm_2d(
    field: _PerlinField,
    x: npt.NDArray[np.float32],
    y: npt.NDArray[np.float32],
    octaves: int,
    lacunarity: float = RIDGED_LACUNARITY,
    gain: float = RIDGED_GAIN,
) -> npt.NDArray[np.float32]:
    """脊状分形：每层 (1-|perlin|)² 翻折，lacunarity=2.15、gain=0.52。"""
    total = np.zeros_like(x, dtype=np.float32)
    amplitude = np.float32(1.0)
    frequency = np.float32(1.0)
    norm = np.float32(0.0)
    for _ in range(int(octaves)):
        noise = field.noise(x * frequency, y * frequency)
        ridge = np.float32(1.0) - np.abs(noise)
        ridge = (ridge * ridge).astype(np.float32)
        total += amplitude * ridge
        norm += amplitude
        amplitude *= np.float32(gain)
        frequency *= np.float32(lacunarity)
    return (total / max(float(norm), 1e-6)).astype(np.float32)


def sample_palette(
    stops: tuple[tuple[float, tuple[int, int, int]], ...], t: npt.NDArray[np.float32]
) -> npt.NDArray[np.float32]:
    """按显式（非等距）位置表做 12 段线性色带插值，返回 0..255 float32。"""
    positions = np.asarray([item[0] for item in stops], dtype=np.float32)
    colors = np.asarray([item[1] for item in stops], dtype=np.float32)
    clipped = np.clip(t, np.float32(0.0), np.float32(1.0))
    index = np.clip(np.searchsorted(positions, clipped, side="right") - 1, 0, len(stops) - 2)
    low = positions[index]
    high = positions[index + 1]
    fraction = np.clip((clipped - low) / np.maximum(high - low, np.float32(1e-6)), np.float32(0.0), np.float32(1.0))
    return (colors[index] * (np.float32(1.0) - fraction[..., None]) + colors[index + 1] * fraction[..., None]).astype(np.float32)


def derive_seed(parts: str | list[str] | tuple[str, ...]) -> int:
    """把各字段 strip 后以 | 拼接，取 UTF-8 SHA-256 前 8 字节大端无符号整数。"""
    if isinstance(parts, str):
        joined = "|".join(piece.strip() for piece in parts.split("|"))
    else:
        joined = "|".join(str(piece).strip() for piece in parts)
    if not joined.strip("|").strip():
        return secrets.randbits(64)
    digest = hashlib.sha256(joined.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False)


def wcag_relative_luminance(rgb: tuple[float, float, float]) -> float:
    """WCAG 2.1 相对亮度，入参为 0..1 的 sRGB 三通道。"""

    def linear(channel: float) -> float:
        return channel / 12.92 if channel <= 0.04045 else ((channel + 0.055) / 1.055) ** 2.4

    red, green, blue = (linear(channel) for channel in rgb)
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


def _pair_contrast(left: tuple[float, float, float], right: tuple[float, float, float]) -> float:
    first, second = wcag_relative_luminance(left), wcag_relative_luminance(right)
    return (max(first, second) + 0.05) / (min(first, second) + 0.05)


def _seed_params(rng: np.random.Generator) -> dict[str, float]:
    """用同一个 rng 在四个窄区间派生构图参数（顺序固定，保证可复现）。"""
    return {
        "flow_angle": round(float(rng.uniform(*FLOW_ANGLE_RANGE)), 6),
        "warp_strength": round(float(rng.uniform(*WARP_STRENGTH_RANGE)), 6),
        "vein_freq": round(float(rng.uniform(*VEIN_FREQ_RANGE)), 6),
        "slope_tilt": round(float(rng.uniform(*SLOPE_TILT_RANGE)), 6),
    }


def _build_fields(
    size: tuple[int, int], params: dict[str, float], rng: np.random.Generator
) -> dict[str, npt.NDArray[np.float32]]:
    """全分辨率生成坐标、四层噪声场、高度场与各雕刻掩码。"""
    width, height = size
    aspect = float(width) / float(height)
    xs = np.linspace(0.0, aspect, width, dtype=np.float32)
    ys = np.linspace(0.0, 1.0, height, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)
    nx = (gx / np.float32(aspect)).astype(np.float32)
    ny = gy

    angle = np.float32(params["flow_angle"])
    cos_a = np.float32(math.cos(float(angle)))
    sin_a = np.float32(math.sin(float(angle)))
    px = ((gx * cos_a - gy * sin_a) * np.float32(ANISO_X)).astype(np.float32)
    py = ((gx * sin_a + gy * cos_a) * np.float32(ANISO_Y)).astype(np.float32)

    warp = np.float32(params["warp_strength"])
    vein_freq = np.float32(params["vein_freq"])
    tilt = np.float32(params["slope_tilt"])
    field = _PerlinField(rng)

    # 1) 一级流场 q：4 octaves FBM，两组不同偏移常数。
    qx = fbm_2d(field, px + np.float32(1.7), py + np.float32(9.2), FBM_OCTAVES_Q)
    qy = fbm_2d(field, px + np.float32(8.3), py + np.float32(2.8), FBM_OCTAVES_Q)
    # 2) 二级折叠流场 r：5 octaves FBM，输入 p + warp*q + 偏移常数。
    rx = fbm_2d(field, px + warp * qx + np.float32(4.1), py + warp * qy + np.float32(7.3), FBM_OCTAVES_R)
    ry = fbm_2d(field, px + warp * qy + np.float32(6.7), py + warp * qx + np.float32(3.3), FBM_OCTAVES_R)
    # 3) 高频紊流 fine：5 octaves FBM，输入 p*2.8 + 2.3*r。
    fine = fbm_2d(field, px * np.float32(2.8) + np.float32(2.3) * rx, py * np.float32(2.8) + np.float32(2.3) * ry, FBM_OCTAVES_FINE)
    # 4) 脊状矿脉 ridge：4 octaves Ridged FBM，输入 p*1.5 + 1.9*r。
    ridge = ridged_fbm_2d(field, px * np.float32(1.5) + np.float32(1.9) * rx, py * np.float32(1.5) + np.float32(1.9) * ry, RIDGED_OCTAVES)

    # 流体层理高度场与颜色标量 t_base（严格按公式，不柔化色带）。
    macro_slope = np.float32(1.28) * nx + tilt * ny - np.float32(0.54)
    strata = macro_slope + np.float32(0.52) * rx + np.float32(0.25) * ry + np.float32(0.16) * fine
    strata_wave = strata + np.float32(0.055) * np.sin(strata * vein_freq + np.float32(2.4) * fine)
    t_base = np.clip((strata_wave + np.float32(0.12)) / np.float32(1.10), np.float32(0.0), np.float32(1.0))

    # 深色黑曜石裂隙：仅 nx > 0.38 显现。
    dark_cut = (
        np.exp(-(((np.sin(strata * (vein_freq + np.float32(1.5)) + np.float32(2.1) * fine) + np.float32(0.30)) / np.float32(0.16)) ** 2))
        * np.clip((nx - np.float32(0.38)) * np.float32(2.2), np.float32(0.0), np.float32(1.0))
        * (np.float32(0.5) + np.float32(0.5) * np.clip(ridge, np.float32(0.0), np.float32(1.0)))
    ).astype(np.float32)

    # 锐利亮金细脉 + 粉尘细脉，过渡区突破暗部。
    sharp_vein = np.exp(-(((np.sin(strata * vein_freq + np.float32(1.9) * ridge + np.float32(1.3) * fine) - np.float32(0.78)) / np.float32(0.10)) ** 2))
    dust_vein = np.exp(-(((np.sin(strata * vein_freq * np.float32(1.7) - np.float32(2.0) * rx) - np.float32(0.82)) / np.float32(0.11)) ** 2))
    vein_mask = (
        np.clip(np.float32(0.80) * sharp_vein + np.float32(0.50) * dust_vein, np.float32(0.0), np.float32(1.0))
        * np.clip((nx - np.float32(0.28)) * np.float32(2.3), np.float32(0.0), np.float32(1.0))
        * np.clip((np.float32(1.05) - nx) * np.float32(2.8) + np.float32(0.30), np.float32(0.0), np.float32(1.0))
        * np.clip(ridge * np.float32(1.4), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)

    # 金属度：金属区 + 细脉区，仅右侧显现。
    metallic_presence = (
        (np.clip((t_base - np.float32(0.48)) * np.float32(2.2), np.float32(0.0), np.float32(1.0)) + np.float32(0.95) * vein_mask)
        * np.clip((nx - np.float32(0.28)) * np.float32(2.5), np.float32(0.0), np.float32(1.0))
    ).astype(np.float32)

    return {
        "nx": nx, "ny": ny, "qx": qx, "ridge": ridge, "fine": fine,
        "t_base": t_base, "dark_cut": dark_cut, "vein_mask": vein_mask,
        "metallic": metallic_presence,
        "height_field": (np.float32(0.55) * strata_wave + np.float32(0.25) * ridge + np.float32(0.20) * fine + np.float32(0.12) * vein_mask).astype(np.float32),
    }


def _compose(
    theme: Theme, fields: dict[str, npt.NDArray[np.float32]], rng: np.random.Generator
) -> npt.NDArray[np.uint8]:
    """按公式落色：色带 → 裂隙 / 细脉 → 闪粉 → 浮雕光照 → 左遮罩 → 胶片颗粒。"""
    nx = fields["nx"]
    qx = fields["qx"]
    t_base = fields["t_base"]
    dark_cut = fields["dark_cut"]
    vein_mask = fields["vein_mask"]
    metallic = fields["metallic"]
    height_field = fields["height_field"]

    # 12 段非单调色带插值。
    color = sample_palette(theme.stops, t_base)

    # 暗黑曜石裂隙：0.58 * dark_cut 混合。
    cut_color = np.asarray(theme.cut_color, dtype=np.float32).reshape(1, 1, 3)
    cut_weight = (np.float32(0.58) * dark_cut)[..., None]
    color = color * (np.float32(1.0) - cut_weight) + cut_color * cut_weight

    # 亮金属细脉：0.85 * vein_mask 混合。
    vein_color = np.asarray(theme.vein_color, dtype=np.float32).reshape(1, 1, 3)
    vein_weight = (np.float32(0.85) * vein_mask)[..., None]
    color = color * (np.float32(1.0) - vein_weight) + vein_color * vein_weight

    # 像素级随机噪声：> 0.962 高光闪粉点 + 细砂噪点，向香槟色提亮。
    sparkle = rng.random(nx.shape, dtype=np.float32)
    glitter_points = (sparkle > np.float32(0.962)).astype(np.float32)
    sand = np.clip((rng.random(nx.shape, dtype=np.float32) - np.float32(0.5)) * np.float32(2.0), np.float32(0.0), np.float32(1.0))
    glitter_weight = np.clip(
        metallic * (np.float32(0.90) * glitter_points + np.float32(0.06) * sand), np.float32(0.0), np.float32(1.0)
    )[..., None]
    glitter_color = np.asarray(theme.glitter_color, dtype=np.float32).reshape(1, 1, 3)
    color = color * (np.float32(1.0) - glitter_weight) + glitter_color * glitter_weight

    # 方向光浮雕：np.gradient 求偏导，(-0.65 dx - 0.55 dy)*16 夹在 [-0.32, 0.42]，乘金属度调制 RGB。
    dy, dx = np.gradient(height_field)
    light_norm = np.clip((np.float32(-0.65) * dx + np.float32(-0.55) * dy) * np.float32(16.0), np.float32(-0.32), np.float32(0.42))
    modulation = np.clip(light_norm * np.clip(metallic, np.float32(0.0), np.float32(1.0)), np.float32(-0.32), np.float32(0.42))
    color = color * (np.float32(1.0) + modulation[..., None])

    # 左侧黑曜石融合遮罩：底色渐变 + 流场扰动 smoothstep，非纯黑、非直线羽化。
    ny = fields["ny"]
    mask_from = np.asarray(theme.mask_from, dtype=np.float32).reshape(1, 1, 3)
    mask_to = np.asarray(theme.mask_to, dtype=np.float32).reshape(1, 1, 3)
    background = mask_from * (np.float32(1.0) - ny[..., None]) + mask_to * ny[..., None]
    mask_coord = (nx - np.float32(_MASK_CENTER) + np.float32(_MASK_WARP) * qx) / np.float32(_MASK_SPAN)
    mask = _smoothstep(mask_coord)
    color = background * (np.float32(1.0) - mask[..., None]) + color * mask[..., None]

    # 全图胶片颗粒：标准差 0.007（按 0..1 归一化幅度）。
    grain = rng.standard_normal(nx.shape, dtype=np.float32) * np.float32(FILM_GRAIN_STD * 255.0)
    color = color + grain[..., None]
    return np.clip(color, np.float32(0.0), np.float32(255.0)).astype(np.uint8)


TEXTURE_GROUPS: dict[str, dict[str, Any]] = {
    "wash": {"label": "水彩与颜料晕染", "styles": ("watercolor_bloom", "backrun_edge", "negative_space")},
    "material": {"label": "纸张 · 纤维 · 矿物", "styles": ("paper_fiber", "marble_vein", "plaster_stucco")},
    "ink": {"label": "东方水墨语境", "styles": ("sumi_ink_wash",)},
}
TEXTURE_GROUP_ORDER = tuple(TEXTURE_GROUPS)
TEXTURE_STYLES: dict[str, dict[str, Any]] = {
    "watercolor_bloom": {"label": "水彩晕染", "form": "色块渗化", "group": "wash", "stage": "low"},
    "backrun_edge": {"label": "背流积色", "form": "边缘回流线", "group": "wash", "stage": "low"},
    "negative_space": {"label": "留白", "form": "负空间透底", "group": "wash", "stage": "low"},
    "paper_fiber": {"label": "纸纹", "form": "纤维肌理", "group": "material", "stage": "full"},
    "marble_vein": {"label": "大理石纹", "form": "矿物脉络", "group": "material", "stage": "low"},
    "plaster_stucco": {"label": "灰泥", "form": "石膏肌理", "group": "material", "stage": "low"},
    "sumi_ink_wash": {"label": "水墨墨韵", "form": "浓淡 · 渲染 · 飞白", "group": "ink", "stage": "low"},
}
TEXTURE_STYLE_ORDER = tuple(TEXTURE_STYLES)


def resolve_texture_pack(seed: int, requested: str, count: int | None) -> dict[str, Any]:
    """兼容旧 --texture 回执：auto / random 按 seed 抽取，显式列表按 id / 组名去重。"""
    text = str(requested or "auto").strip().lower()
    total_styles = len(TEXTURE_STYLE_ORDER)
    if count is not None and not 1 <= int(count) <= total_styles:
        raise TextureError(f"--texture-count 必须在 1..{total_styles} 之间：{count}")
    if text in ("none", "off", "无"):
        return {"mode": "none", "requested": requested, "count": 0, "ids": [], "styles": [], "groups": [], "amplitude_scale": 1.0}

    rng = np.random.default_rng(int(seed) ^ 0x54455854)
    if text in ("auto", "random"):
        total = min(max(1, int(count) if count is not None else 1), total_styles)
        if total == 1:
            picked = [TEXTURE_STYLE_ORDER[int(rng.integers(0, total_styles))]]
        else:
            groups = list(TEXTURE_GROUP_ORDER)
            order = rng.permutation(len(groups))
            picked = []
            cursor = 0
            while len(picked) < total and cursor < total_styles * 3:
                group = groups[int(order[cursor % len(order)])]
                pool = [item for item in TEXTURE_GROUPS[group]["styles"] if item not in picked]
                if pool:
                    picked.append(pool[int(rng.integers(0, len(pool)))])
                cursor += 1
            while len(picked) < total:
                pool = [item for item in TEXTURE_STYLE_ORDER if item not in picked]
                picked.append(pool[int(rng.integers(0, len(pool)))])
        mode = "random"
    else:
        tokens = [token.strip().lower() for token in text.replace("，", ",").replace("、", ",").split(",") if token.strip()]
        picked = []
        for token in tokens:
            if token in TEXTURE_GROUPS:
                for style_id in TEXTURE_GROUPS[token]["styles"]:
                    if style_id not in picked:
                        picked.append(style_id)
                continue
            if token not in TEXTURE_STYLES:
                raise TextureError(f"未知纹理风格：{token}（可选 {', '.join(TEXTURE_STYLE_ORDER)}，或组名 {', '.join(TEXTURE_GROUP_ORDER)}）")
            if token not in picked:
                picked.append(token)
        if not picked:
            raise TextureError("--texture 至少要给一个风格 id、组名，或 auto / random / none")
        if count is not None and len(picked) > int(count):
            picked = picked[: int(count)]
        mode = "fixed"

    picked.sort(key=TEXTURE_STYLE_ORDER.index)
    styles = []
    for style_id in picked:
        spec = TEXTURE_STYLES[style_id]
        styles.append({
            "id": style_id, "label": spec["label"], "form": spec["form"], "group": spec["group"],
            "group_label": TEXTURE_GROUPS[spec["group"]]["label"], "stage": spec["stage"],
        })
    return {
        "mode": mode, "requested": requested, "count": len(picked), "ids": picked,
        "styles": styles,
        "groups": sorted({TEXTURE_STYLES[item]["group"] for item in picked}, key=TEXTURE_GROUP_ORDER.index),
        "amplitude_scale": 1.0,
    }


def resolve_transition(params: dict[str, float]) -> dict[str, Any]:
    """扰动 smoothstep 遮罩回执。"""
    return {
        "mode": "perturbed-smoothstep", "style": "ore-flow",
        "start_ratio": round(_MASK_CENTER - _MASK_WARP, 4),
        "end_ratio": round(_MASK_CENTER + _MASK_SPAN + _MASK_WARP, 4),
        "total_width_ratio": round(_MASK_SPAN, 4),
        "blend": "smoothstep-3r2-2r3", "perturbation": "qx-flow-field",
        "channels": ["color", "density"], "edge_blur_radius_px": 0,
        "slope_tilt": params["slope_tilt"],
    }


def resolve_feather(requested: tuple[str, float] | None, width: int) -> float:
    """兼容旧 --transition-width：仅保留回执口径，不影响公式。"""
    if not requested:
        return 0.75
    mode, value = requested
    if mode == "auto":
        return 0.75
    half = (value * width / 2.0) if mode == "ratio" else (value / 2.0)
    return float(min(3.0, max(0.5, half)))


def normalize_size(width: int, height: int) -> tuple[int, int]:
    """把任意 WxH 收敛成严格 16:9：以宽为准重算高。"""
    if width < 640 or width > 4000:
        raise TextureError(f"画布宽度超出 640..4000：{width}")
    target_h = max(360, min(2250, int(round(width * ASPECT_VALUE))))
    target_w = max(640, min(4000, int(round(target_h * ASPECT_W / ASPECT_H))))
    target_h = max(360, min(2250, int(round(target_w * ASPECT_VALUE))))
    if abs(target_w / target_h - ASPECT_W / ASPECT_H) > 0.002:
        raise TextureError(f"无法把 {width}x{height} 收敛为 16:9 画布；请调整 --size 的宽度")
    return target_w, target_h


def quality_metrics(image: Image.Image, profile: dict[str, Any] | None = None) -> dict[str, Any]:
    """背景自检：动态范围、色阶、左右反差、分区饱和、边缘能量与平坦块。"""
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    luminance = (rgb[..., 0] * np.float32(0.2126) + rgb[..., 1] * np.float32(0.7152) + rgb[..., 2] * np.float32(0.0722)) / np.float32(255.0)
    height, width = luminance.shape
    dynamic_range = float(np.percentile(luminance, 95) - np.percentile(luminance, 5)) * 255.0
    quantized = (rgb / np.float32(4.0)).astype(np.uint8)
    unique_colors = int(np.unique(quantized.reshape(-1, 3), axis=0).shape[0])
    maximum = np.max(rgb, axis=2)
    minimum = np.min(rgb, axis=2)
    pixel_saturation = np.where(maximum > 0, (maximum - minimum) / np.maximum(maximum, np.float32(1.0)), 0)
    dark_saturation = float(np.median(pixel_saturation[:, : max(1, int(width * 0.28))]))
    light_saturation = float(np.median(pixel_saturation[:, int(width * 0.66) :]))
    left_median = float(np.median(luminance[:, : max(1, int(width * 0.34))]))
    right_median = float(np.median(luminance[:, int(width * 0.66) :]))
    left_right_gap = right_median - left_median
    edge_energy = float(np.abs(np.diff(luminance, axis=1)).mean())
    dark_luma = luminance[:, : max(1, int(width * 0.28))]
    dark_spike = float(np.percentile(dark_luma, 99.5) - np.median(dark_luma))
    block = max(16, int(round(height / 28)))
    crop_h = (height // block) * block
    crop_w = (width // block) * block
    blocks = luminance[:crop_h, :crop_w].reshape(crop_h // block, block, crop_w // block, block)
    flat_fraction = float(np.mean(blocks.std(axis=(1, 3)) < 0.0015))

    checks = {
        "dynamic_range": dynamic_range >= 35.0,
        "unique_colors": unique_colors >= 140,
        "left_right_contrast": left_right_gap >= 0.28,
        "dark_saturation": dark_saturation >= 0.50,
        "light_ore_saturation": light_saturation >= 0.08,
        "edge_energy": edge_energy >= 0.0004,
        "clean_dark": dark_spike <= 0.32,
        "no_flat_blocks": flat_fraction <= 0.35,
    }
    return {
        "pass": all(checks.values()), "checks": checks,
        "dynamic_range": round(dynamic_range, 2), "unique_colors": unique_colors,
        "dark_saturation": round(dark_saturation, 4), "light_saturation": round(light_saturation, 4),
        "left_median": round(left_median, 4), "right_median": round(right_median, 4),
        "left_right_gap": round(left_right_gap, 4), "edge_energy": round(edge_energy, 5),
        "dark_spike": round(dark_spike, 4), "flat_fraction": round(flat_fraction, 4),
    }


def generate_background(
    width: int,
    height: int,
    seed: int,
    *,
    theme: str | None = None,
    texture: str = "auto",
    texture_count: int | None = None,
    transition_width: tuple[str, float] | None = None,
) -> Background:
    """按画布宽高、seed 与主题生成流体矿石背景（纯内存、全分辨率、不落盘）。"""
    seed_value = int(seed)
    if not 0 <= seed_value <= MAX_SEED:
        raise TextureError(f"seed 必须在 0..{MAX_SEED} 之间：{seed_value}")
    width_value, height_value = normalize_size(int(width), int(height))
    if theme is not None and str(theme).strip().lower() not in THEMES:
        raise TextureError(f"未知矿石主题：{theme}（可选 {', '.join(THEME_ORDER)}）")
    theme_id = str(theme).strip().lower() if theme is not None else THEME_ORDER[int(seed_value) % len(THEME_ORDER)]
    chosen = THEMES[theme_id]
    pack = resolve_texture_pack(seed_value, texture, texture_count)
    feather = resolve_feather(transition_width, width_value)

    rng = np.random.default_rng(seed_value)
    params = _seed_params(rng)
    fields = _build_fields((width_value, height_value), params, rng)
    rgb = _compose(chosen, fields, rng)
    image = Image.fromarray(rgb, "RGB")

    first_stop = chosen.stops[0][1]
    highlight_stop = chosen.stops[9][1]
    pair_contrast = _pair_contrast(
        tuple(channel / 255.0 for channel in first_stop),
        tuple(channel / 255.0 for channel in highlight_stop),
    )
    profile: dict[str, Any] = {
        "seed": seed_value,
        "seed_source": "sha256(title|eyebrow|title_lines|argument|subtitle|footer)[:8]",
        "text_side": "left",
        "dark_region_ratio": 0.42,
        "boundary_tilt": params["slope_tilt"],
        "boundary_angle_deg": round(math.degrees(math.atan(params["slope_tilt"])), 2),
        "pair_contrast": round(pair_contrast, 2),
        "theme": {
            "id": chosen.id, "label": chosen.label,
            "stops": [[position, list(rgb_value)] for position, rgb_value in chosen.stops],
            "palette_stops": PALETTE_STOPS,
            "non_monotonic": True,
        },
        "palette": {
            "dark_rgb": list(first_stop), "light_rgb": list(highlight_stop),
            "stops": [[position, list(rgb_value)] for position, rgb_value in chosen.stops],
        },
        "seed_params": params,
        "algorithm": {
            "mode": "fluid-ore-exact-formulas", "noise": "2d-perlin-unit-circle-quintic",
            "layers": {
                "q": {"octaves": FBM_OCTAVES_Q, "lacunarity": FBM_LACUNARITY, "gain": FBM_GAIN},
                "r": {"octaves": FBM_OCTAVES_R, "lacunarity": FBM_LACUNARITY, "gain": FBM_GAIN},
                "fine": {"octaves": FBM_OCTAVES_FINE, "lacunarity": FBM_LACUNARITY, "gain": FBM_GAIN},
                "ridge": {"fold": "(1-|n|)^2", "octaves": RIDGED_OCTAVES, "lacunarity": RIDGED_LACUNARITY, "gain": RIDGED_GAIN},
            },
            "anisotropic": {"x": ANISO_X, "y": ANISO_Y},
            "palette": "12-stop-explicit-positions-non-monotonic",
            "carving": ["dark-cut", "sharp-vein", "dust-vein"],
            "relief": "np.gradient-normal-light", "glitter": "pixel-random-0.962",
            "mask": "flow-perturbed-smoothstep", "grain_std": FILM_GRAIN_STD,
            "resolution": "full", "low_frequency_blur": False,
        },
        "coastline": {
            "mode": "flow-perturbed-smoothstep", "slope_tilt": params["slope_tilt"],
            "flow_angle": params["flow_angle"], "start": _MASK_CENTER, "end": _MASK_CENTER + _MASK_SPAN,
        },
        "sdf": {"mode": "flow-perturbed-smoothstep", "blend": "smoothstep-3r2-2r3", "feather_px": feather},
        "texture": pack,
        "transition": resolve_transition(params),
    }
    metrics = quality_metrics(image, profile)
    if not metrics["pass"]:
        failed = [name for name, ok in metrics["checks"].items() if not ok]
        raise TextureError(f"背景像素级质检未通过：{', '.join(failed)}；请换 seed 或画布尺寸后重画")

    return Background(
        width=width_value, height=height_value, seed=seed_value,
        rgb=np.asarray(image, dtype=np.uint8), image=image, profile=profile, quality=metrics,
    )
