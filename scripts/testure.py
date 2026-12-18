#!/usr/bin/env python3
"""双色反差水彩海岸线背景数据（image_generator 技能的背景层）。

本模块只依赖 numpy 与 Pillow，在内存中合成背景：左侧为高饱和深色水彩暗面，
右侧为低饱和浅色冷压纸面，两者由一条随 seed 倾斜、蜿蜒的海岸线分隔。
对外唯一入口是 ``generate_background(width, height, seed)``：按画布宽高与 seed
生成背景像素并返回 ``Background``（像素数据 + 几何 / 配色 / 纹理回执）。

本模块不再生成、也不再输出任何 PNG 底图文件；成品图的排版、合成与落盘全部由
``render.py`` 完成，它会先调用 ``generate_background`` 取背景，再在其上渲染文字。
实现严格遵循以下管线：

1. seed：每轮由 render.py 随机取 64 位（``secrets.randbits``）或显式传入 ``--seed``；
   ``derive_seed`` 仅作为「文本 → 稳定 seed」的可选工具保留（文本走 SHA-256 前 8 字节，
   空文本走随机），管线本身不再用它派生 seed；
2. ``sample_palette``：每轮抽一对彼此不同的高对比双色——暗面色相全圈随机并逐轮下调
   V 至 WCAG 相对亮度 ≤ 0.135，浅面色相与之拉开 0.25..0.75、保持低饱和高明度纸感，
   两色反差不足 5:1 时只继续压暗面；
3. ``sample_coastline_params`` / ``centripetal_catmull_rom_bezier_chain``：分界线倾角在
   52°–80° 间随机取值、方向亦随机，向心 Catmull-Rom（alpha=0.5）转三次贝塞尔，每段 400 点；
4. ``compute_signed_distance``：扫描线估算 + 12px 窄带真实欧氏距离精算，
   再用 ±0.75px ``smoothstep`` 得到刀锋级抗锯齿边界；
5. ``generate_watercolor_textures``：全程 float32，频域高斯模糊，冷压纸肌理、
   水彩晕染、水痕、颗粒沉降、边缘聚色与浅面矿物斑点均以乘法亮度调制叠加。

相同 (width, height, seed, 纹理选择) 必得逐像素一致的背景数据。
"""

from __future__ import annotations

import colorsys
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

# 抗锯齿与窄带精算口径（全分辨率像素）
FEATHER_PX = 0.75
NARROW_BAND_PX = 12.0
CURVE_SAMPLES_PER_SEGMENT = 400
SDF_CHUNK_ROWS = 32

# 海岸线归一化坐标：纵向越界端点、画布内锚点范围与排版安全线
COASTLINE_EXT_Y = (-0.07, 1.07)
COASTLINE_ANCHOR_Y = (0.05, 0.95)
COASTLINE_SMOOTH_KERNEL = (np.float32(0.14), np.float32(0.72), np.float32(0.14))
SAFE_DARK_MIN_X = 0.44

# 双色搭配：两色色相彼此拉开，且暗面 / 浅面必须达到高对比
HIGH_CONTRAST_PAIR_RATIO = 5.0
PALETTE_HUE_SEPARATION = (0.25, 0.75)
LIGHT_SATURATION_RANGE = (0.03, 0.08)
LIGHT_VALUE_RANGE = (0.93, 0.985)

# 分界线：按「与水平线夹角」采样后换算成贯穿整体高度的水平位移
BOUNDARY_ANGLE_RANGE = (52.0, 80.0)
BOUNDARY_TOP_RANGE = (0.27, 0.76)
# Pillow >=9.1 用 Image.Resampling.BICUBIC，旧版回退到 Image.BICUBIC；外层 getattr
# 以字符串取属性，避免静态检查把回退分支（Image 模块）上的 .BICUBIC 判为未知属性。
BICUBIC = getattr(getattr(Image, "Resampling", Image), "BICUBIC")


class TextureError(RuntimeError):
    """可读的生成失败：render.py 统一转成 TEXTURE_ERROR 与退出码 1。"""


@dataclass(frozen=True)
class Background:
    """``generate_background`` 的返回数据：像素 + 几何 / 配色 / 纹理回执。

    ``width`` / ``height`` 是收敛后的真实画布尺寸（严格 16:9，以宽度为准换算）；
    ``rgb`` 是形状为 (height, width, 3) 的 uint8 像素数组，``image`` 是同一像素的
    RGB 图，``profile`` 含海岸线、SDF 融合带、深区比例与纹理选择，``quality`` 是
    像素级质检指标。全部在内存中，不落盘、不经过任何中间 PNG 文件。
    """

    width: int
    height: int
    seed: int
    rgb: npt.NDArray[np.uint8]
    image: Image.Image
    profile: dict[str, Any]
    quality: dict[str, Any]


@dataclass(frozen=True)
class Palette:
    """采样得到的双色配色，RGB 均为 0..255 的 float32 数组。"""

    dark_rgb: npt.NDArray[np.float32]
    dark_accent_rgb: npt.NDArray[np.float32]
    light_rgb: npt.NDArray[np.float32]


@dataclass(frozen=True)
class CoastlineParams:
    """海岸线几何参数；坐标均为画布归一化比例，y 从上到下递增。"""

    direction: int
    horizontal_span: float
    anchors: tuple[tuple[float, float], ...]
    angle_deg: float = 0.0


def _smoothstep(value: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """C1 连续阶跃：3t² - 2t³。"""
    clipped = np.clip(value, np.float32(0.0), np.float32(1.0))
    return (clipped * clipped * (np.float32(3.0) - np.float32(2.0) * clipped)).astype(np.float32)


def _standardize_f32(field: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """零均值单位方差标准化，全程保持 float32。"""
    mean = np.float32(field.mean(dtype=np.float32))
    std = np.float32(field.std(dtype=np.float32))
    return ((field - mean) / max(float(std), 1e-6)).astype(np.float32)


def derive_seed(text: str | None) -> int:
    """非空文本取 UTF-8 SHA-256 前 8 字节作 64 位 seed；空文本走 secrets 随机。"""
    clean = str(text or "").strip()
    if not clean:
        return secrets.randbits(64)
    digest = hashlib.sha256(clean.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False)


def wcag_relative_luminance(rgb: tuple[float, float, float]) -> float:
    """WCAG 2.1 相对亮度，入参为 0..1 的 sRGB 三通道。"""

    def linear(channel: float) -> float:
        return channel / 12.92 if channel <= 0.04045 else ((channel + 0.055) / 1.055) ** 2.4

    red, green, blue = (linear(channel) for channel in rgb)
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


def _pair_contrast(left: tuple[float, float, float], right: tuple[float, float, float]) -> float:
    """两色 WCAG 反差比（入参为 0..1 的 sRGB 三通道）。"""
    first, second = wcag_relative_luminance(left), wcag_relative_luminance(right)
    return (max(first, second) + 0.05) / (min(first, second) + 0.05)


def sample_palette(rng: np.random.Generator) -> Palette:
    """每次随机抽一对彼此不同的高对比双色：高饱和深色暗面 + 高明度低饱和浅面。

    1. 暗面色相在整圈随机，浅面色相与之拉开 0.25..0.75（约 90°–270°）的间距，
       因此每轮搭配的两色不会撞色，浅面也不再固定为象牙 / 冷白三档；
    2. 暗面在亮色相段（H∈[0.11,0.48]）从较暗 V 起步，再逐轮下调 V 直到 WCAG
       相对亮度 ≤ 0.135，守住浅色文字的可读性；
    3. 浅面保持低饱和、高明度的纸感底（核心视觉不变），只复核两色反差 ≥ 5:1；
       不够时继续压暗面（色相与饱和度不动），不靠抬高浅面饱和度凑反差。
    """
    dark_hue = float(rng.uniform(0.0, 1.0))
    light_hue = (dark_hue + float(rng.uniform(*PALETTE_HUE_SEPARATION))) % 1.0

    dark_saturation = float(rng.uniform(0.84, 0.98))
    if 0.11 <= dark_hue <= 0.48:
        dark_value = float(rng.uniform(0.32, 0.46))
    else:
        dark_value = float(rng.uniform(0.46, 0.82))
    dark = colorsys.hsv_to_rgb(dark_hue, dark_saturation, dark_value)
    for _ in range(96):
        if wcag_relative_luminance(dark) <= 0.135:
            break
        dark_value *= 0.94
        dark = colorsys.hsv_to_rgb(dark_hue, dark_saturation, dark_value)
    else:  # 极端色相兜底：继续压暗直到满足阈值
        dark_value = min(dark_value, 0.08)
        dark = colorsys.hsv_to_rgb(dark_hue, dark_saturation, dark_value)

    # 浅面：低饱和、高明度的纸感底，色相与暗面拉开（不再固定纸色三档）。
    light_saturation = float(rng.uniform(*LIGHT_SATURATION_RANGE))
    light_value = float(rng.uniform(*LIGHT_VALUE_RANGE))
    light = colorsys.hsv_to_rgb(light_hue, light_saturation, light_value)

    # 双色高对比兜底：反差不足时只继续压暗面，浅面纸感保持不动。
    for _ in range(64):
        if _pair_contrast(dark, light) >= HIGH_CONTRAST_PAIR_RATIO:
            break
        dark_value *= 0.94
        dark = colorsys.hsv_to_rgb(dark_hue, dark_saturation, dark_value)

    accent_hue = (dark_hue + float(rng.uniform(-0.035, 0.035))) % 1.0
    accent_saturation = min(0.98, max(0.84, dark_saturation + float(rng.uniform(-0.02, 0.02))))
    accent_value = dark_value * float(rng.uniform(0.56, 0.68))
    accent = colorsys.hsv_to_rgb(accent_hue, accent_saturation, accent_value)

    def to_array(rgb: tuple[float, float, float]) -> npt.NDArray[np.float32]:
        """把 colorsys 的 0..1 RGB 转为 0..255 的 float32 数组。"""
        return np.asarray(rgb, dtype=np.float32) * np.float32(255.0)

    return Palette(to_array(dark), to_array(accent), to_array(light))


def _span_for_angle(angle_deg: float) -> float:
    """把「与水平线夹角」换算成贯穿整幅高度所需的水平位移（画布宽归一化）。

    像素坐标里分界线斜率 tan(θ) = (纵向跨度 × H) / (水平跨度 × W)，
    反解即 span = 纵向跨度 / (16:9 × tan θ)：角度越小位移越大、分界越平缓。
    """
    vertical = COASTLINE_EXT_Y[1] - COASTLINE_EXT_Y[0]
    return float(vertical / ((ASPECT_W / ASPECT_H) * math.tan(math.radians(angle_deg))))


def sample_coastline_params(rng: np.random.Generator) -> CoastlineParams:
    """每次按随机倾角采样分界线：角度在 52°–80° 间连续取值，倾斜方向亦随机。

    角度直接决定跨越整幅高度的水平位移（越陡位移越小），再在 [0.27, 0.76]
    的安全窗口内随机平移端点，避免分界跑出画布；窗口夹紧后回算真实角度写入
    回执，所以每一轮的倾斜度都不同且可追溯。画布内锚点夹在安全线右侧，横向
    偏移经 [0.14, 0.72, 0.14] 三抽头平滑两遍。
    """
    direction = 1 if int(rng.integers(0, 2)) == 0 else -1
    span = _span_for_angle(float(rng.uniform(*BOUNDARY_ANGLE_RANGE)))
    span = float(min(span, BOUNDARY_TOP_RANGE[1] - BOUNDARY_TOP_RANGE[0]))
    vertical = COASTLINE_EXT_Y[1] - COASTLINE_EXT_Y[0]
    angle_deg = float(math.degrees(math.atan(vertical / ((ASPECT_W / ASPECT_H) * span))))
    top = float(rng.uniform(BOUNDARY_TOP_RANGE[0], BOUNDARY_TOP_RANGE[1] - span))
    if direction > 0:
        ext_top, ext_bottom = top, top + span
    else:
        ext_top, ext_bottom = top + span, top

    count = int(rng.integers(6, 9))
    gaps = rng.uniform(0.55, 1.45, size=count).astype(np.float32)
    edges = np.concatenate(
        (np.zeros(1, dtype=np.float32), np.cumsum(gaps, dtype=np.float32) / np.float32(gaps.sum(dtype=np.float32)))
    )
    ys = np.float32(COASTLINE_ANCHOR_Y[0]) + np.float32(
        COASTLINE_ANCHOR_Y[1] - COASTLINE_ANCHOR_Y[0]
    ) * edges

    def base_x(y: np.float32 | float) -> float:
        ratio = (float(y) - COASTLINE_EXT_Y[0]) / (COASTLINE_EXT_Y[1] - COASTLINE_EXT_Y[0])
        return ext_top + (ext_bottom - ext_top) * ratio

    xs = [float(np.clip(base_x(ys[0]), SAFE_DARK_MIN_X, BOUNDARY_TOP_RANGE[1]))]
    for y in ys[1:-1]:
        jitter = float(rng.normal(0.0, span * 0.075))
        xs.append(float(np.clip(base_x(y) + jitter, SAFE_DARK_MIN_X, BOUNDARY_TOP_RANGE[1])))
    xs.append(float(np.clip(base_x(ys[-1]), SAFE_DARK_MIN_X, BOUNDARY_TOP_RANGE[1])))

    smoothed = list(xs)
    for _ in range(2):
        nxt = list(smoothed)
        for index in range(1, len(smoothed) - 1):
            nxt[index] = float(
                np.float32(COASTLINE_SMOOTH_KERNEL[0]) * np.float32(smoothed[index - 1])
                + np.float32(COASTLINE_SMOOTH_KERNEL[1]) * np.float32(smoothed[index])
                + np.float32(COASTLINE_SMOOTH_KERNEL[2]) * np.float32(smoothed[index + 1])
            )
        smoothed = nxt

    anchors: tuple[tuple[float, float], ...] = (
        (ext_top, COASTLINE_EXT_Y[0]),
        *tuple((float(x), float(y)) for x, y in zip(smoothed, ys)),
        (ext_bottom, COASTLINE_EXT_Y[1]),
    )
    return CoastlineParams(direction, span, anchors, angle_deg)


def centripetal_catmull_rom_bezier_chain(
    params: CoastlineParams,
    size: tuple[int, int],
    samples_per_segment: int = CURVE_SAMPLES_PER_SEGMENT,
) -> npt.NDArray[np.float32]:
    """向心 Catmull-Rom（alpha=0.5）转三次贝塞尔并逐段采样。

    节点间距取欧氏距离的 0.5 次幂，切向量按非均匀 Hermite 口径推导，
    保证 C1 连续；每段按等参数 u 采样 ``samples_per_segment`` 点。
    """
    width, height = size
    points = np.asarray(
        [(x * width, y * height) for x, y in params.anchors], dtype=np.float32
    )
    alpha = np.float32(0.5)
    sampled: list[npt.NDArray[np.float32]] = []
    for index in range(len(points) - 1):
        p0 = points[max(0, index - 1)].astype(np.float32, copy=False)
        p1 = points[index].astype(np.float32, copy=False)
        p2 = points[index + 1].astype(np.float32, copy=False)
        p3 = points[min(len(points) - 1, index + 2)].astype(np.float32, copy=False)
        d01 = np.float32(np.linalg.norm(p1 - p0)) ** alpha
        d12 = np.float32(np.linalg.norm(p2 - p1)) ** alpha
        d23 = np.float32(np.linalg.norm(p3 - p2)) ** alpha
        t0 = np.float32(0.0)
        t1 = t0 + max(d01, np.float32(1e-3))
        t2 = t1 + max(d12, np.float32(1e-3))
        t3 = t2 + max(d23, np.float32(1e-3))
        span = t2 - t1
        m1 = (p2 - p0) / max(t2 - t0, np.float32(1e-3)) * span
        m2 = (p3 - p1) / max(t3 - t1, np.float32(1e-3)) * span
        b0, b1 = p1, p1 + m1 / np.float32(3.0)
        b3, b2 = p2, p2 - m2 / np.float32(3.0)
        u = (np.arange(samples_per_segment, dtype=np.float32) / np.float32(samples_per_segment))[:, None]
        inv = np.float32(1.0) - u
        curve = (
            inv**3 * b0
            + np.float32(3.0) * inv**2 * u * b1
            + np.float32(3.0) * inv * u**2 * b2
            + u**3 * b3
        )
        sampled.append(curve.astype(np.float32, copy=False))
    sampled.append(points[-1:].astype(np.float32, copy=False))
    return np.concatenate(sampled, axis=0).astype(np.float32, copy=False)


def compute_signed_distance(
    points: npt.NDArray[np.float32],
    size: tuple[int, int],
    feather: float = FEATHER_PX,
    band_px: float = NARROW_BAND_PX,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """扫描线估算 + 12px 窄带真实欧氏距离，返回有符号距离与 smoothstep 混合权重。

    左侧为负、右侧为正；仅对 |估算距离| < ``band_px`` 的像素分块精算到局部
    曲线采样点的最小欧氏距离。混合权重在 ±``feather`` 内由 smoothstep 给出。
    """
    width, height = size
    order = np.argsort(points[:, 1])
    ys = points[order, 1] + np.arange(points.shape[0], dtype=np.float32) * np.float32(1e-4)
    xs = points[order, 0]
    row_centers = np.arange(height, dtype=np.float32) + np.float32(0.5)
    curve_x = np.interp(row_centers, ys, xs).astype(np.float32)
    slope = np.gradient(curve_x, row_centers).astype(np.float32)
    denom = np.sqrt(np.float32(1.0) + slope * slope)[:, None]
    col_centers = np.arange(width, dtype=np.float32) + np.float32(0.5)
    approx = (col_centers[None, :] - curve_x[:, None]) / denom
    signed = approx.astype(np.float32, copy=True)

    for start in range(0, height, SDF_CHUNK_ROWS):
        stop = min(height, start + SDF_CHUNK_ROWS)
        for row in range(start, stop):
            cols = np.flatnonzero(np.abs(approx[row]) < np.float32(band_px))
            if cols.size == 0:
                continue
            center_y = row_centers[row]
            local = points[np.abs(points[:, 1] - center_y) <= np.float32(band_px + 4.0)]
            if local.size == 0:
                continue
            dx = col_centers[cols][:, None] - local[None, :, 0]
            dy = np.float32(center_y) - local[None, :, 1]
            nearest = np.sqrt(np.min(dx * dx + dy * dy, axis=1)).astype(np.float32)
            signed[row, cols] = np.copysign(nearest, approx[row, cols])

    blend = _smoothstep((signed + np.float32(feather)) / np.float32(2.0 * feather))
    return signed, blend


def _gaussian_blur_f32(
    field: npt.NDArray[np.float32],
    sigma_x: float,
    sigma_y: float | None = None,
) -> npt.NDArray[np.float32]:
    """频域精确 2D 高斯模糊：rfft2 / irfft2 全程 float32，不经过 uint8。"""
    if field.dtype != np.float32:
        raise TextureError(f"_gaussian_blur_f32 仅接受 float32，实际为 {field.dtype}")
    sigma_y = sigma_x if sigma_y is None else sigma_y
    if sigma_x <= 0.0 and sigma_y <= 0.0:
        return field.copy()
    height, width = field.shape
    fx = np.fft.rfftfreq(width).astype(np.float32)
    fy = np.fft.fftfreq(height).astype(np.float32)
    factor = np.float32(-2.0) * np.float32(np.pi) * np.float32(np.pi)
    exponent = factor * (
        np.float32(sigma_x) ** 2 * fx[None, :] ** 2
        + np.float32(sigma_y) ** 2 * fy[:, None] ** 2
    )
    kernel = np.exp(exponent).astype(np.float32)
    blurred = np.fft.irfft2(np.fft.rfft2(field) * kernel, s=(height, width))
    return blurred.astype(np.float32, copy=False)


def _random_field(
    rng: np.random.Generator,
    size: tuple[int, int],
    factor: int,
    sigma_x: float,
    sigma_y: float | None = None,
) -> npt.NDArray[np.float32]:
    """低分辨率随机场经频域高斯后双三次放大回全分辨率，全程 float32。"""
    width, height = size
    low = rng.standard_normal((max(2, height // factor), max(2, width // factor)), dtype=np.float32)
    sigma_y_value = sigma_x if sigma_y is None else sigma_y
    low = _gaussian_blur_f32(low, sigma_x / factor, sigma_y_value / factor)
    low = _standardize_f32(low)
    up = Image.fromarray(np.ascontiguousarray(low)).resize((width, height), resample=BICUBIC)
    return _standardize_f32(np.asarray(up, dtype=np.float32))


def _normalize_kernel(values: tuple[float, ...] | npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    kernel = np.asarray(values, dtype=np.float32)
    return (kernel / np.float32(kernel.sum(dtype=np.float32))).astype(np.float32)


def _separable_convolve_f32(
    field: npt.NDArray[np.float32],
    kernel_x: npt.NDArray[np.float32],
    kernel_y: npt.NDArray[np.float32],
) -> npt.NDArray[np.float32]:
    """float32 可分离邻域卷积：先横后纵，逐偏移累加，不引入 dtype 提升。"""
    height, width = field.shape
    pad_x = len(kernel_x) // 2
    pad_y = len(kernel_y) // 2
    padded = np.pad(field, ((0, 0), (pad_x, pad_x)), mode="edge")
    horizontal = np.zeros_like(field, dtype=np.float32)
    for offset, weight in enumerate(kernel_x):
        horizontal += np.float32(weight) * padded[:, offset : offset + width]
    padded_h = np.pad(horizontal, ((pad_y, pad_y), (0, 0)), mode="edge")
    result = np.zeros_like(field, dtype=np.float32)
    for offset, weight in enumerate(kernel_y):
        result += np.float32(weight) * padded_h[offset : offset + height, :]
    return result.astype(np.float32, copy=False)


def _fiber_field(
    rng: np.random.Generator,
    size: tuple[int, int],
    horizontal: bool,
    *,
    density: float = 0.0008,
    length: int = 11,
) -> npt.NDArray[np.float32]:
    """随机散点经水平 / 垂直邻域卷积得到棉浆或棉麻纤维。"""
    width, height = size
    impulses = np.zeros((height, width), dtype=np.float32)
    count = max(1, int(height * width * density))
    ys = rng.integers(0, height, size=count)
    xs = rng.integers(0, width, size=count)
    impulses[ys, xs] = rng.choice(
        np.asarray([-1.0, 1.0], dtype=np.float32), size=count
    ).astype(np.float32)
    half = max(1, (length - 1) // 2)
    ramp = np.linspace(np.float32(0.12), np.float32(1.0), half + 1, dtype=np.float32)
    long_kernel = _normalize_kernel(np.concatenate((ramp[:-1], ramp[::-1])).astype(np.float32))
    short_kernel = _normalize_kernel((0.14, 0.72, 0.14))
    kernel_x, kernel_y = (long_kernel, short_kernel) if horizontal else (short_kernel, long_kernel)
    return _standardize_f32(_separable_convolve_f32(impulses, kernel_x, kernel_y))


def _texture_strengths(rng: np.random.Generator) -> dict[str, float]:
    """按 seed 微调各成分强度；倍频、降采样与 sigma 口径保持固定。"""
    return {
        "paper_fine": float(rng.uniform(0.88, 1.12)),
        "paper_dents": float(rng.uniform(0.86, 1.14)),
        "paper_macro": float(rng.uniform(0.82, 1.18)),
        "cotton": float(rng.uniform(0.84, 1.16)),
        "hemp": float(rng.uniform(0.78, 1.22)),
        "backrun_threshold": float(rng.uniform(0.52, 0.60)),
        "granulation": float(rng.uniform(0.88, 1.12)),
        "fleck_density": float(rng.uniform(0.000025, 0.000055)),
        "ambient_gain": float(rng.uniform(0.85, 1.15)),
    }


def _paper_tooth_texture(
    rng: np.random.Generator,
    size: tuple[int, int],
    strengths: dict[str, float],
) -> npt.NDArray[np.float32]:
    """冷压纸齿纹：细颗粒 + 棉浆凹坑 + 宽幅纸波 + 棉麻微纤维。"""
    width, height = size
    fine = rng.standard_normal((height, width), dtype=np.float32)
    fine = _standardize_f32(_gaussian_blur_f32(fine, 0.65))
    dents = _random_field(rng, size, 4, 2.6)
    macro = _random_field(rng, size, 22, 34.0)
    cotton = _fiber_field(rng, size, True, density=0.00095, length=11)
    hemp = _fiber_field(rng, size, False, density=0.00035, length=15)
    fibers = _standardize_f32(
        np.asarray(
            np.float32(0.62 * strengths["cotton"]) * cotton
            + np.float32(0.38 * strengths["hemp"]) * hemp,
            dtype=np.float32,
        )
    )
    return _standardize_f32(
        np.asarray(
            np.float32(0.52 * strengths["paper_fine"]) * fine
            + np.float32(0.30 * strengths["paper_dents"]) * dents
            + np.float32(0.20 * strengths["paper_macro"]) * macro
            + np.float32(0.26) * fibers,
            dtype=np.float32,
        )
    )


def _mineral_flecks(
    rng: np.random.Generator,
    size: tuple[int, int],
    strengths: dict[str, float],
) -> npt.NDArray[np.float32]:
    """稀疏微小矿物斑点：散点经 0.75px 频域高斯柔化后限幅。"""
    width, height = size
    flecks = np.zeros((height, width), dtype=np.float32)
    count = max(1, int(height * width * strengths["fleck_density"]))
    flecks[rng.integers(0, height, size=count), rng.integers(0, width, size=count)] = (
        rng.random(count, dtype=np.float32)
    )
    return np.clip(
        _gaussian_blur_f32(flecks, 0.75) * np.float32(3.2),
        np.float32(0.0),
        np.float32(1.0),
    )


def _backrun_edges(
    source_field: npt.NDArray[np.float32],
    strengths: dict[str, float],
) -> npt.NDArray[np.float32]:
    """对冷压纸纹源场求梯度模长，归一化后截取陡峭过渡作回流水痕。"""
    gx, gy = np.gradient(source_field)
    magnitude = np.sqrt(gx * gx + gy * gy).astype(np.float32)
    peak = np.float32(np.percentile(magnitude, 93))
    threshold = np.float32(strengths["backrun_threshold"])
    return _smoothstep(
        (magnitude / max(float(peak), 1e-6) - threshold) / np.float32(0.28)
    )


def _granulation_texture(
    paper_tooth: npt.NDArray[np.float32],
    strengths: dict[str, float],
) -> npt.NDArray[np.float32]:
    """颜料沉入纸面凹谷：凹谷负值区归一化后作为颗粒沉积。"""
    valley = np.clip(-paper_tooth, np.float32(0.0), np.float32(2.0))
    normalized = valley / max(float(valley.max(initial=0.0)), 1e-6)
    return (normalized * np.float32(strengths["granulation"])).astype(np.float32)


def _warm_ambient_wash(
    rng: np.random.Generator,
    size: tuple[int, int],
    strengths: dict[str, float],
) -> npt.NDArray[np.float32]:
    """浅色区暖色环境底洗：低频场带轻微正偏置，供暖色通道权重调制。"""
    field = _random_field(rng, size, 30, 60.0)
    return np.clip(
        np.float32(strengths["ambient_gain"])
        * (field * np.float32(0.85) + np.float32(0.15)),
        np.float32(-1.0),
        np.float32(1.0),
    )


def generate_watercolor_textures(
    size: tuple[int, int],
    rng: np.random.Generator,
    amplitude_scale: float = 1.0,
) -> dict[str, npt.NDArray[np.float32]]:
    """合成冷压纸肌理、矿物斑点、回流水痕、颗粒沉降与浅色区暖色底洗。

    所有噪声上采样、模糊与梯度计算都在 float32 上完成；返回各层调制量，
    由 ``composite_layers`` 以乘法亮度方式落色，绝不直接相加灰白噪点。
    """
    strengths = _texture_strengths(rng)
    paper_tooth = _paper_tooth_texture(rng, size, strengths)
    flecks = _mineral_flecks(rng, size, strengths)
    backrun = _backrun_edges(paper_tooth, strengths)
    granulation = _granulation_texture(paper_tooth, strengths)

    ambient = _warm_ambient_wash(rng, size, strengths)
    scale = np.float32(amplitude_scale)
    return {
        "paper_tooth": paper_tooth.astype(np.float32, copy=False),
        "backrun": (backrun * scale).astype(np.float32, copy=False),
        "granulation": (granulation * scale).astype(np.float32, copy=False),
        "ambient_wash": (ambient * scale).astype(np.float32, copy=False),
        "flecks": (flecks * scale).astype(np.float32, copy=False),
    }


def composite_layers(
    palette: Palette,
    blend: npt.NDArray[np.float32],
    layers: dict[str, npt.NDArray[np.float32]],
) -> npt.NDArray[np.uint8]:
    """按 smoothstep 权重混合双色底，并用乘法亮度调制叠加全部纹理层。"""
    paper = layers["paper_tooth"]
    dark = np.broadcast_to(
        palette.dark_rgb.reshape(1, 1, 3),
        (paper.shape[0], paper.shape[1], 3),
    ).astype(np.float32)
    dark_mod = np.float32(1.0) + (
        np.float32(0.018) * paper
        - np.float32(0.085) * layers["granulation"]
        - np.float32(0.055) * layers["backrun"]
    )
    dark = dark * np.clip(dark_mod, np.float32(0.65), np.float32(1.20))[..., None]

    warm_weights = np.asarray((1.0, 0.62, 0.28), dtype=np.float32).reshape(1, 1, 3)
    light_delta = (
        np.float32(0.016) * paper[..., None]
        + np.float32(0.012) * layers["ambient_wash"][..., None] * warm_weights
        - np.float32(0.05) * layers["flecks"][..., None]
    )
    light = palette.light_rgb.reshape(1, 1, 3) * np.clip(
        np.float32(1.0) + light_delta, np.float32(0.88), np.float32(1.10)
    )

    color = dark * (np.float32(1.0) - blend[..., None]) + light * blend[..., None]
    return np.clip(color, np.float32(0.0), np.float32(255.0)).astype(np.uint8)


def compose_texture(
    size: tuple[int, int],
    palette: Palette,
    params: CoastlineParams,
    rng: np.random.Generator,
    amplitude_scale: float,
    feather: float,
) -> tuple[Image.Image, dict[str, Any]]:
    """生成无字背景图与几何回执；返回 RGB 图与可写入回执的参数字典。"""
    width, height = size
    points = centripetal_catmull_rom_bezier_chain(params, size)
    signed, blend = compute_signed_distance(points, size, feather=feather)
    layers = generate_watercolor_textures(size, rng, amplitude_scale)
    rgb = composite_layers(palette, blend, layers)
    image = Image.fromarray(rgb, "RGB")

    text_band = points[(points[:, 1] >= np.float32(0.07 * height)) & (points[:, 1] <= np.float32(0.93 * height))]
    min_x = float(np.min(text_band[:, 0]) / width) if text_band.size else SAFE_DARK_MIN_X
    receipt: dict[str, Any] = {
        "mode": "numpy-pillow-watercolor-coastline",
        "seed_source": "np.random.default_rng(seed)",
        "palette": {
            "dark_rgb": [round(float(channel), 2) for channel in palette.dark_rgb],
            "dark_accent_rgb": [round(float(channel), 2) for channel in palette.dark_accent_rgb],
            "light_rgb": [round(float(channel), 2) for channel in palette.light_rgb],
        },
        "coastline": {
            "direction": params.direction,
            "horizontal_span": round(params.horizontal_span, 4),
            "boundary_angle_deg": round(params.angle_deg, 2),
            "tilt_source": "seed-random-angle",
            "anchors": [[round(x, 4), round(y, 4)] for x, y in params.anchors],
            "samples_per_segment": CURVE_SAMPLES_PER_SEGMENT,
            "curve_samples": int(points.shape[0]),
            "parameterization": "centripetal-catmull-rom-alpha-0.5",
        },
        "sdf": {
            "narrow_band_px": NARROW_BAND_PX,
            "feather_px": feather,
            "total_edge_px": round(2.0 * feather, 3),
            "blend": "smoothstep",
            "sign": "left-negative-right-positive",
        },
        "dark_region_ratio": round(min(0.44, max(0.40, min_x - 0.02)), 4),
    }
    return image, receipt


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
    """解析纹理选项：auto / random 按 seed 抽取，显式列表按 id / 组名去重。"""
    text = str(requested or "auto").strip().lower()
    total_styles = len(TEXTURE_STYLE_ORDER)
    if count is not None and not 1 <= int(count) <= total_styles:
        raise TextureError(f"--texture-count 必须在 1..{total_styles} 之间：{count}")
    if text in ("none", "off", "无"):
        return {
            "mode": "none", "requested": requested, "count": 0, "ids": [],
            "styles": [], "groups": [], "amplitude_scale": 1.0,
        }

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
        tokens = [
            token.strip().lower()
            for token in text.replace("，", ",").replace("、", ",").split(",")
            if token.strip()
        ]
        picked = []
        for token in tokens:
            if token in TEXTURE_GROUPS:
                for style_id in TEXTURE_GROUPS[token]["styles"]:
                    if style_id not in picked:
                        picked.append(style_id)
                continue
            if token not in TEXTURE_STYLES:
                raise TextureError(
                    f"未知纹理风格：{token}（可选 {', '.join(TEXTURE_STYLE_ORDER)}，"
                    f"或组名 {', '.join(TEXTURE_GROUP_ORDER)}）"
                )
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
        styles.append(
            {
                "id": style_id,
                "label": spec["label"],
                "form": spec["form"],
                "group": spec["group"],
                "group_label": TEXTURE_GROUPS[spec["group"]]["label"],
                "stage": spec["stage"],
            }
        )
    return {
        "mode": mode,
        "requested": requested,
        "count": len(picked),
        "ids": picked,
        "styles": styles,
        "groups": sorted({TEXTURE_STYLES[item]["group"] for item in picked}, key=TEXTURE_GROUP_ORDER.index),
        "amplitude_scale": round(1.0 / (1.0 + 0.35 * max(0, len(picked) - 1)), 3),
    }


def resolve_transition(params: CoastlineParams, size: tuple[int, int], feather: float) -> dict[str, Any]:
    """融合带口径：SDF smoothstep 的极窄边界，而非宽幅模糊带。"""
    width, _ = size
    mean_x = 0.5 * (params.anchors[0][0] + params.anchors[-1][0])
    return {
        "mode": "sdf-smoothstep",
        "style": "coastline",
        "feather_px": feather,
        "total_width_px": round(2.0 * feather, 3),
        "total_width_ratio": round(2.0 * feather / max(1, width), 6),
        "narrow_band_px": NARROW_BAND_PX,
        "start_ratio": round(mean_x - feather / max(1, width), 5),
        "end_ratio": round(mean_x + feather / max(1, width), 5),
        "blend": "smoothstep",
        "edge_blur_radius_px": 0,
        "channels": ["color", "density"],
    }


def resolve_feather(requested: tuple[str, float] | None, width: int) -> float:
    """兼容旧 --transition-width：显式值只微调刀锋边界，默认严格 ±0.75px。"""
    if not requested:
        return FEATHER_PX
    mode, value = requested
    if mode == "auto":
        return FEATHER_PX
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
    """背景自检：动态范围、色阶、左右反差、分区饱和与边缘能量。"""
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    luminance = (rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722) / np.float32(255.0)
    height, width = luminance.shape
    dynamic_range = float(np.percentile(luminance, 95) - np.percentile(luminance, 5)) * 255.0
    quantized = (rgb / np.float32(4.0)).astype(np.uint8)
    unique_colors = int(np.unique(quantized.reshape(-1, 3), axis=0).shape[0])
    maximum = np.max(rgb, axis=2)
    minimum = np.min(rgb, axis=2)
    pixel_saturation = np.where(maximum > 0, (maximum - minimum) / np.maximum(maximum, np.float32(1.0)), 0)
    dark_saturation = float(np.median(pixel_saturation[:, : max(1, int(width * 0.28))]))
    light_saturation = float(np.median(pixel_saturation[:, int(width * 0.90) :]))
    left_median = float(np.median(luminance[:, : max(1, int(width * 0.34))]))
    right_median = float(np.median(luminance[:, int(width * 0.66) :]))
    left_right_gap = right_median - left_median
    edge_energy = float(np.abs(np.diff(luminance, axis=1)).mean())
    dark_luma = luminance[:, : max(1, int(width * 0.28))]
    light_luma = luminance[:, int(width * 0.90) :]
    dark_spike = float(np.percentile(dark_luma, 99.5) - np.median(dark_luma))
    light_dip = float(np.median(light_luma) - np.percentile(light_luma, 0.5))
    block = max(16, int(round(height / 28)))
    crop_h = (height // block) * block
    crop_w = (width // block) * block
    blocks = luminance[:crop_h, :crop_w].reshape(crop_h // block, block, crop_w // block, block)
    flat_fraction = float(np.mean(blocks.std(axis=(1, 3)) < 0.0015))

    checks = {
        "dynamic_range": dynamic_range >= 40.0,
        "unique_colors": unique_colors >= 140,
        "left_right_contrast": left_right_gap >= 0.30,
        "dark_saturation": dark_saturation >= 0.55,
        "light_paper_low_saturation": light_saturation <= 0.12,
        "edge_energy": edge_energy >= 0.0005,
        "clean_dark": dark_spike <= 0.32,
        "clean_light": light_dip <= 0.22,
        "no_flat_blocks": flat_fraction <= 0.35,
    }
    return {
        "pass": all(checks.values()),
        "checks": checks,
        "dynamic_range": round(dynamic_range, 2),
        "unique_colors": unique_colors,
        "dark_saturation": round(dark_saturation, 4),
        "light_saturation": round(light_saturation, 4),
        "left_median": round(left_median, 4),
        "right_median": round(right_median, 4),
        "left_right_gap": round(left_right_gap, 4),
        "edge_energy": round(edge_energy, 5),
        "dark_spike": round(dark_spike, 4),
        "light_dip": round(light_dip, 4),
        "flat_fraction": round(flat_fraction, 4),
    }


def generate_background(
    width: int,
    height: int,
    seed: int,
    *,
    texture: str = "auto",
    texture_count: int | None = None,
    transition_width: tuple[str, float] | None = None,
) -> Background:
    """按宽度、高度与 seed 生成双色反差水彩海岸线背景数据（纯内存，不落盘）。

    返回 ``Background``：``rgb`` 为 (height, width, 3) 的 uint8 像素数组，
    ``image`` 为同一像素的 RGB 图，``profile`` 含海岸线 / SDF 融合带 / 深区比例 /
    配色 / 纹理选择，``quality`` 为像素级质检指标。

    宽度与高度以宽度为准收敛为严格 16:9（``width`` 640..4000），返回值里的
    ``width`` / ``height`` 是收敛后的真实尺寸。可选关键字参数只微调背景观感：
    ``texture`` / ``texture_count`` 选择材质纹理，``transition_width`` 微调 SDF
    羽化半宽；三者都不改变「左深右浅 + 高饱和」的硬约束。

    相同 (width, height, seed, 纹理选择) 必得逐像素一致的背景数据；质检不通过时
    抛 ``TextureError``，不返回任何半成品。
    """
    seed_value = int(seed)
    if not 0 <= seed_value <= MAX_SEED:
        raise TextureError(f"seed 必须在 0..{MAX_SEED} 之间：{seed_value}")
    width_value, height_value = normalize_size(int(width), int(height))
    pack = resolve_texture_pack(seed_value, texture, texture_count)
    feather = resolve_feather(transition_width, width_value)

    rng = np.random.default_rng(seed_value)
    palette = sample_palette(rng)
    params = sample_coastline_params(rng)
    image, receipt = compose_texture(
        (width_value, height_value), palette, params, rng, pack["amplitude_scale"], feather
    )
    pair_contrast = _pair_contrast(
        (float(palette.dark_rgb[0]) / 255.0, float(palette.dark_rgb[1]) / 255.0, float(palette.dark_rgb[2]) / 255.0),
        (float(palette.light_rgb[0]) / 255.0, float(palette.light_rgb[1]) / 255.0, float(palette.light_rgb[2]) / 255.0),
    )
    profile: dict[str, Any] = {
        "seed": seed_value,
        "text_side": "left",
        "dark_region_ratio": receipt["dark_region_ratio"],
        "boundary_tilt": params.direction * params.horizontal_span,
        "boundary_angle_deg": round(params.angle_deg, 2),
        "pair_contrast": round(pair_contrast, 2),
        "palette": receipt["palette"],
        "coastline": receipt["coastline"],
        "sdf": receipt["sdf"],
        "texture": pack,
        "transition": resolve_transition(params, (width_value, height_value), feather),
        "random_source": "np.random.default_rng(seed)",
    }
    metrics = quality_metrics(image, profile)
    if not metrics["pass"]:
        failed = [name for name, ok in metrics["checks"].items() if not ok]
        raise TextureError(f"背景像素级质检未通过：{', '.join(failed)}；请换 seed 或画布尺寸后重画")

    return Background(
        width=width_value,
        height=height_value,
        seed=seed_value,
        rgb=np.asarray(image, dtype=np.uint8),
        image=image,
        profile=profile,
        quality=metrics,
    )
