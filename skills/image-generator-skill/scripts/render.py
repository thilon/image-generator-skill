#!/usr/bin/env python3
"""流体矿石纹理成品图合成（image_generator 技能的唯一入口与唯一交付物）。

背景不再经过任何中间 PNG 文件：本模块先调用同目录 ``texture.generate_background``
按画布宽高、内容驱动 seed 与主题在内存中取到流体矿石背景数据，再在其上按严格左对齐
层级渲染眉标、衬线主标题、精简副标题、分割线与落款；文字走 ``draw_tracked_text``
逐字符字距追踪，并以 3*scale 半径暗色高斯柔影 Alpha 合成；各层文字优先暖米白
#F7F3E8（非纯白），逐行反差不足时才回退到按底色绑定的高饱和字色（浅底深字、深底浅字），
最后做文件级与像素级质检。
画布恒为 16:9，所有字号与画布高度绑定（主标题 8.5%–11%、副标题为其 34%–42%、
眉标与落款为其 22%–28%），并按标题长度自适应；副标题优先单行（默认字号量整句宽度，
放不下先微调字号压进单行，仅确实过长才折行，折行时第二行不足 4 字则提前 2 字断句）；
折行、行数与总高一律用 textbbox 实测像素边界校验，越界先紧行距、再降字号，
保证上下留白充足、不贴边、不压底部线条。背景只在内存中流转，交付的只有这张成品图。
成图任何区域都不出现应用名称标识：应用名及其变体、缩写、衍生写法一律不落墨，
也不以水印、签名、边角装饰或 logo 的形式嵌入，排版前对全部文案硬性拦截。

只依赖随包 CPython 的 Pillow + numpy，不调用系统命令、不联网、不安装依赖。
"""

from __future__ import annotations

import argparse
import colorsys
import hashlib
import io
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

try:
    import numpy as np
    from PIL import Image, ImageDraw, ImageFilter, ImageFont, PngImagePlugin
except Exception as exc:  # pragma: no cover - 运行环境缺依赖时给出可读错误
    print(
        f"RENDER_ERROR: 无法导入 Pillow / numpy（{exc}）；当前解释器：{sys.executable}。"
        "请按执行模板使用随应用提供的内置 Python 绝对路径，不要改用系统 python3 或自行安装依赖。",
        file=sys.stderr,
    )
    raise SystemExit(1)

# 同目录的 texture.py 是背景数据模块：按脚本所在目录导入，保证任意工作目录下都能调用。
sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from texture import (
        DEFAULT_SIZE,
        MAX_SEED,
        Background,
        TextureError,
        derive_seed,
        generate_background,
        normalize_size,
    )
except Exception as exc:  # pragma: no cover - 技能目录不完整时给出可读错误
    print(
        f"RENDER_ERROR: 无法导入同目录 texture.py（{exc}）；请确认技能 scripts/ 目录完整。",
        file=sys.stderr,
    )
    raise SystemExit(1)


TEXTURE_KEY = "afu_texture_recipe"
RENDER_KEY = "afu_texture_render"
# 所有文字层优先暖米白（非纯白 #FFFFFF）：深底上近白字冲击力强且不刺眼；
# 逐行反差不足时回退到按底色绑定的高饱和字色，保证浅底/亮斑上仍可读。
SOFT_WHITE_TEXT = (247, 243, 232)  # #F7F3E8
TITLE_CONTRAST = 4.5
# 画布恒为 16:9：底图与成品图共用同一画布，比值超出容差直接报错。
ASPECT_W, ASPECT_H = 16, 9
ASPECT_VALUE = ASPECT_W / ASPECT_H
ASPECT_TOLERANCE = 0.002
# 字号全部与画布高度绑定：主标题占高 8.5%–11%，副标题约为主标题的 34%–42%，
# 眉标 / 落款约为主标题的 22%–28%（900px 高时约 78–98 / 28–36 / 20–24px）。
# 基准取 10.9%，长标题再按 0.78–0.88 收敛，正好落到 8.5% 出头。
HEIGHT_TITLE_MIN = 0.085
HEIGHT_TITLE_MAX = 0.110
HEIGHT_TITLE_BASE = 0.109
SIZE_SUB_RATIO = 0.36
SIZE_AUX_RATIO = 0.23
# 副标题优先单行：默认字号量整句宽度，放不下先微调字号压进单行（下限 34%），
# 只有降到下限仍超长才折行；折行后第二行少于 4 字时把断句点提前 2 字，避免两三个字的孤行。
SIZE_SUB_MIN_RATIO = 0.34
SUBTITLE_ORPHAN_MIN = 4
SUBTITLE_ORPHAN_SHIFT = 2
# 行距候选：先按宽松行距排，放不下再逐档收紧，最后才降字号。
TITLE_LEADINGS = (1.24, 1.17, 1.10, 1.04)
FONT_REGULAR = (
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/System/Library/Fonts/Supplemental/Songti.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/simhei.ttf",
)
FONT_SERIF = (
    "/System/Library/Fonts/Supplemental/Songti.ttc",
    "/System/Library/Fonts/Supplemental/STSong.ttf",
    "/System/Library/Fonts/Songti.ttc",
    str(Path.home() / "Library" / "Fonts" / "SourceHanSerifSC-Regular.otf"),
    "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
    "/usr/share/fonts/truetype/arphic/uming.ttc",
    "C:/Windows/Fonts/simsun.ttc",
    "C:/Windows/Fonts/STSONG.TTF",
    "C:/Windows/Fonts/simfang.ttf",
)


class RenderError(RuntimeError):
    """可读的渲染失败：统一转成 RENDER_ERROR 与退出码 1。"""


# 应用名称零出现：成图任何区域（含角落、水印、签名、边角装饰、落款）都不得出现应用名
# 及其大小写变体、缩写或衍生写法；会落墨的文案在排版前统一硬性拦截。
BRAND_PATTERN = re.compile(
    r"阿\s*扶|(?<![a-z0-9])afu(?:[-_ ]?(?:work|desktop|office))?(?![a-z0-9])",
    re.IGNORECASE,
)
BRAND_TEXT_FIELDS = ("eyebrow", "title", "subtitle", "footer")


def ensure_brand_free(fields: dict[str, str]) -> None:
    """硬性拦截应用名称标识：会落墨的文案都不得含应用名、变体、缩写或衍生形式。"""
    for name in BRAND_TEXT_FIELDS:
        text = (fields.get(name) or "").strip()
        if not text:
            continue
        hit = BRAND_PATTERN.search(text)
        if hit:
            raise RenderError(
                f"文案 {name} 含应用名称标识「{hit.group(0)}」；成品图禁止出现应用名、变体、"
                "缩写或衍生形式，也不得用水印 / 签名 / 边角装饰呈现，请改写文案后重新生成"
            )


# 内容倾向 → 配方：仅用于文案分析、回执与字色候选；背景颜色由 seed 独立采样。
RECIPES: dict[str, dict[str, Any]] = {
    "obsidian_gold": {
        "label": "曜石流金",
        "domain": "架构 / 系统 / 路由 / 底层工程",
        "keywords": (
            "架构", "系统", "路由", "底层", "内核", "工程", "进程", "线程", "协议", "调度",
            "索引", "缓存", "编译", "运行时", "微服务", "网关", "中间件", "存储", "分布式",
            "architecture", "system", "routing", "kernel", "infrastructure", "runtime", "backend",
        ),
        "ink_light": "#FFD24A",
        "ink_dark": "#6B4A0A",
        "accent": "#D4AE52",
        "accent_soft": "#8E7434",
        "allow_light": False,
    },
    "cinnabar_charcoal": {
        "label": "炭黑朱砂",
        "domain": "突破 / 颠覆 / 锐评 / 关键选择",
        "keywords": (
            "突破", "颠覆", "锐评", "关键", "选择", "决断", "反转", "破局", "重构", "决裂",
            "挑战", "危机", "赌注", "重塑", "逆袭", "取舍", "临界", "批判", "改写",
            "breakthrough", "disrupt", "critique", "pivot", "decision", "turning point",
        ),
        "ink_light": "#FF7A5C",
        "ink_dark": "#7A1B12",
        "accent": "#C84234",
        "accent_soft": "#8A2B23",
        "allow_light": False,
    },
    "abyssal_teal_ochre": {
        "label": "深海青赭",
        "domain": "研究 / 洞察 / 数据 / 深度拆解",
        "keywords": (
            "研究", "洞察", "数据", "拆解", "报告", "论文", "调研", "样本", "指标", "统计",
            "证据", "趋势", "模型", "分析", "观察", "实证", "结论", "实验", "图谱", "可视化",
            "research", "insight", "data", "analysis", "evidence", "study", "metrics",
        ),
        "ink_light": "#FFC24A",
        "ink_dark": "#0F4E56",
        "accent": "#C9A15C",
        "accent_soft": "#8A7040",
        "allow_light": False,
    },
    "sumi_alabaster": {
        "label": "水墨留白",
        "domain": "思考 / 叙事 / 哲学 / 留白表达",
        "keywords": (
            "思考", "叙事", "哲学", "留白", "感悟", "随笔", "意义", "时间", "记忆", "孤独",
            "安静", "克制", "慢", "本质", "存在", "自省", "诗", "散文", "隐喻", "秩序之外",
            "thinking", "narrative", "philosophy", "essay", "minimal", "reflection",
        ),
        "ink_light": "#FFB25C",
        "ink_dark": "#46280E",
        "accent": "#4C4A45",
        "accent_soft": "#8A8579",
        "allow_light": True,
    },
    "pine_warm_sand": {
        "label": "松针暖砂",
        "domain": "产品 / 工作流 / 实践 / 落地指南",
        "keywords": (
            "产品", "工作流", "实践", "落地", "指南", "教程", "步骤", "清单", "协作", "交付",
            "上线", "运营", "工具", "方案", "迭代", "复盘", "手册", "流程", "效率", "规范化",
            "product", "workflow", "practice", "guide", "playbook", "onboarding", "delivery",
        ),
        "ink_light": "#FFC85C",
        "ink_dark": "#1F5A18",
        "accent": "#C79A5E",
        "accent_soft": "#8B724B",
        "allow_light": True,
    },
}
RECIPE_ORDER = tuple(RECIPES)
# 文案配方 → 矿石主题：标题 / 论点决定色带走势，seed 再调制流向与纹理参数。
RECIPE_THEME = {
    "obsidian_gold": "obsidian_gold",
    "cinnabar_charcoal": "crimson_rosegold",
    "abyssal_teal_ochre": "sapphire_silver",
    "sumi_alabaster": "amethyst_pearl",
    "pine_warm_sand": "emerald_jade",
}
# 字距追踪（占字号比例）与柔影系数：半径 = 3 * (字号 / SHADOW_UNIT)，即 spec 的 3*scale。
TRACKING_RATIO = 0.04
SHADOW_UNIT = 32.0
SHADOW_ALPHA = 0.62

TENSION_WORDS = (
    "颠覆", "突破", "锐评", "关键", "决断", "反转", "破局", "危机", "赌注", "撕裂",
    "临界", "重构", "挑战", "必须", "失败", "胜负", "冲突", "临界点", "转折点",
)
DARK_WORDS = (
    "暗", "夜", "黑", "深沉", "深海", "曜石", "炭黑", "午夜", "阴", "冷", "墨", "铁",
    "dark", "night", "obsidian", "charcoal", "shadow",
)
LIGHT_WORDS = (
    "亮", "光", "白", "晨", "暖砂", "留白", "生宣", "奶油", "象牙", "晴", "通透", "浅",
    "light", "white", "sand", "ivory", "alabaster",
)


def _count_terms(text: str, terms: tuple[str, ...]) -> float:
    lowered = text.lower()
    return float(sum(lowered.count(term.lower()) for term in terms))


def _saturated(value: str, *, min_saturation: float = 0.72) -> str:
    """保持色相抬到高饱和：字色永远不灰。"""
    red, green, blue = (channel / 255.0 for channel in _rgb(value))
    hue, saturation, current = colorsys.rgb_to_hsv(red, green, blue)
    red, green, blue = colorsys.hsv_to_rgb(hue, max(saturation, min_saturation), current)
    return "#" + "".join(f"{int(round(channel * 255)):02X}" for channel in (red, green, blue))


def analyze_text(
    *,
    title: str,
    arguments: list[str],
    summary: list[str],
    seed: int,
    recipe: str = "auto",
    tone: str = "auto",
) -> dict[str, Any]:
    """从文案提取领域 / 明暗 / 张力信号并选出配方；seed 只做确定性裁决。"""
    weighted = (
        (title or "", 3.0),
        *((item or "", 2.0) for item in arguments),
        *((item or "", 1.0) for item in summary),
    )
    source = "\n".join(text for text, _ in weighted if text.strip())
    scores: dict[str, float] = {}
    for name, spec in RECIPES.items():
        score = sum(weight * _count_terms(text, spec["keywords"]) for text, weight in weighted)
        scores[name] = round(score, 3)

    picked = recipe if recipe in RECIPES else ""
    if not picked:
        best = max(scores.values())
        if best <= 0:
            picked = RECIPE_ORDER[int(seed) % len(RECIPE_ORDER)]
        else:
            tied = sorted(name for name, value in scores.items() if value >= best - 0.75)
            picked = tied[int(seed) % len(tied)]
    spec = RECIPES[picked]

    dark_score = _count_terms(source, DARK_WORDS)
    light_score = _count_terms(source, LIGHT_WORDS)
    if tone == "auto":
        inferred = "light" if light_score > dark_score else "dark"
        chosen = inferred if spec["allow_light"] or inferred == "dark" else "dark"
    else:
        chosen = tone
        if chosen == "light" and not spec["allow_light"]:
            raise RenderError(f"配方「{spec['label']}」不支持浅底；请改用 dark 或选择水墨留白 / 松针暖砂")
    if chosen not in ("dark", "light"):
        raise RenderError(f"非法明暗基调：{tone}")

    tension = _count_terms(source, TENSION_WORDS)
    emotion = "high" if tension >= 2 else ("medium" if tension >= 1 else "low")
    return {
        "recipe": picked,
        "label": spec["label"],
        "domain": spec["domain"],
        "tone": chosen,
        "scores": scores,
        "signals": {
            "emotion": emotion,
            "tension_hits": int(tension),
            "domain_hits": int(scores[picked]),
            "dark_words": int(dark_score),
            "light_words": int(light_score),
        },
    }


def _is_blank_text(value: object) -> bool:
    if value is None:
        return True
    return str(value).strip().lower() in ("", "null")


def wants_text_free(title: object, arguments: object, summary: object) -> bool:
    """标题、核心论点、摘要全部未提供时产出无字成品图。"""
    return (
        _is_blank_text(title)
        and all(_is_blank_text(item) for item in (arguments or []))  # type: ignore[union-attr]
        and all(_is_blank_text(item) for item in (summary or []))  # type: ignore[union-attr]
    )


def _default_subtitle(decision: dict[str, Any], arguments: list[str], summary: list[str]) -> str:
    source = (arguments or summary or [""])[0]
    text = str(source).strip().replace("\n", " ")
    if len(text) <= 38:
        return text
    return text[:37].rstrip() + "…"


def _text_rect(size: tuple[int, int], profile: dict[str, Any]) -> tuple[int, int, int, int]:
    """文字区恒在深区中部：由固定比例深区按边距内缩得到。"""
    width, height = size
    ratio = float(profile.get("dark_region_ratio") or 0.42)
    pad_left = max(28, int(width * 0.05))
    pad_right = max(20, int(width * 0.035))
    pad_y = max(28, int(height * 0.07))
    if profile.get("text_side") == "right":
        return (int(width * (1 - ratio)) + pad_left, pad_y, width - pad_right, height - pad_y)
    return (pad_left, pad_y, int(width * ratio) - pad_right, height - pad_y)


def _region_luminance(image: Image.Image, rect: tuple[int, int, int, int]) -> float:
    crop = np.asarray(image.convert("RGB").crop(rect), dtype=np.float32)
    luminance = (crop[..., 0] * 0.2126 + crop[..., 1] * 0.7152 + crop[..., 2] * 0.0722) / np.float32(255.0)
    return float(np.median(luminance))


# 实测像素边界用的探针：textbbox 给出真实墨迹外接框，比字号推算更贴近成品。
PROBE = ImageDraw.Draw(Image.new("RGB", (8, 8)))


def text_bbox(text: str, font: ImageFont.FreeTypeFont, origin: tuple[int, int] = (0, 0)) -> tuple[int, int, int, int]:
    """用 textbbox 取一行文字的真实像素外接框（含逐字符 tracking 的累计宽度）。"""
    # Pillow 的 textbbox 声明返回 float 四元组，这里统一取整成像素坐标。
    left, top, right, bottom = PROBE.textbbox(origin, text, font=font)
    step = int(round(float(getattr(font, "size", 0) or 0) * TRACKING_RATIO))
    right += step * max(0, len(text) - 1)
    return int(round(left)), int(round(top)), int(round(right)), int(round(bottom))


def text_ink_width(text: str, font: ImageFont.FreeTypeFont) -> int:
    box = text_bbox(text, font)
    return max(0, box[2] - box[0])


def draw_tracked_text(
    canvas: Image.Image,
    text: str,
    font: ImageFont.FreeTypeFont,
    xy: tuple[int, int],
    fill: tuple[int, int, int],
    *,
    size: int,
    tracking: int | None = None,
) -> None:
    """逐字符累加字宽与追踪间距绘制一行，再做暗色高斯柔影 Alpha 合成。

    先按字符把墨迹写进单通道 mask（中英文混排都按同一 tracking 累加），再以
    ``3*scale`` 半径（scale = 字号 / SHADOW_UNIT）生成高斯模糊的暗色底层阴影，
    与近白字分别 ``alpha_composite`` 到画布上，保证深底上的文字对比度。
    """
    mask = Image.new("L", canvas.size, 0)
    measure = ImageDraw.Draw(mask)
    pen_x = float(xy[0])
    step = int(round(size * TRACKING_RATIO)) if tracking is None else int(tracking)
    for char in str(text or ""):
        measure.text((int(round(pen_x)), int(xy[1])), char, font=font, fill=255)
        pen_x += float(measure.textlength(char, font=font)) + float(step)

    radius = max(2, int(round(3.0 * (float(size) / SHADOW_UNIT))))
    blurred = mask.filter(ImageFilter.GaussianBlur(radius))
    shadow_alpha = blurred.point(lambda value: int(value * SHADOW_ALPHA))
    shadow = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    shadow.putalpha(shadow_alpha)
    canvas.alpha_composite(shadow)

    ink = Image.new("RGBA", canvas.size, (int(fill[0]), int(fill[1]), int(fill[2]), 255))
    ink.putalpha(mask)
    canvas.alpha_composite(ink)


def _rgb(value: str | tuple[int, int, int]) -> tuple[int, int, int]:
    if isinstance(value, (tuple, list)):
        return int(value[0]), int(value[1]), int(value[2])
    text = str(value).strip().lstrip("#")
    if len(text) != 6:
        raise RenderError(f"非法颜色值：{value}")
    # 显式给出三元组，避免生成器表达式被推断为不定长 tuple[int, ...]。
    return int(text[0:2], 16), int(text[2:4], 16), int(text[4:6], 16)


def _hex(value: tuple[int, int, int]) -> str:
    return "#" + "".join(f"{channel:02X}" for channel in value)


def _saturation(color: tuple[int, int, int]) -> float:
    high = max(color)
    low = min(color)
    return 0.0 if high <= 0 else (high - low) / high


def _is_white(color: tuple[int, int, int]) -> bool:
    """近白字（含暖米白 #F7F3E8）：允许不满足高饱和要求，但仍须逐行反差达标。"""
    return min(color) >= 232 and (max(color) - min(color)) <= 18


def _saturate(color: tuple[int, int, int], min_saturation: float = 0.62) -> tuple[int, int, int]:
    """保证字色高饱和：不足时保持色相抬饱和度，不做去色处理。"""
    red, green, blue = (channel / 255.0 for channel in color)
    hue, saturation, value = colorsys.rgb_to_hsv(red, green, blue)
    if saturation >= min_saturation:
        return color
    red, green, blue = colorsys.hsv_to_rgb(hue, min_saturation, value)
    # 显式给出三元组，避免生成器表达式被推断为不定长 tuple[int, ...]。
    return (
        int(round(red * 255)),
        int(round(green * 255)),
        int(round(blue * 255)),
    )


def _relative_luminance(color: tuple[int, int, int]) -> float:
    channels = []
    for channel in color:
        unit = channel / 255.0
        channels.append(unit / 12.92 if unit <= 0.04045 else ((unit + 0.055) / 1.055) ** 2.4)
    return 0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2]


def contrast_ratio(left: tuple[int, int, int], right: tuple[int, int, int]) -> float:
    a, b = _relative_luminance(left), _relative_luminance(right)
    return (max(a, b) + 0.05) / (min(a, b) + 0.05)


def find_font(size: int, serif: bool = False) -> ImageFont.FreeTypeFont:
    candidates: list[str] = []
    env_path = os.environ.get("AFU_FONT_PATH", "").strip()
    if env_path:
        candidates.append(env_path)
    candidates.extend(FONT_SERIF if serif else FONT_REGULAR)
    for path in candidates:
        if not path or not Path(path).is_file():
            continue
        for index in (0, 1, 2):
            try:
                return ImageFont.truetype(path, size=size, index=index)
            except (OSError, ValueError):
                continue
    if serif:
        return find_font(size, False)
    raise RenderError("未找到可用中文字体；请设置 AFU_FONT_PATH 指向本机 CJK 字体后重试")


def balanced_split(
    text: str, font: ImageFont.FreeTypeFont, max_width: int, max_lines: int
) -> list[str] | None:
    """把标题均分成不超过 max_lines 行，避免贪心折行留下单字孤行或多余一行。

    只在贪心折行超出行数时作为兜底；每行仍用 textbbox 实测宽度校验，放不下返回 None。
    """
    chars = [char for char in str(text or "").strip() if not char.isspace()]
    total = len(chars)
    if total == 0:
        return None
    for count in range(max_lines, 0, -1):
        if total < count:
            continue
        base, extra = divmod(total, count)
        lines: list[str] = []
        cursor = 0
        for index in range(count):
            take = base + (1 if index < extra else 0)
            lines.append("".join(chars[cursor:cursor + take]))
            cursor += take
        if all(text_ink_width(line, font) <= max_width for line in lines):
            return lines
    return None


def wrap_lines(
    text: str,
    font: ImageFont.FreeTypeFont,
    max_width: int,
    max_lines: int,
    orphan_shift: int = 1,
) -> list[str] | None:
    """按 textbbox 实测像素宽度折行；超过行数或仍有超宽行时返回 None，调用方据此降字号或紧行距。

    `orphan_shift` 控制单字孤行的挪字幅度：标题默认 1（挪 1 字），副标题传 0 由
    `fit_subtitle` 按自己的规则提前断句，避免两条规则叠加把字挪多。
    """
    lines: list[str] = []
    for paragraph in str(text or "").split("\n"):
        current = ""
        for char in paragraph:
            candidate = current + char
            if current and text_ink_width(candidate, font) > max_width:
                lines.append(current.rstrip())
                current = char
            else:
                current = candidate
        if current.strip():
            lines.append(current.rstrip())
    if not lines:
        lines = [""]
    # 避免 CJK 标题出现单字孤行：从上一行末尾挪一个字下来，两行仍按实测宽度校验。
    if (
        orphan_shift > 0
        and len(lines) > 1
        and len(lines[-1].strip()) == 1
        and len(lines[-2].strip()) > 2
    ):
        moved = lines[-2].rstrip()[-1]
        candidate = lines[-2].rstrip()[:-1]
        lines[-2:] = [candidate, moved + lines[-1].strip()]
    if len(lines) > max_lines:
        balanced = balanced_split(text, font, max_width, max_lines)
        if balanced is not None:
            return balanced
        return None
    if any(text_ink_width(line, font) > max_width for line in lines):
        return None
    return lines


def trim_lines(
    text: str,
    font: ImageFont.FreeTypeFont,
    max_width: int,
    max_lines: int,
) -> list[str]:
    """按实测宽度折行；仍放不下时逐字截断补省略号，绝不返回超宽行。"""
    lines = wrap_lines(text, font, max_width, max_lines)
    if lines is not None:
        return lines
    trimmed = str(text or "").strip()
    while trimmed:
        trimmed = trimmed[:-1].rstrip()
        if not trimmed:
            break
        lines = wrap_lines(trimmed + "…", font, max_width, max_lines)
        if lines is not None:
            return lines
    return []


def shift_line_break(
    lines: list[str],
    font: ImageFont.FreeTypeFont,
    max_width: int,
) -> list[str]:
    """副标题折行后避免两三个字的孤行：第二行不足 4 字时把断句点提前 2 字。

    提前量至少 2 字，第二行只剩 1 字时再多挪 1 字，保证第二行至少 4 字；
    挪完仍按 textbbox 实测宽度复核，超宽则退回两行均分，绝不返回超宽行。
    """
    if len(lines) != 2:
        return lines
    first = lines[0].rstrip()
    second = lines[1].strip()
    if len(second) >= SUBTITLE_ORPHAN_MIN:
        return lines
    shift = max(SUBTITLE_ORPHAN_SHIFT, SUBTITLE_ORPHAN_MIN - len(second))
    if len(first) <= shift:
        return lines
    candidate = [first[:-shift].rstrip(), first[-shift:] + second]
    if all(text_ink_width(line, font) <= max_width for line in candidate):
        return candidate
    balanced = balanced_split(first + second, font, max_width, 2)
    return balanced if balanced is not None else lines


def fit_subtitle(
    text: str,
    title_size: int,
    max_width: int,
    max_lines: int = 2,
) -> tuple[list[str], int] | None:
    """副标题优先单行：默认字号先量整句不换行的总宽度，放不下再微调字号压进单行。

    1. 默认字号（主标题 36%）能单行放下 → 直接单行；
    2. 放不下 → 按实测宽度比例估算所需字号并逐级向下校验，压进单行即用该档单行；
    3. 降到下限（主标题 34%，守 34%–42% 绑定区间）仍超长，才允许折行，
       且折行后第二行不足 4 字时提前 2 字断句，避免两三个字的孤行。
    """
    clean = str(text or "").strip()
    default_size = max(12, int(round(title_size * SIZE_SUB_RATIO)))
    if not clean:
        return [], default_size
    floor_size = max(12, int(math.ceil(title_size * SIZE_SUB_MIN_RATIO)))
    # 1) 默认字号：先量整句不换行的总宽度，压得进一行就直接单行。
    width_at_default = text_ink_width(clean, find_font(default_size))
    if width_at_default <= max_width:
        return [clean], default_size
    # 2) 优先微调字号：按实测宽度比例估算所需字号，再逐级向下校验，压进单行即用。
    estimate = int(default_size * max_width / max(1, width_at_default))
    start = max(floor_size, min(default_size - 1, estimate + 2))
    for size in range(start, floor_size - 1, -1):
        if text_ink_width(clean, find_font(size)) <= max_width:
            return [clean], size
    # 3) 下限仍超长才折行，并保证第二行不出现两三个字的孤行。
    font = find_font(floor_size)
    lines = wrap_lines(clean, font, max_width, max_lines, orphan_shift=0)
    if lines is None:
        return None
    return shift_line_break(lines, font, max_width), floor_size


def title_char_count(text: str) -> int:
    """标题字数：只数可见字符，忽略空格、制表与换行。"""
    return sum(1 for char in str(text or "") if not char.isspace())


def title_length_scale(text: str) -> float:
    """按主标题长度自适应字号：短标题显大气，长标题按比例收敛，避免折行过多或挤出安全区。

    6–9 字用基准字号（1.0）；16 字约 0.88、22 字约 0.78；
    更长时继续缓慢收敛并保底 0.72，保证仍落在纵向安全区内。
    """
    count = title_char_count(text)
    if count <= 9:
        return 1.0
    if count <= 16:
        return round(1.0 - (count - 9) * (0.12 / 7.0), 4)
    if count <= 22:
        return round(0.88 - (count - 16) * (0.10 / 6.0), 4)
    return max(0.72, round(0.78 - (count - 22) * 0.012, 4))


def dark_region_ratio(manifest: dict[str, Any]) -> float:
    """左侧深色区域宽度占画布宽度的比例；高度恒为画布满高。

    深色区域采用**固定比例定位**（fixed-ratio）：宽高只由画布尺寸与底图分界参数推导，
    完全不随文案字数、行数或字号变化，因此文案再长也只会缩小文字、不会撑大深区。

    底图深色区域右缘取「任意高度、任意低频扰动都仍完全处于深区」的最坏分界
    0.53 - 0.062 - |tilt| / 2，再内缩 1.4% 作为安全余量；融合带从这条右缘
    之后再展开，带内融合权重由 0 平滑升到 1，因此文字区始终落在纯深底上。
    结果夹在 0.40..0.44，保证 640x360..4000x2250 任何 16:9 画布都有可读的文字列宽。
    """
    declared = manifest.get("dark_region") or {}
    profile = manifest.get("profile") or {}
    ratio = declared.get("width_ratio") or profile.get("dark_region_ratio")
    if not ratio:
        tilt = abs(float(profile.get("boundary_tilt") or 0.0))
        ratio = 0.53 - 0.062 - tilt * 0.5 - 0.014
    return max(0.40, min(0.44, float(ratio)))


def dark_region_box(size: tuple[int, int], manifest: dict[str, Any]) -> tuple[int, int, int, int]:
    width, height = size
    edge = max(1, int(round(width * dark_region_ratio(manifest))))
    if (manifest.get("profile") or {}).get("text_side") == "right":
        return (width - edge, 0, width, height)
    return (0, 0, edge, height)


def build_block(
    copy: dict[str, str],
    area: tuple[int, int, int, int],
    title_size: int,
    canvas_width: int,
    canvas_height: int,
    leading: float,
) -> dict[str, Any] | None:
    """按单一主字号与指定行距排出整块文字，全部用 textbbox 实测像素边界校验。

    流程：先按实测宽度折行，再逐行取 textbbox 的真实墨迹外接框算出总高度，
    最后与文字区可用高度（扣除上下安全留白）比对；任何一行超宽、行数过多或
    总高越界都返回 None，由调用方收紧行距或降低字号重排。
    """
    left = area[0]
    max_width = area[2] - area[0]
    title_font = find_font(title_size, True)
    char_count = title_char_count(copy["title"])
    # 行数上限随标题长度放宽：短标题 2 行，中等 3 行，长标题最多 4 行，避免长标题被迫缩到过小。
    max_title_lines = 2 if char_count <= 12 else (3 if char_count <= 18 else 4)
    title_lines = wrap_lines(copy["title"], title_font, max_width, max_title_lines)
    if title_lines is None or len(title_lines) > max_title_lines:
        return None
    aux_size = max(11, int(round(title_size * SIZE_AUX_RATIO)))
    aux_font = find_font(aux_size)
    # 副标题优先单行：默认字号量整句宽度，放不下先微调字号压进单行，仅过长才折行。
    fitted_sub = fit_subtitle(copy["subtitle"], title_size, max_width, 2)
    if fitted_sub is None:
        # 极长副标题在下限字号仍排不下：退回逐字截断补省略号，绝不产出超宽行。
        fallback_size = max(12, int(math.ceil(title_size * SIZE_SUB_MIN_RATIO)))
        fitted_sub = (trim_lines(copy["subtitle"], find_font(fallback_size), max_width, 2), fallback_size)
    sub_lines, sub_size = fitted_sub
    sub_font = find_font(sub_size)
    eyebrow_text = str(copy.get("eyebrow") or "").strip()
    footer_text = str(copy.get("footer") or "").strip()
    # 空字符串或纯空白不进入布局：不生成空白行、占位符或悬空分隔线。
    eyebrow_lines = trim_lines(eyebrow_text, aux_font, max_width, 1) if eyebrow_text else []
    footer_lines = trim_lines(footer_text, aux_font, max_width, 1) if footer_text else []

    eyebrow_step = max(1, int(round(aux_size * 1.42)))
    title_step = max(1, int(round(title_size * leading)))
    sub_step = max(1, int(round(sub_size * 1.48)))
    gap_aux = max(6, int(round(aux_size * 1.05)))
    gap_title = max(8, int(round(title_size * 0.30)))
    gap_sub = max(4, int(round(sub_size * 0.70)))
    divider_height = max(2, aux_size // 9)
    gap_footer = max(6, int(round(aux_size * 1.20)))

    # 先排相对坐标（0 为块顶），再用 textbbox 实测每行墨迹外接框。
    entries: list[dict[str, Any]] = []
    cursor = 0
    if eyebrow_lines:
        for line in eyebrow_lines:
            entries.append({"role": "eyebrow", "text": line, "font": aux_font, "offset": cursor})
            cursor += eyebrow_step
        cursor += gap_aux
    for line in title_lines:
        entries.append({"role": "title", "text": line, "font": title_font, "offset": cursor})
        cursor += title_step
    if sub_lines:
        cursor += gap_title
        for line in sub_lines:
            entries.append({"role": "subtitle", "text": line, "font": sub_font, "offset": cursor})
            cursor += sub_step
    divider_offset: int | None = None
    if footer_lines:
        cursor += gap_sub
        divider_offset = cursor
        cursor += divider_height + gap_footer
        for line in footer_lines:
            entries.append({"role": "footer", "text": line, "font": aux_font, "offset": cursor})
            cursor += eyebrow_step

    for entry in entries:
        box = text_bbox(entry["text"], entry["font"])
        entry["ink"] = (box[0], box[1] + entry["offset"], box[2], box[3] + entry["offset"])
        # 实测墨迹边界：任一行超出 max_text_w 就交给调用方重新折行 / 降字号。
        if box[2] > max_width or left + box[0] < area[0]:
            return None

    ink_top = min(entry["ink"][1] for entry in entries)
    ink_bottom = max(entry["ink"][3] for entry in entries)
    ink_height = ink_bottom - ink_top
    # 上下安全留白：约画布高 3%、不低于 14px，保证不贴边、不压到底部线条。
    safe_margin = max(14, int(round(canvas_height * 0.030)))
    area_height = area[3] - area[1]
    if ink_height + 2 * safe_margin > area_height:
        return None
    block_top = area[1] + (area_height - ink_height) // 2
    start_y = block_top - ink_top

    boxes_by_role: dict[str, list[tuple[int, int, int, int]]] = {
        "eyebrow": [],
        "title": [],
        "subtitle": [],
        "footer": [],
    }
    pen_by_role: dict[str, list[int]] = {"eyebrow": [], "title": [], "subtitle": [], "footer": []}
    for entry in entries:
        ink = entry["ink"]
        boxes_by_role[entry["role"]].append(
            (left, start_y + ink[1], left + ink[2], start_y + ink[3])
        )
        # 绘制坐标仍用笔位 y（外接框 y0 含有字形上留白），保证落墨位置与实测框一致。
        pen_by_role[entry["role"]].append(start_y + entry["offset"])

    all_boxes = [box for boxes in boxes_by_role.values() for box in boxes]
    block_right = max(box[2] for box in all_boxes)
    block_top_abs = min(box[1] for box in all_boxes)
    block_bottom_abs = max(box[3] for box in all_boxes)
    if block_right > area[2] or block_top_abs < area[1] or block_bottom_abs > area[3]:
        return None
    if block_top_abs - area[1] < safe_margin or area[3] - block_bottom_abs < safe_margin:
        return None

    # 分割线右端自动对齐副标题宽度；副标题为空时回退到主标题墨迹的一半。
    sub_ink_widest = max((box[2] for box in boxes_by_role["subtitle"]), default=0) - left
    if sub_ink_widest > 0:
        divider_width = max(24, min(max_width, int(sub_ink_widest)))
    else:
        title_ink_widest = max((box[2] for box in boxes_by_role["title"]), default=left) - left
        divider_width = max(24, min(max_width, int(canvas_width * 0.20), max(72, title_ink_widest // 2)))
    line_metrics = [
        {
            "role": entry["role"],
            "text": entry["text"],
            "width": int(entry["ink"][2] - entry["ink"][0]),
            "height": int(entry["ink"][3] - entry["ink"][1]),
        }
        for entry in entries
    ]
    return {
        "eyebrow": eyebrow_lines,
        "title": title_lines,
        "subtitle": sub_lines,
        "footer": footer_lines,
        "eyebrow_boxes": boxes_by_role["eyebrow"],
        "title_boxes": boxes_by_role["title"],
        "subtitle_boxes": boxes_by_role["subtitle"],
        "footer_boxes": boxes_by_role["footer"],
        "pen": pen_by_role,
        "divider_y": start_y + divider_offset if divider_offset is not None else None,
        "divider_width": divider_width,
        "start_y": start_y,
        "block_height": block_bottom_abs - block_top_abs,
        "block_bbox": (left, block_top_abs, block_right, block_bottom_abs),
        "center": round((block_top_abs + block_bottom_abs) / 2, 1),
        "safe_margin": safe_margin,
        "leading": leading,
        "line_metrics": line_metrics,
        "sizes": {
            "title": title_size,
            "subtitle": sub_size,
            "aux": aux_size,
            "title_ratio": round(title_size / max(1, max(sub_size, aux_size)), 2),
            "title_height_ratio": round(title_size / max(1, canvas_height), 4),
            "subtitle_title_ratio": round(sub_size / max(1, title_size), 4),
            "aux_title_ratio": round(aux_size / max(1, title_size), 4),
        },
        "fonts": {"title": title_font, "subtitle": sub_font, "aux": aux_font},
    }


def assemble_manifest(
    background: Background,
    decision: dict[str, Any],
    seed: int,
    requested: tuple[int, int],
    text_fields: dict[str, str],
    text_free: bool,
) -> dict[str, Any]:
    """把背景回执与文案分析拼成配方回执（随成品图 PNG 元数据一起落盘）。

    背景由 ``texture.generate_background`` 在内存中生成，回执不再从中间 PNG 读取：
    画布、配色、矿石主题、扰动 smoothstep 融合带与纹理选择来自 ``Background.profile``，
    配方 / 字色候选 / 文案来自本轮文案分析与入参，两者口径与旧底图回执完全一致。
    """
    width, height = background.width, background.height
    profile = background.profile
    spec = RECIPES[decision["recipe"]]
    ink_light = _saturated(spec["ink_light"])
    ink_dark = _saturated(spec["ink_dark"])
    for kind_name, ink_value in (("light", ink_light), ("dark", ink_dark)):
        if _saturation(_rgb(ink_value)) < 0.60:
            raise RenderError(f"{kind_name} 字色饱和度不足，无法保证高饱和文字：{ink_value}")
    rect = _text_rect((width, height), profile)
    suggested_ink = "light" if _region_luminance(background.image, rect) < 0.47 else "dark"
    pack = profile["texture"]
    return {
        "version": 1,
        "seed": seed,
        "canvas": {
            "width": width,
            "height": height,
            "aspect": f"{ASPECT_W}:{ASPECT_H}",
            "aspect_value": round(width / max(1, height), 4),
            "strict": True,
            "requested": [int(requested[0]), int(requested[1])],
            "policy": "16:9-width-derived",
        },
        "background": {
            "source": "texture.generate_background",
            "materialized": "memory-ndarray",
            "intermediate_file": False,
        },
        "recipe": decision["recipe"],
        "label": decision["label"],
        "domain": decision["domain"],
        "tone": decision["tone"],
        "signals": decision["signals"],
        "scores": decision["scores"],
        "profile": profile,
        "ink_candidates": {"light": ink_light, "dark": ink_dark},
        "accent": spec["accent"],
        "accent_soft": spec["accent_soft"],
        "suggested_ink": suggested_ink,
        "text_rect": list(rect),
        "transition": profile["transition"],
        "texture": {
            "mode": pack["mode"],
            "count": pack["count"],
            "ids": pack["ids"],
            "groups": pack["groups"],
            "styles": pack["styles"],
            "amplitude_scale": pack["amplitude_scale"],
        },
        "dark_region": {
            "positioning": "fixed-ratio",
            "content_adaptive": False,
            "side": profile["text_side"],
            "width_ratio": profile["dark_region_ratio"],
            "height_ratio": 1.0,
            "opacity": 1.0,
            "opaque_cover": True,
            "overlap": "sdf-smoothstep",
            "saturation_floor": 0.84,
            "layers": ["texture-dark-region", "text-block"],
        },
        "light_region": {"side": "right", "saturation_floor": 0.065},
        "layout": {
            "dark_side": "left",
            "light_side": "right",
            "text_anchor": "left-middle",
            "title_ink_preference": _hex(SOFT_WHITE_TEXT),
            "transition_style": "perturbed-smoothstep",
            "delivery": "single_final_image",
        },
        "text_free": text_free,
        "text": text_fields,
        "branding": {
            "app_name_allowed": False,
            "watermark_allowed": False,
            "signature_allowed": False,
            "checked_fields": list(BRAND_TEXT_FIELDS),
            "brand_free": True,
        },
        "texture_quality": background.quality,
    }


def plan_layout(size: tuple[int, int], manifest: dict[str, Any]) -> dict[str, Any]:
    """先定死深色区域，再在其中内缩出文字区，最后让文字自动缩到深区内。

    层级关系：底图深色区域（最底层）→ 文字块（上层）。
    深色区域固定比例定位、满高，宽高只随画布缩放；文字区是它的内缩子矩形，
    内容自适应，因此在任何画布尺寸与任何文案长度下都满足「深区宽高严格大于文字块」。
    """
    width, height = size
    profile = manifest["profile"]
    text = manifest["text"]
    title = str(text.get("title") or "").strip()
    if not title:
        raise RenderError("缺少主标题：请传入 --title（或让全部文案留空以生成无字成品图）")
    copy = {
        "title": title,
        "eyebrow": str(text.get("eyebrow") or "").strip(),
        "subtitle": str(text.get("subtitle") or "").strip(),
        "footer": str(text.get("footer") or "").strip(),
    }
    # 二次复核：即使回执被外部改动，也不允许应用名称进入落墨文案。
    ensure_brand_free(copy)

    side = profile.get("text_side", "left")
    dark = dark_region_box(size, manifest)
    # 文字区 = 深色区域按比例内缩，并给边距设像素下限：小画布也不会贴边。
    pad_left = max(28, int(width * 0.05))
    pad_right = max(20, int(width * 0.035))
    pad_y = max(28, int(height * 0.07))
    area = (dark[0] + pad_left, dark[1] + pad_y, dark[2] - pad_right, dark[3] - pad_y)
    if area[2] - area[0] < 96 or area[3] - area[1] < 96:
        raise RenderError("左侧深色区域过小，放不下文字；请加大画布尺寸后重新生成")

    max_width = area[2] - area[0]
    # 字号与画布高度绑定：短标题以画布高的 10.9% 起算（大气），再按主标题长度收敛；
    # 长标题乘 0.78–0.88 后正好落在 8.5% 以上，只有实在排不下才继续降字号。
    scale = title_length_scale(title)
    min_title = max(24, int(round(height * 0.050)))
    max_title = max(min_title, int(round(height * HEIGHT_TITLE_MAX)))
    base_title = int(round(height * HEIGHT_TITLE_BASE * scale))
    title_start = max(min_title, min(base_title, max_title))
    step = 2 if title_start > 48 else 1
    candidates = list(range(title_start, min_title, -step)) + [min_title]
    built: dict[str, Any] | None = None
    for candidate in candidates:
        for leading in TITLE_LEADINGS:
            built = build_block(copy, area, candidate, width, height, leading)
            if built is not None:
                break
        if built is not None:
            break
    if built is None:
        raise RenderError("文字在左侧深色区域的安全边距内排不下；请缩短标题或副标题")
    if built["sizes"]["title"] < 2 * built["sizes"]["subtitle"]:
        raise RenderError("主标题字号必须至少为辅助文字的 2 倍")
    if built["sizes"]["title_height_ratio"] > HEIGHT_TITLE_MAX + 0.002:
        raise RenderError("主标题字号超出画布高度的 11%，请检查字号绑定")

    block = built["block_bbox"]
    width_margin = (dark[2] - dark[0]) - (block[2] - block[0])
    height_margin = (dark[3] - dark[1]) - (block[3] - block[1])
    # 严格包含：文字块四边都在深色区域内部，且横向、纵向都留有正余量。
    if (
        not (block[0] > dark[0] and block[1] > dark[1] and block[2] < dark[2] and block[3] < dark[3])
        or width_margin <= 0
        or height_margin <= 0
    ):
        raise RenderError("文字块越出左侧深色区域")
    center = block[1] + (block[3] - block[1]) / 2
    if abs(center - (dark[1] + dark[3]) / 2) > height * 0.12:
        raise RenderError("文字块未落在左侧区域中部")

    # 文字块及周边边距的底色采样盒，始终裁在深色区域内部，不越过分界。
    sample_box = (
        max(dark[0], block[0] - pad_left // 2),
        max(dark[1], block[1] - pad_y),
        min(dark[2], block[2] + pad_right),
        min(dark[3], block[3] + pad_y),
    )
    layout = dict(built)
    layout.update(
        {
            "side": side,
            "left": block[0],
            "max_width": max_width,
            "background_sample_box": sample_box,
            "dark_region": {
                "box": list(dark),
                "positioning": "fixed-ratio",
                "content_adaptive": False,
                "width_ratio": round(dark_region_ratio(manifest), 4),
                "height_ratio": 1.0,
                "opacity": 1.0,
                "opaque_cover": True,
                "overlap": "opaque-alpha-mask",
                "layers": ["texture-dark-region", "text-block"],
            },
            "text_area": list(area),
            "typography": {
                "binding": "canvas-height",
                "char_count": title_char_count(title),
                "length_scale": round(scale, 4),
                "leading": built["leading"],
                "safe_margin": built["safe_margin"],
                "title_height_ratio": built["sizes"]["title_height_ratio"],
                "title_height_target": [HEIGHT_TITLE_MIN, HEIGHT_TITLE_MAX],
                "subtitle_title_ratio": built["sizes"]["subtitle_title_ratio"],
                "subtitle_title_target": [0.34, 0.42],
                "subtitle_lines": len(built["subtitle"]),
                "subtitle_single_line": len(built["subtitle"]) <= 1,
                "subtitle_orphan_free": all(len(line.strip()) >= SUBTITLE_ORPHAN_MIN for line in built["subtitle"][1:]),
                "aux_title_ratio": built["sizes"]["aux_title_ratio"],
                "aux_title_target": [0.22, 0.28],
                "title_lines": len(built["title"]),
                "line_metrics": built["line_metrics"],
            },
            "margins": {
                "left": area[0] - dark[0],
                "right": dark[2] - area[2],
                "top": area[1] - dark[1],
                "bottom": dark[3] - area[3],
            },
            "containment": {
                "width_margin": width_margin,
                "height_margin": height_margin,
                "strict": True,
            },
            "block_bbox": list(block),
        }
    )
    return layout


def background_color(pixels: np.ndarray, box: tuple[int, int, int, int]) -> tuple[int, int, int]:
    x0, y0, x1, y1 = box
    crop = pixels[max(0, y0):min(pixels.shape[0], y1), max(0, x0):min(pixels.shape[1], x1)]
    if crop.size == 0:
        raise RenderError("文字区域为空，无法测量背景明暗")
    median = np.median(crop.reshape(-1, 3), axis=0)
    # 显式给出三元组，避免生成器表达式被推断为不定长 tuple[int, ...]。
    return (
        int(round(median[0])),
        int(round(median[1])),
        int(round(median[2])),
    )


def choose_ink(background: tuple[int, int, int], manifest: dict[str, Any]) -> tuple[str, tuple[int, int, int], float]:
    """在高饱和字色候选里按实测反差择优选：深底选浅字、浅底选深字，字色始终高饱和。

    旧口径按固定明度阈值 0.42 硬判明暗，再把该侧的候选当成**必需**字色判门槛：
    遇到中调深底（相对亮度约 0.05–0.16）时会被判成「浅底」，于是拿配方的高饱和
    强调色去比 4.5:1，即使首选暖米白已经达标也报「反差不足」。现在改为逐候选
    实测反差、取最大者，只有「首选暖米白 + 全部候选」都不达标时才由调用方报错。
    """
    candidates = manifest["ink_candidates"]
    best_kind = "light"
    best_color = _saturate(_rgb(candidates["light"]))
    best_ratio = contrast_ratio(best_color, background)
    for kind in ("light", "dark"):
        color = _saturate(_rgb(candidates[kind]))
        ratio = contrast_ratio(color, background)
        if ratio > best_ratio:
            best_kind, best_color, best_ratio = kind, color, ratio
    return best_kind, best_color, best_ratio


def choose_text_ink(
    background: tuple[int, int, int], manifest: dict[str, Any], threshold: float = TITLE_CONTRAST
) -> tuple[tuple[int, int, int], float]:
    """文字统一优先暖米白 #F7F3E8：反差达标就用近白字，否则回退高饱和字色。"""
    ratio = contrast_ratio(SOFT_WHITE_TEXT, background)
    if ratio >= threshold:
        return SOFT_WHITE_TEXT, ratio
    _, fallback, fallback_ratio = choose_ink(background, manifest)
    return fallback, fallback_ratio


def manifest_is_text_free(manifest: dict[str, Any]) -> bool:
    """判断是否需要无字成品图：底图回执显式标记，或全部落墨字段都为空。"""
    if manifest.get("text_free"):
        return True
    text = manifest.get("text") or {}
    return all(
        str(text.get(name) or "").strip().lower() in ("", "null")
        for name in BRAND_TEXT_FIELDS
    )


def resolve_output_dir(raw: str | Path) -> Path:
    """解析成品图落盘目录：传目录（已存在或以路径分隔符结尾）就用它，否则取所传路径的父目录。

    成品文件名恒为该图自身的 SHA-256，所以 ``--output`` 只决定落盘目录，
    传入的文件名不参与命名，脚本也不会额外拼时间戳、主题名或随机后缀。
    """
    text = str(raw or "").strip()
    if not text:
        raise RenderError("--output 不能为空；请给出成品图落盘路径或目录")
    hint_dir = text.endswith(("/", "\\"))
    path = Path(text).expanduser()
    directory = path if hint_dir or path.is_dir() else (path.parent or Path("."))
    resolved = directory.resolve()
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def write_final_image(
    canvas: Image.Image,
    info: PngImagePlugin.PngInfo,
    directory: Path,
) -> tuple[Path, str]:
    """按图片自身 SHA-256 落盘（``<sha256>.png``），并回读校验文件名与内容哈希一致。

    先在内存完成 PNG 编码，再取最终字节 SHA-256 的小写十六进制作为主文件名：
    哈希部分不含任何额外前缀、后缀或其它字符，只保留图片格式扩展名 ``.png``。
    写入同目录临时文件后原子替换，回读重算一次哈希，确保文件名就是这张图的哈希值。
    """
    if canvas.mode != "RGB":
        canvas = canvas.convert("RGB")
    buffer = io.BytesIO()
    canvas.save(buffer, format="PNG", pnginfo=info, dpi=(180, 180), optimize=True)
    data = buffer.getvalue()
    digest = hashlib.sha256(data).hexdigest()
    target = directory / f"{digest}.png"
    temp = directory / f".{digest}.tmp"
    try:
        temp.write_bytes(data)
        os.replace(temp, target)
    finally:
        temp.unlink(missing_ok=True)
    written = target.read_bytes() if target.is_file() else b""
    if len(written) != len(data):
        raise RenderError(f"成图写入不完整：{target}")
    if written[:8] != b"\x89PNG\r\n\x1a\n":
        raise RenderError(f"成图不是真实 PNG：{target}")
    if hashlib.sha256(written).hexdigest() != digest:
        raise RenderError(f"成图内容哈希与文件名不一致：{target}")
    return target, digest


def render_text_free(base: Image.Image, manifest: dict[str, Any], output_dir: Path, started: float) -> int:
    """无字成品图：title / argument / summary 全空时，直接交付内存中的纹理背景本身。

    背景由 ``texture.generate_background`` 生成并已通过像素级质检（左深右浅、
    高饱和、无脏斑），这里不绘制任何文字，只补成品图的 PNG 回执与文件级质检。
    交付路径与正常合成一致（RENDER_OUTPUT / RENDER_HASH / RENDER_MANIFEST），
    文件名同样取图片自身的 SHA-256，下游无需区分两种模式。
    """
    width, height = base.size
    receipt = {
        "version": 1,
        "canvas": {
            "width": width,
            "height": height,
            "aspect": f"{ASPECT_W}:{ASPECT_H}",
            "aspect_value": round(width / max(1, height), 4),
            "strict": True,
        },
        "recipe": manifest.get("recipe"),
        "label": manifest.get("label"),
        "seed": manifest.get("seed"),
        "seed_source": manifest.get("seed_source"),
        "theme": manifest.get("theme"),
        "tone": manifest.get("tone"),
        "texture": [
            item.get("id")
            for item in (manifest.get("texture") or {}).get("styles") or []
            if isinstance(item, dict)
        ],
        "text_free": True,
        "delivery": "single_final_image",
        "hard_panel": False,
        "branding": {
            "app_name_allowed": False,
            "watermark_allowed": False,
            "signature_allowed": False,
            "checked_fields": list(BRAND_TEXT_FIELDS),
            "brand_free": True,
        },
    }
    render_info = PngImagePlugin.PngInfo()
    render_info.add_text(TEXTURE_KEY, json.dumps(manifest, ensure_ascii=False, sort_keys=True))
    render_info.add_text(RENDER_KEY, json.dumps(receipt, ensure_ascii=False, sort_keys=True))
    output, digest = write_final_image(base, render_info, output_dir)

    if not output.is_file() or output.stat().st_size < 8192:
        raise RenderError(f"成图文件异常或过小：{output}")
    with Image.open(output) as saved:
        if saved.format != "PNG" or saved.size != base.size:
            raise RenderError(f"成图格式或尺寸不正确：{saved.format} {saved.size}")
        dpi = saved.info.get("dpi") or (0.0, 0.0)
        if any(abs(float(value) - 180.0) > 0.1 for value in dpi):
            raise RenderError(f"成图 DPI 必须为 180：{dpi}")
        if RENDER_KEY not in saved.info:
            raise RenderError("成图缺少渲染质检回执")
    if output.stat().st_mtime < started - 1:
        raise RenderError("成图为历史文件，本轮未真正重新合成")

    print(f"RENDER_OUTPUT={output}")
    print(f"RENDER_HASH={digest}")
    print(f"RENDER_SEED={manifest.get('seed')}")
    print(f"RENDER_RECIPE={manifest.get('recipe')}")
    print(f"RENDER_MANIFEST={json.dumps(receipt, ensure_ascii=False, sort_keys=True)}")
    print(
        f"矿石纹理无字成品图：{receipt['label']}，左深右浅，"
        f"{width}x{height}（16:9），未落任何文字，质检通过；"
        f"最终文件名即该图 SHA-256：{digest}.png。"
    )
    return 0


def render(args: argparse.Namespace) -> int:
    started = time.time()
    output_dir = resolve_output_dir(args.output)

    requested = (int(args.size[0]), int(args.size[1]))
    width, height = normalize_size(*requested)

    # 先定落墨字段（副标题缺省取第一条论点），品牌词校验在生成任何像素前完成。
    text_free = wants_text_free(args.title, args.argument, args.summary)
    if args.subtitle is None:
        subtitle = _default_subtitle({}, list(args.argument or []), list(args.summary or []))
    else:
        subtitle = str(args.subtitle).strip()
    if text_free:
        text_fields = {"eyebrow": "", "title": "", "subtitle": "", "footer": ""}
    else:
        if not str(args.title or "").strip():
            raise RenderError("主标题不能为空：请传 --title；或让标题 / 论点 / 摘要全部留空以生成无字成品图")
        text_fields = {
            "eyebrow": str(args.eyebrow or "").strip(),
            "title": str(args.title or "").strip(),
            "subtitle": subtitle,
            "footer": str(args.footer or "").strip(),
        }
    ensure_brand_free(text_fields)

    # 内容驱动确定性 seed：title | eyebrow | 主标题各行 | argument | subtitle | footer，
    # 每项 strip 后以 | 拼接，取 SHA-256 前 8 字节大端无符号整数；显式 --seed 可覆盖。
    if args.seed is not None:
        seed = int(args.seed)
        seed_source = "explicit-cli"
    else:
        seed_parts = (
            [str(args.title or ""), str(args.eyebrow or "")]
            + [line for line in str(args.title or "").splitlines()]
            + [str(item or "") for item in (args.argument or [])]
            + [subtitle, str(args.footer or "")]
        )
        seed = derive_seed(seed_parts)
        seed_source = "content-sha256"
    if not 0 <= seed <= MAX_SEED:
        raise RenderError(f"seed 必须在 0..{MAX_SEED} 之间：{seed}")

    decision = analyze_text(
        title=args.title,
        arguments=list(args.argument or []),
        summary=list(args.summary or []),
        seed=seed,
        recipe=args.recipe,
        tone=args.tone,
    )

    # 背景按画布宽高与 seed 在内存中生成（generate_background 返回像素与回执），不写中间 PNG。
    background = generate_background(
        width,
        height,
        seed,
        theme=str(args.theme).strip().lower() if args.theme else RECIPE_THEME.get(decision["recipe"]),
        texture=args.texture,
        texture_count=args.texture_count,
        transition_width=args.transition_width,
    )
    base = background.image
    width, height = base.size
    # 背景与成品图都必须严格 16:9：成品直接沿用背景尺寸，generate_background 已按宽度收敛。
    if abs(width / max(1, height) - ASPECT_VALUE) > ASPECT_TOLERANCE:
        raise RenderError(
            f"背景画布必须是 16:9（当前 {width}x{height}，比值 {width / max(1, height):.4f}）；"
            "请重新调用 texture.generate_background"
        )
    manifest = assemble_manifest(background, decision, seed, requested, text_fields, text_free)
    manifest["seed_source"] = seed_source
    manifest["theme"] = background.profile.get("theme")
    # title / argument / summary 全空：跳过文字排版，直接交付无字成品图。
    if manifest_is_text_free(manifest):
        return render_text_free(base, manifest, output_dir, started)
    pixels = np.asarray(base, dtype=np.uint8)
    layout = plan_layout(base.size, manifest)

    # 背景必须是左深右浅的两块高反差区域，左侧还要足够深以承载浅色高饱和文字。
    base_pixels = np.asarray(base, dtype=np.float32)
    base_luma = (
        base_pixels[..., 0] * 0.2126 + base_pixels[..., 1] * 0.7152 + base_pixels[..., 2] * 0.0722
    ) / 255.0
    left_median = float(np.median(base_luma[:, : max(1, int(base.size[0] * 0.34))]))
    right_median = float(np.median(base_luma[:, int(base.size[0] * 0.66):]))
    region_gap = right_median - left_median
    if region_gap < 0.30:
        raise RenderError(f"背景左右反差不足：左 {left_median:.2f} / 右 {right_median:.2f}，左侧须明显深于右侧")

    # 测量文字区底色并绑定高饱和字色；反差不足时直接报错，不改背景像素。
    sample = background_color(pixels, layout["background_sample_box"])
    kind, ink, fallback_score = choose_ink(sample, manifest)
    text_ink, text_score = choose_text_ink(sample, manifest, TITLE_CONTRAST)
    if text_score < TITLE_CONTRAST:
        raise RenderError(
            f"文字区与字色反差不足：实际可用最佳字色 {_hex(text_ink)} 仅 {text_score:.2f}:1"
            f"（要求 {TITLE_CONTRAST}:1；暖米白 {_hex(SOFT_WHITE_TEXT)} "
            f"{contrast_ratio(SOFT_WHITE_TEXT, sample):.2f}:1、高饱和回退 {_hex(ink)} "
            f"{fallback_score:.2f}:1），请换 seed 或重新生成背景"
        )

    background_pixels = pixels.copy()
    # RGBA 画布：文字先落单通道 mask，再以暗色高斯柔影 + 字色分别 Alpha 合成。
    canvas = Image.fromarray(pixels).convert("RGBA")
    draw = ImageDraw.Draw(canvas)
    accent = _saturate(_rgb(manifest.get("accent", "#C9A15C")), 0.66)

    def line_color(role: str, box: tuple[int, int, int, int], threshold: float) -> tuple[int, int, int]:
        """逐行优先暖米白；反差不足才回退高饱和字色，浅底/亮斑上绝不强推近白字。"""
        local = background_color(
            background_pixels, (box[0] - 3, box[1] - 3, box[2] + 3, box[3] + 3)
        )
        preferred, preferred_ratio = choose_text_ink(local, manifest, threshold)
        if preferred_ratio >= threshold:
            return preferred
        if role == "eyebrow" and contrast_ratio(accent, local) >= max(threshold, 3.2):
            return accent
        if contrast_ratio(ink, local) >= threshold:
            return ink
        _, fallback, _ = choose_ink(local, manifest)
        return fallback

    left = layout["left"]
    fonts = layout["fonts"]
    pens = layout["pen"]
    line_colors: list[tuple[tuple[int, int, int, int], tuple[int, int, int], str, float]] = []
    for line, box, pen_y in zip(layout["eyebrow"], layout["eyebrow_boxes"], pens["eyebrow"]):
        color = line_color("eyebrow", box, 3.0)
        draw_tracked_text(canvas, line, fonts["aux"], (left, pen_y), color, size=layout["sizes"]["aux"])
        line_colors.append((box, color, "eyebrow", 3.0))
    for line, box, pen_y in zip(layout["title"], layout["title_boxes"], pens["title"]):
        color = line_color("title", box, TITLE_CONTRAST)
        draw_tracked_text(canvas, line, fonts["title"], (left, pen_y), color, size=layout["sizes"]["title"])
        line_colors.append((box, color, "title", TITLE_CONTRAST))
    for line, box, pen_y in zip(layout["subtitle"], layout["subtitle_boxes"], pens["subtitle"]):
        color = line_color("subtitle", box, 4.5)
        draw_tracked_text(canvas, line, fonts["subtitle"], (left, pen_y), color, size=layout["sizes"]["subtitle"])
        line_colors.append((box, color, "subtitle", 4.5))
    divider_y = layout.get("divider_y")
    if divider_y is not None:
        divider_bg = background_color(
            background_pixels, (left, divider_y - 3, left + layout["divider_width"], divider_y + 4)
        )
        draw.line(
            (left, divider_y, left + layout["divider_width"], divider_y),
            fill=accent if contrast_ratio(accent, divider_bg) >= 2.4 else ink,
            width=max(2, layout["sizes"]["aux"] // 9),
        )
    for line, box, pen_y in zip(layout["footer"], layout["footer_boxes"], pens["footer"]):
        color = line_color("footer", box, 4.5)
        draw_tracked_text(canvas, line, fonts["aux"], (left, pen_y), color, size=layout["sizes"]["aux"])
        line_colors.append((box, color, "footer", 4.5))

    # 像素级质检：左对齐、字号层级、逐行反差、无硬边框。
    left_edge = [box[0] for box, _, _, _ in line_colors]
    if max(left_edge) - min(left_edge) > 2:
        raise RenderError(f"严格左对齐失败：各层左边界偏差 {max(left_edge) - min(left_edge)}px")
    line_receipts: list[dict[str, Any]] = []
    for box, color, role, threshold in line_colors:
        bg = background_color(background_pixels, (box[0] - 3, box[1] - 3, box[2] + 3, box[3] + 3))
        ratio = contrast_ratio(color, bg)
        if ratio < threshold:
            raise RenderError(f"{role} 反差不足：{ratio:.2f}:1（要求 {threshold}:1）")
        saturation = _saturation(color)
        white = _is_white(color)
        # 近白字（暖米白）本身不参与饱和度校验，但仍须满足逐行反差要求。
        if saturation < 0.60 and not white:
            raise RenderError(f"{role} 字色饱和度不足：{_hex(color)}（要求 ≥ 0.60）")
        line_receipts.append(
            {
                "role": role,
                "color": _hex(color),
                "contrast": round(ratio, 2),
                "required": threshold,
                "saturation": round(saturation, 3),
                "white": white,
            }
        )
    if layout["sizes"]["title_ratio"] < 2:
        raise RenderError("主标题字号不足副标题的 2 倍")

    title_colors = [color for _, color, role, _ in line_colors if role == "title"]
    title_white = bool(title_colors) and all(_is_white(color) for color in title_colors)
    title_ink = _hex(title_colors[0]) if title_colors else _hex(ink)
    text_white = bool(line_colors) and all(_is_white(color) for _, color, _, _ in line_colors)

    receipt = {
        "version": 1,
        "canvas": {
            "width": width,
            "height": height,
            "aspect": f"{ASPECT_W}:{ASPECT_H}",
            "aspect_value": round(width / max(1, height), 4),
            "strict": True,
        },
        "recipe": manifest.get("recipe"),
        "label": manifest.get("label"),
        "seed": manifest.get("seed"),
        "seed_source": manifest.get("seed_source"),
        "theme": manifest.get("theme"),
        "tone": manifest.get("tone"),
        "texture": [
            item.get("id")
            for item in (manifest.get("texture") or {}).get("styles") or []
            if isinstance(item, dict)
        ],
        "text_tracking": round(TRACKING_RATIO, 3),
        "text_shadow": {"radius": "3*(size/32)", "alpha": SHADOW_ALPHA, "composite": "alpha"},
        "ink_kind": kind,
        "ink": _hex(ink),
        "text_ink": _hex(text_ink),
        "fallback_contrast": round(fallback_score, 2),
        "title_ink": title_ink,
        "title_white": title_white,
        "text_ink_preference": _hex(SOFT_WHITE_TEXT),
        "text_white": text_white,
        "accent": _hex(accent),
        "background_sample": _hex(sample),
        "contrast": round(text_score, 2),
        "sizes": layout["sizes"],
        "typography": layout["typography"],
        "textbbox_validated": True,
        "max_line_width": max(
            (item["width"] for item in layout["typography"]["line_metrics"]), default=0
        ),
        "left": left,
        "text_anchor": "left-middle",
        "block_center": layout["center"],
        "dark_region": layout["dark_region"],
        "text_area": layout["text_area"],
        "text_block": layout["block_bbox"],
        "margins": layout["margins"],
        "containment": layout["containment"],
        "region_contrast": {
            "left_median": round(left_median, 4),
            "right_median": round(right_median, 4),
            "gap": round(region_gap, 4),
        },
        "ink_saturation": round(_saturation(ink), 3),
        "lines": [len(layout["eyebrow"]), len(layout["title"]), len(layout["subtitle"]), len(layout["footer"])],
        "line_checks": line_receipts,
        "delivery": "single_final_image",
        "hard_panel": False,
        "truncated": False,
        "branding": {
            "app_name_allowed": False,
            "watermark_allowed": False,
            "signature_allowed": False,
            "checked_fields": list(BRAND_TEXT_FIELDS),
            "brand_free": True,
        },
    }
    render_info = PngImagePlugin.PngInfo()
    render_info.add_text(TEXTURE_KEY, json.dumps(manifest, ensure_ascii=False, sort_keys=True))
    render_info.add_text(RENDER_KEY, json.dumps(receipt, ensure_ascii=False, sort_keys=True))
    output, digest = write_final_image(canvas, render_info, output_dir)

    # 文件级质检：PNG 签名、尺寸、DPI、mtime 与回执可回读。
    if not output.is_file() or output.stat().st_size < 8192:
        raise RenderError(f"成图文件异常或过小：{output}")
    with Image.open(output) as saved:
        if saved.format != "PNG" or saved.size != base.size:
            raise RenderError(f"成图格式或尺寸不正确：{saved.format} {saved.size}")
        dpi = saved.info.get("dpi") or (0.0, 0.0)
        if any(abs(float(value) - 180.0) > 0.1 for value in dpi):
            raise RenderError(f"成图 DPI 必须为 180：{dpi}")
        if RENDER_KEY not in saved.info:
            raise RenderError("成图缺少渲染质检回执")
    if output.stat().st_mtime < started - 1:
        raise RenderError("成图为历史文件，本轮未真正重新合成")

    print(f"RENDER_OUTPUT={output}")
    print(f"RENDER_HASH={digest}")
    print(f"RENDER_SEED={seed}")
    print(f"RENDER_RECIPE={manifest['recipe']}")
    print(f"RENDER_MANIFEST={json.dumps(receipt, ensure_ascii=False, sort_keys=True)}")
    print(
        f"矿石纹理成品图：{receipt['label']}，左深右浅（明度差 {region_gap:.2f}），"
        f"{width}x{height}（16:9），文字优先暖米白 {_hex(SOFT_WHITE_TEXT)}（"
        f"{'全部近白' if text_white else '部分行反差不足已回退高饱和'}），"
        f"主标题 {title_ink}，文字字色 {_hex(text_ink)}（{text_score:.2f}:1 首选），"
        f"{kind} 回退字 {_hex(ink)}（{fallback_score:.2f}:1），"
        f"字号绑定画布高（主标题 {receipt['typography']['title_height_ratio']:.1%}，"
        f"副标题 {receipt['typography']['subtitle_title_ratio']:.0%}、"
        f"眉标落款 {receipt['typography']['aux_title_ratio']:.0%} of 主标题），"
        f"背景由 generate_background 内存生成、无中间 PNG，textbbox 实测排版通过；"
        f"最终文件名即该图 SHA-256：{digest}.png。"
    )
    return 0


def parse_size(value: str) -> tuple[int, int]:
    """--size 必须是 WxH（如 2560x1440）；高度会按宽度收敛为严格 16:9。"""
    try:
        left, right = str(value).strip().lower().split("x", 1)
        width, height = int(left), int(right)
    except (ValueError, TypeError) as exc:
        raise argparse.ArgumentTypeError("--size 必须是 WxH，例如 2560x1440") from exc
    if width <= 0 or height <= 0:
        raise argparse.ArgumentTypeError("--size 的宽高必须是正整数")
    return width, height


def parse_transition_width(value: str) -> tuple[str, float]:
    """兼容旧参数：auto / 0~1 比例 / ≥1px；仅用于微调抗锯齿羽化。"""
    text = str(value).strip().lower()
    if text in ("", "auto"):
        return ("auto", 0.0)
    suffix = text.endswith("px")
    try:
        number = float(text[:-2] if suffix else text)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(
            "--transition-width 必须是 auto、0~1 的比例或像素数（可带 px）"
        ) from exc
    if number <= 0:
        raise argparse.ArgumentTypeError("--transition-width 必须大于 0")
    if suffix or number > 1.0:
        return ("px", number)
    return ("ratio", number)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="调用 generate_background 取背景并在内存中合成左对齐文字封面，直接输出唯一成品图"
    )
    parser.add_argument(
        "-o",
        "--output",
        required=True,
        help="成品图落盘路径或目录；文件名恒为该图 SHA-256（<sha256>.png），传入的文件名不参与命名",
    )
    parser.add_argument(
        "--size",
        type=parse_size,
        default=DEFAULT_SIZE,
        help="画布 WxH；恒收敛为 16:9，默认 2560x1440",
    )
    parser.add_argument("--theme", default=None, help="矿石主题 id（obsidian_gold / emerald_jade / sapphire_silver / crimson_rosegold / amethyst_pearl）；省略时由文案配方映射")
    parser.add_argument("--width", type=int, default=None, help="画布宽，默认 2560；与 --height 一起用于替代 --size，宽度决定严格 16:9")
    parser.add_argument("--height", type=int, default=None, help="画布高，默认 1440；仅与 --width 搭配使用，最终按宽收敛为 16:9")
    parser.add_argument("--seed", type=int, default=None, help="64 位确定性种子；省略时由 title|eyebrow|主标题各行|argument|subtitle|footer 的 SHA-256 派生")
    parser.add_argument("--title", default="", help="文章标题（参与配方分析与主标题渲染；全空时输出无字成品图）")
    parser.add_argument("--argument", action="append", default=[], help="核心论点，可重复传入")
    parser.add_argument("--summary", action="append", default=[], help="摘要，可重复传入")
    parser.add_argument("--recipe", default="auto", help="配方 id 或 auto；auto 按文本分析与 seed 选择")
    parser.add_argument(
        "--texture",
        default="auto",
        help=(
            "纹理选项：auto / random / none，或逗号分隔的风格 id 与组名"
            "（wash / material / ink）；只调节矿石裂隙 / 细脉振幅，不改变主题与配色规范"
        ),
    )
    parser.add_argument("--texture-count", type=int, default=None, help="auto / random 时组合数量（1..7）")
    parser.add_argument("--tone", choices=("auto", "dark", "light"), default="auto", help="明暗基调")
    parser.add_argument(
        "--transition-width",
        type=parse_transition_width,
        default=("auto", 0.0),
        metavar="auto|比例|像素",
        help="兼容旧参数；仅微调背景 SDF 羽化半径，默认 ±0.75px",
    )
    parser.add_argument("--eyebrow", default="", help="眉标文案")
    parser.add_argument("--subtitle", default=None, help="精简副标题")
    parser.add_argument("--footer", default="", help="底部落款；禁止应用名称")
    parser.add_argument("--force", action="store_true", help="保留兼容；成品图按哈希命名，同名即同图，本就幂等")
    args = parser.parse_args()
    # 未显式传 --size 时，--width / --height 决定画布；高度最终仍按宽度收敛为 16:9。
    if args.size == DEFAULT_SIZE and (args.width is not None or args.height is not None):
        args.size = (int(args.width if args.width is not None else 2560), int(args.height if args.height is not None else 1440))
    try:
        return render(args)
    except TextureError as exc:
        print(f"TEXTURE_ERROR: {exc}", file=sys.stderr)
        return 1
    except RenderError as exc:
        print(f"RENDER_ERROR: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # pragma: no cover - 兜底可读错误
        print(f"RENDER_ERROR: 合成失败：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
