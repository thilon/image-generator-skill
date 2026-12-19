请使用纯 Python（仅依赖标准库 + NumPy + Pillow，内部噪声与图像数组统一使用 float32 向量化计算）实现一个「由输入文案派生确定性 seed 驱动的 2K 16:9（2560×1440）黑曜石流金/矿石视觉系统渲染脚本」。

必须严格遵循以下全部架构、数学公式、精确参数与排版规范，禁止擅自简化噪声层级或将色带替换为普通线性渐变：

================================================================
一、CLI 接口与内容派生确定性 Seed 规则
================================================================
1. 支持命令行参数：
   - `--theme`：主题名称，支持 `obsidian_gold`（默认）、`emerald_jade`、`sapphire_silver`、`crimson_rosegold`、`amethyst_pearl`（或 `all` 批量输出）
   - `--eyebrow`：顶部英文刊头（默认 `"ISSUE 10 · <theme.eyebrow_prefix>"`）
   - `--title`：主标题（支持 1～3 行，默认 `["让可能", "抵达更远"]`）
   - `--subtitle`：中文副标题（默认 `"以克制秩序与清晰结构承载表达"`）
   - `--footer`：底部英文标识（默认 `"AFU · VISUAL SYSTEM"`）
   - `--width`（默认 `2560`）、`--height`（默认 `1440`）
   - `--seed`（可选整数，传入时覆盖自动派生）
   - `-o / --output`（输出 PNG 路径，默认 `poster_2k.png`）

2. 确定性 Seed 派生：
   - 未传 `--seed` 时，将 `theme_name`、`eyebrow`、`"/".join(title_lines)`、`subtitle`、`footer` 分别 `strip()` 后用 `|` 拼接成规范字符串；
   - 计算 `hashlib.sha256(canonical.encode("utf-8")).digest()`，取前 8 字节按大端无符号整数 `int.from_bytes(digest[:8], "big", signed=False)` 作为 `seed`；
   - 用 `rng = np.random.default_rng(seed)` 驱动所有噪声与粒子，并从 `rng` 在以下美学安全区间内采样宏观流场参数（确保相同文案永远复现同款纹理，不同文案呈现独特走势）：
     * `flow_angle` = `rng.uniform(0.38, 0.72)`
     * `warp_strength` = `rng.uniform(1.65, 2.05)`
     * `vein_freq` = `rng.uniform(11.0, 14.5)`
     * `slope_tilt` = `rng.uniform(0.14, 0.34)`
   - 运行结束后打印输出路径、分辨率与实际使用的 `seed`。

================================================================
二、多主题非单调色带配置（THEMES）
================================================================
使用 `Theme` dataclass 统一管理 5 套主题，每套含 12 段非单调色带（注意第 8 个控制点 `0.78` 为暗色折痕谷底，用于制造颜料折叠棱线，严禁改写为单调递亮渐变）：

1. `obsidian_gold`（黑曜石与流金，eyebrow_prefix `"OBSIDIAN & LIQUID GOLD"`）：
   - bg_left `(9,12,20)`, bg_mid `(12,16,26)`, dark_vein `(15,18,26)`, bright_vein `(235,194,118)`, glitter `(252,228,172)`
   - stops: `[(0.00,(9,12,20)), (0.28,(13,17,27)), (0.43,(23,27,37)), (0.52,(42,33,24)), (0.59,(86,58,27)), (0.66,(138,95,41)), (0.73,(186,136,63)), (0.78,(108,72,32)), (0.83,(172,125,55)), (0.89,(220,178,102)), (0.95,(240,210,146)), (1.00,(248,228,180))]`
   - text_accent `(212,190,148,240)`, text_title `(247,247,245,255)`, text_subtitle `(232,220,196,245)`, rule_color `(186,146,86,210)`

2. `emerald_jade`（苍翠翡翠与玉光，eyebrow_prefix `"EMERALD & LIQUID JADE"`）：
   - bg_left `(7,17,14)`, bg_mid `(10,24,20)`, dark_vein `(10,20,17)`, bright_vein `(164,222,188)`, glitter `(224,248,232)`
   - stops: `[(0.00,(7,17,14)), (0.28,(10,24,20)), (0.43,(16,38,32)), (0.52,(22,58,46)), (0.59,(34,92,69)), (0.66,(56,134,98)), (0.73,(96,176,132)), (0.78,(42,104,78)), (0.83,(88,166,124)), (0.89,(148,212,172)), (0.95,(198,236,208)), (1.00,(228,248,232))]`
   - text_accent `(172,208,188,240)`, text_title `(244,248,246,255)`, text_subtitle `(206,228,216,245)`, rule_color `(122,178,146,210)`

3. `sapphire_silver`（深海蓝宝石与铂银，eyebrow_prefix `"ABYSSAL & LIQUID SILVER"`）：
   - bg_left `(7,11,23)`, bg_mid `(11,18,36)`, dark_vein `(11,16,30)`, bright_vein `(196,218,244)`, glitter `(236,244,255)`
   - stops: `[(0.00,(7,11,23)), (0.28,(11,18,36)), (0.43,(18,30,56)), (0.52,(28,48,86)), (0.59,(46,78,130)), (0.66,(76,114,168)), (0.73,(124,158,204)), (0.78,(54,86,136)), (0.83,(118,152,198)), (0.89,(176,202,232)), (0.95,(216,230,246)), (1.00,(240,246,254))]`
   - text_accent `(182,200,224,240)`, text_title `(246,248,252,255)`, text_subtitle `(212,224,240,245)`, rule_color `(140,168,206,210)`

4. `crimson_rosegold`（熔岩赤铜与玫瑰金，eyebrow_prefix `"CRIMSON & ROSE GOLD"`）：
   - bg_left `(18,8,11)`, bg_mid `(27,12,17)`, dark_vein `(22,10,14)`, bright_vein `(240,184,166)`, glitter `(254,224,212)`
   - stops: `[(0.00,(18,8,11)), (0.28,(27,12,17)), (0.43,(46,18,25)), (0.52,(74,26,32)), (0.59,(116,44,46)), (0.66,(158,76,68)), (0.73,(198,118,102)), (0.78,(122,52,48)), (0.83,(186,108,92)), (0.89,(226,162,142)), (0.95,(244,204,188)), (1.00,(252,228,218))]`
   - text_accent `(218,178,166,240)`, text_title `(248,244,243,255)`, text_subtitle `(234,212,206,245)`, rule_color `(198,134,118,210)`

5. `amethyst_pearl`（幽紫晶石与珠光银紫，eyebrow_prefix `"AMETHYST & LIQUID PEARL"`）：
   - bg_left `(13,8,21)`, bg_mid `(21,13,34)`, dark_vein `(18,11,28)`, bright_vein `(224,198,242)`, glitter `(248,238,255)`
   - stops: `[(0.00,(13,8,21)), (0.28,(21,13,34)), (0.43,(35,22,56)), (0.52,(56,34,86)), (0.59,(88,54,126)), (0.66,(124,84,164)), (0.73,(162,124,198)), (0.78,(96,62,134)), (0.83,(154,116,190)), (0.89,(198,170,224)), (0.95,(232,216,244)), (1.00,(248,240,254))]`
   - text_accent `(202,184,222,240)`, text_title `(248,246,250,255)`, text_subtitle `(226,214,238,245)`, rule_color `(168,140,200,210)`

================================================================
三、程序化流体矿脉纹理合成算法（严格照公式执行）
================================================================
1. 基础噪声原语：
   - `perlin_noise_2d`：256 大小随机置换表 + 单位圆随机梯度向量 + 五次平滑曲线 `t*t*t*(t*(t*6 - 15) + 10)` + 双线性插值。
   - `fbm_2d`：多八度累加 Perlin 噪声（默认 `lacunarity=2.05`, `gain=0.5`）。
   - `ridged_fbm_2d`：脊状分形噪声，每层执行 `n = 1.0 - abs(perlin); n = n * n`（`lacunarity=2.15`, `gain=0.52`）。

2. 坐标系与两级域扭曲（Domain Warping）：
   - `aspect = width / height`，`gx, gy = meshgrid(linspace(0, aspect, width), linspace(0, 1, height))`，`nx = gx / aspect`, `ny = gy`。
   - 各向异性斜向拉伸：
     `px = (gx * cos(flow_angle) - gy * sin(flow_angle)) * 1.9`
     `py = (gx * sin(flow_angle) + gy * cos(flow_angle)) * 1.25`
   - 一级流场：`qx = fbm_2d(px + 1.3, py + 2.7, octaves=4)`，`qy = fbm_2d(px + 5.9, py + 0.8, octaves=4)`
   - 二级折叠流场：`rx = fbm_2d(px + warp_strength*qx + 3.1, py + warp_strength*qy + 7.4, octaves=5)`，`ry = fbm_2d(px + warp_strength*qx + 8.2, py + warp_strength*qy + 2.3, octaves=5)`
   - 高频紊流与矿脉脊线：
     `fine = fbm_2d(px * 2.8 + 2.3 * rx, py * 2.8 + 2.3 * ry, octaves=5)`
     `ridge = ridged_fbm_2d(px * 1.5 + 1.9 * rx, py * 1.5 + 1.9 * ry, octaves=4)`

3. 层理上色与锐利矿脉雕刻：
   - `macro_slope = 1.28 * nx + slope_tilt * ny - 0.54`
   - `strata = macro_slope + 0.52 * rx + 0.25 * ry + 0.16 * fine`
   - `strata_wave = strata + 0.055 * sin(strata * vein_freq + 2.4 * fine)`
   - `t_base = clip((strata_wave + 0.12) / 1.10, 0, 1)`，用分段线性插值映射到 `theme.stops` 得到 `rgb`。
   - 暗色裂隙雕刻（仅出现在 `nx > 0.38`）：
     `dark_cut = exp(-((sin(strata * (vein_freq + 1.5) + 2.1 * fine) + 0.30) / 0.16)^2) * clip((nx - 0.38) * 2.2, 0, 1) * (0.5 + 0.5 * clip(ridge, 0, 1))`
     以 `0.58 * dark_cut` 混入 `theme.dark_vein`。
   - 锐利亮金属细脉（从 `nx > 0.28` 突破暗部过渡带）：
     `sharp_vein = exp(-((sin(strata * vein_freq + 1.9 * ridge + 1.3 * fine) - 0.78) / 0.10)^2)`
     `dust_vein = exp(-((sin(strata * (vein_freq * 1.7) - 2.0 * rx) - 0.82) / 0.11)^2)`
     `vein_mask = clip(0.80 * sharp_vein + 0.50 * dust_vein, 0, 1) * clip((nx - 0.28) * 2.3, 0, 1) * clip((1.05 - nx) * 2.8 + 0.30, 0, 1) * clip(ridge * 1.4, 0, 1)`
     以 `0.85 * vein_mask` 混入 `theme.bright_vein`。

4. 云母闪粉、方向光浮雕与有机左遮罩：
   - 金属存在度：`metallic_presence = clip(clip((t_base - 0.48) * 2.2, 0, 1) + 0.95 * vein_mask, 0, 1) * clip((nx - 0.28) * 2.5, 0, 1)`
   - 云母颗粒：`micro_noise = rng.random((height, width))`；`speckle_bright = (micro_noise > 0.962) * rng.uniform(0.35, 0.95)`；`speckle_mid = clip((micro_noise - 0.58) / 0.42, 0, 1) * 0.18`；`glitter = (speckle_bright * 0.52 + speckle_mid) * metallic_presence`，向 `theme.glitter` 提亮。
   - 高度场梯度浮雕：`height_field = 0.55 * strata_wave + 0.25 * ridge + 0.20 * fine + 0.12 * vein_mask`，`dy, dx = np.gradient(height_field)`，`light_norm = clip((-0.65 * dx - 0.55 * dy) * 16.0, -0.32, 0.42)`，乘以 `clip(metallic_presence * 0.85 + 0.15, 0.15, 1.0)` 调制 `rgb` 明暗。
   - 左侧有机黑曜石融合遮罩（严禁使用纯黑 `#000000` 与直线竖直渐隐）：
     `backdrop` 由 `theme.bg_left` 渐变至 `theme.bg_mid`（`clip(nx / 0.48, 0, 1)`）；
     `mask_coord = (nx - 0.26 + 0.05 * qx) / 0.32`，经 `smoothstep`（`r*r*(3 - 2*r)`）混合 `backdrop` 与 `rgb`，最后叠加标准差 `0.007` 的全图高斯胶片微颗粒。

================================================================
四、2K 16:9 高精度排版规范（scale = width / 1920.0）
================================================================
1. 字体优先级（macOS 环境优先，跨平台回退）：
   - 英文无衬线：`Avenir Next.ttc` (Medium/Regular) -> `HelveticaNeue.ttc`
   - 主标题粗宋体：`Songti.ttc` index 0 (`Songti SC Black`) -> index 1 (`Bold`)
   - 副标题细宋体：`Songti.ttc` index 6 (`Songti SC Regular`) -> index 4 (`STSong`)
2. 自定义字距排版（`draw_tracked_text`）：逐字符绘制并累加 `draw.textlength(ch, font) + tracking`，返回文本总宽度。
3. 视觉层级与定位（`margin_x = 110 * scale`）：
   - 刊头：`y = 118 * scale`，字号 `33 * scale`，字距 `2.4 * scale`，颜色 `theme.text_accent`。
   - 主标题：`x = margin_x - 4 * scale`，起始 `y = 240 * scale`，基准字号 `202 * scale`，行距 `216 * scale`，字距 `3.0 * scale`，颜色 `theme.text_title`；若单行字数 > 4 个汉字，按 `202 * scale * (4 / max_chars_in_line)` 微缩字号或调整字距，保证主标题右边缘不超过画布 `0.48 * width` 且严禁拆词断行。
   - 副标题：`y = title_y + len(lines) * line_step + 32 * scale`，字号 `48 * scale`，字距 `1.8 * scale`，颜色 `theme.text_subtitle`，记录其渲染宽度 `sub_width`。
   - 细分割线：`y = 880 * scale`，从 `margin_x` 画至 `margin_x + max(sub_width, 640 * scale)`，线宽 `max(2, int(2.5 * scale))`，颜色 `theme.rule_color`。
   - 页脚：`y = 926 * scale`，字号 `33 * scale`，字距 `2.6 * scale`，颜色 `theme.text_accent`。
4. 柔和文字阴影合成：
   - 对文字透明图层做半径 `max(1, int(3 * scale))` 的高斯模糊，将 RGB 设为 `(8, 8, 8)`、Alpha 乘以 `0.35`，先与背景做 `alpha_composite`，再叠加清晰文字图层输出 `quality=95` 的 RGB PNG。
