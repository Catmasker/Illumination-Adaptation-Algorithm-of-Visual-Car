"""
测试图像生成器 — Generate Illumination Test Data
==================================================
生成合成道路场景，模拟5种典型光照条件，用于验证光照自适应算法。

生成场景:
  1. normal       - 正常光照（基准）
  2. overexposed  - 强光过曝（正午太阳直射）
  3. underexposed - 弱光欠曝（黄昏/夜间）
  4. mixed        - 混合光照（林荫道阴影 + 阳光斑块）
  5. glare        - 眩光（对向远光灯直射）

每张图像 640x480 像素，模拟车载前视摄像头视角。
"""

import os
import cv2
import numpy as np
from typing import List, Tuple


# ====================================================================
#  基础道路场景生成
# ====================================================================

def _create_road_mask(shape: Tuple[int, int]) -> Tuple[np.ndarray, float, float]:
    """
    生成道路区域的透视掩码。

    道路为梯形：底部宽，顶部（地平线处）窄，模拟透视效果。

    Args:
        shape: (H, W)

    Returns:
        (mask, horizon_y, vanishing_x)
        mask: bool 矩阵，True 表示道路区域
        horizon_y: 地平线 y 坐标
        vanishing_x: 消隐点 x 坐标
    """
    h, w = shape[:2]
    horizon_y = h // 3          # 地平线在 y=160
    cx = w // 2                  # 图像中心

    # 道路宽度（像素）
    road_width_bottom = int(w * 0.78)   # 底部道路宽度
    road_width_top = int(w * 0.16)      # 地平线处道路宽度

    road_vertices = np.array([
        [cx - road_width_top // 2, horizon_y],
        [cx + road_width_top // 2, horizon_y],
        [cx + road_width_bottom // 2, h - 1],
        [cx - road_width_bottom // 2, h - 1],
    ], dtype=np.int32)

    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [road_vertices], 1)

    return mask.astype(bool), horizon_y, cx


def _lane_x(y: int, horizon_y: int, h: int, cx: int,
            road_frac: float) -> int:
    """
    计算车道线上某一点的 x 坐标（考虑透视）。

    Args:
        y: 当前行 y 坐标
        horizon_y: 地平线 y 坐标
        h: 图像高度
        cx: 消隐点 x 坐标（道路中心）
        road_frac: 相对道路宽度的比例 (0~1)，0=左边缘，1=右边缘

    Returns:
        该行上车道的 x 坐标
    """
    if y <= horizon_y:
        return cx  # 地平线以上全汇聚到中心
    t = (y - horizon_y) / (h - horizon_y)  # 0~1, 从地平线到底部
    # 底部位置 = 中心偏左/右
    offset_bottom = int((2 * road_frac - 1) * cx * 0.65)
    offset_top = int((2 * road_frac - 1) * cx * 0.08)
    offset = offset_top + (offset_bottom - offset_top) * t
    return cx + offset


def generate_base_road(
    width: int = 640, height: int = 480,
    add_noise: bool = True
) -> np.ndarray:
    """
    生成基础道路场景（不含光照特效）。

    包含：
      - 天空（淡蓝）
      - 路侧（绿色/棕色）
      - 路面（深灰色沥青）
      - 左车道线（白色实线）
      - 右车道线（白色实线）
      - 中心线（黄色虚线）
      - 道路纹理（轻微高斯噪声）

    Args:
        width, height: 图像尺寸
        add_noise: 是否添加道路纹理噪声

    Returns:
        BGR 图像
    """
    img = np.zeros((height, width, 3), dtype=np.uint8)
    mask, horizon_y, cx = _create_road_mask((height, width))

    # ---- 天空 ----
    sky_color = (180, 200, 220)  # BGR 淡蓝
    img[:horizon_y, :] = sky_color

    # ---- 路侧（非道路区域） ----
    side_color = (55, 105, 55)   # BGR 绿色
    img[horizon_y:, :] = side_color
    img[horizon_y:, :] = side_color

    # ---- 路面 ----
    road_base = 78               # 基础灰度
    if add_noise:
        # 添加沥青纹理
        texture = np.random.randn(height, width).astype(np.float32) * 6
        road_pixels = np.clip(road_base + texture[mask], 40, 120).astype(np.uint8)
    else:
        road_pixels = np.full(mask[mask].shape, road_base, dtype=np.uint8)

    for c in range(3):
        channel = img[:, :, c].astype(np.float32)
        channel[mask] = road_pixels.astype(float)
        img[:, :, c] = np.clip(channel, 0, 255).astype(np.uint8)

    # ---- 车道线 ----
    line_color = (255, 255, 255)  # 白色
    center_color = (180, 220, 255)  # BGR 淡黄

    # 左车道线: road_frac=0.18 (左边缘向内)
    pts_left = []
    for y in range(horizon_y, height):
        x = _lane_x(y, horizon_y, height, cx, 0.18)
        pts_left.append((x, y))
    pts_left = np.array(pts_left, dtype=np.int32)

    # 右车道线: road_frac=0.82
    pts_right = []
    for y in range(horizon_y, height):
        x = _lane_x(y, horizon_y, height, cx, 0.82)
        pts_right.append((x, y))
    pts_right = np.array(pts_right, dtype=np.int32)

    # 画车道线（用多边形确保每条线粗细一致）
    def draw_lane_line(img, pts, color, thickness):
        for i in range(1, len(pts)):
            cv2.line(img, tuple(pts[i-1]), tuple(pts[i]), color, thickness)

    draw_lane_line(img, pts_left, line_color, 6)
    draw_lane_line(img, pts_right, line_color, 6)

    # ---- 中心虚线 ----
    dash_len = 25   # 每段虚线长度
    gap_len = 20    # 间隔长度
    y = horizon_y + 5
    while y < height - 5:
        y_end = min(y + dash_len, height - 5)
        x_start = _lane_x(y, horizon_y, height, cx, 0.50)
        x_end = _lane_x(y_end, horizon_y, height, cx, 0.50)
        cv2.line(img, (int(x_start), int(y)),
                 (int(x_end), int(y_end)), center_color, 4)
        y += dash_len + gap_len

    return img


# ====================================================================
#  光照效果叠加
# ====================================================================

def apply_normal(img: np.ndarray) -> np.ndarray:
    """正常光照：不做额外处理，仅保留基础场景。"""
    return img.copy()


def apply_overexposed(img: np.ndarray, factor: float = 2.0) -> np.ndarray:
    """
    过曝效果（强光直射）。

    模拟正午太阳直射：
      - 全局亮度倍增后截断
      - 高光区域轻微泛白（模糊光晕）
      - 整体对比度降低

    Args:
        img: 输入 BGR 图像
        factor: 亮度倍增系数 (默认2.0)

    Returns:
        过曝图像
    """
    # 亮度倍增
    bright = img.astype(np.float32) * factor
    bright = np.clip(bright, 0, 255).astype(np.uint8)

    # 模拟镜头光晕（中心高亮扩散）
    h, w = img.shape[:2]
    center = (w // 2, h // 2)
    Y, X = np.ogrid[:h, :w]
    dist = np.sqrt((X - center[0]) ** 2 + (Y - center[1]) ** 2)
    glow = np.clip(1 - dist / max(h, w) * 1.5, 0, 1) * 60
    glow = glow.astype(np.float32)

    # 在明亮区域叠加光晕
    gray = cv2.cvtColor(bright, cv2.COLOR_BGR2GRAY)
    bright_mask = gray > 150
    for c in range(3):
        channel = bright[:, :, c].astype(np.float32)
        channel[bright_mask] = np.clip(channel[bright_mask] + glow[bright_mask], 0, 255)
        bright[:, :, c] = channel.astype(np.uint8)

    return bright


def apply_underexposed(
    img: np.ndarray, factor: float = 0.25, noise_std: float = 12
) -> np.ndarray:
    """
    欠曝效果（弱光环境）。

    模拟黄昏/夜间：
      - 全局亮度大幅降低
      - 传感器噪声增强
      - 颜色饱和度降低

    Args:
        img: 输入 BGR 图像
        factor: 亮度衰减系数 (默认0.25)
        noise_std: 高斯噪声标准差 (默认12)

    Returns:
        欠曝图像
    """
    # 亮度衰减
    dark = img.astype(np.float32) * factor
    dark = np.clip(dark, 0, 255)

    # 传感器噪声
    noise = np.random.randn(*dark.shape).astype(np.float32) * noise_std
    dark = np.clip(dark + noise, 0, 255).astype(np.uint8)

    return dark


def apply_mixed_lighting(
    img: np.ndarray, shadow_factor: float = 0.35,
    bright_factor: float = 1.8, transition_width: float = 0.15
) -> np.ndarray:
    """
    混合光照效果（阴影 + 强光斑块）。

    模拟林荫道：
      - 左半部分为阴影区（暗）
      - 右半部分为阳光直射区（亮）
      - 中间有平滑过渡带
      - 额外叠加一些小型斑驳阴影

    Args:
        img: 输入 BGR 图像
        shadow_factor: 阴影区亮度比例 (默认0.35)
        bright_factor: 亮区亮度比例 (默认1.8)
        transition_width: 过渡带宽 (占图像宽度的比例, 默认0.15)

    Returns:
        混合光照图像
    """
    h, w = img.shape[:2]
    result = img.astype(np.float32)

    # 主阴影-阳光渐变
    tw = int(w * transition_width)
    shadow_end = w // 3                    # 阴影结束位置
    bright_start = shadow_end + tw         # 亮区开始位置

    for x in range(w):
        if x < shadow_end:
            ratio = shadow_factor
        elif x > bright_start:
            ratio = bright_factor
        else:
            # 平滑过渡
            t = (x - shadow_end) / tw
            ratio = shadow_factor + (bright_factor - shadow_factor) * t
        result[:, x, :] *= ratio

    # 模拟树影斑驳（随机小阴影块）
    num_spots = 12
    for _ in range(num_spots):
        sx = np.random.randint(0, w - 40)
        sy = np.random.randint(150, h - 40)
        sw = np.random.randint(30, 80)
        sh = np.random.randint(20, 60)
        # 用椭圆模拟阴影斑
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.ellipse(mask, (sx, sy), (sw, sh), 0, 0, 360, 1, -1)
        spot_factor = np.random.uniform(0.3, 0.6)
        for c in range(3):
            result[:, :, c][mask == 1] *= spot_factor

    return np.clip(result, 0, 255).astype(np.uint8)


def apply_glare(
    img: np.ndarray, glare_strength: float = 2.5,
    glare_radius: float = 0.2
) -> np.ndarray:
    """
    眩光效果（对向车辆远光灯）。

    模拟夜间会车：
      - 光源位置略偏下/中
      - 强烈的径向光晕，中心过曝
      - 周围区域被"洗白"
      - 模拟镜头 flare

    Args:
        img: 输入 BGR 图像
        glare_strength: 眩光强度 (默认2.5)
        glare_radius: 光晕半径 (占图像宽度的比例, 默认0.2)

    Returns:
        眩光图像
    """
    h, w = img.shape[:2]
    result = img.astype(np.float32)

    # 眩光光源位置（略偏右下，模拟对向车灯）
    gx = int(w * 0.55)
    gy = int(h * 0.45)

    # 径向距离图
    Y, X = np.ogrid[:h, :w]
    dist = np.sqrt((X - gx) ** 2 + (Y - gy) ** 2)
    max_dist = max(h, w) * 0.5

    # 光晕强度（高斯型衰减）
    glare_mask = np.exp(-dist / (glare_radius * max_dist))
    glare_mask = np.clip(glare_mask, 0, 1)

    # 中心区域过曝
    center_mask = dist < (glare_radius * max_dist * 0.3)

    # 应用到图像
    for c in range(3):
        # 整体亮度增加，越靠近光源越亮
        result[:, :, c] += glare_mask * glare_strength * 50

    # 中心区域强制过曝（白化）
    result[center_mask] = np.clip(result[center_mask] * 1.5, 0, 255)

    # 模拟镜头色散（轻微偏蓝/偏紫）
    result[:, :, 2] = np.clip(result[:, :, 2] + glare_mask * 15, 0, 255)  # 蓝通道

    return np.clip(result, 0, 255).astype(np.uint8)


# ====================================================================
#  批量生成
# ====================================================================

def generate_all_scenes(
    output_dir: str = 'test_data',
    variants_per_scene: int = 3,
    seed: int = 42
) -> List[str]:
    """
    生成所有光照场景的测试图像。

    Args:
        output_dir: 输出目录
        variants_per_scene: 每个场景的变体数量（不同参数）
        seed: 随机种子

    Returns:
        生成的文件路径列表
    """
    np.random.seed(seed)
    os.makedirs(output_dir, exist_ok=True)

    # 基本场景（不同随机种子生成不同纹理/虚线位置）
    base_images = []
    for v in range(variants_per_scene):
        np.random.seed(seed + v * 100)
        base = generate_base_road(640, 480)
        base_images.append(base)

    scene_generators = {
        'normal': [
            (apply_normal, {}),
        ],
        'overexposed': [
            (apply_overexposed, {'factor': 1.8}),
            (apply_overexposed, {'factor': 2.2}),
            (apply_overexposed, {'factor': 2.5}),
        ],
        'underexposed': [
            (apply_underexposed, {'factor': 0.30, 'noise_std': 10}),
            (apply_underexposed, {'factor': 0.20, 'noise_std': 14}),
            (apply_underexposed, {'factor': 0.15, 'noise_std': 18}),
        ],
        'mixed': [
            (apply_mixed_lighting, {'shadow_factor': 0.35, 'bright_factor': 1.8}),
            (apply_mixed_lighting, {'shadow_factor': 0.25, 'bright_factor': 2.0}),
            (apply_mixed_lighting, {'shadow_factor': 0.30, 'bright_factor': 2.2}),
        ],
        'glare': [
            (apply_glare, {'glare_strength': 2.0, 'glare_radius': 0.18}),
            (apply_glare, {'glare_strength': 2.8, 'glare_radius': 0.22}),
            (apply_glare, {'glare_strength': 3.5, 'glare_radius': 0.25}),
        ],
    }

    generated_files = []

    for scene_name, generators in scene_generators.items():
        scene_dir = os.path.join(output_dir, scene_name)
        os.makedirs(scene_dir, exist_ok=True)

        for variant_idx, (func, kwargs) in enumerate(generators):
            base_img = base_images[variant_idx % len(base_images)]
            result = func(base_img, **kwargs)

            filename = f'{scene_name}_{variant_idx:02d}.png'
            filepath = os.path.join(scene_dir, filename)
            cv2.imwrite(filepath, result)
            generated_files.append(filepath)

            print(f'  [✓] {filename} ({result.shape[1]}x{result.shape[0]})')

    return generated_files


if __name__ == '__main__':
    print('生成测试图像...')
    print('=' * 50)
    files = generate_all_scenes('test_data', variants_per_scene=3)
    print('=' * 50)
    print(f'共生成 {len(files)} 张测试图像')
    print('输出目录: test_data/')
    for f in files[:5]:
        print(f'  - {f}')
    if len(files) > 5:
        print(f'  ... 及其他 {len(files) - 5} 张')
