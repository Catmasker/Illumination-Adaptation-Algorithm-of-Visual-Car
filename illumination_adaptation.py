"""
光照自适应算法模块 - Illumination Adaptation Module
=====================================================
专注解决视觉智能小车在不同光照条件下的图像退化问题。

包含5个核心算法：
  ① IlluminationAssessor   - 光照条件感知器
  ② AdaptiveGrayscale      - 基于信息熵的自适应灰度化与去噪
  ③ FuzzyEnhancement       - 模糊逻辑局部对比度增强
  ④ AdaptiveSegmentation   - 自适应分割与改进Canny边缘检测
  ⑤ KalmanTemporalSmoother - 卡尔曼滤波时序容错

下游接口定义（只需对接，无需实现）：
  - 上游输入: BGR图像帧 (np.ndarray) + 可选光照传感器 lux 值
  - 下游输出: 字典包含增强灰度图、二值图、边缘图、置信度等

Author: Catmasker / 小鸡翅
"""

import cv2
import numpy as np
from typing import Dict, Tuple, Optional


# ====================================================================
#  工具函数
# ====================================================================

def find_histogram_valley(hist: np.ndarray, valley_range: Tuple[int, int] = (15, 240)) -> int:
    """
    在灰度直方图中找到"谷底"位置 —— 暗区(路面)与亮区(车道线)的分界。

    步骤：
      1. 对直方图进行高斯平滑，去除毛刺噪声
      2. 在指定范围内搜索最小值

    Args:
        hist: 灰度直方图，shape=(256,)
        valley_range: (min_val, max_val) 搜索范围，避开纯黑/纯白噪声

    Returns:
        valley: 谷底对应的灰度值 (0-255)
    """
    # 高斯平滑直方图
    kernel = cv2.getGaussianKernel(11, 2)
    hist_smooth = cv2.filter2D(hist.astype(np.float32), -1, kernel).flatten()

    lo, hi = valley_range
    search_segment = hist_smooth[lo:hi + 1]
    valley = lo + int(np.argmin(search_segment))
    return valley


def modified_median_filter(img: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    """
    改良极值中值滤波 —— 保护边缘的同时强力去噪。

    核心思想：
      - 若中心像素是窗口内的严格最大值或最小值 → 判定为噪声，替换为中值
      - 否则 → 判定为边缘/纹理，保留原值

    相比传统中值滤波，本方法不会模糊车道线的边缘。

    Args:
        img: 输入灰度图
        kernel_size: 滤波窗口大小（奇数，默认5）

    Returns:
        滤波后的图像
    """
    median = cv2.medianBlur(img, kernel_size)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
    local_min = cv2.erode(img, kernel)
    local_max = cv2.dilate(img, kernel)

    # 标记需要替换的像素
    is_extreme = (img == local_min) | (img == local_max)

    result = img.copy()
    result[is_extreme] = median[is_extreme]
    return result


# ====================================================================
#  ① 光照条件感知器 (Illumination Assessor)
# ====================================================================

class IlluminationAssessor:
    """
    光照条件感知器。

    功能：
      - 分析当前帧的亮度分布、对比度、饱和度、信息熵
      - 结合可选的光照传感器 lux 值，将光照分类为 4 种类型
      - 为后续算法模块提供决策依据

    光照类型：
      - normal      : 正常光照，直方图分布均匀
      - overexposed : 过曝（强光），大量像素饱和
      - underexposed: 欠曝（弱光），大量像素接近0
      - mixed       : 混合光照，高低对比度并存（阴影+强光斑）

    输入接口假设：
      - frame: BGR 图像 (H, W, 3)，由上游摄像头模块提供
      - lux_value: 可选的环境光照传感器读数，单位 lux
                   若未提供则仅基于图像分析
    """

    def assess(self, frame: np.ndarray, lux_value: Optional[float] = None) -> Dict:
        """
        分析当前帧的光照条件。

        Args:
            frame: BGR 图像 (H, W, 3)
            lux_value: 可选，环境光照传感器读数 (lux)

        Returns:
            Dict 包含:
            - 'lighting_type'     : str, 光照类型
            - 'mean_brightness'   : float, 平均亮度
            - 'std_brightness'    : float, 亮度标准差（对比度指标）
            - 'entropy'           : float, 信息熵
            - 'saturated_ratio'   : float, 饱和像素比例 (>245)
            - 'dark_ratio'        : float, 暗像素比例 (<10)
            - 'center_edge_ratio' : float, 中心区域与边缘的亮度比（眩光检测）
            - 'histogram'         : np.ndarray, 灰度直方图 (256,)
            - 'lux_value'         : float or None
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape[:2]
        total_pixels = h * w

        # 基础统计量
        mean_val = float(np.mean(gray))
        std_val = float(np.std(gray))

        # 直方图
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()

        # 信息熵: H = -Σ p(i)·log₂(p(i))
        hist_norm = hist / total_pixels
        entropy = float(-np.sum(hist_norm * np.log2(hist_norm + 1e-10)))

        # 饱和/暗像素比例
        saturated_ratio = float(np.sum(gray > 245) / total_pixels)
        dark_ratio = float(np.sum(gray < 10) / total_pixels)

        # 中心区域 vs 边缘亮度比（用于检测眩光）
        center_roi = gray[h//3:2*h//3, w//3:2*w//3]
        edge_mask = np.ones_like(gray, dtype=bool)
        edge_mask[h//3:2*h//3, w//3:2*w//3] = False
        center_mean = float(np.mean(center_roi))
        edge_mean = float(np.mean(gray[edge_mask]))
        center_edge_ratio = center_mean / max(edge_mean, 1.0)

        # 结合 lux 传感器（如果有）辅助判断
        has_lux_info = lux_value is not None

        # 分类光照类型
        lighting_type = self._classify(
            mean_val, std_val, saturated_ratio, dark_ratio,
            center_edge_ratio, lux_value, has_lux_info
        )

        return {
            'lighting_type': lighting_type,
            'mean_brightness': mean_val,
            'std_brightness': std_val,
            'entropy': entropy,
            'saturated_ratio': saturated_ratio,
            'dark_ratio': dark_ratio,
            'center_edge_ratio': center_edge_ratio,
            'histogram': hist,
            'lux_value': lux_value,
        }

    @staticmethod
    def _classify(
        mean: float, std: float,
        saturated: float, dark: float,
        center_edge_ratio: float,
        lux: Optional[float], has_lux: bool
    ) -> str:
        """
        根据统计量判断光照类型。

        决策树：
          1. lux 传感器超阈值 → 直接判定
          2. 图像饱和度过高且亮度高 → 过曝
          3. 图像亮度过低 → 欠曝
          4. 中心/边缘亮度比异常 + 高标准差 → 眩光
          5. 高标准差 → 混合光照
          6. 其余 → 正常
        """
        # ① lux 传感器
        if has_lux and lux is not None:
            if lux > 50000:
                return 'overexposed'
            elif lux < 50:
                return 'underexposed'

        # ② 混合光照检测（优先）：图像同时存在很亮和很暗的区域
        # 特征：高标准差 + 中等或偏高均值
        if std > 75:
            return 'mixed'
        if std > 55 and saturated > 0.05 and mean < 160:
            return 'mixed'

        # ③ 过曝检测：饱和像素比例高，或全局均值极高
        if saturated > 0.08 or mean > 200:
            return 'overexposed'
        if mean > 180 and saturated > 0.03:
            return 'overexposed'

        # ④ 欠曝检测：全局均值低，或暗像素比例高
        if mean < 50 or dark > 0.05:
            return 'underexposed'

        # ⑤ 眩光检测：中心区域显著亮于边缘（对向远光灯）
        if center_edge_ratio > 1.5 and std > 45:
            return 'overexposed'

        # ⑥ 正常
        return 'normal'

    @staticmethod
    def get_lux_hint(lighting_type: str) -> str:
        """返回每个光照类型的典型 lux 范围，供论文参考。"""
        hints = {
            'normal': '5000–50000 lux (阴天~晴天阴影下)',
            'overexposed': '> 50000 lux (正午太阳直射)',
            'underexposed': '< 50 lux (黄昏/夜间)',
            'mixed': '动态变化 (林荫道/隧道口等)',
        }
        return hints.get(lighting_type, 'unknown')


# ====================================================================
#  ② 基于信息熵的自适应灰度化与去噪 (Adaptive Grayscale & Denoising)
# ====================================================================

class AdaptiveGrayscale:
    """
    基于最大信息熵的自适应灰度化 + 改良中值滤波。

    核心策略：
      1. 对同一帧用多种灰度化方法（分量法/最大值法/平均值法/加权平均法）
         分别转换，计算每种结果的信息熵
      2. 选取使信息熵最大的方法 —— 确保保留最丰富的纹理细节
      3. 对结果应用改良极值中值滤波，保护边缘同时去噪

    参考：论文 §2 "基于信息熵的动态灰度化理论体系"
    """

    # 四种灰度化方法
    METHODS = {
        'R_channel':    lambda r, g, b: r,
        'G_channel':    lambda r, g, b: g,
        'B_channel':    lambda r, g, b: b,
        'max':          lambda r, g, b: np.maximum(np.maximum(r, g), b),
        'average':      lambda r, g, b: (r.astype(np.float32) + g + b) / 3.0,
        'weighted':     lambda r, g, b: 0.299 * r + 0.587 * g + 0.114 * b,
    }

    # 各方法在论文中的代号，方便论文引用
    METHOD_LABELS = {
        'R_channel': '分量法 (R)',
        'G_channel': '分量法 (G)',
        'B_channel': '分量法 (B)',
        'max':       '最大值法',
        'average':   '平均值法',
        'weighted':  '加权平均法',
    }

    def __init__(self, use_modified_median: bool = True):
        self.use_denoise = use_modified_median
        self._last_best_method = 'weighted'  # 缓存上一次的最优方法

    def process(self, frame: np.ndarray, lighting_info: Dict) -> Tuple[np.ndarray, str]:
        """
        执行自适应灰度化。

        Args:
            frame: BGR 图像
            lighting_info: IlluminationAssessor 的输出

        Returns:
            (gray_image, best_method_name)
        """
        b, g, r = cv2.split(frame)

        # 在光照突变或首帧时重新评估所有方法
        # 否则沿用上次的最优方法以节省算力
        reassess = (
            lighting_info['lighting_type'] in ('overexposed', 'underexposed', 'mixed')
            or self._last_best_method is None
        )

        if reassess:
            best_method = None
            max_entropy = -1.0
            best_gray = None

            for name, func in self.METHODS.items():
                gray = func(r, g, b)
                gray_u8 = np.clip(gray, 0, 255).astype(np.uint8)
                entropy = self._compute_entropy(gray_u8)

                if entropy > max_entropy:
                    max_entropy = entropy
                    best_method = name
                    best_gray = gray_u8

            self._last_best_method = best_method
        else:
            func = self.METHODS[self._last_best_method]
            best_gray = np.clip(func(r, g, b), 0, 255).astype(np.uint8)
            best_method = self._last_best_method

        # 应用改良中值滤波去噪
        if self.use_denoise:
            best_gray = modified_median_filter(best_gray)

        return best_gray, best_method

    @staticmethod
    def _compute_entropy(gray: np.ndarray) -> float:
        """计算灰度图的信息熵。"""
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
        hist_norm = hist / hist.sum()
        return -float(np.sum(hist_norm * np.log2(hist_norm + 1e-10)))

    def get_method_label(self, method_name: str) -> str:
        """获取方法的中文/描述性名称。"""
        return self.METHOD_LABELS.get(method_name, method_name)


# ====================================================================
#  ③ 模糊逻辑局部对比度增强 (Fuzzy Logic Contrast Enhancement)
# ====================================================================

class FuzzyEnhancement:
    """
    模糊逻辑局部对比度增强。

    核心思想：
      在混合光照场景（阴影 + 强光并存）中，图像的直方图呈现多峰分布。
      本算法通过找到直方图的"谷底"作为模糊分割阈值，对暗区和亮区
      分别施加不同的非线性映射，使车道线边缘与路面背景的对比度最大化。

    映射策略：
      - 暗区（路面/阴影）: gamma < 1 非线性拉伸，压抑无用背景细节
      - 亮区（车道线/强光）: gamma > 1 非线性压缩，拉大车道线与路面的落差
      - 过渡区: 平滑衔接，防止拼接伪影

    实现方式：查表法 (LUT)，确保实时性 O(1) 每像素。

    参考：论文 §3 "面向局部阴影与强光斑的模糊逻辑对比度增强技术"
    """

    def __init__(self, gamma_dark: float = 0.6, gamma_bright: float = 2.0):
        """
        Args:
            gamma_dark   : 暗区拉伸系数 (< 1 增强暗部细节)
            gamma_bright : 亮区拉伸系数 (> 1 增强亮部对比)
        """
        self.gamma_dark = gamma_dark
        self.gamma_bright = gamma_bright

    def process(self, gray: np.ndarray, lighting_info: Dict) -> np.ndarray:
        """
        对灰度图执行模糊逻辑增强。

        仅在 mixed（混合光照）和 underexposed（欠曝）模式下激活，
        正常和过曝模式跳过增强以保留原始信息。

        Args:
            gray: 灰度图 (H, W) uint8
            lighting_info: 光照分析结果

        Returns:
            增强后的灰度图
        """
        ltype = lighting_info['lighting_type']

        # 仅在需要增强的场景下激活
        if ltype == 'normal':
            return gray
        if ltype == 'overexposed':
            # 过曝时降低亮部拉伸强度，防止信息继续丢失
            return self._apply_lut(gray, valley=180, gamma_dark=0.8, gamma_bright=1.3)

        # mixed / underexposed 场景：找到谷底并执行增强
        hist = lighting_info['histogram']
        valley = find_histogram_valley(hist)

        # 对 underexposed，如果谷底检测异常则用自适应低值
        if ltype == 'underexposed':
            valley = min(valley, 60)  # 弱光下谷底偏低

        if ltype == 'mixed':
            gamma_d = self.gamma_dark
            gamma_b = self.gamma_bright
        else:
            # underexposed: 弱增强，防止过度拉伸导致噪声放大
            gamma_d = 0.8
            gamma_b = 1.5

        return self._apply_lut(gray, valley, gamma_d, gamma_b)

    @staticmethod
    def _apply_lut(
        gray: np.ndarray, valley: int,
        gamma_dark: float, gamma_bright: float
    ) -> np.ndarray:
        """
        使用查表法进行非线性灰度映射。

        映射曲线为分段幂函数，在 valley 处分界。
        """
        lut = np.zeros(256, dtype=np.uint8)
        valley = max(1, min(valley, 254))  # 防止除零

        for i in range(256):
            if i < valley:
                # 暗区: 幂函数拉伸 (gamma < 1 → 提高暗部对比度)
                norm = i / valley
                lut[i] = np.clip(int(valley * (norm ** gamma_dark)), 0, 255)
            else:
                # 亮区: 幂函数压缩+拉伸 (gamma > 1 → 拉开亮部差距)
                norm = (i - valley) / (255 - valley)
                lut[i] = np.clip(
                    int(valley + (255 - valley) * (norm ** gamma_bright)),
                    0, 255
                )

        return cv2.LUT(gray, lut)

    @staticmethod
    def get_curve_description(gamma_dark: float, gamma_bright: float) -> str:
        """返回映射曲线的描述，供论文使用。"""
        return (
            f"暗区 gamma={gamma_dark:.1f} (拉伸), "
            f"亮区 gamma={gamma_bright:.1f} (增强对比)"
        )


# ====================================================================
#  ④ 自适应分割与改进Canny边缘检测 (Adaptive Segmentation)
# ====================================================================

class AdaptiveSegmentation:
    """
    自适应分割与改进 Canny 边缘检测。

    包含两个子模块：
      A. Otsu自适应二值化 —— 根据当前帧灰度分布动态求解最优阈值
      B. 改进Canny边缘检测 —— 自适应阈值 + 高光伪轮廓消除

    参考：论文 §3-§4
    """

    def binarize(self, gray: np.ndarray, lighting_info: Dict) -> np.ndarray:
        """
        Otsu 自适应二值化。

        原理：遍历所有灰度级，寻找使前景(车道线)和背景(路面)
             类间方差最大的阈值 T*，实现自适应分割。

        数学推导：
            σ²_B = ω₀ ω₁ (μ₀ - μ₁)²
            T* = argmax σ²_B(T)

        OpenCV 内置实现，单帧约 4ms。

        Args:
            gray: 灰度图
            lighting_info: 光照信息

        Returns:
            二值图 (uint8: 0 或 255)
        """
        # 对于弱光图，先做轻微增强再二值化效果更好
        if lighting_info['lighting_type'] == 'underexposed':
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            gray_enhanced = clahe.apply(gray)
            _, binary = cv2.threshold(
                gray_enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )
        else:
            _, binary = cv2.threshold(
                gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )

        return binary

    def improved_canny(self, gray: np.ndarray, lighting_info: Dict) -> np.ndarray:
        """
        改进 Canny 边缘检测。

        改进点：
          1. 高低阈值继承自 Otsu 结果，自适应光照变化
             - high_thresh = T* (Otsu 最优阈值)
             - low_thresh  = T* / 2
          2. 伪轮廓消除：检测强光带形成的异常大面积连通域，
             用形态学区域填充消除"虚假双边缘"

        参考：论文 §4 "高光伪边缘消除与自适应Canny边缘检测改良机制"

        Args:
            gray: 灰度图
            lighting_info: 光照信息

        Returns:
            边缘图 (uint8: 0 或 255)
        """
        # 1. 自适应阈值
        otsu_thresh, _ = cv2.threshold(
            gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        high_thresh = max(otsu_thresh, 10)      # 防止阈值过低产生过多噪声
        low_thresh = max(high_thresh * 0.5, 5)

        # 2. 标准 Canny
        edges = cv2.Canny(gray, low_thresh, high_thresh)

        # 3. 伪轮廓消除（主要针对过曝/混合光照场景）
        if lighting_info['lighting_type'] in ('overexposed', 'mixed'):
            edges = self._remove_false_contours(edges, gray.shape)

        return edges

    @staticmethod
    def _remove_false_contours(edges: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
        """
        消除由强光带引起的虚假双边缘伪轮廓。

        检测策略：
          - 连通域分析
          - 若存在面积大、宽度远大于高度的连通域（水平光带特征）
          - 判定为伪轮廓并移除

        Args:
            edges: Canny 输出的边缘图
            shape: 原图尺寸 (H, W)

        Returns:
            清理后的边缘图
        """
        h, w = shape[:2]
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            edges, connectivity=8
        )

        # 如果连通域过多（噪声大），只过滤最明显的
        if num_labels > 200:
            # 仅过滤面积最大的前 5% 连通域
            areas = [(i, stats[i, cv2.CC_STAT_AREA]) for i in range(1, num_labels)]
            areas.sort(key=lambda x: x[1], reverse=True)
            top_n = max(1, len(areas) // 20)
            suspect_ids = [idx for idx, _ in areas[:top_n]]
        else:
            suspect_ids = range(1, num_labels)

        for i in suspect_ids:
            area = stats[i, cv2.CC_STAT_AREA]
            width = stats[i, cv2.CC_STAT_WIDTH]
            height = stats[i, cv2.CC_STAT_HEIGHT]

            # 高光伪轮廓特征：大面积 + 宽度显著大于高度（水平带状）
            min_area = h * w * 0.005   # 至少占图像的0.5%
            if area > min_area and width > 4 * height and width > w * 0.3:
                edges[labels == i] = 0

        return edges

    def process(self, gray: np.ndarray, lighting_info: Dict) -> Dict:
        """
        执行完整分割与边缘检测。

        Returns:
            Dict with 'binary' 和 'edge_map'
        """
        binary = self.binarize(gray, lighting_info)
        edges = self.improved_canny(gray, lighting_info)
        return {'binary': binary, 'edge_map': edges}


# ====================================================================
#  ⑤ 卡尔曼滤波时序容错 (Kalman Temporal Smoothing)
# ====================================================================

class KalmanTemporalSmoother:
    """
    卡尔曼滤波时序容错模块。

    功能：
      1. 对图像质量指标（亮度、对比度、置信度）做卡尔曼平滑
      2. 检测光照突变（如被远光灯直射、进入隧道），
         在短时"致盲"状态下进入推测模式
      3. 提供约 2-3 秒的盲推能力，输出平滑的预测值

    状态模型：
      - 状态向量 x = [brightness, contrast, confidence]^T
      - 采用随机游走模型 (A = I)
      - 当测量值与预测值偏差过大时，标记为遮挡事件

    参考：论文 §5 "车道线提取、局部遮挡补全与动态预测跟踪体系"

    下游接口（用于后续跟踪模块）：
      - 'smoothed_brightness' : float, 平滑后的亮度
      - 'smoothed_confidence' : float, 平滑后的置信度
      - 'in_occlusion'        : bool,  是否处于遮挡/失明模式
      - 'occlusion_frame_count': int,  连续遮挡帧数
      - 'predicted_metrics'   : Dict,  预测的下一帧指标
    """

    def __init__(self, process_noise: float = 0.01, measurement_noise: float = 0.1):
        """
        Args:
            process_noise: 过程噪声 Q（越大 → 越相信测量值）
            measurement_noise: 测量噪声 R（越大 → 越相信预测值）
        """
        # 3 个一维卡尔曼滤波器，分别处理 brightness, contrast, confidence
        self.Q = [process_noise] * 3      # 过程噪声
        self.R = [measurement_noise] * 3  # 测量噪声
        self.x = [0.0] * 3                # 状态估计
        self.P = [10.0] * 3               # 误差协方差

        self.initialized = False

        # 遮挡/失明状态
        self.in_occlusion = False
        self.occlusion_frame_count = 0
        self.max_occlusion_frames = 30  # 假设30帧 (约2-3秒 @ 10-15fps)
        self.occlusion_threshold = 0.5  # 置信度下降超过50%触发

        self._last_good_state = None

    def update(
        self, brightness: float, contrast: float, confidence: float
    ) -> Dict:
        """
        单步卡尔曼滤波更新。

        Args:
            brightness: 当前帧的平均亮度
            contrast: 当前帧的对比度（标准差）
            confidence: 当前帧的信号质量置信度 (0~1)

        Returns:
            平滑后的结果字典
        """
        z = [brightness, contrast, confidence]

        if not self.initialized:
            self.x = z.copy()
            self.P = [10.0] * 3
            self.initialized = True
            self._last_good_state = z.copy()
            return self._build_result(z, confidence)

        # ---- 检测遮挡/突变 ----
        confidence_drop = (self.x[2] - z[2]) / max(self.x[2], 1e-6)

        if confidence_drop > self.occlusion_threshold:
            self.in_occlusion = True
            self.occlusion_frame_count += 1

            if self.occlusion_frame_count <= self.max_occlusion_frames:
                # 遮挡初期：输出预测值（盲推），仅降低置信度
                x_est = self.x.copy()
                x_est[2] = max(0.1, self.x[2] * (1 - self.occlusion_frame_count * 0.03))
                self.x = x_est
                return self._build_result(x_est, x_est[2])
            else:
                # 遮挡太久：退出遮挡模式，接受测量值
                self.in_occlusion = False
                self.occlusion_frame_count = 0
        else:
            # 正常滑动更新
            if self.in_occlusion:
                self.in_occlusion = False
                self.occlusion_frame_count = 0

        # ---- 对每个维度独立执行一维卡尔曼更新 ----
        x_est = [0.0] * 3
        for i in range(3):
            # 预测 (A=1, 随机游走)
            x_pred = self.x[i]
            P_pred = self.P[i] + self.Q[i]

            # 更新
            k = P_pred / (P_pred + self.R[i])  # 卡尔曼增益
            innovation = z[i] - x_pred
            x_est[i] = x_pred + k * innovation
            self.P[i] = (1.0 - k) * P_pred

        self.x = x_est
        self._last_good_state = x_est.copy()

        return self._build_result(x_est, x_est[2])

    def _build_result(self, state: list, confidence: float) -> Dict:
        """构造返回结果。"""
        return {
            'smoothed_brightness': state[0],
            'smoothed_contrast':   state[1],
            'smoothed_confidence': state[2],
            'in_occlusion':        self.in_occlusion,
            'occlusion_frame_count': self.occlusion_frame_count,
            'predicted_brightness': state[0],
            'predicted_confidence': state[2],
        }

    def reset(self):
        """重置滤波器状态。"""
        self.initialized = False
        self.in_occlusion = False
        self.occlusion_frame_count = 0
        self._last_good_state = None
        self._prev_measurement = None


# ====================================================================
#  主调度管线 (IlluminationAdaptationPipeline)
# ====================================================================

class IlluminationAdaptationPipeline:
    """
    光照自适应算法主调度管线。

    整合 ①~⑤ 五个算法模块，按照以下流程处理每一帧：

        ┌──────────────┐
        │  输入图像帧   │ ◄── 来自摄像头或视频
        └──────┬───────┘
               ▼
        ╔══════════════════════════╗
        ║  ① IlluminationAssessor ║ 分析光照条件
        ╚══════════════════════════╝
               ▼
        ╔══════════════════════════╗
        ║  ② AdaptiveGrayscale    ║ 自适应灰度化 + 去噪
        ╚══════════════════════════╝
               ▼
        ╔══════════════════════════╗
        ║  ③ FuzzyEnhancement     ║ 模糊逻辑对比度增强 (按需)
        ╚══════════════════════════╝
               ▼
        ╔══════════════════════════╗
        ║  ④ AdaptiveSegmentation ║ Otsu二值化 + 改进Canny
        ╚══════════════════════════╝
               ▼
        ╔══════════════════════════╗
        ║  ⑤ KalmanSmoother       ║ 时序平滑 + 遮挡容错
        ╚══════════════════════════╝
               ▼
        ┌────────────────┐
        │  输出结果字典   │ ◄── 供下游车道线检测模块使用
        └────────────────┘

    下游接口输出说明（供车道线检测等模块使用）：
      - 'enhanced_gray'  : 增强后的灰度图，供边缘检测/特征提取
      - 'binary'         : Otsu 自适应二值图，供轮廓/直线检测
      - 'edge_map'       : 改进 Canny 边缘图，供霍夫变换等
      - 'confidence'     : 当前帧处理置信度，供决策模块判断是否可信
      - 'lighting_type'  : 当前光照类型，供后续模块调整参数
      - 'occlusion_mode' : 是否处于遮挡盲推模式
      - 'grayscale_method': 所选的灰度化方法名称
      - 'calman_state'   : 卡尔曼滤波的详细状态
    """

    def __init__(self):
        self.assessor = IlluminationAssessor()
        self.grayscale = AdaptiveGrayscale()
        self.enhancement = FuzzyEnhancement()
        self.segmentation = AdaptiveSegmentation()
        self.smoother = KalmanTemporalSmoother()

        self.frame_count = 0

    def process(
        self, frame: np.ndarray, lux_value: Optional[float] = None
    ) -> Dict:
        """
        对一帧图像执行完整的光照自适应处理。

        Args:
            frame: BGR 图像 (H, W, 3)
            lux_value: 可选，环境光照传感器读数 (lux)

        Returns:
            包含所有处理结果的字典
        """
        self.frame_count += 1

        # ---- 步骤 1: 光照条件感知 ----
        lighting_info = self.assessor.assess(frame, lux_value)

        # ---- 步骤 2: 自适应灰度化与去噪 ----
        gray, best_method = self.grayscale.process(frame, lighting_info)

        # ---- 步骤 3: 模糊逻辑对比度增强 ----
        gray_enhanced = self.enhancement.process(gray, lighting_info)

        # ---- 步骤 4: 自适应分割与改进Canny ----
        seg_results = self.segmentation.process(gray_enhanced, lighting_info)

        # ---- 步骤 5: 卡尔曼滤波时序平滑 ----
        # 计算当前帧的置信度（基于亮度分布质量）
        raw_confidence = self._compute_confidence(lighting_info)
        kalman_state = self.smoother.update(
            brightness=lighting_info['mean_brightness'],
            contrast=lighting_info['std_brightness'],
            confidence=raw_confidence,
        )

        # ---- 汇总输出 ----
        return {
            'enhanced_gray': gray_enhanced,
            'binary': seg_results['binary'],
            'edge_map': seg_results['edge_map'],
            'confidence': kalman_state['smoothed_confidence'],
            'lighting_type': lighting_info['lighting_type'],
            'occlusion_mode': kalman_state['in_occlusion'],
            'grayscale_method': best_method,
            'kalman_state': kalman_state,

            # 中间结果（供调试/论文用）
            '_lighting_info': lighting_info,
            '_raw_gray': gray,
            '_best_method': best_method,
        }

    @staticmethod
    def _compute_confidence(lighting_info: Dict) -> float:
        """
        计算当前帧的信号质量置信度。

        基于信息熵和亮度分布进行评估。
        信息熵越高 → 纹理越丰富 → 置信度越高。
        极端过曝/欠曝 → 熵低 → 置信度低。

        Returns:
            confidence: [0, 1] 越高表示越可靠
        """
        entropy = lighting_info['entropy']
        sat_ratio = lighting_info['saturated_ratio']
        dark_ratio = lighting_info['dark_ratio']

        # 正常图像的熵通常在 5~7.5 之间
        entropy_score = min(1.0, entropy / 7.0)

        # 极端过曝/欠曝惩罚
        penalty = 1.0 - min(1.0, sat_ratio + dark_ratio)

        confidence = entropy_score * penalty
        return float(np.clip(confidence, 0.05, 0.99))

    def reset_state(self):
        """重置时序状态（切换视频/场景时调用）。"""
        self.smoother.reset()
        self.frame_count = 0
        self.grayscale._last_best_method = 'weighted'


# ====================================================================
#  简便调用接口
# ====================================================================

def process_frame(
    frame: np.ndarray, pipeline: Optional[IlluminationAdaptationPipeline] = None,
    lux_value: Optional[float] = None
) -> Tuple[Dict, IlluminationAdaptationPipeline]:
    """
    简便的单帧处理接口。

    Args:
        frame: BGR 图像
        pipeline: 可复用的 pipeline 实例（为 None 时自动创建）
        lux_value: 可选光照传感器值

    Returns:
        (result_dict, pipeline_instance)
        保留 pipeline 实例以供后续帧继续使用。
    """
    if pipeline is None:
        pipeline = IlluminationAdaptationPipeline()
    result = pipeline.process(frame, lux_value)
    return result, pipeline


if __name__ == '__main__':
    print("光照自适应算法模块 — Illumination Adaptation Module")
    print("=" * 50)
    print("包含算法:")
    print("  ① IlluminationAssessor     - 光照条件感知器")
    print("  ② AdaptiveGrayscale        - 自适应灰度化与去噪")
    print("  ③ FuzzyEnhancement         - 模糊逻辑对比度增强")
    print("  ④ AdaptiveSegmentation     - 自适应分割与改进Canny")
    print("  ⑤ KalmanTemporalSmoother   - 卡尔曼滤波时序容错")
    print("=" * 50)
    print("用法: from illumination_adaptation import IlluminationAdaptationPipeline")
    print("      pipeline = IlluminationAdaptationPipeline()")
    print("      result = pipeline.process(frame)")
