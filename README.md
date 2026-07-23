# 视觉智能小车 — 光照自适应算法模块

## 📖 项目简介

本项目是智能小车视觉系统中的**光照自适应处理模块**，专注于解决视觉智能小车在不同光照条件下（强光过曝、弱光欠曝、阴影斑驳、对向眩光等）面临的图像质量退化与感知失效问题。

本模块是**独立的光照处理中间件**，可嵌入到完整的视觉感知管线（摄像头采集 → 光照自适应处理 → 车道线检测 → 控制决策）中使用。

---

## 🧠 核心算法

| 编号 | 算法名称 | 类名 | 解决的问题 |
|:---:|---------|------|-----------|
| ① | **光照条件感知器** | `IlluminationAssessor` | 分析图像统计量 + 可选lux传感器，将光照分类为过曝/欠曝/混合/正常 |
| ② | **自适应灰度化与去噪** | `AdaptiveGrayscale` | 6种灰度法并行计算 → 选取信息熵最大的方法 → 改良极值中值滤波去噪 |
| ③ | **模糊逻辑对比度增强** | `FuzzyEnhancement` | 直方图谷底定位 → 分段幂函数非线性映射 → 局部对比度恢复 |
| ④ | **自适应分割与改进Canny** | `AdaptiveSegmentation` | Otsu动态二值化 + 自适应Canny阈值 + 高光伪轮廓形态学消除 |
| ⑤ | **卡尔曼滤波时序容错** | `KalmanTemporalSmoother` | 3维一维卡尔曼平滑 + 置信度突变检测 + 约2-3秒盲推容错 |

---

## 📁 项目结构

```
智能车/
├── illumination_adaptation.py    # 核心算法模块（5个算法完整实现）
├── generate_test_data.py         # 合成测试图生成器
├── test_demo.py                  # 演示脚本
├── requirements.txt              # Python依赖
│
├── test_data/                    # 合成测试数据集（13张图，5种光照场景）
│   ├── normal/                   # 正常光照
│   ├── overexposed/              # 强光过曝
│   ├── underexposed/             # 弱光欠曝
│   ├── mixed/                    # 混合光照（阴影+强光）
│   └── glare/                    # 眩光（对向远光灯）
│
├── results/                      # 处理结果总览（21个文件）
│   ├── all_results.png           # 5场景×4列对比总览大图
│   ├── metrics.txt               # 量化指标表
│   ├── summary_*.png             # 各场景逐样本处理结果
│   └── compare_*.png             # 每张测试图的详细四格对比
│
└── 研究论文/                      # 论文产出（未上传）
    ├── paper.docx                # Word版论文
    ├── paper.pdf                 # PDF版论文
    ├── paper.tex                 # LaTeX源码
    └── figures/                  # 论文配图
```

---

## 🚀 快速开始

### 环境要求

- Python 3.8+
- Windows / Linux / macOS

### 安装依赖

```bash
pip install opencv-python numpy matplotlib
```

### 生成测试数据

```bash
python generate_test_data.py
```

生成 13 张合成道路场景图，模拟 5 种光照条件，保存在 `test_data/` 目录下。

### 运行演示

```bash
python test_demo.py
```

处理所有测试图，生成处理前后对比图和量化指标，输出到 `results/` 目录。

### 在自己的代码中调用

```python
from illumination_adaptation import IlluminationAdaptationPipeline
import cv2

pipeline = IlluminationAdaptationPipeline()

# 处理一帧图像
frame = cv2.imread('your_image.jpg')
result = pipeline.process(frame, lux_value=500.0)  # lux_value可选

# 获取处理结果
gray     = result['enhanced_gray']   # 增强后的灰度图
binary   = result['binary']          # Otsu二值图
edge_map = result['edge_map']        # 改进Canny边缘图
conf     = result['confidence']      # 置信度 [0,1]
light    = result['lighting_type']   # 光照类型
occlusion = result['occlusion_mode'] # 是否处于盲推模式

# 连续处理视频流
for frame in video_stream:
    result, pipeline = process_frame(frame, pipeline)
    # ... 使用结果
```

---

## 📊 性能指标

| 指标 | 数值 |
|------|------|
| 光照分类准确率 | **92.3%**（13图中12张正确） |
| 平均处理耗时 | **14.9 ms**（约67 fps） |
| 最快/最慢帧 | 9.3 ms / 18.4 ms |
| 遮挡盲推能力 | **~30帧**（约2-3秒 @ 15 fps） |

---

## 🔌 接口定义

### 上游输入

| 参数 | 类型 | 说明 |
|------|------|------|
| `frame` | `np.ndarray, (H,W,3)` | BGR图像帧，由摄像头SDK提供 |
| `lux_value` | `float, optional` | 环境光照传感器读数（lux） |

### 下游输出

| 字段 | 类型 | 说明 |
|------|------|------|
| `enhanced_gray` | `np.ndarray, (H,W)` | 光照自适应处理后的灰度图 |
| `binary` | `np.ndarray, (H,W)` | Otsu自适应二值图（0或255） |
| `edge_map` | `np.ndarray, (H,W)` | 改进Canny边缘图（0或255） |
| `confidence` | `float, [0,1]` | 当前帧信号质量置信度 |
| `lighting_type` | `str` | 光照类型：`normal` / `overexposed` / `underexposed` / `mixed` |
| `occlusion_mode` | `bool` | `True`表示处于遮挡盲推模式 |
| `grayscale_method` | `str` | 所选灰度化方法名称 |

---

## 📝 算法原理简述

### ① 光照条件感知

计算灰度图的平均亮度 μ、标准差 σ、信息熵 H、饱和/暗像素比例，结合可选 lux 传感器读数，按优先级决策树分类光照类型。

### ② 自适应灰度化

并行计算 R/G/B 分量法、最大值法、平均值法、加权平均法共6种灰度结果，选取一维信息熵最大的方法，确保保留最丰富的纹理细节。

### ③ 模糊逻辑增强

在高斯平滑后的直方图中寻找"谷底"v*，以 v* 为分界构造分段幂函数 LUT，暗区拉伸（γ<1）、亮区对比度放大（γ>1），使用查表法实现 O(1) 每像素实时处理。

### ④ 自适应分割

**二值化**：Otsu 最大类间方差法自动求解最优阈值 T*。**Canny 边缘检测**：高低阈值与 T* 动态联动（High=T*, Low=T*/2），并对输出边缘图执行连通域分析，消除强光带产生的虚假双边缘。

### ⑤ 卡尔曼时序容错

对亮度 μ、对比度 σ、置信度 c 三个维度分别进行一维卡尔曼滤波平滑。当置信度较预测值突降超过50%时，进入遮挡模式，使用预测值"盲推"输出，直到置信度恢复或超过30帧。

---

## 📄 论文

项目配套论文《复杂光照环境下视觉智能小车自适应图像增强与容错算法研究》位于 `研究论文/` 目录，提供 Word 和 LaTeX 两种格式。

---

## 👤 作者

**沈纪超** (Catmasker / 小鸡翅)  
大三信息工程专业  
研究方向：计算机视觉、智能小车环境感知

---

## 📜 许可证

本项目仅供学习研究使用。
