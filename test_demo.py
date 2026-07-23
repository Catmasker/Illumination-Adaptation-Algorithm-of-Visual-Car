"""
演示脚本 — Illumination Adaptation Demo
=========================================
处理测试图像集中的所有光照场景，展示算法效果。

输出:
  1. results/compare_*.png  — 每张测试图的处理对比图
  2. results/summary_*.png  — 每个场景的汇总对比
  3. results/metrics.txt    — 定量指标 (信息熵、耗时等)
  4. results/all_results.png — 所有场景的最终输出大图
"""

import os
import sys
import time
import cv2
import numpy as np
from pathlib import Path

# 确保能找到主模块
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from illumination_adaptation import IlluminationAdaptationPipeline


def process_and_visualize(
    pipeline: IlluminationAdaptationPipeline,
    img_path: str,
    output_dir: str
) -> dict:
    """
    处理单张图像并生成对比图。

    Args:
        pipeline: 算法管线实例
        img_path: 输入图像路径
        output_dir: 输出目录

    Returns:
        记录的指标字典
    """
    img = cv2.imread(img_path)
    if img is None:
        print(f"  [!] 无法读取: {img_path}")
        return None

    basename = os.path.splitext(os.path.basename(img_path))[0]

    # ---- 运行算法 ----
    t_start = time.perf_counter()
    result = pipeline.process(img)
    elapsed_ms = (time.perf_counter() - t_start) * 1000

    # ---- 提取结果 ----
    enhanced_gray = result['enhanced_gray']
    binary = result['binary']
    edge_map = result['edge_map']
    lighting_type = result['lighting_type']
    confidence = result['confidence']
    occlusion = result['occlusion_mode']
    method = result['grayscale_method']

    # ---- 构建对比图 ----
    h, w = img.shape[:2]

    # 将灰度图转为 BGR 以便显示
    gray_bgr = cv2.cvtColor(
        cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR
    )
    enhanced_bgr = cv2.cvtColor(enhanced_gray, cv2.COLOR_GRAY2BGR)
    binary_bgr = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
    edge_bgr = cv2.cvtColor(edge_map, cv2.COLOR_GRAY2BGR)

    # 缩放至固定宽度便于展示
    display_w = 320
    display_h = int(h * display_w / w)

    def resize(img):
        return cv2.resize(img, (display_w, display_h))

    # 横向排列: 原图 | 增强灰度 | 二值图 | 边缘图
    top_row = np.hstack([
        resize(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)),
        resize(enhanced_bgr),
    ])
    bottom_row = np.hstack([
        resize(binary_bgr),
        resize(edge_bgr),
    ])

    gap = np.ones((10, display_w * 2, 3), dtype=np.uint8) * 200
    canvas = np.vstack([top_row, gap, bottom_row])

    # 标注文字
    label_info = (
        f"Type: {lighting_type} | "
        f"Conf: {confidence:.2f} | "
        f"Occl: {occlusion} | "
        f"Method: {method} | "
        f"Time: {elapsed_ms:.1f}ms"
    )
    cv2.putText(
        canvas, label_info, (10, display_h - 10),
        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1
    )
    cv2.putText(
        canvas, "原图 + 增强灰度", (10, 20),
        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1
    )
    cv2.putText(
        canvas, "二值图 + 边缘图", (display_w + 10, display_h + 30),
        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1
    )

    out_path = os.path.join(output_dir, f'compare_{basename}.png')
    cv2.imwrite(out_path, cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))

    # ---- 记录指标 ----
    metrics = {
        'file': basename,
        'lighting_type': lighting_type,
        'confidence': confidence,
        'entropy': result['_lighting_info']['entropy'],
        'mean_brightness': result['_lighting_info']['mean_brightness'],
        'time_ms': elapsed_ms,
        'occlusion': occlusion,
        'method': method,
    }

    return metrics


def make_scene_summary(
    scene_name: str, image_paths: list, output_dir: str
) -> list:
    """
    处理一个场景的所有变体，生成汇总图。

    Returns:
        所有变体的指标列表
    """
    print(f"\n{'='*50}")
    print(f"场景: {scene_name}")
    print(f"{'='*50}")

    pipeline = IlluminationAdaptationPipeline()
    all_metrics = []

    for idx, path in enumerate(image_paths):
        print(f"  [{idx+1}/{len(image_paths)}] {os.path.basename(path)}")
        metrics = process_and_visualize(pipeline, path, output_dir)
        if metrics:
            all_metrics.append(metrics)
            print(f"    → Type={metrics['lighting_type']}, "
                  f"Conf={metrics['confidence']:.2f}, "
                  f"Entropy={metrics['entropy']:.2f}, "
                  f"Time={metrics['time_ms']:.1f}ms")
        pipeline.reset_state()  # 每张图独立处理

    # 场景汇总图
    make_comparison_grid(scene_name, image_paths, output_dir)

    return all_metrics


def make_comparison_grid(scene_name: str, image_paths: list, output_dir: str):
    """
    生成同一场景下多张图的处理效果对比网格。
    """
    pipeline = IlluminationAdaptationPipeline()
    rows = []

    for path in image_paths:
        img = cv2.imread(path)
        if img is None:
            continue
        result = pipeline.process(img)
        pipeline.reset_state()

        display_w = 200
        h, w = img.shape[:2]
        dh = int(h * display_w / w)

        def resize(img):
            return cv2.resize(img, (display_w, dh))

        # 一行: 原图 → 增强灰度 → 二值图 → 边缘图
        row = np.hstack([
            resize(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)),
            resize(cv2.cvtColor(result['enhanced_gray'], cv2.COLOR_GRAY2BGR)),
            resize(cv2.cvtColor(result['binary'], cv2.COLOR_GRAY2BGR)),
            resize(cv2.cvtColor(result['edge_map'], cv2.COLOR_GRAY2BGR)),
        ])
        rows.append(row)

    if rows:
        gap = np.ones((5, rows[0].shape[1], 3), dtype=np.uint8) * 200
        grid = rows[0]
        for row in rows[1:]:
            grid = np.vstack([grid, gap, row])

        out_path = os.path.join(output_dir, f'summary_{scene_name}.png')
        cv2.imwrite(out_path, cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
        print(f"  [✓] 汇总图已保存: {os.path.basename(out_path)}")


def main():
    # 目录配置
    test_data_dir = 'test_data'
    output_dir = 'results'
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 60)
    print("光照自适应算法 — 测试演示")
    print("=" * 60)

    # ---- 收集所有测试图像 ----
    scene_categories = {}
    for scene in ['normal', 'overexposed', 'underexposed', 'mixed', 'glare']:
        scene_dir = os.path.join(test_data_dir, scene)
        if os.path.isdir(scene_dir):
            paths = sorted([
                os.path.join(scene_dir, f)
                for f in os.listdir(scene_dir)
                if f.endswith('.png')
            ])
            if paths:
                scene_categories[scene] = paths

    if not scene_categories:
        print("[!] 未找到测试数据，请先运行 generate_test_data.py")
        return

    # ---- 逐场景处理 ----
    all_metrics = []
    for scene_name, paths in scene_categories.items():
        metrics = make_scene_summary(scene_name, paths, output_dir)
        all_metrics.extend(metrics)

    # ---- 保存量化指标 ----
    metrics_path = os.path.join(output_dir, 'metrics.txt')
    with open(metrics_path, 'w', encoding='utf-8') as f:
        f.write("光照自适应算法 — 量化指标\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"{'文件名':<30} {'类型':<15} {'置信度':<8} {'熵':<8} "
                f"{'亮度':<8} {'耗时(ms)':<10}\n")
        f.write("-" * 80 + "\n")
        for m in all_metrics:
            f.write(
                f"{m['file']:<30} {m['lighting_type']:<15} "
                f"{m['confidence']:<8.2f} {m['entropy']:<8.2f} "
                f"{m['mean_brightness']:<8.1f} {m['time_ms']:<10.1f}\n"
            )
        f.write("\n" + "=" * 60 + "\n")
        avg_time = np.mean([m['time_ms'] for m in all_metrics])
        f.write(f"平均处理耗时: {avg_time:.1f} ms\n")

    print(f"\n{'='*60}")
    print(f"所有结果已保存至: {output_dir}/")
    print(f"指标文件: {metrics_path}")
    print(f"{'='*60}")

    # ---- 生成最终结果大图 ----
    print("\n生成最终汇总大图...")
    pipeline = IlluminationAdaptationPipeline()
    rows = []

    for scene_name, paths in scene_categories.items():
        # 取每个场景的第一张图
        path = paths[0]
        img = cv2.imread(path)
        if img is None:
            continue
        result = pipeline.process(img)
        pipeline.reset_state()

        display_w = 320
        h, w = img.shape[:2]
        dh = int(h * display_w / w)

        def resize(img):
            return cv2.resize(img, (display_w, dh))

        row_label = np.ones((dh, 80, 3), dtype=np.uint8) * 255
        cv2.putText(row_label, scene_name, (5, dh // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)

        row = np.hstack([
            row_label,
            resize(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)),
            resize(cv2.cvtColor(result['enhanced_gray'], cv2.COLOR_GRAY2BGR)),
            resize(cv2.cvtColor(result['binary'], cv2.COLOR_GRAY2BGR)),
            resize(cv2.cvtColor(result['edge_map'], cv2.COLOR_GRAY2BGR)),
        ])
        rows.append(row)

    if rows:
        gap = np.ones((10, rows[0].shape[1], 3), dtype=np.uint8) * 220
        grid = rows[0]
        for row in rows[1:]:
            grid = np.vstack([grid, gap, row])

        # 顶部标题
        title_bar = np.ones((40, grid.shape[1], 3), dtype=np.uint8) * 240
        cv2.putText(title_bar,
                    "光照自适应算法效果总览  |  原图  →  增强灰度  →  二值图  →  边缘图",
                    (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
        grid = np.vstack([title_bar, grid])

        all_out = os.path.join(output_dir, 'all_results.png')
        cv2.imwrite(all_out, cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
        print(f"  [✓] 总览大图: {os.path.basename(all_out)}")

    print("\n完成！")


if __name__ == '__main__':
    main()
