# CSDD 缺陷检测与分割项目说明

## 问题背景
铸件表面缺陷（如划伤、锈蚀、斑点等）会显著影响产品质量与安全。传统人工质检效率低、主观性强，且难以稳定覆盖多种缺陷形态。本项目基于 CSDD（Casting Surface Defect Detection and Segmentation）数据集，构建“缺陷检测 + 缺陷分割”的端到端方案，用于工业场景中的缺陷定位与像素级分析。

## 问题定义与分析
本项目包含两个相关但不同的视觉任务：
1. **缺陷检测（Detection）**：在输入图像中定位缺陷实例的边界框并分类（Scratch / Rust / Spot）。
2. **缺陷分割（Segmentation）**：对图像进行像素级分类，输出每个像素所属类别（background / Scratch / Spot / Rust）。

挑战主要体现在：
- 缺陷形态细小、边界不清晰，易与背景混淆；
- 类别间外观相似（如浅色斑点与光照反射）；
- 缺陷比例相对背景极小，导致类别不平衡与评价指标偏差。

## 数据集
数据集使用 CSDD：
- **规模**：2100 张高分辨率铸件图像，约 56,356 个缺陷实例标注。
- **标注**：同时提供实例级（检测）与像素级（分割）标注。
- **检测数据结构**：`images/{train2017,val2017,test2017}` 与 `labels/{train2017,val2017,test2017}`（YOLO 格式）。
- **分割数据结构**：`img/{train,val,test}` 与 `ground_truth/{train,val,test}`（灰度 mask）。
- **许可**：CC BY-NC-SA 4.0（非商业使用）。

## 建模
### 缺陷检测
- 使用 **Ultralytics YOLO** 框架（本项目默认 `yolo11n.pt` 预训练权重）。
- 自动生成数据集 YAML，支持训练/验证/测试三分割。
- 输出 mAP50、mAP50-95 以及各类别 mAP。

### 缺陷分割
- 使用 **紧凑型 U-Net**（4 类输出：background + 3 种缺陷）。
- 损失函数为 **Cross-Entropy**，优化器为 **Adam**。
- 评价指标包含 Pixel Accuracy、mIoU（含/不含背景）。

## 模型学习与推理方法
### 检测训练与推理
- 图像缩放至 `imgsz`，采用 Ultralytics 默认增强策略。
- 训练完成后在 test 集上评估，输出 mAP 指标。
- 可视化样本按缺陷数量排序抽取，支持“无缺陷预测时回退到 GT”展示。

### 分割训练与推理
- 训练时将图像和 mask 统一缩放到固定尺寸。
- 计算混淆矩阵，统计 IoU、mIoU、Pixel Accuracy。
- 可视化输出包含分割叠加图与局部放大细节。

## 程序实现
核心脚本位于 `scripts/`：
- `scripts/run_all.py`：一键运行检测与分割流程，支持 `--task all|det|seg`。
- `scripts/train_detection.py`：检测训练/评估，生成 `outputs/detect/` 下的指标与可视化。
- `scripts/train_segmentation.py`：分割训练/评估，生成 `outputs/segmentation/` 下的指标与可视化。
- `scripts/generate_result_figure.py`：将检测与分割结果拼成最终对比图。

依赖见 `requirements.txt`，主要包括：PyTorch、Ultralytics、OpenCV、NumPy、Pillow 等。

运行示例（CPU）：
```bash
python scripts/run_all.py --task all --device cpu
```

## 实验结果对比与分析
以下结果来自当前仓库的输出文件：
- 检测指标：`outputs/detect/detection_metrics.json`
- 分割指标：`outputs/segmentation/segmentation_metrics.json`
- 生成时间：2026-02-25（以文件时间为准）

### 检测结果（YOLO）
- mAP50-95：**0.3499**
- mAP50：**0.6198**
- 各类 mAP50-95：Scratch 0.5457，Rust 0.3031，Spot 0.2010

**分析**：整体属于中等水平，Scratch 表现最好，Spot 最差，说明“小且对比度低的缺陷”更难被检测到。类别间性能差距较大，提示需要针对 Spot 类的样本增强或更大模型容量。

### 分割结果（U-Net）
- Pixel Accuracy：**0.9987**
- mIoU（所有类）：**0.6038**
- mIoU（仅缺陷类）：**0.4722**
- 各类 IoU：background 0.9988，Scratch 0.5800，Spot 0.4045，Rust 0.4320

**分析**：总体 mIoU 达到较好水平，但“仅缺陷类”显著下降，说明背景占比大导致像素精度偏高。Spot 类 IoU 最低，与检测任务趋势一致，反映小目标与弱纹理缺陷在像素级分割中仍是主要瓶颈。

### 对比结论
- **检测**更适合快速定位缺陷位置，但对小缺陷与弱纹理类别敏感度有限。
- **分割**能提供更精细的缺陷形状信息，但对小区域缺陷的召回和边界细节仍需提升。
- 两任务均显示 Spot 类是短板，可考虑：更高分辨率训练、样本均衡、细粒度增强或更强骨干网络。

## 结论
本项目基于 CSDD 数据集实现了铸件表面缺陷的检测与分割完整流程。检测模型在 mAP50-95 上达到中等水平，分割模型总体 mIoU 超过 0.60，但缺陷类 mIoU 仍有提升空间。实验表明 Spot 类缺陷是主要难点，后续可通过更强模型与更针对性的训练策略进一步提升性能。
