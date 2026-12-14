# 计算机视觉课程实验（2026）

中南大学计算机学院《计算机视觉》（课程编号 950816Z10）实验代码与结果存档。

| 实验 | 目录 | 内容 |
| --- | --- | --- |
| 实验1 | `exp1_histogram_filter` | 灰度直方图、直方图均衡化、高斯/椒盐噪声、均值/中值/高斯滤波 |
| 实验2 | `exp2_sift` | 尺度空间、SIFT 关键点与 128 维描述子、两幅图像匹配 |
| 实验3 | `exp3_edge` | Sobel、Prewitt、Laplace、Canny 边缘检测 |
| 实验4 | `exp4_segmentation` | 阈值分割、区域生长、分水岭 |
| 实验5 | `exp5_classification` | MNIST 传统分类器与神经网络，Olivetti 人脸识别 |

运行环境：Python 3.10。依赖见 `requirements.txt`。

```bash
python exp1_histogram_filter/exp1_histogram_filter.py
python exp2_sift/exp2_sift.py
python exp3_edge/exp3_edge.py
python exp4_segmentation/exp4_segmentation.py
python exp5_classification/exp5_classification.py
```

结果图保存在各实验目录的 `results/` 下。
