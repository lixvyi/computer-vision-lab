# 计算机视觉课程实验（2026）

中南大学计算机学院《计算机视觉》（课程编号 950816Z10）实验代码与结果存档。

| 实验 | 目录 | 内容 |
| --- | --- | --- |
输入照片在 `data/user/`。

| 实验 | 目录 | 内容 |
| --- | --- | --- |
| 实验1 | `exp1_histogram_filter` | 机房照片：直方图、均衡化、加噪与三种滤波 |
| 实验2 | `exp2_sift` | 鼠标正放与斜放：SIFT 关键点与匹配 |
| 实验3 | `exp3_edge` | 桌面照片：Sobel、Prewitt、Laplace、Canny |
| 实验4 | `exp4_segmentation` | 橙子、建筑、鹅：阈值、区域生长、分水岭 |
| 实验5 | `exp5_classification` | MNIST 训练，再用自写数字测试线性 SVM 与 CNN |

运行环境：Python 3.10。依赖见 `requirements.txt`。

```bash
python exp1_histogram_filter/exp1_histogram_filter.py
python exp2_sift/exp2_sift.py
python exp3_edge/exp3_edge.py
python exp4_segmentation/exp4_segmentation.py
python exp5_classification/exp5_classification.py
```

结果图保存在各实验目录的 `results/` 下。
