"""实验2《SIFT特征检测》

按实验指导书步骤：
1. 读入两幅角度、比例不同的图像并转灰度
2. 构建高斯尺度空间，并计算高斯差分（DoG）
3. 检测关键点，画出位置、尺度和主方向
4. 生成 128 维描述子并做最近邻比率匹配
5. 用 RANSAC 单应矩阵统计几何一致的对应点
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "data" / "user"
OUT = ROOT / "results"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def load_gray(path: Path, max_side: int = 900) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    scale = max_side / max(h, w)
    if scale < 1:
        gray = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return gray


def rotate_and_scale(image: np.ndarray, angle: float, scale: float) -> np.ndarray:
    """绕中心旋转并缩放，画布随之扩大，避免把目标裁出画面。"""
    h, w = image.shape[:2]
    center = (w / 2.0, h / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle, scale)
    cos = abs(matrix[0, 0])
    sin = abs(matrix[0, 1])
    new_w = int(h * sin + w * cos)
    new_h = int(h * cos + w * sin)
    matrix[0, 2] += new_w / 2.0 - center[0]
    matrix[1, 2] += new_h / 2.0 - center[1]
    return cv2.warpAffine(
        image,
        matrix,
        (new_w, new_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255,
    )


def gaussian_scale_space(image: np.ndarray, num_scales: int = 5, sigma0: float = 1.6) -> tuple[list[np.ndarray], list[float]]:
    """同一 octave 内按 SIFT 的尺度采样 σ_i = σ0 * 2^(i/3) 做高斯模糊。"""
    sigmas = [sigma0 * (2 ** (i / 3.0)) for i in range(num_scales)]
    blurs = [cv2.GaussianBlur(image, (0, 0), sigmaX=s, sigmaY=s) for s in sigmas]
    return blurs, sigmas


def difference_of_gaussian(blurs: list[np.ndarray]) -> list[np.ndarray]:
    return [blurs[i + 1].astype(np.float32) - blurs[i].astype(np.float32) for i in range(len(blurs) - 1)]


def build_pyramid(image: np.ndarray, levels: int = 4) -> list[np.ndarray]:
    pyramid = [image]
    current = image
    for _ in range(levels - 1):
        current = cv2.pyrDown(current)
        pyramid.append(current)
    return pyramid


def draw_keypoints(image: np.ndarray, keypoints: list[cv2.KeyPoint]) -> np.ndarray:
    bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    return cv2.drawKeypoints(
        bgr,
        keypoints,
        None,
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
        color=(20, 90, 220),
    )


def ratio_test(des1: np.ndarray, des2: np.ndarray, ratio: float = 0.75) -> list[cv2.DMatch]:
    """Lowe 比率检验：最近邻距离 < ratio × 次近邻距离才保留。"""
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    pairs = matcher.knnMatch(des1, des2, k=2)
    return [first for first, second in pairs if first.distance < ratio * second.distance]


def ransac_inliers(kp1, kp2, matches: list[cv2.DMatch]) -> tuple[list[cv2.DMatch], float | None]:
    if len(matches) < 4:
        return [], None
    src = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    dst = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
    _h, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    if mask is None:
        return [], None
    kept = [match for match, flag in zip(matches, mask.ravel()) if flag]
    return kept, len(kept) / len(matches)


def main() -> None:
    image1 = load_gray(DATA / "exp2_mouse_a.jpg")
    image2 = load_gray(DATA / "exp2_mouse_b.jpg")

    pyramid = build_pyramid(image1, levels=4)
    blurs, sigmas = gaussian_scale_space(image1)
    dogs = difference_of_gaussian(blurs)

    sift = cv2.SIFT_create(nfeatures=800, contrastThreshold=0.04, edgeThreshold=10)
    kp1, des1 = sift.detectAndCompute(image1, None)
    kp2, des2 = sift.detectAndCompute(image2, None)
    good = ratio_test(des1, des2, ratio=0.75)
    inlier_matches, inlier_ratio = ransac_inliers(kp1, kp2, good)
    inliers = len(inlier_matches)

    fig, axes = plt.subplots(2, 4, figsize=(14, 7), dpi=140)
    for i, level in enumerate(pyramid):
        axes[0, i].imshow(level, cmap="gray")
        axes[0, i].set_title(f"高斯金字塔第{i + 1}层\n{level.shape[1]}×{level.shape[0]}", fontsize=10)
        axes[0, i].axis("off")
    for i, dog in enumerate(dogs):
        axes[1, i].imshow(dog, cmap="gray")
        axes[1, i].set_title(f"DoG σ={sigmas[i]:.2f}→{sigmas[i + 1]:.2f}", fontsize=10)
        axes[1, i].axis("off")
    fig.suptitle("尺度空间：下采样金字塔与高斯差分", fontsize=14)
    fig.tight_layout()
    fig.savefig(OUT / "01_scale_space.png", bbox_inches="tight")
    plt.close(fig)

    vis1 = draw_keypoints(image1, kp1)
    vis2 = draw_keypoints(image2, kp2)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), dpi=140)
    axes[0].imshow(cv2.cvtColor(vis1, cv2.COLOR_BGR2RGB))
    axes[0].set_title(f"正放视角关键点 {len(kp1)} 个\n圆半径表示尺度，半径方向表示主方向", fontsize=11)
    axes[0].axis("off")
    axes[1].imshow(cv2.cvtColor(vis2, cv2.COLOR_BGR2RGB))
    axes[1].set_title(f"斜放视角关键点 {len(kp2)} 个", fontsize=11)
    axes[1].axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "02_keypoints.png", bbox_inches="tight")
    plt.close(fig)

    shown = sorted(inlier_matches, key=lambda m: m.distance)[:40]
    match_img = cv2.drawMatches(
        image1, kp1, image2, kp2, shown, None,
        matchColor=(30, 140, 60),
        singlePointColor=(180, 180, 180),
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )
    fig, ax = plt.subplots(figsize=(10, 8), dpi=140)
    ax.imshow(cv2.cvtColor(match_img, cv2.COLOR_BGR2RGB))
    ax.set_title(
        f"RANSAC 内点匹配（显示 {len(shown)} 对 / 比率检验 {len(good)} 对，内点 {inliers}）",
        fontsize=12,
    )
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "03_matches.png", bbox_inches="tight")
    plt.close(fig)

    scales1 = [k.size for k in kp1]
    metrics = {
        "image": "用户拍摄的同一只鼠标：正放与斜放两张照片",
        "keypoints_image1": len(kp1),
        "keypoints_image2": len(kp2),
        "descriptor_dim": int(des1.shape[1]),
        "good_matches_ratio_0.75": len(good),
        "ransac_inliers": inliers,
        "inlier_ratio": inlier_ratio,
        "keypoint_scale_image1": {
            "min": float(np.min(scales1)),
            "median": float(np.median(scales1)),
            "max": float(np.max(scales1)),
        },
        "sigmas": sigmas,
        "pyramid_shapes": [list(level.shape) for level in pyramid],
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
