"""Shared preprocessing and feature extraction pipeline for mask detection.

Used identically during model training and real-time/image inference so that
preprocessing and feature scaling stay strictly consistent.
"""

from __future__ import annotations

import cv2
import numpy as np

IMAGE_SIZE: tuple[int, int] = (128, 128)

FEATURE_NAMES: list[str] = [
    "ycrcb_hist_corr",
    "ycrcb_bhattacharyya",
    "lab_hist_corr",
    "lab_bhattacharyya",
    "hsv_hist_corr",
    "hsv_bhattacharyya",
    "skin_match_strict",
    "skin_match_relaxed",
    "mean_ab_shift",
    "mean_crcb_shift",
    "delta_L",
    "delta_S",
    "lower_L_mean",
    "lower_L_std",
    "lower_S_mean",
    "lower_S_std",
    "upper_L_std",
    "bridge_horiz_edge_ratio",
    "lower_laplacian_ratio",
    "lower_edge_density",
    "mouth_vs_cheek_edge_ratio",
    "blue_teal_ratio",
    "white_mask_ratio",
    "dark_mask_ratio",
    "grid_0_dL",
    "grid_0_dColor",
    "grid_1_dL",
    "grid_1_dColor",
    "grid_2_dL",
    "grid_2_dColor",
    "grid_3_dL",
    "grid_3_dColor",
    "grid_4_dL",
    "grid_4_dColor",
    "grid_5_dL",
    "grid_5_dColor",
]


def preprocess_face_roi(face_rgb: np.ndarray) -> np.ndarray:
    """Resize and mildly normalize a face ROI into a 128x128 uint8 RGB image."""
    if face_rgb is None or face_rgb.size == 0:
        raise ValueError("Empty face ROI provided for preprocessing.")
    if face_rgb.ndim == 2:
        face_rgb = cv2.cvtColor(face_rgb, cv2.COLOR_GRAY2RGB)
    elif face_rgb.shape[2] == 4:
        face_rgb = cv2.cvtColor(face_rgb, cv2.COLOR_RGBA2RGB)

    resized = cv2.resize(face_rgb, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
    return resized.astype(np.uint8)


def _compare_2d_hist(
    upper_img: np.ndarray,
    lower_img: np.ndarray,
    channels: list[int],
    bins: list[int],
    ranges: list[float],
) -> tuple[float, float]:
    """Compute correlation and Bhattacharyya distance between two 2D histograms."""
    hist_u = cv2.calcHist([upper_img], channels, None, bins, ranges)
    hist_l = cv2.calcHist([lower_img], channels, None, bins, ranges)
    cv2.normalize(hist_u, hist_u, alpha=1.0, beta=0.0, norm_type=cv2.NORM_L1)
    cv2.normalize(hist_l, hist_l, alpha=1.0, beta=0.0, norm_type=cv2.NORM_L1)

    corr = float(cv2.compareHist(hist_u, hist_l, cv2.HISTCMP_CORREL))
    bhatt = float(cv2.compareHist(hist_u, hist_l, cv2.HISTCMP_BHATTACHARYYA))
    return corr, bhatt


def extract_face_features(face_rgb: np.ndarray) -> np.ndarray:
    """Extract a 36-dimensional skin-relative & structural feature vector.

    Comparing the lower face (nose/mouth/chin or mask) against the upper face
    (forehead/upper cheeks) of the same person makes the classifier robust
    across different skin tones and ambient lighting conditions.
    """
    roi = preprocess_face_roi(face_rgb)

    ycrcb = cv2.cvtColor(roi, cv2.COLOR_RGB2YCrCb)
    lab = cv2.cvtColor(roi, cv2.COLOR_RGB2LAB)
    hsv = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY).astype(np.float32)

    # Regions within the 128x128 face bounding box
    # Upper band (rows 22:58) avoids top hair/background border and captures
    # forehead, eye-area, and upper-cheek skin reference.
    upper_ycrcb = ycrcb[22:58, 24:104]
    lower_ycrcb = ycrcb[68:116, 24:104]
    upper_lab = lab[22:58, 24:104]
    lower_lab = lab[68:116, 24:104]
    upper_hsv = hsv[22:58, 24:104]
    lower_hsv = hsv[68:116, 24:104]

    # 1. Color distribution similarity between upper and lower face
    ycrcb_corr, ycrcb_bhatt = _compare_2d_hist(
        upper_ycrcb, lower_ycrcb, [1, 2], [16, 16], [0, 256, 0, 256]
    )
    lab_corr, lab_bhatt = _compare_2d_hist(
        upper_lab, lower_lab, [1, 2], [16, 16], [0, 256, 0, 256]
    )
    hsv_corr, hsv_bhatt = _compare_2d_hist(
        upper_hsv, lower_hsv, [0, 1], [18, 16], [0, 180, 0, 256]
    )

    # 2. Self-calibrated skin match ratio against upper-face skin reference
    ref_ycrcb = ycrcb[24:56, 28:100].astype(np.float32)
    ref_lab = lab[24:56, 28:100].astype(np.float32)
    med_cr = float(np.median(ref_ycrcb[:, :, 1]))
    med_cb = float(np.median(ref_ycrcb[:, :, 2]))
    med_a = float(np.median(ref_lab[:, :, 1]))
    med_b = float(np.median(ref_lab[:, :, 2]))
    mean_u_L = float(np.mean(ref_lab[:, :, 0]))
    std_u_L = float(np.std(ref_lab[:, :, 0]))

    low_ycrcb_f = lower_ycrcb.astype(np.float32)
    low_lab_f = lower_lab.astype(np.float32)
    low_hsv_f = lower_hsv.astype(np.float32)

    crcb_dist = np.sqrt(
        (low_ycrcb_f[:, :, 1] - med_cr) ** 2 + (low_ycrcb_f[:, :, 2] - med_cb) ** 2
    )
    ab_dist = np.sqrt(
        (low_lab_f[:, :, 1] - med_a) ** 2 + (low_lab_f[:, :, 2] - med_b) ** 2
    )

    skin_match_strict = float(np.mean((crcb_dist < 14.0) & (ab_dist < 12.0)))
    skin_match_relaxed = float(np.mean((crcb_dist < 24.0) & (ab_dist < 22.0)))

    mean_ab_shift = float(
        np.hypot(
            np.mean(low_lab_f[:, :, 1]) - med_a,
            np.mean(low_lab_f[:, :, 2]) - med_b,
        )
    )
    mean_crcb_shift = float(
        np.hypot(
            np.mean(low_ycrcb_f[:, :, 1]) - med_cr,
            np.mean(low_ycrcb_f[:, :, 2]) - med_cb,
        )
    )

    # 3. Luminance & saturation shifts
    lower_L_mean = float(np.mean(low_lab_f[:, :, 0]))
    lower_L_std = float(np.std(low_lab_f[:, :, 0]))
    lower_S_mean = float(np.mean(low_hsv_f[:, :, 1]))
    lower_S_std = float(np.std(low_hsv_f[:, :, 1]))
    upper_S_mean = float(np.mean(upper_hsv[:, :, 1].astype(np.float32)))

    delta_L = lower_L_mean - mean_u_L
    delta_S = lower_S_mean - upper_S_mean

    # 4. Structural edges, nose-bridge horizontal seam & texture
    sobel_y = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    sobel_x = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    grad_mag = np.hypot(sobel_x, sobel_y)
    laplacian = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)

    bridge_band_y = sobel_y[52:72, 26:102]
    upper_band_y = sobel_y[24:50, 26:102]
    bridge_horiz_edge_ratio = float(
        np.mean(bridge_band_y) / (np.mean(upper_band_y) + 1.0)
    )

    lower_lap_std = float(np.std(laplacian[68:116, 24:104]))
    upper_lap_std = float(np.std(laplacian[22:58, 24:104]))
    lower_laplacian_ratio = lower_lap_std / (upper_lap_std + 1.0)

    lower_edges = cv2.Canny(roi[68:116, 24:104], 50, 140)
    lower_edge_density = float(np.mean(lower_edges > 0))

    mouth_box = grad_mag[76:102, 42:86]
    cheek_box = grad_mag[68:112, 22:38]
    mouth_vs_cheek_edge_ratio = float(
        np.mean(mouth_box) / (np.mean(cheek_box) + 1.0)
    )

    # 5. Common mask spectral indicators (blue/teal surgical, white KN95, dark cloth)
    h_l = low_hsv_f[:, :, 0]
    s_l = low_hsv_f[:, :, 1]
    l_l = low_lab_f[:, :, 0]

    blue_teal_ratio = float(np.mean((h_l >= 80) & (h_l <= 130) & (s_l >= 35)))
    white_mask_ratio = float(
        np.mean((l_l > max(mean_u_L + 12.0, 165.0)) & (s_l < 42.0))
    )
    dark_mask_ratio = float(
        np.mean((l_l < min(mean_u_L - 22.0, 72.0)))
    )

    # 6. 2x3 spatial grid of normalized L & color deviations in lower face
    grid_features: list[float] = []
    gh, gw = low_lab_f.shape[:2]
    row_step = gh // 2
    col_step = gw // 3
    for r in range(2):
        for c in range(3):
            cell = low_lab_f[
                r * row_step : (r + 1) * row_step,
                c * col_step : (c + 1) * col_step,
            ]
            cell_dL = float(np.mean(cell[:, :, 0]) - mean_u_L)
            cell_dColor = float(
                np.hypot(
                    np.mean(cell[:, :, 1]) - med_a,
                    np.mean(cell[:, :, 2]) - med_b,
                )
            )
            grid_features.extend([cell_dL, cell_dColor])

    features = np.array(
        [
            ycrcb_corr,
            ycrcb_bhatt,
            lab_corr,
            lab_bhatt,
            hsv_corr,
            hsv_bhatt,
            skin_match_strict,
            skin_match_relaxed,
            mean_ab_shift,
            mean_crcb_shift,
            delta_L,
            delta_S,
            lower_L_mean,
            lower_L_std,
            lower_S_mean,
            lower_S_std,
            std_u_L,
            bridge_horiz_edge_ratio,
            lower_laplacian_ratio,
            lower_edge_density,
            mouth_vs_cheek_edge_ratio,
            blue_teal_ratio,
            white_mask_ratio,
            dark_mask_ratio,
            *grid_features,
        ],
        dtype=np.float32,
    )
    return np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
