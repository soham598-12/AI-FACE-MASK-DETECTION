"""Prototype dataset generator for the AI Mask Detection System.

Generates realistic, diverse 128x128 face ROI samples under `dataset/with_mask`
and `dataset/without_mask` for training and evaluating the prototype classifier.
If you replace these folders with your own labeled dataset (e.g., Kaggle / RMFD),
simply re-run `python -m src.train_model` to retrain on your real images.
"""

from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np

SKIN_PALETTES = [
    (235, 198, 174),  # Fair warm
    (220, 176, 146),  # Light-medium
    (201, 152, 118),  # Olive / tan
    (176, 124, 88),   # Medium brown
    (142, 95, 65),    # Deep brown
    (108, 69, 46),    # Dark brown
]

MASK_COLORS = [
    (72, 158, 218),   # Surgical blue
    (95, 182, 204),   # Teal medical
    (238, 241, 244),  # White KN95
    (36, 40, 48),     # Black cloth
    (42, 68, 112),    # Navy cloth
    (118, 126, 134),  # Charcoal grey
    (138, 52, 68),    # Burgundy cloth
    (84, 122, 92),    # Olive green
    (186, 168, 146),  # Beige/cream mask
]


def _clamp_rgb(arr: np.ndarray) -> np.ndarray:
    return np.clip(arr, 0, 255).astype(np.uint8)


def _generate_face_sample(
    rng: np.random.Generator,
    with_mask: bool,
) -> np.ndarray:
    """Synthesize a 128x128 RGB face ROI with natural lighting and variations."""
    h, w = 128, 128

    # Background tone
    bg_color = rng.integers(35, 220, size=3, dtype=np.int32)
    img = np.full((h, w, 3), bg_color, dtype=np.float32)

    # Base skin color with natural variation
    base_skin = np.array(
        SKIN_PALETTES[int(rng.integers(0, len(SKIN_PALETTES)))], dtype=np.float32
    )
    base_skin += rng.normal(0, 8, size=3)

    # Subtle directional lighting gradient across the face
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    light_dx = float(rng.uniform(-0.22, 0.22))
    light_dy = float(rng.uniform(-0.15, 0.12))
    lighting = 1.0 + light_dx * ((xx - 64) / 64.0) + light_dy * ((yy - 64) / 64.0)

    # Oval face mask
    cx = 64.0 + float(rng.uniform(-3.5, 3.5))
    cy = 63.0 + float(rng.uniform(-3.0, 3.0))
    rx = 46.0 + float(rng.uniform(-3.0, 4.0))
    ry = 56.0 + float(rng.uniform(-3.0, 3.0))
    face_ellipse = (((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2) <= 1.0

    face_layer = np.zeros_like(img)
    for c in range(3):
        face_layer[:, :, c] = base_skin[c] * lighting

    # Subtle cheek blush & nose-cheek shading
    cheek_warmth = np.exp(-(((xx - (cx - 21)) ** 2 + (yy - (cy + 5)) ** 2) / 180.0))
    cheek_warmth += np.exp(-(((xx - (cx + 21)) ** 2 + (yy - (cy + 5)) ** 2) / 180.0))
    face_layer[:, :, 0] += cheek_warmth * rng.uniform(4.0, 12.0)

    # Soft jawline/perimeter shading
    radial = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
    edge_shade = np.clip(1.0 - 0.16 * np.maximum(0.0, radial - 0.55), 0.78, 1.0)
    face_layer *= edge_shade[:, :, None]

    # Blend face into background
    img[face_ellipse] = face_layer[face_ellipse]

    # Hair / forehead top region
    hair_color = rng.choice([28, 45, 70, 95, 130]) + rng.normal(0, 8, size=3)
    hair_region = face_ellipse & (yy < (cy - ry * 0.74 + 4.0 * np.sin((xx - cx) / 12.0)))
    img[hair_region] = hair_color

    # Draw eyebrows and eyes in upper face
    eye_y = int(round(cy - 16 + rng.uniform(-2, 2)))
    eye_sep = int(round(19 + rng.uniform(-2, 2)))
    left_eye_x = int(round(cx - eye_sep))
    right_eye_x = int(round(cx + eye_sep))

    img_u8 = _clamp_rgb(img)
    brow_color = tuple(int(max(15, v)) for v in (base_skin * 0.35))
    cv2.line(img_u8, (left_eye_x - 9, eye_y - 9), (left_eye_x + 8, eye_y - 10), brow_color, 2)
    cv2.line(img_u8, (right_eye_x - 8, eye_y - 10), (right_eye_x + 9, eye_y - 9), brow_color, 2)

    for ex in (left_eye_x, right_eye_x):
        cv2.ellipse(img_u8, (ex, eye_y), (7, 4), 0, 0, 360, (238, 238, 240), -1)
        iris = tuple(int(v) for v in rng.integers(30, 85, size=3))
        cv2.circle(img_u8, (ex, eye_y), 3, iris, -1)
        cv2.circle(img_u8, (ex, eye_y), 1, (15, 15, 18), -1)

    # Optional eyeglasses on some samples
    if rng.random() < 0.25:
        frame_col = tuple(int(v) for v in rng.integers(25, 95, size=3))
        cv2.rectangle(img_u8, (left_eye_x - 11, eye_y - 7), (left_eye_x + 11, eye_y + 7), frame_col, 1)
        cv2.rectangle(img_u8, (right_eye_x - 11, eye_y - 7), (right_eye_x + 11, eye_y + 7), frame_col, 1)
        cv2.line(img_u8, (left_eye_x + 11, eye_y), (right_eye_x - 11, eye_y), frame_col, 1)

    # Nose bridge & nostrils
    nose_y = int(round(cy + 4))
    nose_shadow = tuple(int(max(20, v)) for v in (base_skin * 0.82))
    cv2.line(img_u8, (int(cx) - 2, eye_y + 4), (int(cx) - 3, nose_y), nose_shadow, 2)
    cv2.circle(img_u8, (int(cx) - 5, nose_y + 2), 2, tuple(int(max(15, v)) for v in base_skin * 0.52), -1)
    cv2.circle(img_u8, (int(cx) + 5, nose_y + 2), 2, tuple(int(max(15, v)) for v in base_skin * 0.52), -1)

    if not with_mask:
        # Optional subtle facial hair / beard shading
        if rng.random() < 0.28:
            beard_mask = face_ellipse & (yy > cy + 16)
            beard_strength = float(rng.uniform(0.68, 0.88))
            arr = img_u8.astype(np.float32)
            arr[beard_mask] *= beard_strength
            img_u8 = _clamp_rgb(arr)

        # Mouth / lips
        mouth_y = int(round(cy + 24 + rng.uniform(-2, 2)))
        mouth_w = int(round(13 + rng.uniform(-2, 3)))
        lip_col = (
            int(np.clip(base_skin[0] * 0.86 + 16, 60, 215)),
            int(np.clip(base_skin[1] * 0.62, 35, 165)),
            int(np.clip(base_skin[2] * 0.64, 35, 165)),
        )
        cv2.ellipse(img_u8, (int(cx), mouth_y), (mouth_w, 4), 0, 0, 360, lip_col, -1)
        # Mouth crease (or slight open smile)
        if rng.random() < 0.35:
            cv2.ellipse(img_u8, (int(cx), mouth_y + 1), (mouth_w - 3, 2), 0, 0, 180, (230, 225, 220), -1)
        else:
            crease_col = tuple(int(max(20, v * 0.58)) for v in lip_col)
            cv2.line(img_u8, (int(cx) - mouth_w + 1, mouth_y), (int(cx) + mouth_w - 1, mouth_y), crease_col, 1)
    else:
        # Realistic face mask covering nose bridge down to chin
        mask_col = np.array(
            MASK_COLORS[int(rng.integers(0, len(MASK_COLORS)))], dtype=np.float32
        )
        mask_col += rng.normal(0, 10, size=3)
        mask_col = np.clip(mask_col, 15, 248)

        top_y = int(round(cy - 2 + rng.uniform(-4, 3)))
        chin_y = int(round(cy + ry * 0.92))
        half_w = int(round(rx * 0.88))

        poly = np.array(
            [
                [int(cx) - half_w, top_y + 7],
                [int(cx), top_y - 3],
                [int(cx) + half_w, top_y + 7],
                [int(cx) + int(half_w * 0.85), chin_y - 8],
                [int(cx), chin_y],
                [int(cx) - int(half_w * 0.85), chin_y - 8],
            ],
            dtype=np.int32,
        )

        mask_alpha = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(mask_alpha, [poly], 255)
        mask_region = (mask_alpha > 0) & face_ellipse

        # Apply lighting curvature and optional subtle pleats/pattern
        arr = img_u8.astype(np.float32)
        pleat_wave = 1.0 + 0.04 * np.sin((yy - top_y) * 0.45)
        mask_shade = lighting * pleat_wave
        for c in range(3):
            channel_val = mask_col[c] * mask_shade
            arr[:, :, c] = np.where(mask_region, channel_val, arr[:, :, c])

        img_u8 = _clamp_rgb(arr)

        # Nose-bridge seam shadow / metal wire trim
        seam_col = tuple(int(max(12, v * 0.72)) for v in mask_col)
        cv2.polylines(img_u8, [poly[:3]], False, seam_col, 2)

        # Ear loops
        strap_col = tuple(int(v) for v in np.clip(mask_col * 0.9 + 25, 30, 240))
        cv2.line(img_u8, (int(cx) - half_w, top_y + 9), (max(2, int(cx - rx - 4)), top_y + 3), strap_col, 1)
        cv2.line(img_u8, (int(cx) + half_w, top_y + 9), (min(w - 3, int(cx + rx + 4)), top_y + 3), strap_col, 1)

    # Global natural camera sensor noise & slight blur/contrast jitter
    noise = rng.normal(0, rng.uniform(1.5, 4.5), size=img_u8.shape)
    img_u8 = _clamp_rgb(img_u8.astype(np.float32) + noise)
    if rng.random() < 0.4:
        img_u8 = cv2.GaussianBlur(img_u8, (3, 3), 0.6)

    return img_u8


def build_prototype_dataset(
    dataset_dir: Path,
    samples_per_class: int = 250,
    seed: int = 42,
    force: bool = False,
) -> tuple[int, int]:
    """Create `with_mask` and `without_mask` prototype images on disk."""
    with_dir = dataset_dir / "with_mask"
    without_dir = dataset_dir / "without_mask"
    with_dir.mkdir(parents=True, exist_ok=True)
    without_dir.mkdir(parents=True, exist_ok=True)

    existing_with = list(with_dir.glob("*.png")) + list(with_dir.glob("*.jpg"))
    existing_without = list(without_dir.glob("*.png")) + list(without_dir.glob("*.jpg"))

    if not force and len(existing_with) >= samples_per_class and len(existing_without) >= samples_per_class:
        return len(existing_with), len(existing_without)

    rng = np.random.default_rng(seed)

    for idx in range(samples_per_class):
        rgb_masked = _generate_face_sample(rng, with_mask=True)
        cv2.imwrite(str(with_dir / f"mask_{idx:04d}.png"), cv2.cvtColor(rgb_masked, cv2.COLOR_RGB2BGR))

        rgb_unmasked = _generate_face_sample(rng, with_mask=False)
        cv2.imwrite(str(without_dir / f"nomask_{idx:04d}.png"), cv2.cvtColor(rgb_unmasked, cv2.COLOR_RGB2BGR))

    return samples_per_class, samples_per_class


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent / "dataset"
    n_with, n_without = build_prototype_dataset(root, samples_per_class=250, force=True)
    print(f"Generated prototype dataset: {n_with} with_mask, {n_without} without_mask in {root}")
