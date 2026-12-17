"""Generate a deterministic, clearly synthetic demo image collection.

These programmatic illustrations are for UI demos and pipeline smoke checks only.
They are not a substitute for a representative, held-out deepfake benchmark.
"""

import csv
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


ROOT = Path(__file__).resolve().parents[1]
SAMPLES_DIR = ROOT / "frontend" / "assets" / "samples"
MANIFEST = SAMPLES_DIR / "demo_manifest.csv"
SEED = 20261202
COUNT = 1000
SIZE = 256


def make_portrait(rng: random.Random, label: str, index: int) -> Image.Image:
    """Create a stylized portrait, with visible synthetic artifacts for FAKE."""
    is_corporate_style = (index % 4 == 0)
    if is_corporate_style:
        bg = (rng.randint(210, 240), rng.randint(215, 242), rng.randint(225, 248))
        shirt = (rng.randint(18, 45), rng.randint(25, 55), rng.randint(35, 70))
    else:
        bg = tuple(rng.randint(20, 225) for _ in range(3))
        shirt = tuple(rng.randint(20, 190) for _ in range(3))
    skin = tuple(rng.randint(125, 240) for _ in range(3))
    hair = tuple(rng.randint(15, 100) for _ in range(3))
    img = Image.new("RGB", (SIZE, SIZE), bg)
    draw = ImageDraw.Draw(img)
    if index % 3 == 1:
        base_c = rng.randint(25, 65)
        for y in range(SIZE):
            c = int(base_c + (y / SIZE) * 24)
            draw.line([(0, y), (SIZE, y)], fill=(c, c + 5, c + 15))

    # Neck, shoulders, hair, face, eyes, nose and mouth.
    cx = rng.randint(112, 144) if is_corporate_style else rng.randint(105, 151)
    face_w = rng.randint(84, 106) if is_corporate_style else rng.randint(76, 105)
    face_h = rng.randint(102, 126) if is_corporate_style else rng.randint(94, 128)
    top = rng.randint(58, 76) if is_corporate_style else rng.randint(48, 73)
    if is_corporate_style:
        draw.rectangle((cx - 78, 196, cx + 78, SIZE), fill=shirt)
        draw.polygon([(cx - 22, 196), (cx + 22, 196), (cx, 232)], fill=(248, 248, 250))
        draw.polygon([(cx - 5, 210), (cx + 5, 210), (cx + 7, SIZE), (cx - 7, SIZE)], fill=(18, 55, 85))
    else:
        draw.ellipse((cx - 83, 174, cx + 83, 300), fill=shirt)
    draw.rectangle((cx - 20, top + face_h - 8, cx + 20, top + face_h + 32), fill=skin)
    draw.ellipse((cx - face_w // 2 - 6, top - 15, cx + face_w // 2 + 6, top + face_h // 2), fill=hair)
    face_box = (cx - face_w // 2, top, cx + face_w // 2, top + face_h)
    draw.ellipse(face_box, fill=skin)
    # Hair cap in front, leaving most facial features visible.
    draw.pieslice((cx - face_w // 2 - 4, top - 11, cx + face_w // 2 + 4, top + 45), 180, 360, fill=hair)
    eye_y = top + face_h // 2 - 5
    eye_gap = face_w // 4
    for ex in (cx - eye_gap, cx + eye_gap):
        draw.ellipse((ex - 8, eye_y - 4, ex + 8, eye_y + 5), fill=(245, 245, 238))
        draw.ellipse((ex - 3, eye_y - 3, ex + 3, eye_y + 4), fill=(35, 45, 55))
    draw.line((cx, eye_y + 6, cx - 3, eye_y + 22, cx + 3, eye_y + 23), fill=(100, 70, 60), width=2)
    mouth_y = top + int(face_h * 0.77)
    draw.arc((cx - 17, mouth_y - 4, cx + 17, mouth_y + 12), 5, 175, fill=(115, 45, 55), width=3)

    if label == "FAKE":
        # Split FAKE examples across two distinct artifact modes so the classifier
        # learns both face-swap blending seams and periodic upsampling grids.
        is_faceswap_mode = (index % 2 == 0)
        mask = Image.new("L", img.size, 0)
        md = ImageDraw.Draw(mask)
        if is_faceswap_mode:
            md.ellipse((cx - face_w // 2 + 2, top + 18, cx + face_w // 2 - 2, top + face_h - 2), outline=240, width=12)
            overlay = img.copy()
            od = ImageDraw.Draw(overlay)
            od.ellipse(
                (cx - face_w // 2 + 6, top + 24, cx + face_w // 2 - 6, top + face_h - 6),
                fill=tuple(min(255, c + 18) for c in skin),
                outline=(235, 165, 135),
                width=2,
            )
            blurred = overlay.filter(ImageFilter.GaussianBlur(2.2))
            img = Image.composite(blurred, overlay, mask)
        else:
            md.ellipse((cx - face_w // 2 + 5, top + 28, cx + face_w // 2 - 5, top + face_h - 5), outline=210, width=7)
            overlay = img.copy()
            od = ImageDraw.Draw(overlay)
            od.ellipse((cx - face_w // 2 + 7, top + 30, cx + face_w // 2 - 7, top + face_h - 7), fill=tuple(min(255, c + 14) for c in skin))
            img = Image.composite(overlay, img, mask.filter(ImageFilter.GaussianBlur(1.2)))
            arr = np.asarray(img).astype(np.float32)
            yy, xx = np.indices((SIZE, SIZE))
            grid = np.sin((xx + index % 8) * np.pi / 4) * np.sin((yy + index % 8) * np.pi / 4)
            arr += grid[:, :, None] * 5.0
            img = Image.fromarray(np.uint8(np.clip(arr, 0, 255)))

    # Small seeded sensor-like grain so examples vary between images.
    if is_corporate_style and index % 8 == 0:
        noise_sigma = 0.5
    elif index % 3 == 1:
        noise_sigma = 4.2
    else:
        noise_sigma = 2.0
    arr = np.asarray(img).astype(np.int16)
    noise = np.random.default_rng(SEED + index).normal(0, noise_sigma, arr.shape)
    return Image.fromarray(np.uint8(np.clip(arr + noise, 0, 255)))


def main() -> None:
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    records = []
    for index in range(COUNT):
        label = "REAL" if index < COUNT // 2 else "FAKE"
        local_index = index if label == "REAL" else index - COUNT // 2
        filename = f"demo_{label.lower()}_{local_index + 1:04d}.jpg"
        make_portrait(rng, label, index).save(SAMPLES_DIR / filename, quality=88, optimize=True)
        records.append((filename, label, "generated_stylized_demo"))
    with MANIFEST.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(("filename", "label", "source"))
        writer.writerows(records)
    print(f"Generated {len(records)} labeled demo images in {SAMPLES_DIR}")
    print(f"Manifest: {MANIFEST}")


if __name__ == "__main__":
    main()
