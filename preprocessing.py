import os
import glob
import cv2
import numpy as np


# ---------- Config ----------
INPUT_GENUINE_DIR = "dataset/genuine"
INPUT_FAKE_DIR = "dataset/counterfeit"
TEMPLATE_PATH = "templates/RM50_template.jpg"

OUT_BASE = "output/preprocessed"
OUT_GENUINE_DIR = os.path.join(OUT_BASE, "genuine")
OUT_FAKE_DIR = os.path.join(OUT_BASE, "counterfeit")
OUT_TEMPLATE_DIR = os.path.join(OUT_BASE, "template")
DEBUG_DIR = "output/debug"

# Resize target
TARGET_WIDTH = 900  # keep aspect ratio

# Preprocess parameters
GAUSSIAN_BLUR = (5, 5)
CLAHE_CLIP = 2.0
CLAHE_TILE = (8, 8)


def ensure_dirs():
    for d in [OUT_GENUINE_DIR, OUT_FAKE_DIR, OUT_TEMPLATE_DIR, DEBUG_DIR]:
        os.makedirs(d, exist_ok=True)


def resize_keep_aspect(img, target_width=900):
    h, w = img.shape[:2]
    if w == 0:
        return img
    if w == target_width:
        return img
    scale = target_width / float(w)
    new_w = target_width
    new_h = int(h * scale)
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)


def preprocess_image(bgr_img):
    """
    Standard preprocessing:
    1) resize
    2) grayscale
    3) denoise (Gaussian blur)
    4) contrast normalize (CLAHE)
    """
    img = resize_keep_aspect(bgr_img, TARGET_WIDTH)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # light denoise
    blur = cv2.GaussianBlur(gray, GAUSSIAN_BLUR, 0)

    # contrast normalize with CLAHE (better than plain equalizeHist for varied lighting)
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=CLAHE_TILE)
    norm = clahe.apply(blur)

    return norm


def save_image(path, img):
    # Ensure PNG output for consistent quality
    cv2.imwrite(path, img)


def preprocess_folder(input_dir, output_dir, prefix_debug=None, max_debug=3):
    patterns = ["*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"]
    files = []
    for p in patterns:
        files.extend(glob.glob(os.path.join(input_dir, p)))
    files = sorted(files)

    if not files:
        print(f"[WARN] No images found in {input_dir}")
        return 0

    debug_count = 0
    processed = 0

    for fpath in files:
        bgr = cv2.imread(fpath)
        if bgr is None:
            print(f"[WARN] Could not read: {fpath}")
            continue

        out = preprocess_image(bgr)

        base = os.path.splitext(os.path.basename(fpath))[0]
        out_path = os.path.join(output_dir, f"{base}_p.png")
        save_image(out_path, out)
        processed += 1

        # Save a few debug previews
        if prefix_debug and debug_count < max_debug:
            dbg_path = os.path.join(DEBUG_DIR, f"{prefix_debug}_{base}_preprocessed.png")
            save_image(dbg_path, out)
            debug_count += 1

    return processed


def preprocess_template(template_path, output_dir):
    bgr = cv2.imread(template_path)
    if bgr is None:
        raise FileNotFoundError(f"Template not found or unreadable: {template_path}")

    out = preprocess_image(bgr)
    out_path = os.path.join(output_dir, "RM50_template_p.png")
    save_image(out_path, out)

    dbg_path = os.path.join(DEBUG_DIR, "template_preprocessed.png")
    save_image(dbg_path, out)

    return out_path


def main():
    ensure_dirs()

    print("=== Step 2: Preprocessing Started ===")

    # Template
    try:
        t_out = preprocess_template(TEMPLATE_PATH, OUT_TEMPLATE_DIR)
        print(f"[OK] Template saved: {t_out}")
    except Exception as e:
        print(f"[ERROR] Template preprocessing failed: {e}")
        return

    # Genuine
    g_count = preprocess_folder(INPUT_GENUINE_DIR, OUT_GENUINE_DIR, prefix_debug="genuine", max_debug=3)
    print(f"[OK] Genuine processed: {g_count}")

    # Counterfeit
    f_count = preprocess_folder(INPUT_FAKE_DIR, OUT_FAKE_DIR, prefix_debug="fake", max_debug=3)
    print(f"[OK] Counterfeit processed: {f_count}")

    print("=== Step 2: Preprocessing Done ===")
    print("Check:")
    print(" - output/preprocessed/template/RM50_template_p.png")
    print(" - output/preprocessed/genuine/*_p.png")
    print(" - output/preprocessed/counterfeit/*_p.png")
    print(" - output/debug/ (preview images)")


if __name__ == "__main__":
    main()
