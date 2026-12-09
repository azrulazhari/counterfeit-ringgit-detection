import argparse
from app_paths import GROUPS, SESSION_DIR, reference_folder
import os
import glob
import cv2
from image_io import read_image, write_image

TARGET_WIDTH = 900
GAUSSIAN_BLUR = (5, 5)
CLAHE_CLIP = 2.0
CLAHE_TILE = (8, 8)

def resize_keep_aspect(img, target_width=900):
    h, w = img.shape[:2]
    if w == 0:
        return img
    if w == target_width:
        return img
    scale = target_width / float(w)
    return cv2.resize(img, (target_width, int(h * scale)), interpolation=cv2.INTER_AREA)

def preprocess(bgr):
    img = resize_keep_aspect(bgr, TARGET_WIDTH)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, GAUSSIAN_BLUR, 0)
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=CLAHE_TILE)
    return clahe.apply(blur)

def main():
    parser = argparse.ArgumentParser(description="Stage processed reference images without changing the dataset.")
    parser.add_argument("group", choices=GROUPS)
    group = parser.parse_args().group
    for split, label in (("train", "genuine"), ("train", "counterfeit"),
                         ("test", "genuine"), ("test", "counterfeit")):
        folder = reference_folder(group, split, label)
        output = SESSION_DIR / "prepared-references" / group / split / label
        files = []
        for ext in ("*.jpg","*.jpeg","*.png","*.JPG","*.JPEG","*.PNG"):
            files.extend(glob.glob(os.path.join(folder, ext)))
        files = sorted(files)

        if not files:
            print(f"[WARN] No images found in {folder}")
            continue

        output.mkdir(parents=True, exist_ok=True)
        for f in files:
            if f.lower().endswith("_p.png"):
                continue
            bgr = read_image(f)
            if bgr is None:
                print(f"[WARN] Cannot read {f}")
                continue

            out = preprocess(bgr)
            base = os.path.splitext(os.path.basename(f))[0]
            out_path = str(output / f"{base}_p.png")
            if not write_image(out_path, out):
                raise OSError(f"Could not write {out_path}")

        print(f"Processed references staged in {output}")

if __name__ == "__main__":
    main()
