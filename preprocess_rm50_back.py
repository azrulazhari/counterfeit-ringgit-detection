from app_paths import SESSION_DIR, reference_folder
import os
import glob
import cv2
from image_io import read_image, write_image
from gui_app import preprocess_bgr_to_gray  # reuse same preprocessing

def process_folder(folder, output):
    paths = []
    for ext in ("*.jpg","*.jpeg","*.png","*.JPG","*.JPEG"):
        paths += glob.glob(os.path.join(folder, ext))

    count = 0
    output.mkdir(parents=True, exist_ok=True)
    for p in paths:
        if p.lower().endswith("_p.png"):
            continue
        img = read_image(p)
        if img is None:
            continue

        out = preprocess_bgr_to_gray(img)
        out_path = str(output / (os.path.splitext(os.path.basename(p))[0] + "_p.png"))
        if not write_image(out_path, out):
            raise OSError(f"Could not write {out_path}")
        count += 1

    return count


def main():
    folders = [
        "train/genuine",
        "train/counterfeit",
        "test/genuine",
        "test/counterfeit"
    ]

    for f in folders:
        split, label = f.split("/")
        full = reference_folder("RM50_BACK", split, label)
        output = SESSION_DIR / "prepared-references" / "RM50_BACK" / split / label
        if not os.path.exists(full):
            print("Skip:", full)
            continue

        n = process_folder(full, output)
        print("Processed", n, "images into", output)


if __name__ == "__main__":
    main()