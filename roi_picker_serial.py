import argparse
from app_paths import RUNTIME_ROOT, save_roi
import json
import cv2
from image_io import read_image
import tkinter as tk


# Display scaling: make sure the picker window fits on screen
MAX_DISPLAY_W = 1200
MAX_DISPLAY_H = 800


def clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def get_screen_size():
    root = tk.Tk()
    root.withdraw()
    sw = root.winfo_screenwidth()
    sh = root.winfo_screenheight()
    root.destroy()
    return sw, sh


def center_roi_window(win_name: str, win_w: int, win_h: int):
    sw, sh = get_screen_size()
    x = max(0, (sw - win_w) // 2)
    y = max(0, (sh - win_h) // 2)
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, win_w, win_h)
    cv2.moveWindow(win_name, x, y)


def main():
    parser = argparse.ArgumentParser(description="Calibrate ROI using a local back-side image.")
    parser.add_argument("image")
    img_path = parser.parse_args().image
    img0 = read_image(img_path)
    if img0 is None:
        raise FileNotFoundError(f"Cannot read the supplied back-side image: {img_path}")

    h0, w0 = img0.shape[:2]
    print("Original image size:", w0, "x", h0)

    # ---- scale image for DISPLAY ONLY ----
    scale_w = MAX_DISPLAY_W / w0
    scale_h = MAX_DISPLAY_H / h0
    scale = min(1.0, scale_w, scale_h)  # never upscale, only downscale if needed

    if scale < 1.0:
        disp = cv2.resize(img0, (int(w0 * scale), int(h0 * scale)), interpolation=cv2.INTER_AREA)
        print(f"Display scaled to: {disp.shape[1]} x {disp.shape[0]}  (scale={scale:.4f})")
    else:
        disp = img0.copy()
        print("Display scale=1.0 (no resize needed)")

    # Helpful note for user
    print("Tip: drag to select ROI. Press ENTER/SPACE to confirm. Press ESC to cancel.")

    # ---- select ROIs on the DISPLAY image ----
    print("Select TOP serial ROI (horizontal serial).")
    win_top = "Select TOP serial ROI"
    center_roi_window(win_top, disp.shape[1], disp.shape[0])
    r1 = cv2.selectROI(win_top, disp, fromCenter=False, showCrosshair=True)
    cv2.destroyWindow("Select TOP serial ROI")

    print("Select RIGHT serial ROI (vertical serial).")
    win_right = "Select RIGHT serial ROI"
    center_roi_window(win_right, disp.shape[1], disp.shape[0])
    r2 = cv2.selectROI(win_right, disp, fromCenter=False, showCrosshair=True)
    cv2.destroyWindow("Select RIGHT serial ROI")

    x1d, y1d, rw1d, rh1d = r1
    x2d, y2d, rw2d, rh2d = r2

    # Basic validation
    if rw1d <= 0 or rh1d <= 0:
        raise RuntimeError("TOP ROI was not selected (width/height is 0). Try again.")
    if rw2d <= 0 or rh2d <= 0:
        raise RuntimeError("RIGHT ROI was not selected (width/height is 0). Try again.")

    # ---- convert DISPLAY ROI back to ORIGINAL coordinates ----
    x1 = int(round(x1d / scale))
    y1 = int(round(y1d / scale))
    rw1 = int(round(rw1d / scale))
    rh1 = int(round(rh1d / scale))

    x2 = int(round(x2d / scale))
    y2 = int(round(y2d / scale))
    rw2 = int(round(rw2d / scale))
    rh2 = int(round(rh2d / scale))

    # clamp to image bounds
    x1 = max(0, min(x1, w0 - 1))
    y1 = max(0, min(y1, h0 - 1))
    x2 = max(0, min(x2, w0 - 1))
    y2 = max(0, min(y2, h0 - 1))

    rw1 = max(1, min(rw1, w0 - x1))
    rh1 = max(1, min(rh1, h0 - y1))
    rw2 = max(1, min(rw2, w0 - x2))
    rh2 = max(1, min(rh2, h0 - y2))

    # ---- save RELATIVE ROI (0..1) for resolution independence ----
    cfg = {
        "top": {
            "x": clamp01(x1 / w0),
            "y": clamp01(y1 / h0),
            "w": clamp01(rw1 / w0),
            "h": clamp01(rh1 / h0),
        },
        "right": {
            "x": clamp01(x2 / w0),
            "y": clamp01(y2 / h0),
            "w": clamp01(rw2 / w0),
            "h": clamp01(rh2 / h0),
        },
        "pad": 0.03,  # 1% padding around ROI
        "meta": {
            "original_size": [w0, h0],
            "display_scale": scale
        }
    }

    save_roi(cfg)

    print("[OK] Saved:", RUNTIME_ROOT / "serial_roi.json")
    print(json.dumps(cfg, indent=2))


if __name__ == "__main__":
    main()
