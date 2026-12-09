import os
import cv2
from image_io import write_image
import numpy as np
from skimage.metrics import structural_similarity as ssim
from align_module import load_gray, align_test_to_template


def roi_for_ssim(img):
    """
    Use an inner ROI (remove borders/background).
    Tune these if needed.
    """
    h, w = img.shape[:2]
    x1 = int(w * 0.08)
    x2 = int(w * 0.92)
    y1 = int(h * 0.08)
    y2 = int(h * 0.92)
    return img[y1:y2, x1:x2]


def ssim_compare(template_path: str, test_path: str, out_debug_img: str):
    tpl = load_gray(template_path)
    tst = load_gray(test_path)

    aligned, aligned_ok, align_details = align_test_to_template(tpl, tst)

    # If alignment fails, fall back to resize (but mark aligned_ok False)
    if aligned is None:
        h, w = tpl.shape[:2]
        aligned = cv2.resize(tst, (w, h), interpolation=cv2.INTER_AREA)
        aligned_ok = False

    tpl_roi = roi_for_ssim(tpl)
    ali_roi = roi_for_ssim(aligned)

    score, diff = ssim(tpl_roi, ali_roi, full=True)
    ssim_score = float(np.clip(score * 100.0, 0.0, 100.0))

    diff_img = (diff * 255).astype("uint8")
    thresh = cv2.threshold(diff_img, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]

    os.makedirs(os.path.dirname(out_debug_img), exist_ok=True)

    tpl_bgr = cv2.cvtColor(tpl_roi, cv2.COLOR_GRAY2BGR)
    ali_bgr = cv2.cvtColor(ali_roi, cv2.COLOR_GRAY2BGR)
    diff_heat = cv2.applyColorMap(diff_img, cv2.COLORMAP_JET)
    thresh_bgr = cv2.cvtColor(thresh, cv2.COLOR_GRAY2BGR)

    combo = np.hstack([tpl_bgr, ali_bgr, diff_heat, thresh_bgr])
    write_image(out_debug_img, combo)

    # New thresholds (we’ll tune after batch)
    if ssim_score >= 35 and aligned_ok:
        decision = "STRUCTURE_OK"
    elif ssim_score >= 20:
        decision = "STRUCTURE_BORDERLINE"
    else:
        decision = "STRUCTURE_BAD"

    details = {
        "aligned_ok": aligned_ok,
        "ssim_score": ssim_score,
        "align_details": align_details
    }

    return ssim_score, decision, out_debug_img, details


if __name__ == "__main__":
    template = "output/preprocessed/template/RM50_template_p.png"
    test_img = "output/preprocessed/genuine/RM50_G_1_p.png"
    out_img = "output/debug/ssim_test.png"

    ssim_score, decision, saved, details = ssim_compare(template, test_img, out_img)
    print("SSIM Score:", ssim_score)
    print("Decision:", decision)
    print("Saved:", saved)
    print("Details:", details)
