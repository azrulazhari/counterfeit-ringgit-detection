import cv2
from image_io import read_image
import numpy as np


def load_gray(path: str):
    img = read_image(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return img


def center_roi(img, roi_ratio=0.90):
    h, w = img.shape[:2]
    new_w = int(w * roi_ratio)
    new_h = int(h * roi_ratio)
    x1 = (w - new_w) // 2
    y1 = (h - new_h) // 2
    return img[y1:y1+new_h, x1:x1+new_w]


def align_test_to_template(template_gray, test_gray, nfeatures=3000, good_dist_thresh=55):
    """
    Align test to template using ORB + RANSAC homography.
    Returns: aligned_test, aligned_ok, details(dict)
    """
    tpl = center_roi(template_gray, 0.90)
    tst = center_roi(test_gray, 0.90)

    orb = cv2.ORB_create(nfeatures=nfeatures)
    kp1, des1 = orb.detectAndCompute(tpl, None)
    kp2, des2 = orb.detectAndCompute(tst, None)

    if des1 is None or des2 is None or len(kp1) < 10 or len(kp2) < 10:
        return None, False, {"reason": "no_features"}

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = sorted(bf.match(des1, des2), key=lambda x: x.distance)

    good = [m for m in matches if m.distance <= good_dist_thresh]
    if len(good) < 12:
        return None, False, {"reason": "too_few_good_matches", "good": len(good)}

    pts1 = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    pts2 = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

    H, mask = cv2.findHomography(pts2, pts1, cv2.RANSAC, 5.0)  # warp test -> template
    if H is None or mask is None:
        return None, False, {"reason": "homography_failed"}

    inliers = int(mask.sum())
    inlier_ratio = inliers / float(len(good))

    # Warp the ORIGINAL test (not ROI) into template size
    hT, wT = template_gray.shape[:2]
    aligned_full = cv2.warpPerspective(test_gray, H, (wT, hT), flags=cv2.INTER_LINEAR)

    details = {
        "good": len(good),
        "inliers": inliers,
        "inlier_ratio": float(inlier_ratio)
    }

    # alignment is OK only if geometry is consistent
    aligned_ok = (inlier_ratio >= 0.80 and inliers >= 30)
    return aligned_full, aligned_ok, details
