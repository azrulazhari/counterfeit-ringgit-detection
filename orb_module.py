import os
import cv2
from image_io import read_image, write_image
import numpy as np


def load_gray(path: str):
    img = read_image(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return img


def center_roi(img, roi_ratio=0.75):
    """
    Crop a centered ROI to reduce background influence.
    roi_ratio=0.75 keeps 75% of width/height (centered).
    """
    h, w = img.shape[:2]
    new_w = int(w * roi_ratio)
    new_h = int(h * roi_ratio)
    x1 = (w - new_w) // 2
    y1 = (h - new_h) // 2
    return img[y1:y1 + new_h, x1:x1 + new_w]


def orb_match(template_path: str, test_path: str, out_match_img: str,
              roi_ratio=0.75, nfeatures=2000, good_dist_thresh=50):
    """
    Returns:
      score (0-100), decision(str), debug_path(str), details(dict)

    score is based on:
      - ratio of good matches
      - RANSAC inlier ratio (geometric consistency)
    """
    tpl = load_gray(template_path)
    tst = load_gray(test_path)

    tpl_roi = center_roi(tpl, roi_ratio=roi_ratio)
    tst_roi = center_roi(tst, roi_ratio=roi_ratio)

    orb = cv2.ORB_create(nfeatures=nfeatures)

    kp1, des1 = orb.detectAndCompute(tpl_roi, None)
    kp2, des2 = orb.detectAndCompute(tst_roi, None)

    if des1 is None or des2 is None or len(kp1) < 8 or len(kp2) < 8:
        details = {
            "kp_template": 0 if kp1 is None else len(kp1),
            "kp_test": 0 if kp2 is None else len(kp2),
            "good_matches": 0,
            "total_matches": 0,
            "inliers": 0,
            "inlier_ratio": 0.0
        }
        return 0.0, "NO_FEATURES", None, details

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = bf.match(des1, des2)
    matches = sorted(matches, key=lambda x: x.distance)

    total_matches = len(matches)
    good_matches = [m for m in matches if m.distance <= good_dist_thresh]
    good_count = len(good_matches)

    # --- RANSAC homography inlier ratio ---
    inlier_ratio = 0.0
    inliers = 0
    if good_count >= 8:
        pts1 = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        pts2 = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

        H, mask = cv2.findHomography(pts1, pts2, cv2.RANSAC, 5.0)
        if mask is not None:
            inliers = int(mask.sum())
            inlier_ratio = inliers / float(good_count)

    # Score components (0..1)
    good_ratio = good_count / float(max(1, total_matches))
    # Better combine: make "good_ratio" matter more
    combined = 0.60 * good_ratio + 0.40 * inlier_ratio
    score = float(np.clip(combined * 100.0, 0.0, 100.0))

    # Hard rule: require enough good matches, otherwise it can't be genuine
    MIN_GOOD_MATCHES = 200
    MIN_INLIER_RATIO = 0.85

    if score >= 60 and good_count >= MIN_GOOD_MATCHES and inlier_ratio >= MIN_INLIER_RATIO:
     decision = "LIKELY_GENUINE"
    elif score >= 45:
     decision = "BORDERLINE"
    else:
     decision = "LIKELY_FAKE"


    # Save debug match image (draw top N matches)
    os.makedirs(os.path.dirname(out_match_img), exist_ok=True)
    draw_n = min(60, total_matches)
    vis = cv2.drawMatches(tpl_roi, kp1, tst_roi, kp2, matches[:draw_n], None,
                          flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    write_image(out_match_img, vis)

    details = {
        "kp_template": len(kp1),
        "kp_test": len(kp2),
        "good_matches": good_count,
        "total_matches": total_matches,
        "inliers": inliers,
        "inlier_ratio": float(inlier_ratio),
        "good_ratio": float(good_ratio)
    }

    return score, decision, out_match_img, details


if __name__ == "__main__":
    # Quick manual test (change these paths if your folders differ)
    template = "output/preprocessed/template/RM50_template_p.png"
    test_img = "output/preprocessed/counterfeit/RM50_F_1_p.png"
    out_img = "output/debug/orb_match_test.png"

    score, decision, saved, details = orb_match(template, test_img, out_img)
    print("ORB Score:", score)
    print("Decision:", decision)
    print("Saved:", saved)
    print("Details:", details)
