import os
from orb_module import orb_match
from ssim_module import ssim_compare

GEN_REF_DIR = "output/preprocessed/genuine"  # use your 10 genuine as references


def list_ref_images():
    files = []
    for name in os.listdir(GEN_REF_DIR):
        if name.lower().endswith((".png", ".jpg", ".jpeg")):
            files.append(os.path.join(GEN_REF_DIR, name))
    return sorted(files)


def verify_against_references(test_path: str, out_dir="output/debug_ref"):
    """
    Compare test image against ALL genuine references.
    Return best ORB + best SSIM results.
    """
    os.makedirs(out_dir, exist_ok=True)
    refs = list_ref_images()
    if not refs:
        raise RuntimeError("No genuine references found in output/preprocessed/genuine")

    best_orb = (-1, None, None, None)   # score, ref_path, saved_img, details
    best_ssim = (-1, None, None, None)  # score, ref_path, saved_img, details

    for ref_path in refs:
        orb_out = os.path.join(out_dir, f"orb_{os.path.basename(ref_path)}.png")
        ssim_out = os.path.join(out_dir, f"ssim_{os.path.basename(ref_path)}.png")

        orb_score, _, orb_saved, orb_details = orb_match(ref_path, test_path, orb_out)
        ssim_score, _, ssim_saved, ssim_details = ssim_compare(ref_path, test_path, ssim_out)

        if orb_score > best_orb[0]:
            best_orb = (orb_score, ref_path, orb_saved, orb_details)

        if ssim_score > best_ssim[0]:
            best_ssim = (ssim_score, ref_path, ssim_saved, ssim_details)

    # ---- Decision rule (simple + robust) ----
    # Genuine if it matches strongly with at least one genuine reference.
    # Otherwise counterfeit or suspicious.
    best_orb_score, orb_ref, orb_img, orb_details = best_orb
    best_ssim_score, ssim_ref, ssim_img, ssim_details = best_ssim

    good_matches = orb_details.get("good_matches", 0)
    inlier_ratio = orb_details.get("inlier_ratio", 0.0)
    aligned_ok = bool(ssim_details.get("aligned_ok", False))

    # Stricter genuine gate: reduces counterfeit -> genuine
    GEN_ORB_SCORE = 65
    GEN_MIN_GOOD = 220
    GEN_MIN_INLIER = 0.85
    GEN_MIN_SSIM = 30

    # Counterfeit gate (still conservative)
    FAKE_MAX_SSIM = 10
    FAKE_MAX_ORB = 55

    if (best_orb_score >= GEN_ORB_SCORE and
        good_matches >= GEN_MIN_GOOD and
        inlier_ratio >= GEN_MIN_INLIER and
        best_ssim_score >= GEN_MIN_SSIM and
        aligned_ok):
        final = "GENUINE"

    elif (best_ssim_score <= FAKE_MAX_SSIM and (not aligned_ok) and best_orb_score <= FAKE_MAX_ORB):
        final = "COUNTERFEIT"

    else:
        final = "SUSPICIOUS"


    reasons = [
        f"BEST ORB={best_orb_score:.2f} vs {os.path.basename(orb_ref)} | good_matches={good_matches} | inlier_ratio={inlier_ratio:.3f}",
        f"BEST SSIM={best_ssim_score:.2f} vs {os.path.basename(ssim_ref)} | aligned_ok={aligned_ok}",
    ]

    return {
        "final": final,
        "best_orb_score": best_orb_score,
        "best_ssim_score": best_ssim_score,
        "best_orb_ref": orb_ref,
        "best_ssim_ref": ssim_ref,
        "reasons": reasons,
        "debug_best_orb_img": orb_img,
        "debug_best_ssim_img": ssim_img,
    }


if __name__ == "__main__":
    test_img = "output/preprocessed/genuine/RM50_G_1_p.png"
    res = verify_against_references(test_img)

    print("\n=== REF-FUSION RESULT ===")
    print("Final:", res["final"])
    print("Best ORB:", res["best_orb_score"])
    print("Best SSIM:", res["best_ssim_score"])
    for r in res["reasons"]:
        print("-", r)
