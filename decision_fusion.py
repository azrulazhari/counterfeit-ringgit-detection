import os
import json
from orb_module import orb_match
from ssim_module import ssim_compare

CFG = None

def load_cfg():
    cfg_path = "config/thresholds.json"
    if not os.path.exists(cfg_path):
        # fallback defaults if tuning not done yet
        return {
            "orb_score_genuine": 60,
            "min_good_matches": 200,
            "min_inlier_ratio": 0.85,
            "ssim_ok": 35,
            "ssim_soft": 20,
            "ssim_very_low": 10,
            "orb_very_low": 25
        }
    with open(cfg_path, "r") as f:
        return json.load(f)


def fuse_decision(orb_score, orb_details, ssim_score, ssim_details):
    global CFG
    if CFG is None:
        CFG = load_cfg()

    reasons = []
    good_matches = orb_details.get("good_matches", 0)
    inlier_ratio = orb_details.get("inlier_ratio", 0.0)
    aligned_ok = bool(ssim_details.get("aligned_ok", False))

    reasons.append(f"ORB score={orb_score:.2f}, good_matches={good_matches}, inlier_ratio={inlier_ratio:.3f}")
    reasons.append(f"SSIM score={ssim_score:.2f}, aligned_ok={aligned_ok}")
    reasons.append(f"CFG={CFG}")

    orb_ok = (
        orb_score >= CFG["orb_score_genuine"] and
        good_matches >= CFG["min_good_matches"] and
        inlier_ratio >= CFG["min_inlier_ratio"]
    )

    counterfeit_by_orb = (
        orb_score <= CFG["orb_very_low"] or
        good_matches <= CFG["good_very_low"]
    )

    counterfeit_by_ssim = (
        ssim_score <= CFG["ssim_very_low"] and
        (not aligned_ok)
    )

    # Strict genuine (stops counterfeit -> genuine)
    if orb_ok and ssim_score >= CFG["ssim_soft"]:
        return "GENUINE", reasons

    if counterfeit_by_orb or counterfeit_by_ssim:
        return "COUNTERFEIT", reasons

    return "SUSPICIOUS", reasons



def verify_one_note(template_path, test_path, out_dir="output/debug"):
    os.makedirs(out_dir, exist_ok=True)

    orb_out = os.path.join(out_dir, "fusion_orb.png")
    ssim_out = os.path.join(out_dir, "fusion_ssim.png")

    orb_score, _, orb_saved, orb_details = orb_match(template_path, test_path, orb_out)
    ssim_score, _, ssim_saved, ssim_details = ssim_compare(template_path, test_path, ssim_out)

    final_label, reasons = fuse_decision(orb_score, orb_details, ssim_score, ssim_details)

    return {
        "final": final_label,
        "orb_score": orb_score,
        "ssim_score": ssim_score,
        "orb_details": orb_details,
        "ssim_details": ssim_details,
        "debug_orb": orb_saved,
        "debug_ssim": ssim_saved,
        "reasons": reasons,
    }


if __name__ == "__main__":
    template = "output/preprocessed/template/RM50_template_p.png"
    test_img = "output/preprocessed/genuine/RM50_G_1_p.png"
    res = verify_one_note(template, test_img)

    print("\n=== FUSION RESULT ===")
    print("Final:", res["final"])
    print("ORB:", res["orb_score"])
    print("SSIM:", res["ssim_score"])
    for r in res["reasons"]:
        print("-", r)
