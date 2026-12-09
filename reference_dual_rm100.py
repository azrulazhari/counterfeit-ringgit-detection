from app_paths import SESSION_DIR, config_path, require_references
import os
import json
from orb_module import orb_match
from ssim_module import ssim_compare
from ocr_module import read_serial


# Debug outputs for GUI/batch runs
DEBUG_DIR = str(SESSION_DIR / "debug_dual_rm100_front")


def load_dual_cfg():
    path = config_path("dual_thresholds_rm100_front.json")
    if not os.path.exists(path):
        return None
    with open(path, "r") as f:
        return json.load(f)



def best_match_against_refs(test_path_preprocessed, ref_paths, out_dir, tag):
    best = {
        "score": -1.0,
        "ref": None,
        "orb": None,
        "ssim": None,
        "orb_details": {},
        "ssim_details": {},
        "debug_orb": None,
        "debug_ssim": None,
    }

    os.makedirs(out_dir, exist_ok=True)

    for ref_path in ref_paths:
        orb_out = os.path.join(out_dir, f"{tag}_orb_{os.path.basename(ref_path)}.png")
        ssim_out = os.path.join(out_dir, f"{tag}_ssim_{os.path.basename(ref_path)}.png")

        orb_score, _, orb_saved, orb_details = orb_match(ref_path, test_path_preprocessed, orb_out)
        ssim_score, _, ssim_saved, ssim_details = ssim_compare(ref_path, test_path_preprocessed, ssim_out)

        # Combine ORB+SSIM for ranking only
        combo = 0.65 * float(orb_score) + 0.35 * float(ssim_score)

        if combo > best["score"]:
            best.update({
                "score": combo,
                "ref": ref_path,
                "orb": float(orb_score),
                "ssim": float(ssim_score),
                "orb_details": orb_details or {},
                "ssim_details": ssim_details or {},
                "debug_orb": orb_saved,
                "debug_ssim": ssim_saved,
            })

    return best


def verify_dual(test_path_preprocessed, original_path=None):
    """
    test_path_preprocessed: preprocessed image path (e.g., output/gui/user_input_p.png)
    original_path: original uploaded image path for OCR (e.g., .jpg/.jpeg)
    """
    gen_refs = require_references("RM100_FRONT", "train", "genuine")
    fak_refs = require_references("RM100_FRONT", "train", "counterfeit")

    out_dir = DEBUG_DIR
    os.makedirs(out_dir, exist_ok=True)

    best_gen = best_match_against_refs(test_path_preprocessed, gen_refs, out_dir, tag="GEN")
    best_fak = best_match_against_refs(test_path_preprocessed, fak_refs, out_dir, tag="FAK")

    # Evidence features
    g_orb = best_gen.get("orb", 0.0) or 0.0
    g_ssim = best_gen.get("ssim", 0.0) or 0.0
    g_good = int((best_gen.get("orb_details") or {}).get("good_matches", 0))
    g_inlier = float((best_gen.get("orb_details") or {}).get("inlier_ratio", 0.0))
    g_aligned = bool((best_gen.get("ssim_details") or {}).get("aligned_ok", False))

    f_orb = best_fak.get("orb", 0.0) or 0.0
    f_ssim = best_fak.get("ssim", 0.0) or 0.0

    # Primary decision: which side matches better?
    margin = float(best_gen["score"]) - float(best_fak["score"])
    confidence = abs(margin)

    cfg = load_dual_cfg()
    if cfg is None:
        # fallback (loose)
        gen_score_min = 45
        fak_score_min = 45
    else:
        gen_score_min = float(cfg.get("gen_score_min", 45))
        fak_score_min = float(cfg.get("fak_score_min", 45))

    # Tunable decision thresholds
    FAK_STRONG = 55.0      # fake match is strong
    FAK_MARGIN = -1.5      # fake is at least slightly stronger
    HIGH_CONF = 6.0        # strong evidence
    MED_CONF = 3.0         # moderate evidence

    # --- Decision rules ---
    if float(best_fak["score"]) >= FAK_STRONG and margin <= FAK_MARGIN:
        final = "COUNTERFEIT"
    else:
        if confidence >= HIGH_CONF:
            final = "GENUINE" if margin > 0 else "COUNTERFEIT"
        elif confidence >= MED_CONF:
            if margin > 0 and float(best_gen["score"]) >= gen_score_min * 0.9:
                final = "GENUINE"
            elif margin < 0 and float(best_fak["score"]) >= fak_score_min * 0.9:
                final = "COUNTERFEIT"
            else:
                final = "SUSPICIOUS"
        else:
            final = "SUSPICIOUS"

    reasons = [
        f"Best GEN combo={best_gen['score']:.2f} (ORB={g_orb:.2f}, SSIM={g_ssim:.2f}) ref={os.path.basename(best_gen['ref']) if best_gen['ref'] else 'None'}",
        f"Best FAK combo={best_fak['score']:.2f} (ORB={f_orb:.2f}, SSIM={f_ssim:.2f}) ref={os.path.basename(best_fak['ref']) if best_fak['ref'] else 'None'}",
        f"margin(GEN-FAK)={margin:.2f}, GEN good={g_good}, inlier={g_inlier:.3f}, aligned_ok={g_aligned}",
    ]

    # --- OCR on ORIGINAL uploaded image (not preprocessed) ---
    if original_path:
        ocr = read_serial(original_path)
    else:
        ocr = {"serial": "", "top_serial": "", "right_serial": "", "anomaly": False}

    return {
        "final": final,
        "best_gen": best_gen,
        "best_fak": best_fak,
        "margin": margin,
        "reasons": reasons,
        "serial": ocr.get("serial", ""),
        "top_serial": ocr.get("top_serial", ""),
        "right_serial": ocr.get("right_serial", ""),
        "serial_anomaly": ocr.get("anomaly", False),
    }


if __name__ == "__main__":
    # quick test (preprocessed image)
    test_img = "output/preprocessed/genuine/RM50_G_1_p.png"
    res = verify_dual(test_img, original_path=None)
    print("\n=== DUAL REF RESULT ===")
    print("Final:", res["final"])
    for r in res["reasons"]:
        print("-", r)
    print("Serial:", res["serial"])
    print("Serial anomaly:", res["serial_anomaly"])