from app_paths import SESSION_DIR, config_path, require_references
import os
import json
import re
from orb_module import orb_match
from ssim_module import ssim_compare
from ocr_module import read_serial

DEBUG_DIR = str(SESSION_DIR / "debug_dual_rm100_back")

# strict serial: 2 letters + 7 digits
SERIAL_RE = re.compile(r"^[A-Z]{2}[0-9]{7}$")
# display serial: 9-char core + optional trailing alnum (the X suffix)

def load_dual_cfg():
    path = config_path("dual_thresholds_rm100_back.json")
    if not os.path.exists(path):
        return None
    with open(path, "r") as f:
        return json.load(f)


def best_match_against_refs(test_path_preprocessed, ref_paths, out_dir, tag):
    best = {
        "score": -1.0,
        "ref": None,
        "orb": 0.0,
        "ssim": 0.0,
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

def is_valid_serial(s: str) -> bool:
    # Strict format expected by this app: 2 letters + 7 digits only.
    return bool(s) and bool(SERIAL_RE.match(s))

def verify_dual_back(test_path_preprocessed, original_path=None):
    gen_refs = require_references("RM100_BACK", "train", "genuine")
    fak_refs = require_references("RM100_BACK", "train", "counterfeit")

    os.makedirs(DEBUG_DIR, exist_ok=True)

    # ---- Visual matching ----
    best_gen = best_match_against_refs(test_path_preprocessed, gen_refs, DEBUG_DIR, tag="GEN")
    best_fak = best_match_against_refs(test_path_preprocessed, fak_refs, DEBUG_DIR, tag="FAK")

    margin = float(best_gen["score"]) - float(best_fak["score"])
    confidence = abs(margin)

    cfg = load_dual_cfg()
    if cfg is None:
        gen_score_min = 45.0
        fak_score_min = 45.0
    else:
        gen_score_min = float(cfg.get("gen_score_min", 45.0))
        fak_score_min = float(cfg.get("fak_score_min", 45.0))

    # Visual decision
    FAK_STRONG = 55.0
    FAK_MARGIN = -1.5
    HIGH_CONF = 6.0
    MED_CONF = 3.0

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
        f"Best GEN combo={best_gen['score']:.2f} (ORB={best_gen['orb']:.2f}, SSIM={best_gen['ssim']:.2f}) ref={os.path.basename(best_gen['ref']) if best_gen['ref'] else 'None'}",
        f"Best FAK combo={best_fak['score']:.2f} (ORB={best_fak['orb']:.2f}, SSIM={best_fak['ssim']:.2f}) ref={os.path.basename(best_fak['ref']) if best_fak['ref'] else 'None'}",
        f"margin(GEN-FAK)={margin:.2f}",
    ]

    # ---- OCR (BACK) ----
    if original_path:
        ocr = read_serial(original_path)
    else:
        ocr = {
            "serial": "",
            "serial_display": "",
            "top_serial": "",
            "top_serial_display": "",
            "right_serial": "",
            "right_serial_display": "",
            "right_serial_raw": "",
            "right_serial_display_raw": "",
            "anomaly": False,
            "format_invalid": False,
            "confidence": 0.0,
            "right_ocr_conf": 0.0,
            "right_ocr_valid": False,
            "top_right_similar": 1.0,
        }

    # Core (strict 9 chars)
    serial_core  = ocr.get("serial", "")
    top_core     = ocr.get("top_serial", "")
    right_core   = ocr.get("right_serial", "")

    # Display (can include trailing X)
    serial_display = ocr.get("serial_display", "")
    top_disp       = ocr.get("top_serial_display", "")
    right_disp     = ocr.get("right_serial_display", "")

    # Raw right OCR (before any repair) — this is what we compare against top for anomaly
    right_disp_raw = ocr.get("right_serial_display_raw", "")

    ocr_conf         = float(ocr.get("confidence", 0.0))
    top_ocr_conf     = float(ocr.get("top_ocr_conf", ocr_conf))
    right_ocr_conf   = float(ocr.get("right_ocr_conf", 0.0))
    right_ocr_valid  = bool(ocr.get("right_ocr_valid", False))
    top_right_sim    = float(ocr.get("top_right_similar", 1.0))

    # ---------- SERIAL RULES ----------
    # Compare top vs raw-right by CORE serial (first 9 chars) so trailing suffix
    # Differences confined to a trailing suffix do not count as a mismatch.
    top_norm = re.sub(r"[^A-Z0-9]", "", (top_disp or "").upper())
    right_norm = re.sub(r"[^A-Z0-9]", "", (right_disp_raw or "").upper())
    top_cmp = top_norm[:9]
    right_cmp = right_norm[:9]

    # Only trust mismatch if BOTH reads are reasonably confident/readable and
    # difference is not just tiny OCR noise (e.g., one char off).
    if (
        top_cmp and right_cmp and
        len(top_cmp) == 9 and len(right_cmp) == 9 and
        float(top_ocr_conf) >= 55.0 and float(right_ocr_conf) >= 55.0
    ):
        diff_count = sum(1 for a, b in zip(top_cmp, right_cmp) if a != b)
        # Treat near-match as non-mismatch when similarity is high and only 1 char differs.
        serial_mismatch = not (diff_count <= 1 and float(top_right_sim) >= 0.85)
    else:
        serial_mismatch = False

    # Format invalid if either side exists and is not in accepted display format.
    top_format_bad = bool(top_disp) and float(top_ocr_conf) >= 60.0 and (not is_valid_serial(top_norm))
    right_format_bad = bool(right_disp_raw) and float(right_ocr_conf) >= 60.0 and (not is_valid_serial(right_norm))
    serial_format_invalid = bool(top_format_bad or right_format_bad)

    # Decide if serial rules should override (only if OCR is confident)
    CONF_FORCE = 35.0
    serial_forced = False
    serial_reason = ""

    if ocr_conf >= CONF_FORCE:
        reason_parts = []

        if serial_mismatch:
            final = "COUNTERFEIT"
            serial_forced = True
            reason_parts.append(
                f"serial numbers do not match (top: {top_disp or 'N/A'}, right: {right_disp_raw or 'N/A'})"
            )
            reasons.append(
                f"Serial numbers are different (top={top_disp or 'N/A'}, right={right_disp_raw or 'N/A'})"
            )

        if serial_format_invalid:
            final = "COUNTERFEIT"
            serial_forced = True
            bad_parts = []
            if top_format_bad:
                bad_parts.append(f"top={top_disp or 'N/A'}")
            if right_format_bad:
                bad_parts.append(f"right={right_disp_raw or 'N/A'}")
            reason_parts.append(
                "serial format is invalid (expected: 2 letters + 7 digits only)"
            )
            reasons.append("Serial format invalid (" + ", ".join(bad_parts) + ")")

        if reason_parts:
            serial_reason = "Counterfeit because " + " and ".join(reason_parts) + "."
    else:
        reasons.append(f"OCR confidence low ({ocr_conf:.1f}) → serial rules not forced")

    # Log right OCR diagnostic
    reasons.append(
        f"Right OCR raw={right_disp_raw!r} valid={right_ocr_valid} conf={right_ocr_conf:.1f} "
        f"top_right_sim={top_right_sim:.2f}"
    )

    return {
        "final": final,
        "best_gen": best_gen,
        "best_fak": best_fak,
        "margin": margin,
        "reasons": reasons,

        # Serial outputs
        "serial": serial_core,
        "serial_display": serial_display,
        "top_serial": top_core,
        "top_serial_display": top_disp,
        "right_serial": right_core,
        "right_serial_display": right_disp,

        # Raw right OCR (before repair) — what anomaly is based on
        "right_serial_raw": ocr.get("right_serial_raw", ""),
        "right_serial_display_raw": right_disp_raw,

        "serial_anomaly": serial_mismatch,
        "serial_format_invalid": serial_format_invalid,

        "serial_forced": serial_forced,
        "serial_reason": serial_reason,
        "ocr_confidence": ocr_conf,

        # New diagnostics
        "right_ocr_conf": right_ocr_conf,
        "right_ocr_valid": right_ocr_valid,
        "top_right_similar": top_right_sim,
    }


if __name__ == "__main__":
    print("Use via GUI: verify_dual_back(preprocessed_path, original_path=raw_path)")
