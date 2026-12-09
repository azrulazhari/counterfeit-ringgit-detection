from app_paths import RUNTIME_ROOT, SESSION_DIR, require_references
import json
from reference_dual import best_match_against_refs

OUT_JSON = RUNTIME_ROOT / "research" / "dual_thresholds_rm100_front.json"

def safe_percentile(values, p):
    if not values:
        return None
    values = sorted(values)
    k = int(round((p/100.0) * (len(values)-1)))
    return values[max(0, min(len(values)-1, k))]

def main():
    gen_refs = require_references("RM100_FRONT", "train", "genuine")
    fak_refs = require_references("RM100_FRONT", "train", "counterfeit")
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    if len(gen_refs) < 3 or len(fak_refs) < 3:
        raise RuntimeError("Need at least 3 refs in each train folder to calibrate.")

    # For calibration, treat each train item as a query and compare to refs (excluding itself when possible).
    gen_margins = []
    fak_margins = []
    gen_gen_scores = []
    fak_fak_scores = []

    # --- Genuine calibration ---
    for q in gen_refs:
        refs_gen = [r for r in gen_refs if r != q] or gen_refs
        refs_fak = fak_refs

        best_gen = best_match_against_refs(q, refs_gen, SESSION_DIR / "_calib", tag="CAL_G")
        best_fak = best_match_against_refs(q, refs_fak, SESSION_DIR / "_calib", tag="CAL_F")

        margin = best_gen["score"] - best_fak["score"]
        gen_margins.append(margin)
        gen_gen_scores.append(best_gen["score"])

    # --- Counterfeit calibration ---
    for q in fak_refs:
        refs_fak = [r for r in fak_refs if r != q] or fak_refs
        refs_gen = gen_refs

        best_fak = best_match_against_refs(q, refs_fak, SESSION_DIR / "_calib", tag="CAL_FF")
        best_gen = best_match_against_refs(q, refs_gen, SESSION_DIR / "_calib", tag="CAL_GG")

        margin = best_gen["score"] - best_fak["score"]
        fak_margins.append(margin)
        fak_fak_scores.append(best_fak["score"])

    # Pick conservative thresholds:
    # - Genuine threshold: keep most genuine as genuine (10th percentile margin)
    # - Counterfeit threshold: keep most counterfeit as counterfeit (90th percentile margin but negative side)
    gen_margin_min = safe_percentile(gen_margins, 10)   # genuine usually has positive margin
    fak_margin_max = safe_percentile(fak_margins, 90)   # counterfeit usually has negative margin

    # Also require minimum "match strength" to commit
    gen_score_min = safe_percentile(gen_gen_scores, 10)
    fak_score_min = safe_percentile(fak_fak_scores, 10)

    cfg = {
        "gen_margin_min": float(gen_margin_min if gen_margin_min is not None else 0.0),
        "fak_margin_max": float(fak_margin_max if fak_margin_max is not None else 0.0),
        "gen_score_min": float(gen_score_min if gen_score_min is not None else 0.0),
        "fak_score_min": float(fak_score_min if fak_score_min is not None else 0.0),
    }

    with open(OUT_JSON, "w") as f:
        json.dump(cfg, f, indent=2)

    print("[OK] Saved calibration:", OUT_JSON)
    print("Calibration values:", cfg)
    print("Genuine margins:", gen_margins)
    print("Counterfeit margins:", fak_margins)

if __name__ == "__main__":
    main()
