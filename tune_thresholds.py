import os, csv, json
import numpy as np

FEATURES_CSV = "output/features.csv"
OUT_JSON = "config/thresholds.json"

def load_rows():
    rows = []
    with open(FEATURES_CSV, "r") as f:
        r = csv.DictReader(f)
        for row in r:
            row["orb_score"] = float(row["orb_score"])
            row["good_matches"] = int(float(row["good_matches"]))
            row["inlier_ratio"] = float(row["inlier_ratio"])
            row["ssim_score"] = float(row["ssim_score"])
            row["aligned_ok"] = int(row["aligned_ok"])
            rows.append(row)
    return rows

def predict(row, cfg):
    orb_ok = (
        row["orb_score"] >= cfg["orb_score_genuine"] and
        row["good_matches"] >= cfg["min_good_matches"] and
        row["inlier_ratio"] >= cfg["min_inlier_ratio"]
    )

    # Strong counterfeit signals
    counterfeit_by_orb = (
        row["orb_score"] <= cfg["orb_very_low"] or
        row["good_matches"] <= cfg["good_very_low"]
    )

    counterfeit_by_ssim = (
        row["ssim_score"] <= cfg["ssim_very_low"] and
        row["aligned_ok"] == 0
    )

    # Genuine rule (must be strict, to stop counterfeit -> genuine)
    if orb_ok and row["ssim_score"] >= cfg["ssim_soft"]:
        return "GENUINE"

    # Counterfeit rule (confident)
    if counterfeit_by_orb or counterfeit_by_ssim:
        return "COUNTERFEIT"

    return "SUSPICIOUS"

def score(rows, cfg):
    correct = 0
    total = 0
    # Strongly penalize "COUNTERFEIT predicted as GENUINE"
    penalty = 0

    for row in rows:
        truth = row["truth"]
        pred = predict(row, cfg)
        total += 1
        if pred == truth:
            correct += 1
        if truth == "COUNTERFEIT" and pred == "GENUINE":
            penalty += 1

    acc = correct / total if total else 0.0
    # penalized metric: each false-genuine on counterfeit counts heavily
    metric = acc - 0.15 * penalty
    return metric, acc, penalty

def main():
    os.makedirs("config", exist_ok=True)
    rows = load_rows()

    best = None
    best_cfg = None
    best_acc = 0
    best_pen = 999

    # Grids (small dataset -> manageable)
    orb_score_genuine_grid = range(55, 76, 5)         # 55..75
    min_good_matches_grid = range(120, 321, 20)       # 120..320
    min_inlier_ratio_grid = [0.75, 0.80, 0.85, 0.90]  # key

    ssim_soft_grid = range(10, 46, 5)                 # 10..45
    ssim_very_low_grid = range(2, 16, 2)              # 2..14

    orb_very_low_grid = range(15, 46, 5)              # 15..45
    good_very_low_grid = range(20, 141, 20)           # 20..140

    for orb_score_genuine in orb_score_genuine_grid:
        for min_good_matches in min_good_matches_grid:
            for min_inlier_ratio in min_inlier_ratio_grid:
                for ssim_soft in ssim_soft_grid:
                    for ssim_very_low in ssim_very_low_grid:
                        for orb_very_low in orb_very_low_grid:
                            for good_very_low in good_very_low_grid:

                                cfg = dict(
                                    orb_score_genuine=orb_score_genuine,
                                    min_good_matches=min_good_matches,
                                    min_inlier_ratio=min_inlier_ratio,
                                    ssim_soft=ssim_soft,
                                    ssim_very_low=ssim_very_low,
                                    orb_very_low=orb_very_low,
                                    good_very_low=good_very_low,
                                )

                                metric, acc, penalty = score(rows, cfg)
                                if best is None or metric > best:
                                    best = metric
                                    best_cfg = cfg
                                    best_acc = acc
                                    best_pen = penalty

    with open(OUT_JSON, "w") as f:
        json.dump(best_cfg, f, indent=2)

    print("[OK] Saved best thresholds to:", OUT_JSON)
    print("Best cfg:", best_cfg)
    print(f"Accuracy: {best_acc*100:.2f}%")
    print(f"False-genuine-on-counterfeit count: {best_pen}")

if __name__ == "__main__":
    main()
