from app_paths import RUNTIME_ROOT, require_references
import csv
import os
from reference_dual_rm100_back import verify_dual_back as verify_dual

OUT_CSV = RUNTIME_ROOT / "research" / "results_dual_rm100_back.csv"


def confusion_update(cm, truth, pred):
    cm.setdefault(truth, {})
    cm[truth][pred] = cm[truth].get(pred, 0) + 1

def main():
    genuine = require_references("RM100_BACK", "test", "genuine")
    counterfeit = require_references("RM100_BACK", "test", "counterfeit")
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    cm = {}
    rows = []
    correct = 0
    total = 0

    for p in genuine:
        res = verify_dual(p)
        truth = "GENUINE"
        pred = res["final"]
        confusion_update(cm, truth, pred)
        total += 1
        if pred == truth:
            correct += 1
        rows.append([os.path.basename(p), truth, pred, f"{res['margin']:.2f}"])

    for p in counterfeit:
        res = verify_dual(p)
        truth = "COUNTERFEIT"
        pred = res["final"]
        confusion_update(cm, truth, pred)
        total += 1
        if pred == truth:
            correct += 1
        rows.append([os.path.basename(p), truth, pred, f"{res['margin']:.2f}"])

    with open(OUT_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file","ground_truth","prediction","margin_GEN_minus_FAK"])
        w.writerows(rows)

    acc = (correct / total) * 100 if total else 0.0

    print("\n=== DUAL REF-BATCH EVALUATION ===")
    print(f"Total: {total}")
    print(f"Correct: {correct}")
    print(f"Accuracy: {acc:.2f}%")
    print("\nConfusion Matrix (counts):")
    labels = ["GENUINE", "SUSPICIOUS", "COUNTERFEIT"]
    for truth in ["GENUINE", "COUNTERFEIT"]:
        line = [truth]
        for pred in labels:
            line.append(str(cm.get(truth, {}).get(pred, 0)))
        print("  " + " | ".join(line))

    print(f"\nSaved: {OUT_CSV}")

if __name__ == "__main__":
    main()
