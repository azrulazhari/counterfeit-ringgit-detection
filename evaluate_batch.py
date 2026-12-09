import os
import glob
import csv
from decision_fusion import verify_one_note

TEMPLATE = "output/preprocessed/template/RM50_template_p.png"
GENUINE_DIR = "output/preprocessed/genuine"
FAKE_DIR = "output/preprocessed/counterfeit"

OUT_CSV = "output/results.csv"


def list_images(folder):
    exts = ("*.png", "*.jpg", "*.jpeg", "*.PNG", "*.JPG", "*.JPEG")
    files = []
    for e in exts:
        files.extend(glob.glob(os.path.join(folder, e)))
    return sorted(files)


def confusion_update(cm, truth, pred):
    cm.setdefault(truth, {})
    cm[truth][pred] = cm[truth].get(pred, 0) + 1


def main():
    os.makedirs("output", exist_ok=True)

    genuine = list_images(GENUINE_DIR)
    fake = list_images(FAKE_DIR)

    rows = []
    cm = {}
    correct = 0
    total = 0

    for path in genuine:
        res = verify_one_note(TEMPLATE, path, out_dir="output/debug")
        truth = "GENUINE"
        pred = res["final"]
        confusion_update(cm, truth, pred)
        total += 1
        if pred == truth:
            correct += 1
        rows.append([os.path.basename(path), truth, pred, f"{res['orb_score']:.2f}", f"{res['ssim_score']:.2f}"])

    for path in fake:
        res = verify_one_note(TEMPLATE, path, out_dir="output/debug")
        truth = "COUNTERFEIT"
        pred = res["final"]
        confusion_update(cm, truth, pred)
        total += 1
        if pred == truth:
            correct += 1
        rows.append([os.path.basename(path), truth, pred, f"{res['orb_score']:.2f}", f"{res['ssim_score']:.2f}"])

    # Save CSV
    with open(OUT_CSV, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "ground_truth", "prediction", "orb_score", "ssim_score"])
        writer.writerows(rows)

    acc = (correct / total) * 100 if total else 0.0

    print("\n=== BATCH EVALUATION ===")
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
