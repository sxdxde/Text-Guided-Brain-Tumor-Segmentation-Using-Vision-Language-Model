import csv
import random
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from tqdm import tqdm
from scipy.ndimage import label
from skimage.metrics import hausdorff_distance as skimage_hausdorff

from data_loader_utils import get_dataloaders
from model_utils import MultimodalSegNet, MultimodalSegNet_ImageOnly

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.backends.cudnn.deterministic = True

BASE_DIR = Path(__file__).parent
CKPT_DIR = BASE_DIR / "checkpoints"
OUT_DIR = BASE_DIR / "outputs"
OUT_DIR.mkdir(exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


# ── Metric implementations ────────────────────────────────────────────────────

def dice_coefficient(pred: np.ndarray, target: np.ndarray, smooth: float = 1e-6) -> float:
    intersection = (pred * target).sum()
    return (2 * intersection + smooth) / (pred.sum() + target.sum() + smooth)


def iou(pred: np.ndarray, target: np.ndarray, smooth: float = 1e-6) -> float:
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum() - intersection
    return (intersection + smooth) / (union + smooth)


def hausdorff_distance(pred: np.ndarray, target: np.ndarray) -> float:
    if pred.sum() == 0 and target.sum() == 0:
        return 0.0
    if pred.sum() == 0 or target.sum() == 0:
        return float("inf")
    return float(skimage_hausdorff(pred.astype(bool), target.astype(bool)))


def precision_recall(pred: np.ndarray, target: np.ndarray, smooth: float = 1e-6):
    tp = (pred * target).sum()
    prec = (tp + smooth) / (pred.sum() + smooth)
    rec = (tp + smooth) / (target.sum() + smooth)
    return float(prec), float(rec)


def clip_cosine_similarity(emb1: torch.Tensor, emb2: torch.Tensor) -> float:
    return F.cosine_similarity(emb1, emb2, dim=-1).mean().item()


# ── Evaluation loop ───────────────────────────────────────────────────────────

def evaluate_model(model, loader, label: str):
    model.eval()
    rows = []
    all_embs = []

    with torch.no_grad():
        for images, masks, input_ids, attention_mask, metas in tqdm(loader, desc=f"Evaluating {label}"):
            images = images.to(device)
            masks = masks.to(device)
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)

            logits, text_embs, _ = model(images, input_ids, attention_mask)
            preds = (torch.sigmoid(logits) > 0.5).float()

            preds_np = preds.cpu().numpy()
            masks_np = masks.cpu().numpy()
            all_embs.append(text_embs.cpu())

            for i in range(len(images)):
                pred_i = preds_np[i, 0]
                mask_i = masks_np[i, 0]
                pid = metas[i]["patient_id"]
                sidx = metas[i]["slice_index"]

                d = dice_coefficient(pred_i, mask_i)
                j = iou(pred_i, mask_i)
                hd = hausdorff_distance(pred_i, mask_i)
                prec, rec = precision_recall(pred_i, mask_i)

                rows.append({
                    "patient_id": pid,
                    "slice_index": sidx,
                    "dice": d,
                    "iou": j,
                    "hausdorff": hd,
                    "precision": prec,
                    "recall": rec,
                })

    return rows, torch.cat(all_embs, dim=0)


def print_summary(rows, label):
    dices = [r["dice"] for r in rows]
    ious = [r["iou"] for r in rows]
    hds = [r["hausdorff"] for r in rows if r["hausdorff"] != float("inf")]
    precs = [r["precision"] for r in rows]
    recs = [r["recall"] for r in rows]

    print(f"\n{'='*60}")
    print(f"Results — {label}")
    print(f"{'='*60}")
    print(f"  Dice:       {np.mean(dices):.4f} ± {np.std(dices):.4f}")
    print(f"  IoU:        {np.mean(ious):.4f} ± {np.std(ious):.4f}")
    print(f"  Hausdorff:  {np.mean(hds):.4f} ± {np.std(hds):.4f}  (finite only)")
    print(f"  Precision:  {np.mean(precs):.4f} ± {np.std(precs):.4f}")
    print(f"  Recall:     {np.mean(recs):.4f} ± {np.std(recs):.4f}")

    gt_08 = sum(d > 0.8 for d in dices) / len(dices) * 100
    mid = sum(0.5 <= d <= 0.8 for d in dices) / len(dices) * 100
    lt_05 = sum(d < 0.5 for d in dices) / len(dices) * 100
    print(f"\n  Dice > 0.8:       {gt_08:.1f}%")
    print(f"  Dice 0.5 – 0.8:   {mid:.1f}%")
    print(f"  Dice < 0.5:       {lt_05:.1f}%")


def save_results(mm_rows, io_rows, out_path):
    fieldnames = ["model", "patient_id", "slice_index", "dice", "iou",
                  "hausdorff", "precision", "recall"]
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in mm_rows:
            w.writerow({"model": "multimodal", **r})
        for r in io_rows:
            w.writerow({"model": "image_only", **r})

        # Aggregate rows
        for label, rows in [("multimodal_mean", mm_rows), ("image_only_mean", io_rows)]:
            agg = {
                "model": label,
                "patient_id": "ALL",
                "slice_index": "ALL",
                "dice": np.mean([r["dice"] for r in rows]),
                "iou": np.mean([r["iou"] for r in rows]),
                "hausdorff": np.mean([r["hausdorff"] for r in rows if r["hausdorff"] != float("inf")]),
                "precision": np.mean([r["precision"] for r in rows]),
                "recall": np.mean([r["recall"] for r in rows]),
            }
            w.writerow(agg)

    print(f"\nSaved results -> {out_path}")


def load_model(model_cls, ckpt_path):
    model = model_cls(img_size=128).to(device)
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        print(f"Loaded checkpoint: {ckpt_path}  (epoch {ckpt.get('epoch','?')}, dice {ckpt.get('val_dice', '?'):.4f})")
    else:
        print(f"WARNING: checkpoint not found at {ckpt_path}. Using random weights.")
    return model


def main():
    _, _, test_loader = get_dataloaders(batch_size=16, num_workers=4)

    mm_model = load_model(MultimodalSegNet, CKPT_DIR / "best_model.pth")
    io_model = load_model(MultimodalSegNet_ImageOnly, CKPT_DIR / "best_model_image_only.pth")

    mm_rows, mm_embs = evaluate_model(mm_model, test_loader, "Multimodal")
    io_rows, io_embs = evaluate_model(io_model, test_loader, "Image-Only")

    print_summary(mm_rows, "Multimodal")
    print_summary(io_rows, "Image-Only")

    # CLIP cosine similarity (multimodal model embeds both image and text)
    if mm_embs.shape[0] > 1:
        sim = clip_cosine_similarity(mm_embs[:-1], mm_embs[1:])
        print(f"\nCLIP text embedding cosine similarity (adjacent pairs): {sim:.4f}")

    save_results(mm_rows, io_rows, OUT_DIR / "results_table.csv")

    # Save per-slice dice for visualization
    np.save(OUT_DIR / "mm_dice_per_slice.npy",
            np.array([r["dice"] for r in mm_rows], dtype=np.float32))
    np.save(OUT_DIR / "io_dice_per_slice.npy",
            np.array([r["dice"] for r in io_rows], dtype=np.float32))
    np.save(OUT_DIR / "mm_rows_meta.npy",
            np.array([[r["patient_id"], r["slice_index"]] for r in mm_rows]))


if __name__ == "__main__":
    main()
