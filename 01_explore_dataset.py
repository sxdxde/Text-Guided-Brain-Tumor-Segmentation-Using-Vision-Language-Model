import os
import json
import random
import numpy as np
from pathlib import Path

random.seed(42)
np.random.seed(42)

BASE_DIR = Path(__file__).parent
DATASET_DIR = BASE_DIR / "dataset"
FLAIR_DIR = DATASET_DIR / "FLAIR_BRATS2020_split"
TEXT_DIR = DATASET_DIR / "TextBRats" / "TextBraTSData"


def print_tree(root, depth=0, max_depth=5, max_files=5):
    if depth > max_depth:
        return
    root = Path(root)
    items = sorted(root.iterdir()) if root.is_dir() else []
    dirs = [i for i in items if i.is_dir()]
    files = [i for i in items if i.is_file()]
    for d in dirs:
        print("  " * depth + f"[DIR] {d.name}")
        print_tree(d, depth + 1, max_depth, max_files)
    for i, f in enumerate(files):
        if i >= max_files:
            print("  " * depth + f"... ({len(files) - max_files} more files)")
            break
        print("  " * depth + f"{f.name}")


def load_image(path):
    return np.load(path)


def load_mask(path):
    return np.load(path)


def main():
    print("=" * 60)
    print("DATASET TREE (depth <= 5)")
    print("=" * 60)
    print_tree(DATASET_DIR, max_depth=4, max_files=3)

    train_img_dir = FLAIR_DIR / "train" / "images"
    train_mask_dir = FLAIR_DIR / "train" / "masks"
    val_img_dir = FLAIR_DIR / "val" / "images"
    val_mask_dir = FLAIR_DIR / "val" / "masks"

    train_images = sorted([f for f in train_img_dir.glob("*.npy")])
    train_masks = sorted([f for f in train_mask_dir.glob("*.npy")])
    val_images = sorted([f for f in val_img_dir.glob("*.npy")])
    val_masks = sorted([f for f in val_mask_dir.glob("*.npy")])
    text_patients = sorted([p for p in TEXT_DIR.iterdir() if p.is_dir() and p.name.startswith("BraTS")])

    total_images = len(train_images) + len(val_images)
    total_text = len(text_patients)

    print(f"\nTrain images: {len(train_images)}")
    print(f"Train masks:  {len(train_masks)}")
    print(f"Val images:   {len(val_images)}")
    print(f"Val masks:    {len(val_masks)}")
    print(f"Total images: {total_images}")
    print(f"Text patients: {total_text}")

    print("\n" + "=" * 60)
    print("RANDOM PATIENT INSPECTION (3 samples)")
    print("=" * 60)

    sample_imgs = random.sample(train_images, 3)
    shape_set = set()

    for img_path in sample_imgs:
        idx = int(img_path.stem.split("_")[1])
        mask_path = train_mask_dir / f"mask_{idx}.npy"
        patient_id = f"BraTS20_Training_{idx:03d}"
        txt_path = TEXT_DIR / patient_id / f"{patient_id}_flair_text.txt"

        img = load_image(img_path)
        shape_set.add(img.shape)
        print(f"\nPatient: {patient_id}  (index {idx})")
        print(f"  Image shape: {img.shape}  dtype: {img.dtype}")
        print(f"  Image range: [{img.min():.4f}, {img.max():.4f}]")

        if mask_path.exists():
            mask = load_mask(mask_path)
            print(f"  Mask shape:  {mask.shape}  unique: {np.unique(mask)}")
        else:
            print(f"  Mask: NOT FOUND at {mask_path}")

        if txt_path.exists():
            with open(txt_path) as f:
                text = f.read()
            print(f"  Text (200 chars): {text[:200]!r}")
        else:
            print(f"  Text: NOT FOUND at {txt_path}")

    print("\n" + "=" * 60)
    print("MISMATCH REPORT")
    print("=" * 60)

    all_img_nums = set()
    for f in list(train_images) + list(val_images):
        all_img_nums.add(int(f.stem.split("_")[1]))

    text_nums = set(int(p.name.split("_")[-1]) for p in text_patients)

    imgs_without_text = sorted(all_img_nums - text_nums)
    text_without_imgs = sorted(text_nums - all_img_nums)

    print(f"Images without text: {len(imgs_without_text)}  -> {imgs_without_text[:10]}")
    print(f"Text without images: {len(text_without_imgs)}  -> {text_without_imgs[:10]}")

    matched = len(all_img_nums & text_nums)
    print(f"Matched pairs: {matched}")

    all_mask_nums = set()
    for f in list(train_masks) + list(val_masks):
        all_mask_nums.add(int(f.stem.split("_")[1]))
    imgs_without_masks = sorted(all_img_nums - all_mask_nums)
    print(f"Images without masks: {len(imgs_without_masks)}  -> {imgs_without_masks[:10]}")

    slices_per_patient = shape_set.pop()[2] if len(shape_set) == 1 else "varies"

    summary = {
        "total_images": total_images,
        "train_images": len(train_images),
        "val_images": len(val_images),
        "text_patient_count": total_text,
        "matched_image_text_pairs": matched,
        "slices_per_volume": slices_per_patient,
        "images_without_text": imgs_without_text,
        "text_without_images": text_without_imgs[:20],
        "images_without_masks": imgs_without_masks,
    }

    out_path = BASE_DIR / "outputs" / "dataset_summary.json"
    out_path.parent.mkdir(exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved dataset_summary.json -> {out_path}")


if __name__ == "__main__":
    main()
