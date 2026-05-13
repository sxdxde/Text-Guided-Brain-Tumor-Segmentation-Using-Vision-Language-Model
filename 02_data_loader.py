import os
import random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from typing import List, Tuple, Optional
from transformers import CLIPTokenizer

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

BASE_DIR = Path(__file__).parent
DATASET_DIR = Path(os.environ.get("BRATS_DATASET_DIR", BASE_DIR / "dataset"))
FLAIR_DIR = DATASET_DIR / "FLAIR_BRATS2020_split"
TEXT_DIR = DATASET_DIR / "TextBRats" / "TextBraTSData"

PLACEHOLDER_TEXT = "No radiology report available for this patient."
SLICE_AXIS = 2
TARGET_SIZE = (128, 128)

_CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"
_tokenizer: Optional[CLIPTokenizer] = None


def _get_tokenizer() -> CLIPTokenizer:
    global _tokenizer
    if _tokenizer is None:
        _tokenizer = CLIPTokenizer.from_pretrained(_CLIP_MODEL_NAME)
    return _tokenizer


def collate_fn(batch):
    images, masks, texts, metas = zip(*batch)
    tok = _get_tokenizer()
    tokens = tok(list(texts), padding="max_length", max_length=77,
                 truncation=True, return_tensors="pt")
    return (torch.stack(images), torch.stack(masks),
            tokens["input_ids"], tokens["attention_mask"], list(metas))


def get_text_for_patient(idx: int) -> str:
    patient_id = f"BraTS20_Training_{idx:03d}"
    txt_path = TEXT_DIR / patient_id / f"{patient_id}_flair_text.txt"
    if txt_path.exists():
        with open(txt_path) as f:
            text = f.read().strip().lower()
        return text if text else PLACEHOLDER_TEXT
    return PLACEHOLDER_TEXT


def build_sample_list(split: str) -> List[Tuple]:
    """Returns list of (patient_idx, slice_idx, img_path, mask_path, text)."""
    img_dir = FLAIR_DIR / split / "images"
    mask_dir = FLAIR_DIR / split / "masks"

    samples = []
    img_files = sorted(img_dir.glob("*.npy"), key=lambda p: int(p.stem.split("_")[1]))

    for img_path in img_files:
        idx = int(img_path.stem.split("_")[1])
        mask_path = mask_dir / f"mask_{idx}.npy"
        if not mask_path.exists():
            continue

        text = get_text_for_patient(idx)
        volume = np.load(img_path)
        n_slices = volume.shape[SLICE_AXIS]

        for s in range(n_slices):
            samples.append((idx, s, str(img_path), str(mask_path), text))

    return samples


def build_patient_split_samples(seed: int = 42) -> Tuple[List, List, List]:
    """Build train/val/test splits at patient level from the pre-split dataset.

    The dataset already has train/val folders; we further split val into val+test.
    """
    train_samples = build_sample_list("train")
    val_all_samples = build_sample_list("val")

    # Group val samples by patient to split at patient level
    val_patients: dict = {}
    for sample in val_all_samples:
        pid = sample[0]
        val_patients.setdefault(pid, []).append(sample)

    patient_ids = sorted(val_patients.keys())
    rng = random.Random(seed)
    rng.shuffle(patient_ids)
    split_at = len(patient_ids) // 2

    val_samples, test_samples = [], []
    for pid in patient_ids[:split_at]:
        val_samples.extend(val_patients[pid])
    for pid in patient_ids[split_at:]:
        test_samples.extend(val_patients[pid])

    return train_samples, val_samples, test_samples


class BraTSMultimodalDataset(Dataset):
    """
    Returns:
        image  : torch.Tensor [1, H, W]  — normalized FLAIR slice
        mask   : torch.Tensor [1, H, W]  — binary tumor mask (0/1)
        text   : str                     — radiology report
        meta   : dict {patient_id, slice_index}
    """

    def __init__(self, samples: List[Tuple], include_blank: bool = True):
        self._raw = samples
        self.include_blank = include_blank
        self._volume_cache: dict = {}
        self.samples = self._filter(samples)

    def _load_volume(self, path: str):
        if path not in self._volume_cache:
            self._volume_cache[path] = np.load(path)
        return self._volume_cache[path]

    def _filter(self, samples):
        if self.include_blank:
            return samples
        filtered = []
        masks_seen: dict = {}
        for s in samples:
            _, slice_idx, _, mask_path, _ = s
            if mask_path not in masks_seen:
                masks_seen[mask_path] = np.load(mask_path)
            mask_vol = masks_seen[mask_path]
            binary = (mask_vol[:, :, slice_idx, 1:].sum(axis=-1) > 0).astype(np.float32)
            if binary.sum() > 0:
                filtered.append(s)
        return filtered

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        patient_idx, slice_idx, img_path, mask_path, text = self.samples[idx]

        img_vol = self._load_volume(img_path)
        mask_vol = self._load_volume(mask_path)

        # Extract 2D slice — volume is (H, W, D) or (H, W, D)
        img_slice = img_vol[:, :, slice_idx].astype(np.float32)
        mask_4ch = mask_vol[:, :, slice_idx, :]  # (H, W, 4)

        # Z-score normalise
        mean, std = img_slice.mean(), img_slice.std()
        if std > 1e-6:
            img_slice = (img_slice - mean) / std
        else:
            img_slice = img_slice - mean

        # Binary mask: collapse tumor channels (1,2,3) to 1
        binary_mask = (mask_4ch[:, :, 1:].sum(axis=-1) > 0).astype(np.float32)

        image = torch.from_numpy(img_slice).unsqueeze(0)   # [1, H, W]
        mask = torch.from_numpy(binary_mask).unsqueeze(0)  # [1, H, W]

        meta = {"patient_id": f"BraTS20_Training_{patient_idx:03d}", "slice_index": slice_idx}
        return image, mask, text, meta


def get_dataloaders(batch_size: int = 16, num_workers: int = 4, include_blank_train: bool = False):
    train_s, val_s, test_s = build_patient_split_samples()

    train_ds = BraTSMultimodalDataset(train_s, include_blank=include_blank_train)
    val_ds = BraTSMultimodalDataset(val_s, include_blank=True)
    test_ds = BraTSMultimodalDataset(test_s, include_blank=True)

    _pin = torch.cuda.is_available()
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, collate_fn=collate_fn,
                              pin_memory=_pin, persistent_workers=(num_workers > 0))
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, collate_fn=collate_fn,
                            pin_memory=_pin, persistent_workers=(num_workers > 0))
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, collate_fn=collate_fn,
                             pin_memory=_pin, persistent_workers=(num_workers > 0))

    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    print("Building sample lists...")
    train_s, val_s, test_s = build_patient_split_samples()
    print(f"Train slices: {len(train_s)}")
    print(f"Val   slices: {len(val_s)}")
    print(f"Test  slices: {len(test_s)}")

    print("\nBuilding datasets...")
    train_ds = BraTSMultimodalDataset(train_s[:50], include_blank=True)
    img, mask, text, meta = train_ds[0]
    print(f"Image shape: {img.shape}  dtype: {img.dtype}")
    print(f"Mask shape:  {mask.shape}  unique: {mask.unique()}")
    print(f"Text (100): {text[:100]!r}")
    print(f"Meta: {meta}")

    print("\nDataLoader sanity check...")
    dl = DataLoader(train_ds, batch_size=4, shuffle=True, num_workers=0, collate_fn=lambda b: (
        torch.stack([x[0] for x in b]),
        torch.stack([x[1] for x in b]),
        [x[2] for x in b],
        [x[3] for x in b],
    ))
    imgs, masks, texts, metas = next(iter(dl))
    print(f"Batch images: {imgs.shape}  masks: {masks.shape}")
    print("Data loader OK.")
