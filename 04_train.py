import os
import csv
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from pathlib import Path
from tqdm import tqdm

from data_loader_utils import get_dataloaders
from model_utils import MultimodalSegNet, MultimodalSegNet_ImageOnly

# ── Config ───────────────────────────────────────────────────────────────────

IMAGE_ONLY = False   # set to True (or IMAGE_ONLY=1 env var) for ablation baseline

SEED = 42
BATCH_SIZE = 32      # 16 per GPU across 2x T4
EPOCHS = 50
LR_UNET = 1e-4
LR_CLIP = 1e-6
PATIENCE = 10
MAX_NORM = 1.0
NUM_WORKERS = 4

BASE_DIR = Path(__file__).parent
CKPT_DIR = Path(os.environ.get("BRATS_CKPT_DIR", BASE_DIR / "checkpoints"))
OUT_DIR  = Path(os.environ.get("BRATS_OUT_DIR",  BASE_DIR / "outputs"))
CKPT_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Seed ─────────────────────────────────────────────────────────────────────

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.backends.cudnn.deterministic = True

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
n_gpus = torch.cuda.device_count()
print(f"Using device: {device}  |  GPUs available: {n_gpus}")

# ── Loss functions ────────────────────────────────────────────────────────────

def dice_loss(pred_logits: torch.Tensor, target: torch.Tensor, smooth: float = 1e-6) -> torch.Tensor:
    pred = torch.sigmoid(pred_logits)
    intersection = (pred * target).sum(dim=(1, 2, 3))
    union = pred.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    dice = (2 * intersection + smooth) / (union + smooth)
    return 1.0 - dice.mean()


def focal_loss(pred_logits: torch.Tensor, target: torch.Tensor,
               alpha: float = 0.25, gamma: float = 2.0) -> torch.Tensor:
    bce = nn.functional.binary_cross_entropy_with_logits(pred_logits, target, reduction="none")
    p_t = torch.exp(-bce)
    focal = alpha * (1 - p_t) ** gamma * bce
    return focal.mean()


def combined_loss(pred_logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    bce = nn.functional.binary_cross_entropy_with_logits(pred_logits, target)
    return 0.5 * dice_loss(pred_logits, target) + 0.3 * bce + 0.2 * focal_loss(pred_logits, target)


# ── Metrics ───────────────────────────────────────────────────────────────────

def dice_score(pred_logits: torch.Tensor, target: torch.Tensor, smooth: float = 1e-6) -> float:
    pred = (torch.sigmoid(pred_logits) > 0.5).float()
    intersection = (pred * target).sum(dim=(1, 2, 3))
    union = pred.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    return ((2 * intersection + smooth) / (union + smooth)).mean().item()


def iou_score(pred_logits: torch.Tensor, target: torch.Tensor, smooth: float = 1e-6) -> float:
    pred = (torch.sigmoid(pred_logits) > 0.5).float()
    intersection = (pred * target).sum(dim=(1, 2, 3))
    union = pred.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) - intersection
    return ((intersection + smooth) / (union + smooth)).mean().item()


# ── Training & validation ─────────────────────────────────────────────────────

def run_epoch(model, loader, optimizer, scaler, is_train: bool, epoch: int):
    model.train(is_train)
    total_loss, total_dice, total_iou = 0.0, 0.0, 0.0
    n_batches = len(loader)

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for images, masks, input_ids, attention_mask, _ in tqdm(
                loader, desc="train" if is_train else "val", leave=False):
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            input_ids = input_ids.to(device, non_blocking=True)
            attention_mask = attention_mask.to(device, non_blocking=True)

            if is_train:
                optimizer.zero_grad()

            with autocast(enabled=device.type == "cuda"):
                logits, _, _ = model(images, input_ids, attention_mask)
                loss = combined_loss(logits, masks)

            if is_train:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_NORM)
                scaler.step(optimizer)
                scaler.update()

            total_loss += loss.item()
            total_dice += dice_score(logits.detach(), masks)
            total_iou += iou_score(logits.detach(), masks)

    return total_loss / n_batches, total_dice / n_batches, total_iou / n_batches


def build_optimizer(model, image_only: bool):
    # Unwrap DataParallel to access named param groups
    core = model.module if isinstance(model, nn.DataParallel) else model
    if image_only:
        return optim.AdamW(core.parameters(), lr=LR_UNET)
    clip_params = list(core.clip_encoder.parameters())
    clip_ids = {id(p) for p in clip_params}
    other_params = [p for p in core.parameters() if id(p) not in clip_ids]
    return optim.AdamW([
        {"params": other_params, "lr": LR_UNET},
        {"params": clip_params, "lr": LR_CLIP},
    ])


def train():
    print(f"\n{'='*60}")
    print(f"Training {'Image-Only Baseline' if IMAGE_ONLY else 'Multimodal Model'}")
    print(f"{'='*60}\n")

    train_loader, val_loader, _ = get_dataloaders(batch_size=BATCH_SIZE, num_workers=NUM_WORKERS)

    if IMAGE_ONLY:
        base_model = MultimodalSegNet_ImageOnly(img_size=128).to(device)
        ckpt_path = CKPT_DIR / "best_model_image_only.pth"
        log_path = OUT_DIR / "training_log_image_only.csv"
    else:
        base_model = MultimodalSegNet(img_size=128).to(device)
        ckpt_path = CKPT_DIR / "best_model.pth"
        log_path = OUT_DIR / "training_log.csv"

    # Wrap in DataParallel when 2+ GPUs are available
    if n_gpus > 1:
        print(f"Using DataParallel across {n_gpus} GPUs")
        model = nn.DataParallel(base_model)
    else:
        model = base_model

    optimizer = build_optimizer(model, IMAGE_ONLY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    scaler = GradScaler(enabled=device.type == "cuda")

    best_val_dice = 0.0
    epochs_no_improve = 0

    with open(log_path, "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["epoch", "train_loss", "val_loss", "val_dice", "val_iou"])

        for epoch in range(1, EPOCHS + 1):
            # on_epoch_start lives on the unwrapped model
            if not IMAGE_ONLY:
                core = model.module if isinstance(model, nn.DataParallel) else model
                core.on_epoch_start(epoch - 1)

            train_loss, train_dice, _ = run_epoch(
                model, train_loader, optimizer, scaler, is_train=True, epoch=epoch)
            val_loss, val_dice, val_iou = run_epoch(
                model, val_loader, optimizer, scaler, is_train=False, epoch=epoch)

            scheduler.step()

            writer.writerow([epoch, f"{train_loss:.6f}", f"{val_loss:.6f}",
                             f"{val_dice:.6f}", f"{val_iou:.6f}"])
            csvfile.flush()

            print(f"Epoch {epoch:03d}/{EPOCHS}  "
                  f"train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
                  f"val_dice={val_dice:.4f}  val_iou={val_iou:.4f}")

            if val_dice > best_val_dice:
                best_val_dice = val_dice
                epochs_no_improve = 0
                # Always save the unwrapped model state
                core = model.module if isinstance(model, nn.DataParallel) else model
                torch.save({
                    "epoch": epoch,
                    "model_state": core.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "val_dice": val_dice,
                }, ckpt_path)
                print(f"  ✓ Saved best model (dice={val_dice:.4f})")
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= PATIENCE:
                    print(f"Early stopping at epoch {epoch} (no improvement for {PATIENCE} epochs)")
                    break

    print(f"\nTraining complete. Best val dice: {best_val_dice:.4f}")
    print(f"Checkpoint: {ckpt_path}")
    print(f"Log:        {log_path}")


if __name__ == "__main__":
    if os.environ.get("IMAGE_ONLY", "0") == "1":
        IMAGE_ONLY = True
    train()
