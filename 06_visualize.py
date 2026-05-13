import random
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
from tqdm import tqdm

from data_loader_utils import get_dataloaders, build_patient_split_samples, BraTSMultimodalDataset
from model_utils import MultimodalSegNet, MultimodalSegNet_ImageOnly, CLIP_MODEL_NAME

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

BASE_DIR = Path(__file__).parent
OUT_DIR = BASE_DIR / "outputs"
FIG_DIR = OUT_DIR / "figures"
CKPT_DIR = BASE_DIR / "checkpoints"
FIG_DIR.mkdir(parents=True, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DPI = 150


def load_model(model_cls, ckpt_path):
    model = model_cls(img_size=128).to(device)
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model_state"])
    else:
        print(f"  WARNING: {ckpt_path} not found, using random weights")
    model.eval()
    return model


# ── Fig 1-3: Training curves ──────────────────────────────────────────────────

def plot_training_curves():
    mm_log = OUT_DIR / "training_log.csv"
    io_log = OUT_DIR / "training_log_image_only.csv"

    def safe_read(p):
        if p.exists():
            return pd.read_csv(p)
        return None

    mm = safe_read(mm_log)
    io_ = safe_read(io_log)

    for df, label in [(mm, "Multimodal"), (io_, "Image-Only")]:
        if df is None:
            continue

        # Fig 1: Dice
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.set_title(f"Dice Score vs Epoch — {label}")
        if "val_dice" in df.columns:
            ax.plot(df["epoch"], df["val_dice"], label="Val Dice")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Dice Score")
        ax.legend()
        ax.grid(True)
        suffix = "" if label == "Multimodal" else "_image_only"
        fig.savefig(FIG_DIR / f"fig1_dice_vs_epoch{suffix}.png", dpi=DPI, bbox_inches="tight")
        plt.close(fig)

        # Fig 2: IoU
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.set_title(f"IoU vs Epoch — {label}")
        if "val_iou" in df.columns:
            ax.plot(df["epoch"], df["val_iou"], label="Val IoU", color="orange")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("IoU")
        ax.legend()
        ax.grid(True)
        fig.savefig(FIG_DIR / f"fig2_iou_vs_epoch{suffix}.png", dpi=DPI, bbox_inches="tight")
        plt.close(fig)

        # Fig 3: Loss
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.set_title(f"Loss vs Epoch — {label}")
        if "train_loss" in df.columns:
            ax.plot(df["epoch"], df["train_loss"], label="Train Loss")
        if "val_loss" in df.columns:
            ax.plot(df["epoch"], df["val_loss"], label="Val Loss")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.legend()
        ax.grid(True)
        fig.savefig(FIG_DIR / f"fig3_loss_vs_epoch{suffix}.png", dpi=DPI, bbox_inches="tight")
        plt.close(fig)

    print("  fig1-3 saved")


# ── Fig 4: Segmentation grid ──────────────────────────────────────────────────

def overlay(image, mask, color):
    """Return RGB image with mask overlay."""
    img_rgb = np.stack([image, image, image], axis=-1)
    img_rgb = (img_rgb - img_rgb.min()) / (img_rgb.max() - img_rgb.min() + 1e-8)
    overlay_img = img_rgb.copy()
    ch_map = {"green": 1, "red": 0, "yellow": None}
    if color == "yellow":
        overlay_img[mask > 0, 0] = 1.0
        overlay_img[mask > 0, 1] = 1.0
        overlay_img[mask > 0, 2] = 0.0
    else:
        ch = ch_map[color]
        overlay_img[mask > 0, ch] = 1.0
        for other_ch in [c for c in range(3) if c != ch]:
            overlay_img[mask > 0, other_ch] *= 0.3
    return np.clip(overlay_img, 0, 1)


def plot_segmentation_grid(model_mm, test_samples, n_samples=10):
    indices = random.sample(range(len(test_samples)), min(n_samples, len(test_samples)))
    fig, axes = plt.subplots(len(indices), 4, figsize=(16, 4 * len(indices)))
    if len(indices) == 1:
        axes = axes[np.newaxis, :]

    for row, idx in enumerate(indices):
        pid, sidx, img_path, mask_path, text = test_samples[idx]
        img_vol = np.load(img_path)
        mask_vol = np.load(mask_path)

        img_sl = img_vol[:, :, sidx].astype(np.float32)
        mask_sl = (mask_vol[:, :, sidx, 1:].sum(axis=-1) > 0).astype(np.float32)

        mean, std = img_sl.mean(), img_sl.std()
        if std > 1e-6:
            img_norm = (img_sl - mean) / std
        else:
            img_norm = img_sl - mean

        img_t = torch.from_numpy(img_norm).unsqueeze(0).unsqueeze(0).to(device)
        with torch.no_grad():
            logits, _, _ = model_mm(img_t, [text], device=device)
        pred_sl = (torch.sigmoid(logits)[0, 0].cpu().numpy() > 0.5).astype(np.float32)

        img_disp = (img_sl - img_sl.min()) / (img_sl.max() - img_sl.min() + 1e-8)

        axes[row, 0].imshow(img_disp, cmap="gray")
        axes[row, 0].set_title(f"FLAIR (P{pid:03d} S{sidx})")
        axes[row, 1].imshow(overlay(img_sl, mask_sl, "green"))
        axes[row, 1].set_title("Ground Truth")
        axes[row, 2].imshow(overlay(img_sl, pred_sl, "red"))
        axes[row, 2].set_title("Prediction")
        both = overlay(img_sl, mask_sl, "green")
        both[pred_sl > 0, :] = [1.0, 0.0, 0.0]
        overlap = (mask_sl > 0) & (pred_sl > 0)
        both[overlap, :] = [1.0, 1.0, 0.0]
        axes[row, 3].imshow(both)
        axes[row, 3].set_title("Overlay (G=GT, R=Pred, Y=Overlap)")

        for ax in axes[row]:
            ax.axis("off")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_segmentation_grid.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print("  fig4 saved")


# ── Fig 5: Attention maps ─────────────────────────────────────────────────────

def plot_attention_maps(model_mm, test_samples, n_samples=5):
    indices = random.sample(range(len(test_samples)), min(n_samples, len(test_samples)))
    fig, axes = plt.subplots(len(indices), 3, figsize=(12, 4 * len(indices)))
    if len(indices) == 1:
        axes = axes[np.newaxis, :]

    for row, idx in enumerate(indices):
        pid, sidx, img_path, _, text = test_samples[idx]
        img_vol = np.load(img_path)
        img_sl = img_vol[:, :, sidx].astype(np.float32)
        mean, std = img_sl.mean(), img_sl.std()
        if std > 1e-6:
            img_norm = (img_sl - mean) / std
        else:
            img_norm = img_sl - mean

        img_t = torch.from_numpy(img_norm).unsqueeze(0).unsqueeze(0).to(device)
        with torch.no_grad():
            _, _, attn = model_mm(img_t, [text], device=device)
        attn_np = attn[0, 0].cpu().numpy()

        img_disp = (img_sl - img_sl.min()) / (img_sl.max() - img_sl.min() + 1e-8)

        axes[row, 0].imshow(img_disp, cmap="gray")
        axes[row, 0].set_title(f"FLAIR (P{pid:03d} S{sidx})")
        axes[row, 1].imshow(attn_np, cmap="hot")
        axes[row, 1].set_title("Text Attention Map")
        axes[row, 2].imshow(img_disp, cmap="gray")
        axes[row, 2].imshow(attn_np, cmap="hot", alpha=0.5)
        axes[row, 2].set_title("Attention Overlay")

        for ax in axes[row]:
            ax.axis("off")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_attention_maps.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print("  fig5 saved")


# ── Fig 6: Grad-CAM ───────────────────────────────────────────────────────────

def plot_gradcam(model_mm, test_samples, n_samples=5):
    try:
        from pytorch_grad_cam import GradCAM
        from pytorch_grad_cam.utils.image import show_cam_on_image
    except ImportError:
        print("  pytorch-grad-cam not installed, skipping fig6")
        return

    target_layer = model_mm.unet.enc4.conv.block[-2]  # last BN of enc4
    cam = GradCAM(model=model_mm.unet, target_layers=[target_layer])

    indices = random.sample(range(len(test_samples)), min(n_samples, len(test_samples)))
    fig, axes = plt.subplots(len(indices), 2, figsize=(8, 4 * len(indices)))
    if len(indices) == 1:
        axes = axes[np.newaxis, :]

    for row, idx in enumerate(indices):
        pid, sidx, img_path, _, text = test_samples[idx]
        img_vol = np.load(img_path)
        img_sl = img_vol[:, :, sidx].astype(np.float32)
        mean, std = img_sl.mean(), img_sl.std()
        img_norm = (img_sl - mean) / (std + 1e-6)

        # For Grad-CAM we pass the fused input to the UNet
        img_t = torch.from_numpy(img_norm).unsqueeze(0).unsqueeze(0).to(device)
        with torch.no_grad():
            token_dict = model_mm.clip_encoder.tokenize([text], device)
            text_emb = model_mm.clip_encoder(token_dict)
            attn_map = model_mm.text_attn_head(text_emb)
            fused = img_t * attn_map

        grayscale_cam = cam(input_tensor=fused)
        img_disp = (img_sl - img_sl.min()) / (img_sl.max() - img_sl.min() + 1e-8)
        rgb = np.stack([img_disp] * 3, axis=-1)
        cam_img = show_cam_on_image(rgb, grayscale_cam[0], use_rgb=True)

        axes[row, 0].imshow(img_disp, cmap="gray")
        axes[row, 0].set_title(f"FLAIR (P{pid:03d} S{sidx})")
        axes[row, 1].imshow(cam_img)
        axes[row, 1].set_title("Grad-CAM")
        for ax in axes[row]:
            ax.axis("off")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig6_gradcam.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print("  fig6 saved")


# ── Fig 7: Ablation study ─────────────────────────────────────────────────────

def plot_ablation():
    results_path = OUT_DIR / "results_table.csv"
    if not results_path.exists():
        print("  results_table.csv not found, skipping fig7")
        return

    df = pd.read_csv(results_path)

    def agg(model_label):
        sub = df[df["model"] == model_label]
        if sub.empty:
            return None, None, None, None
        return sub["dice"].mean(), sub["dice"].std(), sub["iou"].mean(), sub["iou"].std()

    mm_d, mm_d_std, mm_i, mm_i_std = agg("multimodal")
    io_d, io_d_std, io_i, io_i_std = agg("image_only")

    if mm_d is None or io_d is None:
        print("  insufficient data for ablation plot, skipping fig7")
        return

    x = np.arange(2)
    width = 0.3

    fig, ax = plt.subplots(figsize=(7, 5))
    bars1 = ax.bar(x - width / 2, [mm_d, mm_i], width, yerr=[mm_d_std, mm_i_std],
                   label="Multimodal", capsize=5, color="#4C72B0")
    bars2 = ax.bar(x + width / 2, [io_d, io_i], width, yerr=[io_d_std, io_i_std],
                   label="Image-Only", capsize=5, color="#DD8452")

    ax.set_xticks(x)
    ax.set_xticklabels(["Dice Score", "IoU"])
    ax.set_ylabel("Score")
    ax.set_title("Ablation Study: Multimodal vs Image-Only")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.7)
    ax.set_ylim(0, 1)
    fig.savefig(FIG_DIR / "fig7_ablation_study.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print("  fig7 saved")


# ── Fig 8: t-SNE embeddings ───────────────────────────────────────────────────

def plot_tsne(model_mm, test_samples):
    try:
        from sklearn.manifold import TSNE
    except ImportError:
        print("  scikit-learn not available, skipping fig8")
        return

    MAX_SAMPLES = 500
    indices = random.sample(range(len(test_samples)), min(MAX_SAMPLES, len(test_samples)))

    img_embs, txt_embs = [], []

    model_mm.eval()
    with torch.no_grad():
        from transformers import CLIPModel as _CLIPModel, CLIPProcessor as _CLIPProcessor
        clip_full = _CLIPModel.from_pretrained(CLIP_MODEL_NAME).to(device)
        clip_proc = _CLIPProcessor.from_pretrained(CLIP_MODEL_NAME)

        batch_size = 32
        for start in tqdm(range(0, len(indices), batch_size), desc="CLIP embeddings"):
            batch_idx = indices[start:start + batch_size]
            imgs_list, texts_list = [], []
            for idx in batch_idx:
                pid, sidx, img_path, _, text = test_samples[idx]
                img_vol = np.load(img_path)
                img_sl = img_vol[:, :, sidx].astype(np.float32)
                img_disp = (img_sl - img_sl.min()) / (img_sl.max() - img_sl.min() + 1e-8)
                img_uint8 = (img_disp * 255).astype(np.uint8)
                from PIL import Image as PILImage
                pil_img = PILImage.fromarray(img_uint8).convert("RGB")
                imgs_list.append(pil_img)
                texts_list.append(text[:200])

            inputs = clip_proc(text=texts_list, images=imgs_list, return_tensors="pt",
                               padding=True, truncation=True, max_length=77).to(device)
            out = clip_full(**inputs)
            img_embs.append(out.image_embeds.cpu().numpy())
            txt_embs.append(out.text_embeds.cpu().numpy())

    img_embs = np.concatenate(img_embs, axis=0)
    txt_embs = np.concatenate(txt_embs, axis=0)

    combined = np.concatenate([img_embs, txt_embs], axis=0)
    tsne = TSNE(n_components=2, random_state=SEED, perplexity=30, n_iter=1000)
    reduced = tsne.fit_transform(combined)

    n = len(img_embs)
    img_2d = reduced[:n]
    txt_2d = reduced[n:]

    fig, ax = plt.subplots(figsize=(9, 7))
    ax.scatter(img_2d[:, 0], img_2d[:, 1], s=10, c="steelblue", alpha=0.7, label="Image Embeddings")
    ax.scatter(txt_2d[:, 0], txt_2d[:, 1], s=10, c="darkorange", alpha=0.7, label="Text Embeddings")

    for i in range(min(100, n)):
        ax.plot([img_2d[i, 0], txt_2d[i, 0]], [img_2d[i, 1], txt_2d[i, 1]],
                color="gray", alpha=0.2, linewidth=0.5)

    ax.set_title("t-SNE: CLIP Image vs Text Embeddings")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.savefig(FIG_DIR / "fig8_tsne_embeddings.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print("  fig8 saved")


# ── Fig 9-10: Error analysis ──────────────────────────────────────────────────

def plot_error_analysis(model_mm, test_samples):
    dice_scores = []

    model_mm.eval()
    for idx, sample in enumerate(tqdm(test_samples, desc="Computing dice per slice")):
        pid, sidx, img_path, mask_path, text = sample
        img_vol = np.load(img_path)
        mask_vol = np.load(mask_path)
        img_sl = img_vol[:, :, sidx].astype(np.float32)
        mask_sl = (mask_vol[:, :, sidx, 1:].sum(axis=-1) > 0).astype(np.float32)

        mean, std = img_sl.mean(), img_sl.std()
        img_norm = (img_sl - mean) / (std + 1e-6)
        img_t = torch.from_numpy(img_norm).unsqueeze(0).unsqueeze(0).to(device)

        with torch.no_grad():
            logits, _, _ = model_mm(img_t, [text], device=device)
        pred = (torch.sigmoid(logits)[0, 0].cpu().numpy() > 0.5).astype(np.float32)

        sm = 1e-6
        d = (2 * (pred * mask_sl).sum() + sm) / (pred.sum() + mask_sl.sum() + sm)
        dice_scores.append((d, idx))

    dices = [d for d, _ in dice_scores]

    # Fig 9: Histogram
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(dices, bins=40, color="#4C72B0", edgecolor="white")
    ax.axvline(0.5, color="red", linestyle="--", label="0.5 threshold")
    ax.axvline(0.8, color="green", linestyle="--", label="0.8 threshold")
    ax.set_xlabel("Dice Score")
    ax.set_ylabel("Count")
    ax.set_title("Distribution of Per-Slice Dice Scores")
    ax.legend()
    ax.grid(axis="y", alpha=0.5)
    fig.savefig(FIG_DIR / "fig9_dice_distribution.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print("  fig9 saved")

    # Fig 10: Worst 10 cases
    worst = sorted(dice_scores, key=lambda x: x[0])[:10]
    fig, axes = plt.subplots(len(worst), 4, figsize=(16, 4 * len(worst)))
    if len(worst) == 1:
        axes = axes[np.newaxis, :]

    for row, (dice_val, idx) in enumerate(worst):
        pid, sidx, img_path, mask_path, text = test_samples[idx]
        img_vol = np.load(img_path)
        mask_vol = np.load(mask_path)
        img_sl = img_vol[:, :, sidx].astype(np.float32)
        mask_sl = (mask_vol[:, :, sidx, 1:].sum(axis=-1) > 0).astype(np.float32)

        mean, std = img_sl.mean(), img_sl.std()
        img_norm = (img_sl - mean) / (std + 1e-6)
        img_t = torch.from_numpy(img_norm).unsqueeze(0).unsqueeze(0).to(device)
        with torch.no_grad():
            logits, _, _ = model_mm(img_t, [text], device=device)
        pred_sl = (torch.sigmoid(logits)[0, 0].cpu().numpy() > 0.5).astype(np.float32)

        img_disp = (img_sl - img_sl.min()) / (img_sl.max() - img_sl.min() + 1e-8)
        axes[row, 0].imshow(img_disp, cmap="gray")
        axes[row, 0].set_title(f"P{pid:03d} S{sidx} Dice={dice_val:.3f}")
        axes[row, 1].imshow(overlay(img_sl, mask_sl, "green"))
        axes[row, 1].set_title("Ground Truth")
        axes[row, 2].imshow(overlay(img_sl, pred_sl, "red"))
        axes[row, 2].set_title("Prediction")
        both = overlay(img_sl, mask_sl, "green")
        both[pred_sl > 0, :] = [1.0, 0.0, 0.0]
        both[(mask_sl > 0) & (pred_sl > 0), :] = [1.0, 1.0, 0.0]
        axes[row, 3].imshow(both)
        axes[row, 3].set_title("Overlay")
        for ax in axes[row]:
            ax.axis("off")

    fig.suptitle("Top 10 Worst Segmentations (Failure Cases)", fontsize=14)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig10_failure_cases.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print("  fig10 saved")


# ── Per-patient slice dice (3 patients) ──────────────────────────────────────

def plot_per_patient_dice(model_mm, model_io, test_samples):
    from collections import defaultdict

    patient_map = defaultdict(list)
    for idx, sample in enumerate(test_samples):
        pid = sample[0]
        patient_map[pid].append(idx)

    chosen_pids = sorted(list(patient_map.keys()))[:3]

    fig, axes = plt.subplots(1, len(chosen_pids), figsize=(6 * len(chosen_pids), 5))
    if len(chosen_pids) == 1:
        axes = [axes]

    for ax, pid in zip(axes, chosen_pids):
        idxs = sorted(patient_map[pid], key=lambda i: test_samples[i][1])

        mm_dices, io_dices, slice_nums = [], [], []
        for idx in idxs:
            _, sidx, img_path, mask_path, text = test_samples[idx]
            img_vol = np.load(img_path)
            mask_vol = np.load(mask_path)
            img_sl = img_vol[:, :, sidx].astype(np.float32)
            mask_sl = (mask_vol[:, :, sidx, 1:].sum(axis=-1) > 0).astype(np.float32)
            mean, std = img_sl.mean(), img_sl.std()
            img_norm = (img_sl - mean) / (std + 1e-6)
            img_t = torch.from_numpy(img_norm).unsqueeze(0).unsqueeze(0).to(device)

            sm = 1e-6
            with torch.no_grad():
                logits, _, _ = model_mm(img_t, [text], device=device)
            pred = (torch.sigmoid(logits)[0, 0].cpu().numpy() > 0.5).astype(np.float32)
            mm_dices.append((2 * (pred * mask_sl).sum() + sm) / (pred.sum() + mask_sl.sum() + sm))

            with torch.no_grad():
                logits, _, _ = model_io(img_t, [text], device=device)
            pred = (torch.sigmoid(logits)[0, 0].cpu().numpy() > 0.5).astype(np.float32)
            io_dices.append((2 * (pred * mask_sl).sum() + sm) / (pred.sum() + mask_sl.sum() + sm))

            slice_nums.append(sidx)

        ax.plot(slice_nums, mm_dices, label="Multimodal")
        ax.plot(slice_nums, io_dices, label="Image-Only", linestyle="--")
        ax.set_title(f"Patient {pid:03d}")
        ax.set_xlabel("Slice Index")
        ax.set_ylabel("Dice Score")
        ax.legend()
        ax.grid(True, alpha=0.5)

    fig.suptitle("Per-Slice Dice: Multimodal vs Image-Only")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig7b_per_patient_slice_dice.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print("  fig7b saved")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("Loading models...")
    mm_model = load_model(MultimodalSegNet, CKPT_DIR / "best_model.pth")
    io_model = load_model(MultimodalSegNet_ImageOnly, CKPT_DIR / "best_model_image_only.pth")

    _, _, test_s = build_patient_split_samples()
    print(f"Test samples: {len(test_s)}")

    print("\nGenerating figures...")
    print("Figs 1-3: Training curves")
    plot_training_curves()

    print("Fig 4: Segmentation grid")
    plot_segmentation_grid(mm_model, test_s)

    print("Fig 5: Attention maps")
    plot_attention_maps(mm_model, test_s)

    print("Fig 6: Grad-CAM")
    plot_gradcam(mm_model, test_s)

    print("Fig 7: Ablation study")
    plot_ablation()

    print("Fig 8: t-SNE")
    plot_tsne(mm_model, test_s)

    print("Fig 9-10: Error analysis")
    plot_error_analysis(mm_model, test_s)

    print("Fig 7b: Per-patient slice dice")
    plot_per_patient_dice(mm_model, io_model, test_s)

    print(f"\nAll figures saved to {FIG_DIR}")


if __name__ == "__main__":
    main()
