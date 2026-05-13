import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import CLIPModel, CLIPTokenizer
from typing import Optional

CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"

_tokenizer_cache: Optional[CLIPTokenizer] = None


def get_clip_tokenizer() -> CLIPTokenizer:
    """Return a cached CLIP tokenizer (loaded once per process)."""
    global _tokenizer_cache
    if _tokenizer_cache is None:
        _tokenizer_cache = CLIPTokenizer.from_pretrained(CLIP_MODEL_NAME)
    return _tokenizer_cache


# ── U-Net building blocks ────────────────────────────────────────────────────

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class DownBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = ConvBlock(in_ch, out_ch)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        skip = self.conv(x)
        return self.pool(skip), skip


class UpBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2)
        self.conv = ConvBlock(out_ch + skip_ch, out_ch)

    def forward(self, x, skip):
        x = self.up(x)
        if x.shape != skip.shape:
            x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


# ── Cross-attention at bottleneck ────────────────────────────────────────────

class CrossAttentionFusion(nn.Module):
    """Fuses spatial bottleneck features with a text vector via cross-attention."""

    def __init__(self, spatial_ch: int = 512, text_dim: int = 512, num_heads: int = 8):
        super().__init__()
        self.proj_text = nn.Linear(text_dim, spatial_ch)
        self.attn = nn.MultiheadAttention(spatial_ch, num_heads, batch_first=True)
        self.norm = nn.LayerNorm(spatial_ch)

    def forward(self, feat: torch.Tensor, text_emb: torch.Tensor) -> torch.Tensor:
        # feat: [B, C, H, W]  text_emb: [B, text_dim]
        B, C, H, W = feat.shape
        tokens = feat.flatten(2).permute(0, 2, 1)          # [B, H*W, C]
        key = self.proj_text(text_emb).unsqueeze(1)         # [B, 1, C]
        out, _ = self.attn(tokens, key, key)
        out = self.norm(out + tokens)
        return out.permute(0, 2, 1).view(B, C, H, W)


# ── Text attention head ──────────────────────────────────────────────────────

class TextAttentionHead(nn.Module):
    """Maps CLIP text embedding to a spatial attention map of size (H, W)."""

    def __init__(self, text_dim: int = 512, h: int = 128, w: int = 128):
        super().__init__()
        self.h = h
        self.w = w
        self.fc = nn.Sequential(
            nn.Linear(text_dim, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, h * w),
        )

    def forward(self, text_emb: torch.Tensor) -> torch.Tensor:
        # text_emb: [B, text_dim]
        out = self.fc(text_emb)                             # [B, H*W]
        out = torch.sigmoid(out)
        return out.view(-1, 1, self.h, self.w)              # [B, 1, H, W]


# ── CLIP text encoder wrapper ────────────────────────────────────────────────

class CLIPTextEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        clip = CLIPModel.from_pretrained(CLIP_MODEL_NAME)
        self.text_model = clip.text_model
        self.text_projection = clip.text_projection

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.text_model(input_ids=input_ids, attention_mask=attention_mask)
        pooled = out.pooler_output                          # [B, 512]
        return self.text_projection(pooled)                 # [B, 512]


# ── Full U-Net with optional text injection ───────────────────────────────────

class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1 = DownBlock(1, 32)
        self.enc2 = DownBlock(32, 64)
        self.enc3 = DownBlock(64, 128)
        self.enc4 = DownBlock(128, 256)
        self.bottleneck = ConvBlock(256, 512)
        self.cross_attn = CrossAttentionFusion(512, 512, num_heads=8)
        self.dec4 = UpBlock(512, 256, 256)
        self.dec3 = UpBlock(256, 128, 128)
        self.dec2 = UpBlock(128, 64, 64)
        self.dec1 = UpBlock(64, 32, 32)
        self.head = nn.Conv2d(32, 1, kernel_size=1)

    def forward(self, x: torch.Tensor, text_emb: torch.Tensor) -> torch.Tensor:
        x, s1 = self.enc1(x)
        x, s2 = self.enc2(x)
        x, s3 = self.enc3(x)
        x, s4 = self.enc4(x)
        x = self.bottleneck(x)
        x = self.cross_attn(x, text_emb)
        x = self.dec4(x, s4)
        x = self.dec3(x, s3)
        x = self.dec2(x, s2)
        x = self.dec1(x, s1)
        return self.head(x)                                 # [B, 1, H, W] logits


# ── Combined multimodal model ────────────────────────────────────────────────

class MultimodalSegNet(nn.Module):
    def __init__(self, img_size: int = 128, freeze_clip_epochs: int = 10):
        super().__init__()
        self.clip_encoder = CLIPTextEncoder()
        self.text_attn_head = TextAttentionHead(text_dim=512, h=img_size, w=img_size)
        self.unet = UNet()
        self._freeze_clip_epochs = freeze_clip_epochs
        self._current_epoch = 0
        self._set_clip_grad(requires_grad=False)

    def _set_clip_grad(self, requires_grad: bool):
        for p in self.clip_encoder.parameters():
            p.requires_grad = requires_grad

    def on_epoch_start(self, epoch: int):
        self._current_epoch = epoch
        if epoch >= self._freeze_clip_epochs:
            self._set_clip_grad(requires_grad=True)

    def forward(self, image: torch.Tensor, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        text_emb = self.clip_encoder(input_ids, attention_mask)  # [B, 512]
        attn_map = self.text_attn_head(text_emb)                 # [B, 1, H, W]
        fused = image * attn_map                                  # element-wise modulation
        logits = self.unet(fused, text_emb)                      # [B, 1, H, W]
        return logits, text_emb, attn_map


class MultimodalSegNet_ImageOnly(nn.Module):
    """Ablation: text branch disabled; attention map is all-ones."""

    def __init__(self, img_size: int = 128):
        super().__init__()
        self.unet = UNet()
        # dummy text embedding (zeros) fed to cross-attention
        self._dummy_text: Optional[torch.Tensor] = None

    def forward(self, image: torch.Tensor, input_ids=None, attention_mask=None):
        B = image.size(0)
        text_emb = torch.zeros(B, 512, device=image.device)
        attn_map = torch.ones(B, 1, image.size(2), image.size(3), device=image.device)
        fused = image * attn_map
        logits = self.unet(fused, text_emb)
        return logits, text_emb, attn_map


if __name__ == "__main__":
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    tok = get_clip_tokenizer()
    texts = ["tumor in frontal lobe with edema", "small lesion near temporal lobe"]
    tokens = tok(texts, padding="max_length", max_length=77, truncation=True, return_tensors="pt")
    input_ids = tokens["input_ids"].to(device)
    attention_mask = tokens["attention_mask"].to(device)

    model = MultimodalSegNet(img_size=128).to(device)
    imgs = torch.randn(2, 1, 128, 128, device=device)

    logits, emb, attn = model(imgs, input_ids, attention_mask)
    print(f"logits: {logits.shape}  emb: {emb.shape}  attn: {attn.shape}")
    print(f"Multimodal model params: {sum(p.numel() for p in model.parameters()):,}")

    model_io = MultimodalSegNet_ImageOnly(img_size=128).to(device)
    logits_io, _, _ = model_io(imgs)
    print(f"ImageOnly logits: {logits_io.shape}")
    print(f"ImageOnly model params: {sum(p.numel() for p in model_io.parameters()):,}")
