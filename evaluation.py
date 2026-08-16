#!/usr/bin/env python3
"""
KLA Restormer V1.1 standalone evaluator.

Usage:
    python evaluation.py --input_dir ./test_images --output_dir ./restored_outputs

Expected model weights:
    ./weights/restormer_v1_1.pth

The script accepts .npy inputs (the KLA dataset format) and common image
formats. For .npy inputs, arrays are expected to be normalized to [0, 1].
Outputs are saved as both .npy and .png files.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from PIL import Image
except ImportError:
    Image = None


# ============================================================
# MODEL — Restormer-SR used in the KLA notebook
# ============================================================

class BiasFreeLayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super().__init__()
        if isinstance(normalized_shape, int):
            normalized_shape = (normalized_shape,)
        self.weight = nn.Parameter(torch.ones(normalized_shape))

    def forward(self, x):
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(sigma + 1e-5) * self.weight


class WithBiasLayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super().__init__()
        if isinstance(normalized_shape, int):
            normalized_shape = (normalized_shape,)
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma + 1e-5) * self.weight + self.bias


class LayerNorm2d(nn.Module):
    def __init__(self, dim, bias=False):
        super().__init__()
        self.body = (
            WithBiasLayerNorm(dim)
            if bias else BiasFreeLayerNorm(dim)
        )

    def forward(self, x):
        h, w = x.shape[-2:]
        x = x.permute(0, 2, 3, 1).contiguous()
        x = self.body(x)
        x = x.permute(0, 3, 1, 2).contiguous()
        return x


class MDTA(nn.Module):
    def __init__(self, dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        self.qkv = nn.Conv2d(
            dim, dim * 3, kernel_size=1, bias=False
        )
        self.qkv_dwconv = nn.Conv2d(
            dim * 3, dim * 3,
            kernel_size=3, stride=1, padding=1,
            groups=dim * 3, bias=False
        )
        self.project_out = nn.Conv2d(
            dim, dim, kernel_size=1, bias=False
        )

    def forward(self, x):
        b, c, h, w = x.shape

        qkv = self.qkv_dwconv(self.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)

        q = q.reshape(
            b, self.num_heads, c // self.num_heads, h * w
        )
        k = k.reshape(
            b, self.num_heads, c // self.num_heads, h * w
        )
        v = v.reshape(
            b, self.num_heads, c // self.num_heads, h * w
        )

        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)

        attn = torch.matmul(q, k.transpose(-2, -1))
        attn = attn * self.temperature
        attn = attn.softmax(dim=-1)

        out = torch.matmul(attn, v)
        out = out.reshape(b, c, h, w)

        return self.project_out(out)


class GDFN(nn.Module):
    def __init__(self, dim, expansion_factor=2.66):
        super().__init__()
        hidden_dim = int(dim * expansion_factor)

        self.project_in = nn.Conv2d(
            dim, hidden_dim * 2, kernel_size=1, bias=False
        )
        self.dwconv = nn.Conv2d(
            hidden_dim * 2, hidden_dim * 2,
            kernel_size=3, stride=1, padding=1,
            groups=hidden_dim * 2, bias=False
        )
        self.project_out = nn.Conv2d(
            hidden_dim, dim, kernel_size=1, bias=False
        )

    def forward(self, x):
        x = self.project_in(x)
        x = self.dwconv(x)
        x1, x2 = x.chunk(2, dim=1)
        x = F.gelu(x1) * x2
        return self.project_out(x)


class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, ffn_expansion_factor=2.66):
        super().__init__()
        self.norm1 = LayerNorm2d(dim, bias=False)
        self.attn = MDTA(dim, num_heads)
        self.norm2 = LayerNorm2d(dim, bias=False)
        self.ffn = GDFN(dim, ffn_expansion_factor)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class Downsample(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(
                dim, dim // 2,
                kernel_size=3, padding=1, bias=False
            ),
            nn.PixelUnshuffle(2)
        )

    def forward(self, x):
        return self.body(x)


class Upsample(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(
                dim, dim * 2,
                kernel_size=3, padding=1, bias=False
            ),
            nn.PixelShuffle(2)
        )

    def forward(self, x):
        return self.body(x)


class OverlapPatchEmbed(nn.Module):
    def __init__(self, in_channels, dim):
        super().__init__()
        self.proj = nn.Conv2d(
            in_channels, dim,
            kernel_size=3, stride=1, padding=1, bias=False
        )

    def forward(self, x):
        return self.proj(x)


class RestormerSR(nn.Module):
    def __init__(
        self,
        in_channels=1,
        out_channels=1,
        dim=32,
        num_blocks=(2, 2, 4),
        num_heads=(1, 2, 4),
        ffn_expansion=2.66,
        scale=2,
    ):
        super().__init__()
        self.scale = scale

        self.patch_embed = OverlapPatchEmbed(in_channels, dim)

        self.encoder1 = nn.Sequential(*[
            TransformerBlock(dim, num_heads[0], ffn_expansion)
            for _ in range(num_blocks[0])
        ])
        self.down1 = Downsample(dim)

        self.encoder2 = nn.Sequential(*[
            TransformerBlock(dim * 2, num_heads[1], ffn_expansion)
            for _ in range(num_blocks[1])
        ])
        self.down2 = Downsample(dim * 2)

        self.latent = nn.Sequential(*[
            TransformerBlock(dim * 4, num_heads[2], ffn_expansion)
            for _ in range(num_blocks[2])
        ])

        self.up2 = Upsample(dim * 4)
        self.decoder2 = nn.Sequential(*[
            TransformerBlock(dim * 2, num_heads[1], ffn_expansion)
            for _ in range(num_blocks[1])
        ])

        self.up1 = Upsample(dim * 2)
        self.decoder1 = nn.Sequential(*[
            TransformerBlock(dim, num_heads[0], ffn_expansion)
            for _ in range(num_blocks[0])
        ])

        self.reconstruction = nn.Sequential(
            nn.Conv2d(
                dim, dim * (scale ** 2),
                kernel_size=3, padding=1, bias=False
            ),
            nn.PixelShuffle(scale),
            nn.Conv2d(
                dim, out_channels,
                kernel_size=3, padding=1, bias=True
            ),
        )

    def forward(self, x):
        x1 = self.patch_embed(x)
        x1 = self.encoder1(x1)

        x2 = self.down1(x1)
        x2 = self.encoder2(x2)

        x3 = self.down2(x2)
        x3 = self.latent(x3)

        x = self.up2(x3)
        x = x + x2
        x = self.decoder2(x)

        x = self.up1(x)
        x = x + x1
        x = self.decoder1(x)

        return self.reconstruction(x)


# ============================================================
# CHECKPOINT / INPUT HELPERS
# ============================================================

def load_checkpoint(model, checkpoint_path, device):
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device
    )

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
        epoch = checkpoint.get("epoch", "unknown")
        psnr = checkpoint.get("psnr", None)
        ssim = checkpoint.get("ssim", None)
    else:
        state_dict = checkpoint
        epoch = "unknown"
        psnr = None
        ssim = None

    model.load_state_dict(state_dict, strict=True)
    model.eval()

    return checkpoint, epoch, psnr, ssim


def load_input(path):
    suffix = path.suffix.lower()

    if suffix == ".npy":
        arr = np.load(path).astype(np.float32, copy=False)

        if arr.ndim == 2:
            tensor = torch.from_numpy(
                np.ascontiguousarray(arr)
            ).unsqueeze(0).unsqueeze(0)
        elif arr.ndim == 3 and arr.shape[0] == 1:
            tensor = torch.from_numpy(
                np.ascontiguousarray(arr)
            ).unsqueeze(0)
        elif arr.ndim == 3 and arr.shape[-1] == 1:
            tensor = torch.from_numpy(
                np.ascontiguousarray(arr)
            ).permute(2, 0, 1).unsqueeze(0)
        else:
            raise ValueError(
                f"Unsupported .npy shape {arr.shape} in {path}"
            )

        return tensor

    if Image is None:
        raise ImportError(
            "Pillow is required for non-.npy image inputs."
        )

    image = Image.open(path).convert("L")
    arr = np.asarray(image, dtype=np.float32) / 255.0

    return torch.from_numpy(
        arr
    ).unsqueeze(0).unsqueeze(0)


def save_output(prediction, output_stem):
    arr = prediction.squeeze().detach().cpu().numpy()
    arr = np.clip(arr, 0.0, 1.0).astype(np.float32)

    np.save(
        str(output_stem) + ".npy",
        arr
    )

    if Image is not None:
        image_u8 = np.round(arr * 255.0).astype(np.uint8)
        Image.fromarray(image_u8, mode="L").save(
            str(output_stem) + ".png"
        )


def main():
    parser = argparse.ArgumentParser(
        description="Run KLA Restormer V1.1 inference."
    )
    parser.add_argument(
        "--input_dir",
        required=True,
        type=Path,
        help="Directory containing test .npy/images."
    )
    parser.add_argument(
        "--output_dir",
        required=True,
        type=Path,
        help="Directory where restored outputs will be written."
    )
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    checkpoint_path = (
        script_dir / "weights" / "restormer_v1_1.pth"
    )

    if not args.input_dir.exists():
        raise FileNotFoundError(
            f"Input directory not found: {args.input_dir}"
        )

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            "Model weights not found at "
            f"{checkpoint_path}. "
            "Place restormer_v1_1.pth in ./weights/."
        )

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = RestormerSR().to(device)

    checkpoint, epoch, psnr, ssim = load_checkpoint(
        model,
        checkpoint_path,
        device
    )

    # KLA test archive contains 400 usable NoisyLR .npy files.
    supported = {".npy", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}

    input_files = sorted(
        p for p in args.input_dir.rglob("*")
        if p.is_file()
        and p.suffix.lower() in supported
        and "__macosx" not in str(p).lower()
        and not p.name.startswith("._")
    )

    if not input_files:
        raise RuntimeError(
            f"No supported input images found in {args.input_dir}"
        )

    print("=" * 70)
    print("KLA RESTORMER V1.1 STANDALONE EVALUATION")
    print("=" * 70)
    print(f"Input directory  : {args.input_dir}")
    print(f"Output directory : {args.output_dir}")
    print(f"Checkpoint       : {checkpoint_path}")
    print(f"Checkpoint epoch : {epoch}")
    if psnr is not None:
        print(f"Checkpoint PSNR  : {psnr:.4f} dB")
    if ssim is not None:
        print(f"Checkpoint SSIM  : {ssim:.4f}")
    print(f"Device           : {device}")
    print(f"Images found     : {len(input_files)}")
    if torch.cuda.is_available():
        print(f"GPU              : {torch.cuda.get_device_name(0)}")
    print("=" * 70)

    total_seconds = 0.0

    with torch.inference_mode():
        for idx, input_path in enumerate(input_files, start=1):
            tensor = load_input(input_path)

            # The trained model expects 128x128 single-channel inputs.
            if tuple(tensor.shape[1:]) != (1, 128, 128):
                raise ValueError(
                    f"{input_path.name}: expected input shape "
                    f"(1, 128, 128), got {tuple(tensor.shape[1:])}"
                )

            tensor = tensor.to(
                device,
                non_blocking=True
            )

            if device.type == "cuda":
                torch.cuda.synchronize()

            start = time.perf_counter()

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=(device.type == "cuda")
            ):
                prediction = model(tensor)

            if device.type == "cuda":
                torch.cuda.synchronize()

            elapsed = time.perf_counter() - start
            total_seconds += elapsed

            prediction = torch.clamp(
                prediction.float(),
                0.0,
                1.0
            )

            # Preserve the input filename stem.
            output_stem = args.output_dir / input_path.stem
            save_output(prediction, output_stem)

            if (
                idx == 1
                or idx % 50 == 0
                or idx == len(input_files)
            ):
                print(
                    f"Processed {idx}/{len(input_files)} | "
                    f"{elapsed * 1000:.2f} ms/image"
                )

    print()
    print("=" * 70)
    print("EVALUATION COMPLETE")
    print("=" * 70)
    print(f"Images processed       : {len(input_files)}")
    print(
        f"Mean inference time    : "
        f"{(total_seconds / len(input_files)) * 1000:.2f} ms/image"
    )
    print(
        f"Total inference time   : "
        f"{total_seconds:.2f} sec"
    )
    print(f"Restored outputs       : {args.output_dir}")
    print("=" * 70)


if __name__ == "__main__":
    main()
