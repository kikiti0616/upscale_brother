#!/usr/bin/env python3
"""
Image Upscaler using Real-ESRGAN
Usage:
    python upscale.py                          # image/ -> output/ (2x, PNG)
    python upscale.py -i photo.jpg             # single file
    python upscale.py -i image/ -o result/     # directory
    python upscale.py -s 4                     # 4x upscale
"""

import argparse
import glob
import os
import sys
import time

import cv2
import numpy as np
import torch
from basicsr.archs.rrdbnet_arch import RRDBNet
from realesrgan import RealESRGANer


SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}


def get_model(scale: int):
    """Return (model, netscale, model_url) for the given upscale factor."""
    if scale in (2, 4):
        model = RRDBNet(
            num_in_ch=3, num_out_ch=3, num_feat=64,
            num_block=23, num_grow_ch=32, scale=4,
        )
        netscale = 4
        url = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"
    else:
        print(f"Error: scale {scale} is not supported. Use 2 or 4.")
        sys.exit(1)
    return model, netscale, url


def collect_images(input_path: str) -> list[str]:
    """Collect image file paths from a file or directory."""
    if os.path.isfile(input_path):
        return [input_path]
    if os.path.isdir(input_path):
        files = []
        for ext in SUPPORTED_EXTENSIONS:
            files.extend(glob.glob(os.path.join(input_path, f"*{ext}")))
            files.extend(glob.glob(os.path.join(input_path, f"*{ext.upper()}")))
        return sorted(set(files))
    print(f"Error: '{input_path}' is not a valid file or directory.")
    sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description="Upscale images using Real-ESRGAN")
    parser.add_argument("-i", "--input", default="image", help="Input image file or directory (default: image/)")
    parser.add_argument("-o", "--output", default="output", help="Output directory (default: output/)")
    parser.add_argument("-s", "--scale", type=int, default=2, choices=[2, 4], help="Upscale factor (default: 2)")
    parser.add_argument("--fp32", action="store_true", help="Use fp32 precision (slower but more compatible)")
    args = parser.parse_args()

    # Collect input images
    images = collect_images(args.input)
    if not images:
        print("No supported images found.")
        sys.exit(1)

    os.makedirs(args.output, exist_ok=True)

    # Setup model
    model, netscale, model_url = get_model(args.scale)

    # Determine device
    if torch.backends.mps.is_available():
        device = "mps"
        print("Using Apple Silicon GPU (MPS)")
    elif torch.cuda.is_available():
        device = "cuda"
        print("Using NVIDIA GPU (CUDA)")
    else:
        device = "cpu"
        print("Using CPU")

    half = not args.fp32 and device == "cuda"

    upsampler = RealESRGANer(
        scale=netscale,
        model_path=model_url,
        model=model,
        tile=0,
        tile_pad=10,
        pre_pad=0,
        half=half,
        device=device,
    )

    # Process images
    print(f"\nUpscaling {len(images)} image(s) at {args.scale}x -> {args.output}/\n")

    for idx, img_path in enumerate(images, 1):
        filename = os.path.basename(img_path)
        name, _ = os.path.splitext(filename)
        out_path = os.path.join(args.output, f"{name}_x{args.scale}.png")

        print(f"[{idx}/{len(images)}] {filename}", end=" ... ", flush=True)
        start = time.time()

        img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
        if img is None:
            print("SKIP (cannot read)")
            continue

        h, w = img.shape[:2]

        try:
            output, _ = upsampler.enhance(img, outscale=args.scale)
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                print("OOM, retrying with tiling...")
                upsampler.tile_size = 256
                output, _ = upsampler.enhance(img, outscale=args.scale)
                upsampler.tile_size = 0
            else:
                raise

        oh, ow = output.shape[:2]
        elapsed = time.time() - start
        cv2.imwrite(out_path, output)
        print(f"{w}x{h} -> {ow}x{oh}  ({elapsed:.1f}s)  -> {out_path}")

        # Free GPU memory between images to prevent accumulation
        if device == "mps":
            torch.mps.empty_cache()
        elif device == "cuda":
            torch.cuda.empty_cache()

    print("\nDone!")


if __name__ == "__main__":
    main()
