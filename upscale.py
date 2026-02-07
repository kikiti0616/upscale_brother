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

MODELS = {
    "realesrgan-x4plus": {
        "name": "RealESRGAN x4plus (General)",
        "desc": "General images - high quality",
        "build": lambda: RRDBNet(
            num_in_ch=3, num_out_ch=3, num_feat=64,
            num_block=23, num_grow_ch=32, scale=4,
        ),
        "netscale": 4,
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
        "prefix": "up_G",
    },
    "realesrgan-x4plus-anime": {
        "name": "RealESRGAN x4plus Anime 6B",
        "desc": "Anime/illustration images",
        "build": lambda: RRDBNet(
            num_in_ch=3, num_out_ch=3, num_feat=64,
            num_block=6, num_grow_ch=32, scale=4,
        ),
        "netscale": 4,
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth",
        "prefix": "up_A",
    },
}


def select_model() -> tuple:
    """Show model selection menu and return (model, netscale, url, model_name)."""
    model_keys = list(MODELS.keys())

    print(f"\n{'='*50}")
    print(" Model Selection")
    print(f"{'='*50}")
    for i, key in enumerate(model_keys, 1):
        m = MODELS[key]
        print(f"  [{i}] {m['name']}")
        print(f"      {m['desc']}")
    print(f"{'='*50}")

    choice = input("\nSelect model [1]: ").strip()
    if choice == "" or choice == "1":
        idx = 0
    else:
        idx = int(choice) - 1
        if idx < 0 or idx >= len(model_keys):
            print("Invalid selection.")
            sys.exit(1)

    key = model_keys[idx]
    m = MODELS[key]
    return m["build"](), m["netscale"], m["url"], m["name"], m["prefix"]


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

    # Show image list and let user select
    print(f"\n{'='*50}")
    print(f" Images in '{args.input}/' ({len(images)} files)")
    print(f"{'='*50}")
    for i, img_path in enumerate(images, 1):
        print(f"  [{i}] {os.path.basename(img_path)}")
    print(f"  [A] All")
    print(f"{'='*50}")

    selection = input("\nSelect images (e.g. 1,3,5 or 1-3 or A for all): ").strip()

    if selection.upper() == "A" or selection == "":
        selected = images
    else:
        indices = set()
        for part in selection.split(","):
            part = part.strip()
            if "-" in part:
                start, end = part.split("-", 1)
                for j in range(int(start), int(end) + 1):
                    indices.add(j)
            else:
                indices.add(int(part))
        selected = [images[i - 1] for i in sorted(indices) if 1 <= i <= len(images)]

    if not selected:
        print("No images selected.")
        sys.exit(1)

    images = selected
    os.makedirs(args.output, exist_ok=True)

    # Setup model
    model, netscale, model_url, model_name, file_prefix = select_model()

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
    print(f"\nModel: {model_name}")
    print(f"Upscaling {len(images)} image(s) at {args.scale}x -> {args.output}/\n")

    for idx, img_path in enumerate(images, 1):
        filename = os.path.basename(img_path)
        name, _ = os.path.splitext(filename)
        out_path = os.path.join(args.output, f"{file_prefix}_{name}.png")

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
