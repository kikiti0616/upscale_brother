# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Image upscaler using Real-ESRGAN. Single-file Python CLI tool (`upscale.py`) that interactively selects images and models for AI super-resolution.

## Setup & Run

```bash
# Create venv and install deps
python3 -m venv venv
venv/bin/pip install -r requirements.txt

# Patch basicsr compatibility (torchvision removed functional_tensor)
# In venv/lib/python*/site-packages/basicsr/data/degradations.py:
#   change: from torchvision.transforms.functional_tensor import rgb_to_grayscale
#   to:     from torchvision.transforms.functional import rgb_to_grayscale

# Run (interactive: select images -> select model -> upscale)
venv/bin/python upscale.py
venv/bin/python upscale.py -i photo.jpg -o result/ -s 4 --fp32
```

## Architecture

- **upscale.py** — Single entry point. Interactive flow: image selection -> model selection -> upscale.
- **Models** (auto-downloaded on first run):
  - `RealESRGAN x4plus (General)` — RRDBNet 23 blocks, general-purpose. Output prefix: `up_G_`
  - `RealESRGAN x4plus Anime 6B` — RRDBNet 6 blocks, anime/illustration optimized. Output prefix: `up_A_`
- **Interactive selection**: image list from input folder (individual, range, or all), then model choice.
- **Output naming**: `up_G_<original>.png` (General) / `up_A_<original>.png` (Anime).
- Device auto-detection: MPS (Apple Silicon) > CUDA > CPU. fp16 only on CUDA; MPS/CPU use fp32.
- OOM recovery: automatically retries with 256px tiling on memory errors.
- GPU cache cleared between images (`torch.mps.empty_cache()` / `torch.cuda.empty_cache()`).
- Supported input formats: jpg, jpeg, png, bmp, tiff, webp. Output is always PNG.
