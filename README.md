# upscale_brother

Real-ESRGAN 기반 이미지 업스케일러 CLI 도구.

## Setup

```bash
python3 -m venv venv
venv/bin/pip install -r requirements.txt
```

> **Note**: `basicsr`과 최신 `torchvision` 간 호환 이슈가 있을 수 있습니다.
> `venv/lib/python*/site-packages/basicsr/data/degradations.py`에서
> `from torchvision.transforms.functional_tensor import rgb_to_grayscale`를
> `from torchvision.transforms.functional import rgb_to_grayscale`로 수정하세요.

## Usage

```bash
# 기본 실행 (image/ -> output/, 2x, PNG)
venv/bin/python upscale.py

# 단일 파일
venv/bin/python upscale.py -i photo.jpg

# 입출력 경로 및 배율 지정
venv/bin/python upscale.py -i /path/to/images -o /path/to/results -s 4

# fp32 모드 (MPS/CPU 호환성)
venv/bin/python upscale.py --fp32
```

### Options

| Flag | Default | Description |
|------|---------|-------------|
| `-i, --input` | `image/` | 입력 이미지 파일 또는 디렉토리 |
| `-o, --output` | `output/` | 출력 디렉토리 |
| `-s, --scale` | `2` | 업스케일 배율 (2 또는 4) |
| `--fp32` | off | fp32 정밀도 사용 |

### Supported Formats

- **Input**: jpg, jpeg, png, bmp, tiff, webp
- **Output**: PNG (무손실)

## Model

[RealESRGAN_x4plus](https://github.com/xinntao/Real-ESRGAN) 모델을 사용하며, 첫 실행 시 자동 다운로드됩니다 (~64MB).

GPU 자동 감지: Apple Silicon (MPS) > NVIDIA (CUDA) > CPU
