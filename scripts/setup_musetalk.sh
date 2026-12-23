#!/usr/bin/env bash
# Install MuseTalk, patched to run on Apple Silicon, together with this project's render server.
#
# Usage:  scripts/setup_musetalk.sh
#
# Installs to ~/github/MuseTalk; set MUSETALK_DIR to use another location. Safe to run again:
# finished steps are skipped. It makes two Python 3.10 environments in that folder:
#   .venv        PyTorch 2.0 + OpenMMLab, for preparing avatars (face landmarks)
#   .venv-fp16   recent PyTorch, for the render server (fast float16 on the Apple GPU)
set -euo pipefail

MUSETALK_DIR="${MUSETALK_DIR:-$HOME/github/MuseTalk}"
MUSETALK_COMMIT="c7513c2"   # the upstream version renderer/musetalk-mac.patch was made for
RENDERER="$(cd "$(dirname "$0")/../renderer" && pwd)"

for tool in git uv ffmpeg curl; do
    command -v "$tool" >/dev/null || { echo "Error: $tool is not installed"; exit 1; }
done

# ---- source code ----
if [ ! -d "$MUSETALK_DIR/.git" ]; then
    echo "==> Cloning MuseTalk to $MUSETALK_DIR"
    git clone -q https://github.com/TMElyralab/MuseTalk.git "$MUSETALK_DIR"
    git -C "$MUSETALK_DIR" checkout -q --detach "$MUSETALK_COMMIT"
fi
cd "$MUSETALK_DIR"
if [ ! -f musetalk/utils/device.py ]; then   # this file is added by the patch
    echo "==> Applying the Apple Silicon patch"
    git apply "$RENDERER/musetalk-mac.patch"
fi
if [ -f scripts/render_server.py ] && ! cmp -s "$RENDERER/render_server.py" scripts/render_server.py; then
    echo "    keeping your previous render server as scripts/render_server.py.bak"
    cp scripts/render_server.py scripts/render_server.py.bak
fi
cp "$RENDERER/render_server.py" scripts/render_server.py

# ---- environments ----
if [ ! -f .venv-fp16/.ready ]; then
    echo "==> Installing the render environment"
    uv venv -q --allow-existing --python 3.10 .venv-fp16
    uv pip install -q -p .venv-fp16/bin/python -r requirements-mac.txt -c constraints-fp16.txt torch torchvision
    touch .venv-fp16/.ready
fi
if [ ! -f .venv/.ready ]; then
    echo "==> Installing the avatar preparation environment (compiles mmcv; several minutes)"
    uv venv -q --allow-existing --python 3.10 .venv
    uv pip install -q -p .venv/bin/python -r requirements-mac.txt -c constraints-mac.txt \
        torch torchvision torchaudio setuptools wheel pip cython ninja
    # These build against the numpy and torch installed above. Recent Xcode compilers reject a
    # type trait in PyTorch 2.0's headers unless that warning is turned off.
    CFLAGS="${CFLAGS:-} -Wno-invalid-specialization" MAX_JOBS="$(( $(sysctl -n hw.ncpu) / 2 ))" \
        uv pip install -q -p .venv/bin/python -c constraints-mac.txt --no-build-isolation \
        chumpy==0.70 xtcocotools==1.14.3 mmengine==0.10.7 mmcv==2.0.1 mmdet==3.1.0 mmpose==1.1.0
    touch .venv/.ready
fi

# ---- model weights (about 4 GB) ----
echo "==> Downloading model weights"
hf() {   # hf <repo> <local folder> <file>...
    local repo="$1" dir="$2"; shift 2
    .venv-fp16/bin/huggingface-cli download "$repo" "$@" --local-dir "models/$dir" >/dev/null
}
hf TMElyralab/MuseTalk . musetalkV15/musetalk.json musetalkV15/unet.pth
hf stabilityai/sd-vae-ft-mse sd-vae config.json diffusion_pytorch_model.bin
hf madebyollin/taesd taesd config.json diffusion_pytorch_model.safetensors
hf openai/whisper-tiny whisper config.json pytorch_model.bin preprocessor_config.json
hf yzd-v/DWPose dwpose dw-ll_ucoco_384.pth
mkdir -p models/face-parse-bisent
if [ ! -f models/face-parse-bisent/79999_iter.pth ]; then
    .venv-fp16/bin/gdown -q 154JgKpzCPW82qINcVieuPH3fZ2e0P812 -O models/face-parse-bisent/79999_iter.pth
fi
if [ ! -f models/face-parse-bisent/resnet18-5c106cde.pth ]; then
    curl -fsSL https://download.pytorch.org/models/resnet18-5c106cde.pth \
        -o models/face-parse-bisent/resnet18-5c106cde.pth
fi

echo
echo "Done. Next, make an avatar from a video:  scripts/prepare_avatar.sh clip.mov me"
