#!/bin/bash
set -e

echo "=== Setting up robo-vlm environment ==="
echo "Existing: PyTorch 2.8, Python 3.12, CUDA 12.8"

# Install LLaMA-Factory
cd ~
if [ ! -d "LLaMA-Factory" ]; then
    git clone --depth 1 https://github.com/hiyouga/LLaMA-Factory.git
fi
cd LLaMA-Factory
pip install -e ".[torch,metrics]"

# Install Qwen2.5-VL dependencies
pip install qwen-vl-utils

# Install flash-attn (skip if already installed)
pip install flash-attn --no-build-isolation || echo "Warning: flash-attn install failed, training will use eager attention"

# Install data processing dependencies
pip install opencv-python-headless pyarrow Pillow tqdm

# Download model if not exists
MODEL_DIR="/root/autodl-tmp/models/Qwen2.5-VL-7B-Instruct"
if [ ! -d "$MODEL_DIR" ]; then
    echo "Downloading Qwen2.5-VL-7B-Instruct..."
    pip install huggingface_hub
    huggingface-cli download Qwen/Qwen2.5-VL-7B-Instruct --local-dir "$MODEL_DIR"
fi

echo ""
echo "=== Setup complete! ==="
echo "Next steps:"
echo "  1. python ~/robo-vlm-sft/convert_data.py"
echo "  2. python ~/robo-vlm-sft/data/register_dataset.py"
echo "  3. bash ~/robo-vlm-sft/scripts/train.sh"
