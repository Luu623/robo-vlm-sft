#!/bin/bash
set -e

# Fix AutoDL environment issues
unset OMP_NUM_THREADS

# Fix CUDA library path for torchaudio
CUDA_LIB=$(python -c "import torch; print(torch.utils.cmake_prefix_path(''))" 2>/dev/null)
TORCH_LIB=$(python -c "import torch; import os; print(os.path.dirname(torch.__file__))" 2>/dev/null)
export LD_LIBRARY_PATH="${CUDA_LIB}:${TORCH_LIB}/lib:${LD_LIBRARY_PATH:-}"

cd ~/LLaMA-Factory

echo "=== Start training Qwen2.5-VL-7B on RoboInter-Data ==="
llamafactory-cli train ~/robo-vlm-sft/configs/qwen25_vl_7b_qlora.yaml

echo "=== Training complete! ==="
echo "Output saved to: /root/autodl-tmp/robo-vlm-output"
