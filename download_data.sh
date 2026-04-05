#!/bin/bash
set -e

# Download RoboInter-Data demo subset (~12GB, 120 videos)
# Target: /root/autodl-tmp/RoboInter-Data/Annotation_demo_larger/

echo "=== Downloading RoboInter-Data demo subset (~12GB) ==="

pip install -q huggingface_hub

python3 -c "
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id='InternRobotics/RoboInter-Data',
    repo_type='dataset',
    allow_patterns=['Annotation_demo_larger/*'],
    local_dir='/root/autodl-tmp/RoboInter-Data',
    max_workers=4,
)

print('Download complete!')
"

echo ""
echo "=== Verifying ==="
ls -lh /root/autodl-tmp/RoboInter-Data/Annotation_demo_larger/
echo ""
du -sh /root/autodl-tmp/RoboInter-Data/Annotation_demo_larger/
