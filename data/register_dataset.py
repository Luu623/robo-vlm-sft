#!/usr/bin/env python3
"""
Register robo_inter_sft dataset in LLaMA-Factory's dataset_info.json.
Run this after convert_data.py generates the training data.
"""

import json
import os

LLAMAFACTORY_DIR = os.path.expanduser("~/LLaMA-Factory")
DATASET_INFO_PATH = os.path.join(LLAMAFACTORY_DIR, "data", "dataset_info.json")

# Our dataset registration entries
NEW_DATASETS = {
    "robo_inter_sft": {
        "file_name": "/root/robo-vlm-sft/data/robo_inter_sft.json",
        "formatting": "sharegpt",
        "columns": {
            "messages": "messages",
            "images": "images",
        },
        "tags": {
            "role_tag": "role",
            "content_tag": "content",
            "user_tag": "user",
            "assistant_tag": "assistant",
        },
    }
}


def main():
    # Ensure LLaMA-Factory data dir exists
    data_dir = os.path.join(LLAMAFACTORY_DIR, "data")
    os.makedirs(data_dir, exist_ok=True)

    # Load existing dataset_info.json or create new
    if os.path.exists(DATASET_INFO_PATH):
        with open(DATASET_INFO_PATH, "r", encoding="utf-8") as f:
            dataset_info = json.load(f)
    else:
        dataset_info = {}

    # Add/update our datasets
    for name, config in NEW_DATASETS.items():
        dataset_info[name] = config
        print(f"Registered dataset: {name}")

    # Save back
    with open(DATASET_INFO_PATH, "w", encoding="utf-8") as f:
        json.dump(dataset_info, f, ensure_ascii=False, indent=2)

    print(f"Dataset info saved to {DATASET_INFO_PATH}")
    print(f"Total datasets registered: {len(dataset_info)}")


if __name__ == "__main__":
    main()
