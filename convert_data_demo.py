"""
Convert RoboInter-Data demo subset (LMDB + MP4) to ShareGPT format for LLaMA-Factory.

Usage:
    python convert_data_demo.py \
        --demo_dir /root/autodl-tmp/RoboInter-Data/Annotation_demo_larger \
        --output_dir /root/robo-vlm-sft/data
"""

import os
import json
import random
import argparse
import pickle
from pathlib import Path

import cv2
import lmdb
from tqdm import tqdm


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo_dir", default="/root/autodl-tmp/RoboInter-Data/Annotation_demo_larger")
    parser.add_argument("--output_dir", default="/root/robo-vlm-sft/data")
    parser.add_argument("--frames_per_video", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def normalize_bbox(bbox, img_w, img_h):
    """Pixel bbox [[x1,y1],[x2,y2]] -> Qwen2.5-VL 0-1000 format."""
    x1 = max(0, min(999, round(bbox[0][0] / img_w * 1000)))
    y1 = max(0, min(999, round(bbox[0][1] / img_h * 1000)))
    x2 = max(0, min(999, round(bbox[1][0] / img_w * 1000)))
    y2 = max(0, min(999, round(bbox[1][1] / img_h * 1000)))
    x1, x2 = min(x1, x2), max(x1, x2)
    y1, y2 = min(y1, y2), max(y1, y2)
    return f"({x1},{y1}),({x2},{y2})"


def parse_bbox(raw):
    if raw is None:
        return None
    import numpy as np
    if isinstance(raw, np.ndarray):
        raw = raw.tolist()
    if isinstance(raw, list) and len(raw) == 2 and len(raw[0]) == 2 and len(raw[1]) == 2:
        return [[int(raw[0][0]), int(raw[0][1])], [int(raw[1][0]), int(raw[1][1])]]
    return None


def main():
    args = parse_args()
    random.seed(args.seed)
    os.makedirs(os.path.join(args.output_dir, "images"), exist_ok=True)

    # --- Read LMDB ---
    lmdb_path = None
    for candidate in ["demo_data", "demo_annotations"]:
        p = os.path.join(args.demo_dir, candidate)
        if os.path.exists(p):
            lmdb_path = p
            break

    if not lmdb_path:
        print(f"ERROR: LMDB not found in {args.demo_dir}")
        print(f"Expected demo_data/ or demo_annotations/ subdirectory")
        return

    print(f"Reading LMDB: {lmdb_path}")
    env = lmdb.open(lmdb_path, readonly=True, lock=False, readahead=False)
    annotations = {}
    with env.begin() as txn:
        cursor = txn.cursor()
        for key, value in cursor:
            annotations[key.decode("utf-8")] = pickle.loads(value)
    env.close()
    print(f"Loaded {len(annotations)} episodes")

    # --- Find videos directory ---
    videos_dir = os.path.join(args.demo_dir, "videos")
    if not os.path.isdir(videos_dir):
        print(f"ERROR: videos directory not found: {videos_dir}")
        return

    # List available videos
    video_files = {}
    for f in os.listdir(videos_dir):
        name = os.path.splitext(f)[0]
        video_files[name] = os.path.join(videos_dir, f)
    print(f"Found {len(video_files)} video files")

    training_data = []
    total_videos = 0

    for ep_name, ep_data in tqdm(annotations.items(), desc="Converting"):
        # Match episode to video
        video_path = None
        for vf_name, vf_path in video_files.items():
            if vf_name == ep_name or vf_name.endswith(ep_name) or ep_name.endswith(vf_name):
                video_path = vf_path
                break

        if video_path is None:
            # Try direct name match
            if ep_name in video_files:
                video_path = video_files[ep_name]
            else:
                continue

        total_videos += 1
        cap = cv2.VideoCapture(video_path)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        if frame_count <= 0:
            continue

        # Get annotated frame indices
        frame_indices = sorted(ep_data.keys())
        if not frame_indices:
            continue

        # Prefer frames with meaningful skill annotations
        skilled_indices = [i for i in frame_indices
                          if ep_data[i].get("primitive_skill") not in (None, "", "none", "idle")]
        if len(skilled_indices) >= 3:
            sample_pool = skilled_indices
        else:
            sample_pool = frame_indices

        n_sample = min(args.frames_per_video, len(sample_pool))
        sample_indices = sorted(random.sample(sample_pool, n_sample))

        for fidx in sample_indices:
            fdata = ep_data[fidx]

            # Extract frame
            cap = cv2.VideoCapture(video_path)
            cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
            ret, frame = cap.read()
            cap.release()
            if not ret:
                continue

            img_h, img_w = frame.shape[:2]
            safe_name = ep_name.replace("/", "_").replace("\\", "_")
            img_filename = f"{safe_name}_f{fidx:05d}.jpg"
            img_path = os.path.join(args.output_dir, "images", img_filename)
            cv2.imwrite(img_path, frame)

            skill = fdata.get("primitive_skill", "")
            subtask = fdata.get("substask", "")
            instruction = fdata.get("instruction_add", "")
            object_box = parse_bbox(fdata.get("object_box"))
            gripper_box = parse_bbox(fdata.get("gripper_box"))

            # --- Task A: Skill Recognition ---
            if skill and skill not in ("", "none"):
                text = f"技能：{skill}。"
                if subtask:
                    text += f"子任务：{subtask}。"
                training_data.append({
                    "messages": [
                        {"content": "<image>请识别图像中机器人正在执行的操作技能和当前子任务。", "role": "user"},
                        {"content": text, "role": "assistant"},
                    ],
                    "images": [img_path],
                })

            # --- Task B: Object Localization ---
            if object_box:
                bbox_str = normalize_bbox(object_box, img_w, img_h)
                training_data.append({
                    "messages": [
                        {"content": "<image>请标出被操作物体的位置，用边界框表示。", "role": "user"},
                        {"content": f"<|object_ref_start|>被操作物体<|object_ref_end|><|box_start|>{bbox_str}<|box_end|>", "role": "assistant"},
                    ],
                    "images": [img_path],
                })

            # --- Task C: Gripper Localization ---
            if gripper_box:
                bbox_str = normalize_bbox(gripper_box, img_w, img_h)
                training_data.append({
                    "messages": [
                        {"content": "<image>请标出机器人夹爪的位置，用边界框表示。", "role": "user"},
                        {"content": f"<|object_ref_start|>夹爪<|object_ref_end|><|box_start|>{bbox_str}<|box_end|>", "role": "assistant"},
                    ],
                    "images": [img_path],
                })

            # --- Task D: Scene Description ---
            if instruction:
                parts = []
                if skill and skill not in ("", "none"):
                    parts.append(f"机器人正在执行{skill}操作")
                if subtask:
                    parts.append(f"当前子任务是「{subtask}」")
                if instruction:
                    parts.append(f"任务指令：「{instruction}」")
                if parts:
                    training_data.append({
                        "messages": [
                            {"content": "<image>请描述图像中的机器人操作场景。", "role": "user"},
                            {"content": "。".join(parts) + "。", "role": "assistant"},
                        ],
                        "images": [img_path],
                    })

    # Shuffle & split
    random.shuffle(training_data)
    val_size = max(1, int(len(training_data) * 0.05))
    val_data = training_data[:val_size]
    train_data = training_data[val_size:]

    train_path = os.path.join(args.output_dir, "robo_inter_sft.json")
    val_path = os.path.join(args.output_dir, "robo_inter_sft_val.json")
    with open(train_path, "w", encoding="utf-8") as f:
        json.dump(train_data, f, ensure_ascii=False, indent=2)
    with open(val_path, "w", encoding="utf-8") as f:
        json.dump(val_data, f, ensure_ascii=False, indent=2)

    print(f"\n{'='*50}")
    print(f"Done!")
    print(f"  Videos: {total_videos}")
    print(f"  Train: {len(train_data)}")
    print(f"  Val: {len(val_data)}")
    print(f"  Saved: {train_path}")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()
