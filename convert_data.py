"""
Convert RoboInter-Data (LeRobot v2.1 format) to ShareGPT format for LLaMA-Factory.

Usage:
    python convert_data.py \
        --data_dir /root/autodl-tmp/RoboInter-Data/Annotation_with_action_lerobotv21/lerobot_droid_anno \
        --output_dir /root/projects/robo-vlm-sft/data \
        --max_episodes 20000 \
        --frames_per_episode 3
"""

import os
import json
import random
import argparse
import cv2
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm


def parse_args():
    parser = argparse.ArgumentParser(description="Convert RoboInter-Data to ShareGPT format")
    parser.add_argument(
        "--data_dir",
        type=str,
        default="/root/autodl-tmp/RoboInter-Data/Annotation_with_action_lerobotv21/lerobot_droid_anno",
        help="Path to the lerobot dataset directory",
    )
    parser.add_argument("--output_dir", type=str, default="/root/projects/robo-vlm-sft/data")
    parser.add_argument("--max_episodes", type=int, default=20000, help="Max episodes to process")
    parser.add_argument("--frames_per_episode", type=int, default=3, help="Frames to sample per episode")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--img_width", type=int, default=320, help="Image width for bbox normalization")
    parser.add_argument("--img_height", type=int, default=180, help="Image height for bbox normalization")
    return parser.parse_args()


def find_parquet_files(data_dir: str) -> list[Path]:
    """Find all episode parquet files in data/chunk-*/ directories."""
    parquet_files = []
    data_path = Path(data_dir) / "data"
    if not data_path.exists():
        raise FileNotFoundError(f"Data directory not found: {data_path}")
    for chunk_dir in sorted(data_path.glob("chunk-*")):
        for pq in sorted(chunk_dir.glob("episode_*.parquet")):
            parquet_files.append(pq)
    return parquet_files


def get_video_path(data_dir: str, parquet_path: Path) -> Path:
    """Map parquet path to the corresponding primary camera video path."""
    chunk_name = parquet_path.parent.name
    episode_name = parquet_path.stem
    return Path(data_dir) / "videos" / chunk_name / "observation.images.primary" / f"{episode_name}.mp4"


def extract_frame(video_path: Path, frame_idx: int):
    """Extract a single frame from an MP4 video."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame = cap.read()
    cap.release()
    return frame if ret else None


def normalize_bbox(bbox, img_w: int, img_h: int) -> str:
    """
    Convert pixel bbox [[x1,y1],[x2,y2]] to Qwen2.5-VL normalized format.
    Coordinates are mapped to 0-1000 range.
    """
    x1 = round(bbox[0][0] / img_w * 1000)
    y1 = round(bbox[0][1] / img_h * 1000)
    x2 = round(bbox[1][0] / img_w * 1000)
    y2 = round(bbox[1][1] / img_h * 1000)
    x1, x2 = min(x1, x2), max(x1, x2)
    y1, y2 = min(y1, y2), max(y1, y2)
    x1 = max(0, min(999, x1))
    y1 = max(0, min(999, y1))
    x2 = max(0, min(999, x2))
    y2 = max(0, min(999, y2))
    return f"({x1},{y1}),({x2},{y2})"


def parse_bbox(raw):
    """Parse bbox from various formats to [[x1,y1],[x2,y2]]."""
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return None
    if isinstance(raw, str):
        if not raw.strip():
            return None
        parsed = json.loads(raw)
    elif isinstance(raw, (list, np.ndarray)):
        parsed = raw
    else:
        return None
    if isinstance(parsed, (list, np.ndarray)) and len(parsed) == 2:
        if all(isinstance(p, (list, np.ndarray)) and len(p) == 2 for p in parsed):
            return [[int(parsed[0][0]), int(parsed[0][1])],
                    [int(parsed[1][0]), int(parsed[1][1])]]
    return None


def get_field(row, name: str):
    """Get a field value from a row, handling different naming conventions."""
    for col in row.index:
        if col == name or col.replace(".", "_") == name.replace(".", "_"):
            val = row[col]
            if isinstance(val, float) and np.isnan(val):
                return None
            return val
    return None


def discover_columns(df: pd.DataFrame):
    """Discover relevant column names from the parquet."""
    cols = df.columns.tolist()
    mapping = {}

    for target in [
        "annotation.primitive_skill", "annotation_primitive_skill",
        "annotation.substask", "annotation_substask",
        "annotation.object_box", "annotation_object_box",
        "annotation.instruction_add", "annotation_instruction_add",
        "annotation.gripper_box", "annotation_gripper_box",
        "annotation.trace", "annotation_trace",
        "Q_annotation.primitive_skill", "Q_annotation_primitive_skill",
        "Q_annotation.object_box", "Q_annotation_object_box",
        "action", "frame_index",
    ]:
        for col in cols:
            if col == target or col.replace(".", "_") == target.replace(".", "_"):
                mapping[target.split(".")[-1] if "." in target else target] = col
                break

    print(f"Discovered columns: {mapping}")
    return mapping


def is_quality_primary(row, col_map: dict) -> bool:
    """Check if the frame has Primary quality annotations for our target fields."""
    for skill_key in ["Q_annotation.primitive_skill", "Q_annotation_primitive_skill"]:
        if skill_key in row.index:
            val = row[skill_key]
            if val is not None and not (isinstance(val, float) and np.isnan(val)):
                if val != "Primary":
                    return False
    for box_key in ["Q_annotation.object_box", "Q_annotation_object_box"]:
        if box_key in row.index:
            val = row[box_key]
            if val is not None and not (isinstance(val, float) and np.isnan(val)):
                if val != "Primary":
                    return False
    return True


def is_idle_frame(row, col_map: dict) -> bool:
    """Detect idle frames by checking if action deltas are near zero."""
    if "action" in row.index:
        action = row["action"]
        if isinstance(action, str):
            try:
                action = json.loads(action)
            except json.JSONDecodeError:
                return False
        if isinstance(action, (list, np.ndarray)) and len(action) >= 3:
            trans = [float(a) for a in action[:3]]
            if all(abs(a) < 1e-4 for a in trans):
                return True
    return False


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)

    os.makedirs(os.path.join(args.output_dir, "images"), exist_ok=True)

    # Discover parquet files
    parquet_files = find_parquet_files(args.data_dir)
    print(f"Found {len(parquet_files)} episode parquet files")

    # Shuffle and limit
    random.shuffle(parquet_files)
    parquet_files = parquet_files[: args.max_episodes]

    training_data = []
    skipped_no_video = 0
    skipped_no_annotation = 0
    skipped_quality = 0
    total_frames_extracted = 0

    for pq_path in tqdm(parquet_files, desc="Processing episodes"):
        # Check video exists
        video_path = get_video_path(args.data_dir, pq_path)
        if not video_path.exists():
            skipped_no_video += 1
            continue

        # Read parquet
        try:
            df = pd.read_parquet(pq_path)
        except Exception as e:
            print(f"\nError reading {pq_path}: {e}")
            continue

        if len(df) == 0:
            continue

        # Discover columns (only once, assume same schema)
        col_map = discover_columns(df) if not training_data else {}

        # Determine frame index column
        frame_col = None
        for candidate in ["frame_index", "frame_index"]:
            if candidate in df.columns:
                frame_col = candidate
                break

        # Find non-idle frames
        non_idle_indices = []
        for idx in range(len(df)):
            row = df.iloc[idx]
            if not is_idle_frame(row, col_map):
                non_idle_indices.append(idx)

        if len(non_idle_indices) < 5:
            continue

        # Check if any frame has Primary quality
        has_primary = False
        for idx in non_idle_indices[:5]:
            row = df.iloc[idx]
            skill = get_field(row, "annotation.primitive_skill")
            if skill is not None:
                if is_quality_primary(row, col_map):
                    has_primary = True
                break

        if not has_primary:
            skipped_quality += 1
            # Still process but note quality

        # Sample frames
        n_sample = min(args.frames_per_episode, len(non_idle_indices))
        sample_indices = sorted(random.sample(non_idle_indices, n_sample))

        for idx in sample_indices:
            row = df.iloc[idx]

            # Get frame index for video extraction
            if frame_col and frame_col in row.index:
                video_frame_idx = int(row[frame_col])
            else:
                video_frame_idx = idx

            # Get annotations
            skill = get_field(row, "annotation.primitive_skill")
            subtask = get_field(row, "annotation.substask")
            object_box_raw = get_field(row, "annotation.object_box")

            if skill is None and object_box_raw is None:
                skipped_no_annotation += 1
                continue

            # Extract frame from video
            frame = extract_frame(video_path, video_frame_idx)
            if frame is None:
                continue

            img_filename = f"{pq_path.stem}_f{video_frame_idx:05d}.jpg"
            img_save_path = os.path.join(args.output_dir, "images", img_filename)
            cv2.imwrite(img_save_path, frame)
            total_frames_extracted += 1

            # --- Task A: Skill Recognition ---
            if skill is not None:
                skill_text = f"技能：{skill}。"
                if subtask:
                    skill_text += f"子任务：{subtask}。"

                training_data.append(
                    {
                        "messages": [
                            {
                                "content": "<image>请识别图像中机器人正在执行的操作技能和当前子任务。",
                                "role": "user",
                            },
                            {"content": skill_text, "role": "assistant"},
                        ],
                        "images": [img_save_path],
                    }
                )

            # --- Task B: Object Localization ---
            object_box = parse_bbox(object_box_raw)
            if object_box is not None:
                try:
                    bbox_str = normalize_bbox(object_box, args.img_width, args.img_height)
                    training_data.append(
                        {
                            "messages": [
                                {
                                    "content": "<image>请标出被操作物体的位置，用边界框表示。",
                                    "role": "user",
                                },
                                {
                                    "content": f"<|object_ref_start|>被操作物体<|object_ref_end|><|box_start|>{bbox_str}<|box_end|>",
                                    "role": "assistant",
                                },
                            ],
                            "images": [img_save_path],
                        }
                    )
                except Exception:
                    pass

    # Shuffle and split train/val
    random.shuffle(training_data)
    val_size = max(1, int(len(training_data) * 0.05))
    val_data = training_data[:val_size]
    train_data = training_data[val_size:]

    # Save training data
    train_path = os.path.join(args.output_dir, "robo_inter_sft.json")
    with open(train_path, "w", encoding="utf-8") as f:
        json.dump(train_data, f, ensure_ascii=False, indent=2)

    # Save validation data
    val_path = os.path.join(args.output_dir, "robo_inter_sft_val.json")
    with open(val_path, "w", encoding="utf-8") as f:
        json.dump(val_data, f, ensure_ascii=False, indent=2)

    # Print stats
    print(f"\n{'='*50}")
    print(f"Conversion complete!")
    print(f"  Total episodes processed: {len(parquet_files)}")
    print(f"  Skipped (no video): {skipped_no_video}")
    print(f"  Skipped (no annotation): {skipped_no_annotation}")
    print(f"  Skipped (quality): {skipped_quality}")
    print(f"  Frames extracted: {total_frames_extracted}")
    print(f"  Train samples: {len(train_data)}")
    print(f"  Val samples: {len(val_data)}")
    print(f"  Train saved: {train_path}")
    print(f"  Val saved: {val_path}")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()
