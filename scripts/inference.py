"""
Inference and evaluation script for the fine-tuned RoboInter VLM.

Usage:
    # Single image inference
    python inference.py --image_path /path/to/image.jpg

    # Batch evaluation on converted val data
    python inference.py --eval --val_json /root/robo-vlm-sft/data/robo_inter_sft_val.json

    # Specify custom model/adapter paths
    python inference.py --image_path test.jpg \
        --model_path /root/autodl-tmp/models/Qwen/Qwen2.5-VL-7B-Instruct \
        --adapter_path /root/autodl-tmp/robo-vlm-output
"""

import json
import re
import argparse
import os
from pathlib import Path

import torch
from PIL import Image
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from peft import PeftModel


def load_model(model_path: str, adapter_path: str = None):
    """Load base model and optionally merge LoRA adapter."""
    print(f"Loading model from {model_path}...")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )

    if adapter_path and os.path.isdir(adapter_path):
        print(f"Loading LoRA adapter from {adapter_path}...")
        model = PeftModel.from_pretrained(model, adapter_path)
        model = model.merge_and_unload()

    model.eval()
    processor = AutoProcessor.from_pretrained(model_path)
    return model, processor


def inference_single(model, processor, image_path: str, prompt: str) -> str:
    """Run inference on a single image with a text prompt."""
    from qwen_vl_utils import process_vision_info

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": f"file://{image_path}"},
                {"type": "text", "text": prompt},
            ],
        }
    ]

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    ).to(model.device)

    with torch.no_grad():
        output_ids = model.generate(**inputs, max_new_tokens=256)

    output_ids = output_ids[:, inputs.input_ids.shape[1] :]
    response = processor.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
    return response


def parse_bbox_from_response(text: str):
    """Extract bbox coordinates from model response."""
    match = re.search(r"\((\d+),(\d+)\),\((\d+),(\d+)\)", text)
    if match:
        return [int(match.group(i)) for i in range(1, 5)]
    return None


def parse_skill_from_response(text: str):
    """Extract skill label from model response."""
    match = re.search(r"技能[：:](\S+)", text)
    if match:
        return match.group(1).rstrip("。")
    return text.strip()


def evaluate(model, processor, val_json: str, img_dir: str, max_samples: int = 200):
    """Evaluate on validation data."""
    with open(val_json, "r", encoding="utf-8") as f:
        val_data = json.load(f)

    val_data = val_data[:max_samples]

    skill_correct = 0
    skill_total = 0
    bbox_iou_sum = 0
    bbox_total = 0

    print(f"\nEvaluating on {len(val_data)} samples...")

    for i, sample in enumerate(val_data):
        messages = sample["messages"]
        image_path = sample["images"][0]

        # Fix path: might be absolute from conversion machine
        if not os.path.exists(image_path):
            image_path = os.path.join(img_dir, os.path.basename(image_path))

        if not os.path.exists(image_path):
            continue

        user_msg = messages[0]["content"]
        gt_response = messages[1]["content"]

        pred_response = inference_single(model, processor, image_path, user_msg.replace("<image>", ""))

        # Evaluate based on task type
        if "技能" in gt_response:
            gt_skill = parse_skill_from_response(gt_response)
            pred_skill = parse_skill_from_response(pred_response)
            skill_total += 1
            if gt_skill == pred_skill:
                skill_correct += 1

        if "<|box_start|>" in gt_response:
            gt_bbox = parse_bbox_from_response(gt_response)
            pred_bbox = parse_bbox_from_response(pred_response)
            if gt_bbox and pred_bbox:
                iou = compute_iou(gt_bbox, pred_bbox)
                bbox_iou_sum += iou
                bbox_total += 1

        if (i + 1) % 20 == 0:
            print(f"  [{i+1}/{len(val_data)}] "
                  f"Skill acc: {skill_correct}/{skill_total}, "
                  f"Bbox mean IoU: {bbox_iou_sum/max(1,bbox_total):.3f}")

    print(f"\n{'='*50}")
    print(f"Evaluation Results:")
    if skill_total > 0:
        print(f"  Skill Accuracy: {skill_correct}/{skill_total} = {skill_correct/skill_total:.3f}")
    if bbox_total > 0:
        print(f"  Bbox Mean IoU: {bbox_iou_sum/bbox_total:.3f}")
    print(f"{'='*50}")


def compute_iou(box1, box2):
    """Compute IoU between two bboxes in [x1, y1, x2, y2] format."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - inter

    return inter / max(union, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default="/root/autodl-tmp/models/Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--adapter_path", default="/root/autodl-tmp/robo-vlm-output")
    parser.add_argument("--image_path", type=str, help="Single image to test")
    parser.add_argument("--eval", action="store_true", help="Run evaluation on val set")
    parser.add_argument("--val_json", default="/root/robo-vlm-sft/data/robo_inter_sft_val.json")
    parser.add_argument("--img_dir", default="/root/robo-vlm-sft/data/images")
    parser.add_argument("--max_samples", type=int, default=200)
    args = parser.parse_args()

    model, processor = load_model(args.model_path, args.adapter_path)

    if args.eval:
        evaluate(model, processor, args.val_json, args.img_dir, args.max_samples)
    elif args.image_path:
        print("\n--- Task A: Skill Recognition ---")
        response = inference_single(
            model, processor, args.image_path,
            "请识别图像中机器人正在执行的操作技能和当前子任务。"
        )
        print(f"Response: {response}")

        print("\n--- Task B: Object Localization ---")
        response = inference_single(
            model, processor, args.image_path,
            "请标出被操作物体的位置，用边界框表示。"
        )
        print(f"Response: {response}")
    else:
        print("Please specify --image_path for single inference or --eval for batch evaluation.")


if __name__ == "__main__":
    main()
