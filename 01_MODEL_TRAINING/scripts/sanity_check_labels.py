import argparse
import json
import os
import random
from typing import Dict, List

import cv2

CATEGORIES = {
    0: "Person",
    1: "Car",
    2: "Bicycle",
    3: "OtherVehicle",
    4: "DontCare",
}


def load_json(path: str) -> Dict:
    with open(path, "r") as f:
        return json.load(f)


def index_annotations(annotations: List[Dict]) -> Dict[int, List[Dict]]:
    by_img = {}
    for ann in annotations:
        img_id = ann.get("image_id")
        if img_id is None:
            continue
        by_img.setdefault(img_id, []).append(ann)
    return by_img


def draw_boxes(img, anns: List[Dict]) -> None:
    for ann in anns:
        x, y, w, h = ann["bbox"]
        x1, y1, x2, y2 = int(x), int(y), int(x + w), int(y + h)
        cat_id = ann.get("category_id", -1)
        label = CATEGORIES.get(cat_id, str(cat_id))
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(img, label, (x1, max(10, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Sanity check COCO labels by visualizing boxes.")
    parser.add_argument(
        "--ann",
        default=None,
        help="Path to COCO annotations json (train/val/test)",
    )
    parser.add_argument(
        "--images-dir",
        default=None,
        help="Path to images root (contains train/val/test subfolders)",
    )
    parser.add_argument("--num", type=int, default=10, help="Number of images to visualize")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--out-dir",
        default=None,
        help="If set, save visualizations to this folder instead of displaying",
    )
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.abspath(os.path.join(script_dir, "..", ".."))

    if args.ann is None:
        args.ann = os.path.join(
            repo_root, "01_MODEL_TRAINING", "data", "processed", "HIT-UAV-coco", "annotations", "train.json"
        )
    if args.images_dir is None:
        args.images_dir = os.path.join(
            repo_root, "01_MODEL_TRAINING", "data", "processed", "HIT-UAV-coco", "images"
        )

    data = load_json(args.ann)
    images = data.get("images", [])
    annotations = data.get("annotations", [])
    by_img = index_annotations(annotations)

    random.seed(args.seed)
    sample = random.sample(images, min(args.num, len(images)))

    if args.out_dir:
        os.makedirs(args.out_dir, exist_ok=True)

    for img_info in sample:
        file_name = img_info.get("file_name")
        if not file_name:
            continue
        img_path = os.path.join(args.images_dir, file_name)
        img = cv2.imread(img_path)
        if img is None:
            print(f"Missing image: {img_path}")
            continue

        anns = by_img.get(img_info.get("id"), [])
        draw_boxes(img, anns)
        if args.out_dir:
            out_path = os.path.join(args.out_dir, os.path.basename(file_name))
            cv2.imwrite(out_path, img)
        else:
            cv2.imshow("sanity_check", img)
            key = cv2.waitKey(0)
            if key == 27:  # ESC to exit early
                break
    if not args.out_dir:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
