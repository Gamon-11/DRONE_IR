import argparse
import json
import os
import shutil
from typing import Dict, List

DEFAULT_CATEGORIES = [
    {"id": 0, "name": "Person", "supercategory": "Person"},
    {"id": 1, "name": "Car", "supercategory": "Vehicle"},
    {"id": 2, "name": "Bicycle", "supercategory": "Vehicle"},
    {"id": 3, "name": "OtherVehicle", "supercategory": "Vehicle"},
]


def load_json(path: str) -> Dict:
    with open(path, "r") as f:
        return json.load(f)


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def copy_images(images: List[Dict], src_dir: str, dst_dir: str) -> None:
    ensure_dir(dst_dir)
    for img in images:
        # HIT-UAV uses `filename` in images
        filename = img.get("file_name") or img.get("filename")
        if not filename:
            continue
        # `file_name` may include split prefix (e.g., train/xxx.jpg)
        src = os.path.join(src_dir, os.path.basename(filename))
        dst = os.path.join(dst_dir, os.path.basename(filename))
        if not os.path.exists(src):
            raise FileNotFoundError(f"Missing image: {src}")
        if not os.path.exists(dst):
            shutil.copy2(src, dst)


def convert_split(split: str, src_root: str, out_root: str, ignore_dontcare: bool, drop_empty: bool) -> None:
    ann_path = os.path.join(src_root, "normal_json", "annotations", f"{split}.json")
    data = load_json(ann_path)

    # HIT-UAV stores annotations under `annotation` (singular)
    annotations = data.get("annotations") or data.get("annotation") or []

    # Build image list and update file_name to include split subfolder
    images = data.get("images", [])
    for img in images:
        filename = img.get("file_name") or img.get("filename")
        if filename:
            img["file_name"] = f"{split}/{filename}"
        # Standardize key name
        if "filename" in img:
            img.pop("filename", None)

    # Filter annotations (remove DontCare id=4)
    if ignore_dontcare:
        annotations = [a for a in annotations if a.get("category_id") != 4]

    # Optionally drop images with no annotations
    if drop_empty:
        img_ids_with_ann = {a.get("image_id") for a in annotations}
        images = [img for img in images if img.get("id") in img_ids_with_ann]

    # Remap categories (drop DontCare)
    categories = DEFAULT_CATEGORIES
    if not ignore_dontcare:
        categories = DEFAULT_CATEGORIES + [
            {"id": 4, "name": "DontCare", "supercategory": "DontCare"}
        ]

    out = {
        "info": data.get("info", {}),
        "licenses": data.get("licenses", []),
        "images": images,
        "annotations": annotations,
        "categories": categories,
    }

    out_ann_dir = os.path.join(out_root, "annotations")
    ensure_dir(out_ann_dir)
    out_path = os.path.join(out_ann_dir, f"{split}.json")
    with open(out_path, "w") as f:
        json.dump(out, f)

    # Copy images into processed/images/{split}
    src_img_dir = os.path.join(src_root, "normal_json", split)
    dst_img_dir = os.path.join(out_root, "images", split)
    copy_images(data.get("images", []), src_img_dir, dst_img_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert HIT-UAV normal_json to COCO standard.")
    parser.add_argument(
        "--src-root",
        default=None,
        help="Path to HIT-UAV dataset root",
    )
    parser.add_argument(
        "--out-root",
        default=None,
        help="Output path for COCO dataset",
    )
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    parser.add_argument("--keep-dontcare", action="store_true", help="Keep DontCare class")
    # If you want to KEEP DontCare, run the script with: --keep-dontcare
    parser.add_argument("--drop-empty", action="store_true", help="Drop images with no annotations")
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.abspath(os.path.join(script_dir, "..", ".."))
    if args.src_root is None:
        args.src_root = os.path.join(
            repo_root, "01_MODEL_TRAINING", "data", "raw", "HIT-UAV-Infrared-Thermal-Dataset"
        )
    if args.out_root is None:
        args.out_root = os.path.join(
            repo_root, "01_MODEL_TRAINING", "data", "processed", "HIT-UAV-coco"
        )

    for split in args.splits:
        convert_split(
            split=split,
            src_root=args.src_root,
            out_root=args.out_root,
            ignore_dontcare=not args.keep_dontcare,
            drop_empty=args.drop_empty,
        )

    print("Done. COCO dataset written to:", args.out_root)


if __name__ == "__main__":
    main()
