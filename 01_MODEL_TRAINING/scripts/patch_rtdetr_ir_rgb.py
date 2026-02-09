import argparse
from pathlib import Path

DEFAULT_FILE = (
    "01_MODEL_TRAINING/third_party/RT-DETR/"
    "rtdetrv2_pytorch/src/data/dataset/coco_dataset.py"
)

PATCH_LINE = '        if image.mode != "RGB":\n            image = image.convert("RGB")\n'


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Patch RT-DETR CocoDetection to convert IR (1 channel) to RGB."
    )
    parser.add_argument(
        "--file",
        default=DEFAULT_FILE,
        help="Path to coco_dataset.py inside RT-DETR repo",
    )
    args = parser.parse_args()

    path = Path(args.file)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    text = path.read_text()
    if "image.convert(\"RGB\")" in text:
        print("Patch already applied.")
        return

    needle = "image, target = super(FasterCocoDetection, self).__getitem__(idx)\n"
    if needle not in text:
        raise RuntimeError("Expected line not found in file. Aborting.")

    text = text.replace(needle, needle + PATCH_LINE)
    path.write_text(text)
    print("Patch applied successfully.")


if __name__ == "__main__":
    main()
