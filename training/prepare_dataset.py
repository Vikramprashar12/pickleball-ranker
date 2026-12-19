"""Download the pickleball dataset and reshape it for training.

    python training/prepare_dataset.py                      # needs ULTRALYTICS_API_KEY
    python training/prepare_dataset.py --ndjson export.ndjson

The source is https://platform.ultralytics.com/ironanchor/datasets/pickleball-trainingv5. Two
things about it need fixing first:

1. Each image is two 1280x720 camera views side by side. Our phone gives one view, so every image
   is cut into its two halves. That also keeps the ball twice as large at the same input size.
2. Its train, val and test images come from the same few clips, so near-identical frames sit on
   both sides and test scores look better than they should. This splits by clip instead: one whole
   clip is kept for val and another for test.

Neighbouring frames are nearly identical and most show no ball, so training keeps every view with a
ball and only some of the rest. Val and test keep everything.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2

SOURCE = "ul://ironanchor/datasets/pickleball-trainingv5"
# "left court" and "right court" exist in the source but have no labels.
CLASSES = ["ball", "player", "paddle"]
KEEP_EVERY = 3  # of the training views without a ball
MIN_VISIBLE = 0.35  # drop a box if the cut leaves less than this much of it
IMAGES = {".jpg", ".jpeg", ".png", ".webp"}


def download(ndjson: Path, folder: Path) -> Path:
    """Fetch the images an export lists, in YOLO layout. Returns the dataset's yaml file."""
    from ultralytics.data.converter import convert_ndjson_to_yolo

    return Path(asyncio.run(convert_ndjson_to_yolo(ndjson, output_path=folder)))


def original_names(ndjson: Path) -> dict[int, str]:
    """The name each image had, by its line in the export. Downloading replaces it with
    <hash>_<line>, which loses the clip it came from."""
    with ndjson.open(encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    return {i: Path(r["file"]).stem for i, r in enumerate(records) if i}


def clip_of(stem: str) -> str:
    """Frames are named by clip then number: out3_0159 or daytwo1031."""
    return re.sub(r"_?\d+$", "", stem)


def split_boxes(boxes, left: float, right: float):
    """Boxes (class, cx, cy, w, h) that fall in a vertical slice, in the slice's own units."""
    out = []
    for c, cx, cy, w, h in boxes:
        x1, x2 = max(cx - w / 2, left), min(cx + w / 2, right)
        if x2 <= x1 or (x2 - x1) < MIN_VISIBLE * w:
            continue
        width = right - left
        out.append((c, ((x1 + x2) / 2 - left) / width, cy, (x2 - x1) / width, h))
    return out


def choose_splits(clips: Counter, val: str | None, test: str | None) -> dict[str, str]:
    """Hold out the two smallest clips unless told which, so most images stay in training."""
    if len(clips) < 3:
        raise SystemExit(f"Need at least 3 clips to split by clip, found {dict(clips)}")
    for name in (val, test):
        if name and name not in clips:
            raise SystemExit(f"No clip called {name}. Clips: {', '.join(sorted(clips))}")
    spare = [c for c, _ in sorted(clips.items(), key=lambda kv: kv[1]) if c not in (val, test)]
    val = val or spare.pop(0)
    test = test or spare.pop(0)
    return {c: "val" if c == val else "test" if c == test else "train" for c in clips}


def prepare(
    yaml: Path, ndjson: Path, out: Path, val: str | None = None, test: str | None = None
) -> dict:
    from ultralytics.utils import YAML

    names = YAML.load(yaml)["names"]
    names = dict(enumerate(names)) if isinstance(names, list) else names
    remap = {int(i): CLASSES.index(n) for i, n in names.items() if n in CLASSES}
    if len(remap) != len(CLASSES):
        raise SystemExit(f"Expected classes {CLASSES}, found {names}")

    images = [p for p in (yaml.parent / "images").rglob("*") if p.suffix.lower() in IMAGES]
    if not images:
        raise SystemExit(f"No images under {yaml.parent / 'images'}")
    originals = original_names(ndjson)
    name_of = {p: originals[int(p.stem.rsplit("_", 1)[-1])] for p in images}
    images.sort(key=name_of.get)  # in filming order, so thinning skips neighbours
    clips = Counter(map(clip_of, name_of.values()))
    split_for = choose_splits(clips, val, test)

    if out.exists():
        if any(out.iterdir()) and not (out / "data.yaml").exists():
            raise SystemExit(f"{out} holds something else. Pick another --out folder")
        shutil.rmtree(out)
    stats = defaultdict(Counter)
    without_ball = Counter()
    for path in images:
        split = split_for[clip_of(name_of[path])]
        label = yaml.parent / "labels" / path.relative_to(yaml.parent / "images")
        label = label.with_suffix(".txt")
        boxes = []
        for line in label.read_text().splitlines() if label.exists() else []:
            c, *numbers = line.split()
            if int(c) in remap:
                boxes.append((remap[int(c)], *map(float, numbers[:4])))
        image = cv2.imread(str(path))
        if image is None:
            stats[split]["unreadable"] += 1
            continue
        height, width = image.shape[:2]
        # Single views, if any turn up, stay whole.
        halves = 2 if width / height > 3 else 1
        for n in range(halves):
            part = image[:, n * width // halves : (n + 1) * width // halves]
            kept = split_boxes(boxes, n / halves, (n + 1) / halves)
            if split == "train" and not any(CLASSES[b[0]] == "ball" for b in kept):
                without_ball[n] += 1
                if without_ball[n] % KEEP_EVERY != 1:
                    continue
            stem = f"{name_of[path]}-{'LR'[n]}"
            for kind in ("images", "labels"):
                (out / kind / split).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out / "images" / split / f"{stem}.jpg"), part)
            (out / "labels" / split / f"{stem}.txt").write_text(
                "".join(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for c, x, y, w, h in kept)
            )
            stats[split]["images"] += 1
            stats[split].update(CLASSES[b[0]] for b in kept)
    YAML.save(
        out / "data.yaml",
        {
            "path": str(out.resolve()),
            **{s: f"images/{s}" for s in ("train", "val", "test")},
            "names": dict(enumerate(CLASSES)),
        },
    )
    return {
        "clips": {c: {"split": split_for[c], "source_images": n} for c, n in clips.items()},
        "splits": {s: dict(c) for s, c in stats.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ndjson", help="use a downloaded export instead of the API key")
    parser.add_argument("--raw", default="datasets/raw")
    parser.add_argument("--out", default="datasets/pickleball")
    parser.add_argument("--val-clip")
    parser.add_argument("--test-clip")
    args = parser.parse_args()
    if args.ndjson:
        ndjson = Path(args.ndjson)
    else:
        from ultralytics.utils.checks import check_file

        ndjson = Path(check_file(SOURCE))
    yaml = download(ndjson, Path(args.raw))
    summary = prepare(yaml, ndjson, Path(args.out), args.val_clip, args.test_clip)
    print(json.dumps(summary, indent=2))
    print(f"Ready: {args.out}/data.yaml")


if __name__ == "__main__":
    main()
