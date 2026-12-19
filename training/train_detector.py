"""Train the player, paddle and ball detector, then score it on the held-out clip.

python training/train_detector.py
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer


class Trainer(DetectionTrainer):
    def get_dataloader(self, *args, **kwargs):
        # Locking memory for the GPU can fail partway through a run on Windows, with "resource
        # already mapped". It saves little time, and Ultralytics has no setting for it.
        loader = super().get_dataloader(*args, **kwargs)
        loader.pin_memory = False
        return loader


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default="datasets/pickleball/data.yaml")
    parser.add_argument("--model", default="yolo26s.pt", help="starting weights")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--image-size", type=int, default=1280, help="the ball needs the detail")
    parser.add_argument("--batch", type=int, default=6, help="6 needs about 9 GB of GPU memory")
    parser.add_argument("--workers", type=int, default=4, help="validation uses twice this")
    parser.add_argument("--resume", metavar="LAST.PT", help="carry on an interrupted run")
    parser.add_argument("--out", default="weights/pickleball.pt")
    args = parser.parse_args()

    model = YOLO(args.resume or args.model)
    if args.resume:
        model.train(resume=True, trainer=Trainer)
    else:
        model.train(
            trainer=Trainer,
            data=args.data,
            epochs=args.epochs,
            patience=15,
            imgsz=args.image_size,
            batch=args.batch,
            workers=args.workers,
            # The footage is one court from two fixed cameras, so vary colour and scale hard.
            hsv_h=0.03,
            hsv_s=0.7,
            hsv_v=0.5,
            scale=0.6,
            project=str(Path("runs").resolve()),
            name="detector",
        )
    best = Path(model.trainer.best)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(best, args.out)

    scores = YOLO(args.out).val(data=args.data, split="test", imgsz=args.image_size)
    print("\nHeld-out clip:")
    for i, c in enumerate(scores.box.ap_class_index):
        precision, recall, ap50, _ = scores.box.class_result(i)
        name = scores.names[c]
        print(f"  {name:<7} precision {precision:.2f}  recall {recall:.2f}  AP50 {ap50:.2f}")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
