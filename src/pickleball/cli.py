"""Command line: serve the web app, or analyse a video file directly."""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

DEFAULT_WEIGHTS = "weights/pickleball.pt"
STOCK_WEIGHTS = "yolo26s.pt"


def pick_weights(choice: str | None) -> tuple[str, str | None]:
    """Weights for the ball and paddles, and a separate set for people if they need one."""
    if choice or Path(DEFAULT_WEIGHTS).exists():
        weights = choice or DEFAULT_WEIGHTS
        return weights, None if weights == STOCK_WEIGHTS else STOCK_WEIGHTS
    logging.warning(
        "No trained model at %s. Using a stock model, which finds people well but often misses "
        "the ball. See the README to train one.",
        DEFAULT_WEIGHTS,
    )
    return STOCK_WEIGHTS, None


def serve(args) -> None:
    import uvicorn

    from .server import create_app
    from .store import Store
    from .worker import Worker

    store = Store(Path(args.data))
    worker = Worker(store, *pick_weights(args.weights), device=args.device)
    uvicorn.run(
        create_app(store, worker),
        host=args.host,
        port=args.port,
        ssl_certfile=args.cert,
        ssl_keyfile=args.key,
    )


def analyse(args) -> None:
    from .analysis import build_report
    from .court import Court
    from .vision import Detector, watch

    court = Court.from_corners(args.corners)
    detector = Detector(*pick_weights(args.weights), device=args.device)
    dets, looks, _ = watch(
        [Path(args.video)], detector, court, lambda s: print(f"\r{s:.0f} s", end="", flush=True)
    )
    print()
    report = build_report(dets, court, looks, gallery={})
    Path(args.out).write_text(json.dumps(report, indent=1), "utf-8")
    print(f"{len(report['rallies'])} rallies. Report saved to {args.out}")


def corner(text: str) -> tuple[float, float]:
    x, y = text.split(",")
    return float(x), float(y)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(prog="pickleball")
    commands = parser.add_subparsers(required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--weights", help=f"detector weights (default {DEFAULT_WEIGHTS})")
    common.add_argument("--device", help="cpu, or a GPU number such as 0")

    s = commands.add_parser("serve", parents=[common], help="run the web app")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8000)))
    s.add_argument("--data", default="data", help="where recordings and results are kept")
    s.add_argument("--cert", help="TLS certificate. Phones only allow the camera over HTTPS")
    s.add_argument("--key", help="TLS private key")
    s.set_defaults(run=serve)

    a = commands.add_parser("analyse", parents=[common], help="analyse a video file")
    a.add_argument("video")
    a.add_argument(
        "--corners",
        nargs=4,
        type=corner,
        required=True,
        metavar="X,Y",
        help="court corners in pixels: near-left near-right far-right far-left",
    )
    a.add_argument("--out", default="report.json")
    a.set_defaults(run=analyse)

    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
