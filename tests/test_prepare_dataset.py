import json

import cv2
import numpy as np
import pytest

from training.prepare_dataset import choose_splits, clip_of, prepare, split_boxes

NAMES = ["ball", "player", "left court", "right court", "paddle"]


@pytest.fixture
def source(tmp_path):
    """Three clips spread over train and test, saved under the names the downloader gives them."""
    root = tmp_path / "raw"
    records = [{"type": "dataset"}]
    frames = [("train", "out_0001"), ("test", "out_0002"), ("train", "out_0003")]
    frames += [("train", "out_0004"), ("train", "out2_0001"), ("test", "out2_0002")]
    for i, (split, name) in enumerate([*frames, ("val", "daytwo12")], start=1):
        records.append({"file": f"{name}.jpg", "split": split})
        for kind in ("images", "labels"):
            (root / kind / split).mkdir(parents=True, exist_ok=True)
        image = np.full((72, 256, 3), 10 * i, np.uint8)
        stem = f"{i:032x}_{i}"
        cv2.imwrite(str(root / "images" / split / f"{stem}.jpg"), image)
        # A player in the left view, a paddle in the right one, and a ball there in one frame.
        label = "1 0.25 0.5 0.1 0.4\n4 0.75 0.5 0.02 0.1\n"
        if name == "out_0003":
            label += "0 0.6 0.5 0.01 0.03\n"
        (root / "labels" / split / f"{stem}.txt").write_text(label)
    (root / "data.yaml").write_text(f"names: {NAMES}\n")
    ndjson = tmp_path / "export.ndjson"
    ndjson.write_text("\n".join(map(json.dumps, records)))
    return root / "data.yaml", ndjson


def test_splits_views_and_keeps_clips_apart(source, tmp_path):
    out = tmp_path / "ready"
    summary = prepare(*source, out)
    where = {}
    for image in out.glob("images/*/*.jpg"):
        clip = clip_of(image.stem[:-2])
        assert where.setdefault(clip, image.parent.name) == image.parent.name
        assert cv2.imread(str(image)).shape[:2] == (72, 128)
    assert where == {"out": "train", "out2": "test", "daytwo": "val"}
    # Training keeps the view with a ball and every third view without. Test keeps everything.
    assert {p.stem for p in out.glob("images/train/*")} == {
        *("out_0001-L", "out_0004-L"),
        *("out_0001-R", "out_0003-R"),
    }
    assert summary["splits"]["test"] == {"images": 4, "player": 2, "paddle": 2}

    left = (out / "labels/train/out_0001-L.txt").read_text().split()
    right = (out / "labels/train/out_0001-R.txt").read_text().split()
    assert left[0] == "1" and float(left[1]) == pytest.approx(0.5)
    assert float(left[3]) == pytest.approx(0.2)
    assert right[0] == "2"


def test_will_not_wipe_an_unrelated_folder(source, tmp_path):
    out = tmp_path / "precious"
    out.mkdir()
    (out / "notes.txt").write_text("keep")
    with pytest.raises(SystemExit, match="something else"):
        prepare(*source, out)
    assert (out / "notes.txt").exists()


def test_a_box_on_the_seam_goes_to_the_side_that_sees_it():
    box = [(1, 0.49, 0.5, 0.1, 0.4)]
    assert len(split_boxes(box, 0, 0.5)) == 1
    assert len(split_boxes(box, 0.5, 1)) == 1
    assert split_boxes([(1, 0.46, 0.5, 0.1, 0.4)], 0.5, 1) == []


def test_needs_enough_clips():
    with pytest.raises(SystemExit, match="at least 3 clips"):
        choose_splits({"out": 5, "out2": 4}, None, None)


def test_clip_names():
    stems = ("out_0147", "out2_0133", "daytwo1031")
    assert [clip_of(s) for s in stems] == ["out", "out2", "daytwo"]
