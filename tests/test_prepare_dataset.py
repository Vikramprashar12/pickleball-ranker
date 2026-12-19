import cv2
import numpy as np
import pytest

from training.prepare_dataset import choose_splits, clip_of, prepare, split_boxes

NAMES = ["ball", "player", "left court", "right court", "paddle"]


@pytest.fixture
def source(tmp_path):
    """Three clips whose frames are spread over train and test, like the real dataset."""
    root = tmp_path / "raw"
    for i, (split, stem) in enumerate(
        [("train", "out_0001"), ("test", "out_0002"), ("train", "out_0003"), ("train", "out_0004")]
        + [("train", "out2_0001"), ("test", "out2_0002"), ("val", "out3_0001")]
    ):
        for kind in ("images", "labels"):
            (root / kind / split).mkdir(parents=True, exist_ok=True)
        image = np.full((72, 256, 3), 10 * i, np.uint8)
        cv2.imwrite(str(root / "images" / split / f"{stem}.jpg"), image)
        # A player in the left view and a paddle in the right one.
        (root / "labels" / split / f"{stem}.txt").write_text(
            "1 0.25 0.5 0.1 0.4\n4 0.75 0.5 0.02 0.1\n"
        )
    (root / "data.yaml").write_text(f"names: {NAMES}\n")
    return root / "data.yaml"


def test_splits_views_and_keeps_clips_apart(source, tmp_path):
    out = tmp_path / "ready"
    summary = prepare(source, out)
    where = {}
    for image in out.glob("images/*/*.jpg"):
        clip = clip_of(image.stem.split("-")[1])
        assert where.setdefault(clip, image.parent.name) == image.parent.name
        assert cv2.imread(str(image)).shape[:2] == (72, 128)
    assert where == {"out": "train", "out2": "test", "out3": "val"}
    assert summary["splits"]["train"] == {"images": 8, "player": 4, "paddle": 4}

    left = (out / "labels/train/train-out_0001-0.txt").read_text().split()
    right = (out / "labels/train/train-out_0001-1.txt").read_text().split()
    assert left[0] == "1" and float(left[1]) == pytest.approx(0.5)
    assert float(left[3]) == pytest.approx(0.2)
    assert right[0] == "2"


def test_will_not_wipe_an_unrelated_folder(source, tmp_path):
    out = tmp_path / "precious"
    out.mkdir()
    (out / "notes.txt").write_text("keep")
    with pytest.raises(SystemExit, match="something else"):
        prepare(source, out)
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
    assert [clip_of(s) for s in ("out_0147", "out2_0133", "out3_0011_jpg.rf.a1")] == [
        "out",
        "out2",
        "out3",
    ]
