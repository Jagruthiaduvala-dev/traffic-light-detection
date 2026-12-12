"""Run with:  python tests/test_filter.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
from tracking_filter import near, persist  # noqa: E402


def test_small_fast_box_is_matched():
    # IoU of these is 0 but they are clearly the same lamp moving ~10 px
    assert near((100, 100, 112, 124), (112, 100, 124, 124))


def test_far_box_is_not_matched():
    assert not near((100, 100, 112, 124), (400, 300, 412, 324))


def test_persist_requires_same_class():
    prev = [("green", 0.9, (100, 100, 112, 124))]
    assert persist([("green", 0.8, (104, 100, 116, 124))], prev)
    assert not persist([("red", 0.8, (104, 100, 116, 124))], prev)


def test_first_frame_has_no_detections():
    assert persist([("green", 0.9, (1, 1, 10, 20))], []) == []


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
