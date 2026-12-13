"""Exact-ground-truth tests on synthetic photos: python -m pytest -q test_find_objects.py

Each scene draws a known set of shaded, textured discs ("fruit") of two colours on a table, with
touching pairs, a decoy of a third colour and an elongated decoy of a product's colour (a
"banana"), then checks that every instance is found, with the right label, and nothing else.
"""
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

HERE = Path(__file__).resolve().parent


def draw_fruit(img, centre, radius, bgr, rng):
    """A shaded, slightly noisy disc: brighter towards the top-left, like a lit fruit."""
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    d = np.hypot(xx - centre[0], yy - centre[1])
    inside = d <= radius
    shade = 1.0 - 0.35 * np.clip(np.hypot(xx - (centre[0] - radius * 0.3), yy - (centre[1] - radius * 0.3)) / (1.6 * radius), 0, 1)
    noise = rng.normal(1.0, 0.04, size=(h, w))
    for c in range(3):
        img[..., c][inside] = np.clip(bgr[c] * shade[inside] * noise[inside], 0, 255)


def make_scene(path, background, products, decoys, seed=0, size=(900, 1200)):
    rng = np.random.default_rng(seed)
    img = np.empty((*size, 3), np.uint8)
    img[:] = background
    img = np.clip(img.astype(np.float32) * rng.normal(1.0, 0.03, size=(*size, 1)), 0, 255).astype(np.uint8)
    truth = {}
    for name, colour, centres, radius in products:
        for c in centres:
            draw_fruit(img, c, radius, colour, rng)
        truth[name] = [tuple(c) for c in centres]
    for kind, colour, a, b in decoys:
        if kind == "disc":
            draw_fruit(img, a, b, colour, rng)
        else:  # elongated ellipse, e.g. a banana of the same colour as one product
            cv2.ellipse(img, a, b, 30, 0, 360, colour, -1)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    cv2.imwrite(str(path), img)
    return truth


def run(path, out, boxes, extra=()):
    cmd = [sys.executable, str(HERE / "find_objects.py"), "--image", str(path), "--out", str(out)]
    for name, box in boxes.items():
        cmd += ["--exemplar", f"{name}={','.join(str(v) for v in box)}"]
    subprocess.run(cmd + list(extra), check=True, capture_output=True)
    return json.loads((out / f"{path.stem}_detections.json").read_text())["detections"]


def match(dets, truth, radius):
    """Each detection must be centred on a true instance of its label (within half a radius),
    and each true instance may be matched once."""
    used, tp, fp = set(), 0, 0
    for d in dets:
        x, y, w, h = d["box"]
        cx, cy = x + w / 2, y + h / 2
        best = None
        for i, (tx, ty) in enumerate(truth.get(d["label"], [])):
            if (d["label"], i) not in used and np.hypot(cx - tx, cy - ty) < 0.5 * radius:
                best = i
                break
        if best is None:
            fp += 1
        else:
            used.add((d["label"], best))
            tp += 1
    n = sum(len(v) for v in truth.values())
    return tp, fp, n - tp


@pytest.fixture
def tmp(tmp_path):
    return tmp_path


def test_spaced_and_touching_two_products(tmp):
    r = 70
    apples = [(150, 150), (400, 160), (640, 150), (150, 420), (290, 420)]   # last two touch
    oranges = [(900, 160), (1040, 300), (900, 450), (1040, 600), (600, 650)]  # a touching chain
    truth = make_scene(tmp / "scene1.png", (200, 205, 210),
                       [("apple", (40, 40, 200), apples, r), ("orange", (20, 140, 245), oranges, r)],
                       [("disc", (200, 60, 40), (400, 700), r)])  # a blue decoy of the same size
    dets = run(tmp / "scene1.png", tmp, {"apple": (80, 80, 140, 140), "orange": (830, 90, 140, 140)})
    tp, fp, fn = match(dets, truth, r)
    assert fp == 0, dets
    assert fn == 0, f"missed {fn} of {tp + fn}"


def test_same_colour_elongated_decoy_is_rejected(tmp):
    r = 70
    apples = [(150, 150), (400, 150), (650, 150), (150, 500)]
    lemons = [(900, 150), (900, 450), (1060, 450), (650, 500)]
    truth = make_scene(tmp / "scene2.png", (60, 60, 60),
                       [("apple", (60, 200, 90), apples, r), ("lemon", (40, 220, 240), lemons, r)],
                       [("ellipse", (40, 220, 240), (400, 750), (220, 55))])  # a yellow "banana"
    dets = run(tmp / "scene2.png", tmp, {"apple": (80, 80, 140, 140), "lemon": (830, 80, 140, 140)})
    tp, fp, fn = match(dets, truth, r)
    assert fp == 0, dets
    assert fn == 0, f"missed {fn} of {tp + fn}"


def test_packed_grid_is_split(tmp):
    r = 60
    limes = [(130 + 121 * i, 130 + 121 * j) for i in range(3) for j in range(3)]  # 9 touching limes
    lemons = [(800 + 121 * i, 130 + 121 * j) for i in range(3) for j in range(3)]
    truth = make_scene(tmp / "scene3.png", (190, 190, 190),
                       [("lime", (40, 170, 60), limes, r), ("lemon", (40, 220, 240), lemons, r)], [])
    dets = run(tmp / "scene3.png", tmp, {"lime": (70, 70, 120, 120), "lemon": (740, 70, 120, 120)})
    tp, fp, fn = match(dets, truth, r)
    assert fp == 0, dets
    assert tp >= 16, f"found {tp} of 18 packed fruit"
