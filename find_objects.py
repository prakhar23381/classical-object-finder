"""Find every instance of a new product in one photo, from one example of it. Classical CV only.

No detector, no training, no pre-trained network: OpenCV and NumPy.

  Search    : colour back-projection. Each product's colour histogram (from one example box)
              is divided by the whole image's histogram (Swain & Ballard ratio histogram), so
              colours that are everywhere (table, wall) are suppressed. That gives a per-pixel
              "looks like product c" map for every product.
  Describe  : a region is described by its hue-saturation histogram, its size relative to the
              example, and its roundness (solidity).
  Decide    : pixels go to the product whose map is strongest. Blobs are cleaned, touching
              objects are split with a distance transform + watershed using the example's size,
              and each region is kept only if its histogram is close to the example
              (Bhattacharyya distance), it is a plausible size and it is compact.

Usage:
  python find_objects.py --image photo.jpg --pick apple orange          # draw one box per product
  python find_objects.py --image photo.jpg --exemplar apple=x,y,w,h --exemplar orange=x,y,w,h
Outputs <out>/<name>_detections.jpg, <out>/<name>_debug.jpg and <out>/<name>_detections.json.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

H_BINS, S_BINS = 30, 32
MAX_SIDE = 1024
PALETTE = [(0, 0, 255), (0, 165, 255), (255, 0, 0), (0, 200, 0), (255, 0, 255), (255, 255, 0)]


@dataclass
class Exemplar:
    name: str
    box: tuple[int, int, int, int]  # x, y, w, h in working-image pixels
    hist: np.ndarray                # normalised H-S histogram
    radius: float                   # equivalent radius in pixels
    area: float


def valid_mask(hsv: np.ndarray, min_v: int, min_s: int) -> np.ndarray:
    """Pixels whose hue means something: not too dark, not grey, not a specular highlight."""
    s, v = hsv[..., 1], hsv[..., 2]
    return ((v >= min_v) & (s >= min_s)).astype(np.uint8) * 255


def hs_hist(hsv: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    h = cv2.calcHist([hsv], [0, 1], mask, [H_BINS, S_BINS], [0, 180, 0, 256])
    return h / max(float(h.sum()), 1e-9)


def ellipse_mask(shape, box, shrink=0.8) -> np.ndarray:
    x, y, w, h = box
    m = np.zeros(shape[:2], np.uint8)
    cv2.ellipse(m, (int(x + w / 2), int(y + h / 2)), (max(1, int(w * shrink / 2)), max(1, int(h * shrink / 2))),
                0, 0, 360, 255, -1)
    return m


def make_exemplar(name, box, hsv, valid) -> Exemplar:
    m = cv2.bitwise_and(ellipse_mask(hsv.shape, box), valid)
    _, _, w, h = box
    area = np.pi * (w / 2) * (h / 2)
    return Exemplar(name, box, hs_hist(hsv, m), float(np.sqrt(area / np.pi)), float(area))


def ratio_backproject(hsv, ex_hist, img_hist, valid, power=1.0) -> np.ndarray:
    """P(product | colour) up to scale: example histogram / image histogram, clipped to 1."""
    ratio = np.minimum(ex_hist / np.maximum(img_hist, 1e-9), 1.0)
    ratio = ratio / max(float(ratio.max()), 1e-9)
    plain = ex_hist / max(float(ex_hist.max()), 1e-9)  # plain back-projection, no background suppression
    ratio = power * ratio + (1.0 - power) * plain
    h = (hsv[..., 0].astype(np.int32) * H_BINS) // 180
    s = (hsv[..., 1].astype(np.int32) * S_BINS) // 256
    p = ratio[np.clip(h, 0, H_BINS - 1), np.clip(s, 0, S_BINS - 1)].astype(np.float32)
    return p * (valid > 0)


def fill_holes(mask: np.ndarray, max_area: float | None = None) -> np.ndarray:
    """Fill holes (e.g. a specular highlight inside a fruit), optionally only those smaller than
    max_area, so that the enclosed gaps between densely packed objects stay open."""
    holes = cv2.bitwise_not(mask)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(holes, connectivity=4)
    out = mask.copy()
    h, w = mask.shape
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if x == 0 or y == 0 or x + bw >= w or y + bh >= h:  # touches the border: background, not a hole
            continue
        if max_area is None or area <= max_area:
            out[lab == i] = 255
    return out


PEAK_SEP, PEAK_DEPTH = 0.8, 0.45  # set from --peak-sep / --peak-depth


def split_touching(region: np.ndarray, radius: float, bgr: np.ndarray) -> list[np.ndarray]:
    """Split a blob of touching objects. Seeds are distance-transform peaks at least 0.8 example
    radii apart (greedy non-maximum suppression); every pixel then goes to the seed with the
    smallest power distance |p - c|^2 - r_c^2, where r_c is the seed's own distance value. For
    touching discs this boundary is the line through the two contact points."""
    dist = cv2.distanceTransform(region, cv2.DIST_L2, 5)
    k = 2 * max(1, int(radius * 0.3)) + 1
    cand = (dist == cv2.dilate(dist, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))) & (dist >= PEAK_DEPTH * radius)
    ys, xs = np.nonzero(cand)
    order = np.argsort(-dist[ys, xs])
    seeds: list[tuple[int, int, float]] = []
    for i in order:
        y, x, d = ys[i], xs[i], float(dist[ys[i], xs[i]])
        if all((x - sx) ** 2 + (y - sy) ** 2 > (PEAK_SEP * radius) ** 2 for sx, sy, _ in seeds):
            seeds.append((x, y, d))
    if len(seeds) <= 1:
        return [region]
    py, px = np.nonzero(region)
    power = np.stack([(px - sx) ** 2 + (py - sy) ** 2 - sd ** 2 for sx, sy, sd in seeds]).astype(np.float32)
    owner = power.argmin(0)
    parts = []
    for j in range(len(seeds)):
        m = np.zeros_like(region)
        m[py[owner == j], px[owner == j]] = 255
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m)  # keep the piece that holds the seed
        if n > 2:
            m = (lab == lab[seeds[j][1], seeds[j][0]]).astype(np.uint8) * 255
        parts.append(m)
    return parts


def detect(bgr, exemplars, args):
    hsv = cv2.cvtColor(cv2.GaussianBlur(bgr, (5, 5), 0), cv2.COLOR_BGR2HSV)
    valid = valid_mask(hsv, args.min_v, args.min_s)
    img_hist = hs_hist(hsv, valid)
    maps = []
    for ex in exemplars:
        p = ratio_backproject(hsv, ex.hist, img_hist, valid, args.ratio_power)
        k = max(3, int(ex.radius * args.smooth) | 1)
        maps.append(cv2.GaussianBlur(p, (k, k), 0))
    dark = hsv[..., 2] < args.min_v
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.dilate(cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 60, 150), np.ones((3, 3), np.uint8))
    stack = np.stack(maps)
    winner = stack.argmax(0)
    best = stack.max(0)
    dets = []
    for ci, ex in enumerate(exemplars):
        # dark pixels (shadows in the gaps between packed objects) are kept out: they are often the
        # only thing separating neighbours, and smoothing would otherwise paint over them
        mask = ((winner == ci) & (best >= args.thr) & ~dark).astype(np.uint8) * 255
        if args.edge_cut:  # strong edges (the shaded rim between two touching objects) also separate
            mask[edges > 0] = 0
        r = max(3, int(ex.radius * 0.15))
        se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        rc = max(1, int(ex.radius * args.close))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, se)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rc + 1, 2 * rc + 1)))
        mask = fill_holes(mask, max_area=args.max_hole * ex.area)  # highlights, not gaps between objects
        n, lab, stats, _ = cv2.connectedComponentsWithStats(mask)
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] < args.min_size * ex.area:
                continue
            blob = (lab == i).astype(np.uint8) * 255
            for piece in split_touching(blob, ex.radius, bgr):
                # still far bigger than one object (merged with a similar-coloured background or a
                # different product): cut along edges / raise the threshold, then split again
                subs = break_oversized(piece, maps[ci], edges, ex, args)
                parts = [piece] if len(subs) == 1 and subs[0] is piece else \
                    [q for sub in subs for q in split_touching(sub, ex.radius, bgr)]
                for part in parts:
                    d = describe_and_decide(part, hsv, valid, ex, exemplars, ci, args)
                    if d:
                        dets.append(d)
    if args.circles:
        circles = circle_search(bgr, hsv, valid, dark, maps, exemplars, [], args)
        cover = np.zeros(bgr.shape[:2], np.uint8)
        for d in circles:
            cv2.drawContours(cover, [d["contour"]], -1, 255, -1)
        kept = []
        for d in dets:  # a colour region mostly covered by circles was a merge of them: the circles win
            m = np.zeros_like(cover)
            cv2.drawContours(m, [d["contour"]], -1, 255, -1)
            if cv2.countNonZero(m & cover) < args.circle_override * cv2.countNonZero(m):
                kept.append(d)
        if args.explain:
            print(f"  circles: {len(circles)} kept, colour regions replaced by circles: {len(dets) - len(kept)}")
        dets = kept + circles
    return dets, maps


def circle_search(bgr, hsv, valid, dark, maps, exemplars, dets, args):
    """Shape cue for round products: Hough circles with the example's radius (+-30%) propose
    objects that colour segmentation merged or missed (packed fruit, a background of similar
    colour). A circle is kept only if it does not overlap anything already found, its disc
    is mostly that product's colour (mean map value), and its colour histogram is closest to that
    product's example, with the stricter distance used for uncertain regions."""
    gray = cv2.medianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), 5)
    taken = np.zeros(gray.shape, np.uint8)
    for d in dets:
        cv2.drawContours(taken, [d["contour"]], -1, 255, -1)
    found = []
    for ci, ex in enumerate(exemplars):
        r = ex.radius
        circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1.5, minDist=args.circle_sep * r, param1=100,
                                   param2=args.hough_acc, minRadius=int((1 - args.circle_range) * r), maxRadius=int((1 + args.circle_range) * r))
        if circles is None:
            continue
        for cx, cy, rc in circles[0]:
            disc = np.zeros(gray.shape, np.uint8)
            cv2.circle(disc, (int(cx), int(cy)), int(rc * 0.8), 255, -1)
            area = cv2.countNonZero(disc)
            if area == 0 or cv2.countNonZero(disc & taken) > 0.2 * area:
                continue
            if float(maps[ci][disc > 0].mean()) < args.circle_min_map:
                if args.explain:
                    print(f"  circle reject {ex.name} at ({cx:.0f},{cy:.0f},r{rc:.0f}): map {float(maps[ci][disc > 0].mean()):.2f}")
                continue
            hist = hs_hist(hsv, disc & valid & (~dark).astype(np.uint8) * 255)
            dists = [cv2.compareHist(hist.astype(np.float32), e.hist.astype(np.float32), cv2.HISTCMP_BHATTACHARYYA)
                     for e in exemplars]
            others = [d for j, d in enumerate(dists) if j != ci]
            margin = (min(others) - dists[ci]) if others else 1.0  # how clearly this product wins
            if int(np.argmin(dists)) != ci or dists[ci] > args.max_dist or margin < args.circle_margin:
                if args.explain:
                    print(f"  circle reject {ex.name} at ({cx:.0f},{cy:.0f},r{rc:.0f}): colour {[round(d, 2) for d in dists]}")
                continue
            full = np.zeros(gray.shape, np.uint8)
            cv2.circle(full, (int(cx), int(cy)), int(rc), 255, -1)
            cnts, _ = cv2.findContours(full, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            c = max(cnts, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(c)
            if args.explain:
                print(f"  CIRCLE {ex.name:>10} at ({x},{y},{w},{h}): map {float(maps[ci][disc > 0].mean()):.2f}, colour dist {dists[ci]:.2f}")
            found.append({"label": ex.name, "score": round(1.0 - float(dists[ci]), 3), "box": [x, y, w, h],
                          "area_vs_example": round(cv2.countNonZero(full) / ex.area, 2), "solidity": 1.0,
                          "contour": c, "source": "circle"})
            taken |= full
    return found


def break_oversized(blob, pmap, edges, ex, args):
    """A blob far bigger than the example (objects merged with each other or with a similar-coloured
    background): cut it along strong image edges, then raise the colour threshold inside it until
    object-sized pieces appear. Pieces of plausible size are kept; the rest is passed on as is."""
    if cv2.countNonZero(blob) <= args.max_size * ex.area:
        return [blob]
    r = max(3, int(ex.radius * 0.1))
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    found, taken = [], np.zeros_like(blob)
    for thr in [args.thr] + [round(t, 2) for t in np.arange(args.thr + 0.1, 0.96, 0.1)]:
        m = ((pmap >= thr) & (blob > 0) & (edges == 0) & (taken == 0)).astype(np.uint8) * 255
        m = fill_holes(cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, se), cv2.MORPH_CLOSE, se))
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
        for i in range(1, n):
            a = stats[i, cv2.CC_STAT_AREA] / ex.area
            if args.min_size <= a <= args.max_size:
                piece = (lab == i).astype(np.uint8) * 255
                found.append(piece)
                taken |= cv2.dilate(piece, se)
    return found or [blob]


def ex_elong(ex) -> float:
    _, _, w, h = ex.box
    return max(w, h) / max(min(w, h), 1)


def describe_and_decide(part, hsv, valid, ex, exemplars, ci, args):
    """Accept a region as product `ci` or reject it; with --explain, say why."""
    area = float(cv2.countNonZero(part))
    rel = area / ex.area
    cnts, _ = cv2.findContours(part, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(cnts, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(c)
    H, W = part.shape
    on_edge = x <= 1 or y <= 1 or x + w >= W - 1 or y + h >= H - 1  # cut off by the photo's edge

    def reject(why):
        if args.explain:
            print(f"  reject {ex.name:>10} at ({x},{y},{w},{h}): {why}")
        return None

    min_size = args.min_size * (0.5 if on_edge else 1.0)
    if not (min_size <= rel <= args.max_size):
        return reject(f"size {rel:.2f}x example, allowed {min_size:.2f}-{args.max_size}")
    solidity = cv2.contourArea(c) / max(cv2.contourArea(cv2.convexHull(c)), 1.0)
    if solidity < args.min_solidity:
        return reject(f"solidity {solidity:.2f} < {args.min_solidity}")
    if len(c) >= 5:  # elongation: a banana-shaped region is not an apple
        (_, _), (ma, mi), _ = cv2.fitEllipse(c)
        el = max(ma, mi) / max(min(ma, mi), 1.0)
        limit = args.max_elongation * ex_elong(ex) * (1.5 if on_edge else 1.0)  # cut-off objects look longer
        if el > limit:
            return reject(f"elongation {el:.2f} > {limit:.2f}")
    hist = hs_hist(hsv, cv2.bitwise_and(part, valid))
    dists = [cv2.compareHist(hist.astype(np.float32), e.hist.astype(np.float32), cv2.HISTCMP_BHATTACHARYYA)
             for e in exemplars]
    if int(np.argmin(dists)) != ci:
        return reject(f"colour closer to {exemplars[int(np.argmin(dists))].name} ({[round(d, 2) for d in dists]})")
    max_dist = args.max_dist - (0.1 if on_edge else 0.0)  # cut-off regions get looser size/shape, so a stricter colour test
    if dists[ci] > max_dist:
        return reject(f"colour distance {dists[ci]:.2f} > {max_dist:.2f}")
    if args.explain:
        print(f"  KEEP   {ex.name:>10} at ({x},{y},{w},{h}): size {rel:.2f}, solidity {solidity:.2f}, colour dist {dists[ci]:.2f}")
    return {"label": ex.name, "score": round(1.0 - float(dists[ci]), 3), "box": [x, y, w, h],
            "area_vs_example": round(rel, 2), "solidity": round(solidity, 2), "contour": c}


def draw(bgr, dets, exemplars, scale):
    out = bgr.copy()
    colours = {e.name: PALETTE[i % len(PALETTE)] for i, e in enumerate(exemplars)}
    counts = {e.name: 0 for e in exemplars}
    for d in sorted(dets, key=lambda d: (d["label"], d["box"][0])):
        counts[d["label"]] += 1
        d["index"] = counts[d["label"]]
        col = colours[d["label"]]
        cv2.drawContours(out, [d["contour"]], -1, col, 2)
        x, y, w, h = d["box"]
        cv2.rectangle(out, (x, y), (x + w, y + h), col, 1)
        txt = f'{d["label"]} {d["index"]} ({d["score"]:.2f})'
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(out, (x, max(0, y - th - 8)), (x + tw + 6, y), col, -1)
        cv2.putText(out, txt, (x + 3, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    summary = "   ".join(f"{k}: {v}" for k, v in counts.items())
    cv2.rectangle(out, (0, 0), (out.shape[1], 30), (0, 0, 0), -1)
    cv2.putText(out, summary, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
    for e in exemplars:  # dashed-looking marker of the example box used as the query
        x, y, w, h = e.box
        cv2.rectangle(out, (x, y), (x + w, y + h), (255, 255, 255), 1, cv2.LINE_4)
    return out, counts


def debug_panel(bgr, maps, exemplars):
    tiles = [bgr]
    for m, e in zip(maps, exemplars):
        t = cv2.applyColorMap((np.clip(m, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        cv2.putText(t, f"looks like {e.name}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        tiles.append(t)
    h = 360
    tiles = [cv2.resize(t, (int(t.shape[1] * h / t.shape[0]), h)) for t in tiles]
    return np.hstack(tiles)


def parse_exemplar(s):
    name, box = s.split("=")
    return name, tuple(int(float(v)) for v in box.split(","))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", required=True)
    ap.add_argument("--exemplar", action="append", default=[], help="name=x,y,w,h in original-image pixels")
    ap.add_argument("--pick", nargs="*", help="product names; draw one box around one example of each")
    ap.add_argument("--out", default="output")
    ap.add_argument("--thr", type=float, default=0.25, help="min smoothed back-projection to be a candidate pixel")
    ap.add_argument("--max-dist", type=float, default=0.6, help="max Bhattacharyya distance to the example")
    ap.add_argument("--min-size", type=float, default=0.3, help="min region area, relative to the example")
    ap.add_argument("--max-size", type=float, default=2.5, help="max region area, relative to the example")
    ap.add_argument("--min-solidity", type=float, default=0.7)
    ap.add_argument("--max-elongation", type=float, default=1.6,
                    help="max (long axis / short axis) of a region, relative to the example box's")
    ap.add_argument("--min-v", type=int, default=40)
    ap.add_argument("--min-s", type=int, default=50)
    ap.add_argument("--ratio-power", type=float, default=1.0,
                    help="how strongly colours common in the whole image are suppressed (0 = not at all, 1 = Swain & Ballard)")
    ap.add_argument("--circles", type=int, default=1, help="1 = also search for round objects with Hough circles")
    ap.add_argument("--hough-acc", type=float, default=30, help="Hough accumulator threshold (lower = more circles)")
    ap.add_argument("--circle-override", type=float, default=0.3,
                    help="a colour region is replaced by circles that cover this fraction of it")
    ap.add_argument("--circle-range", type=float, default=0.3, help="circle radius range, +- this fraction of the example's")
    ap.add_argument("--circle-sep", type=float, default=1.4, help="min distance between circle centres, in example radii")
    ap.add_argument("--circle-margin", type=float, default=0.25,
                    help="a circle's colour must beat the next product's by this Bhattacharyya margin")
    ap.add_argument("--circle-min-map", type=float, default=0.3, help="min mean colour-map value inside a circle")
    ap.add_argument("--peak-sep", type=float, default=0.8, help="min distance between object centres, in example radii")
    ap.add_argument("--peak-depth", type=float, default=0.45, help="min depth of an object centre, in example radii")
    ap.add_argument("--edge-cut", type=int, default=0, help="1 = also cut the colour mask along strong image edges")
    ap.add_argument("--close", type=float, default=0.06, help="closing radius, in example radii")
    ap.add_argument("--max-hole", type=float, default=0.1, help="largest hole filled, relative to the example area")
    ap.add_argument("--smooth", type=float, default=0.35, help="smoothing of the colour maps, in example radii")
    ap.add_argument("--explain", action="store_true", help="print why each candidate region was kept or rejected")
    args = ap.parse_args()
    global PEAK_SEP, PEAK_DEPTH
    PEAK_SEP, PEAK_DEPTH = args.peak_sep, args.peak_depth

    orig = cv2.imread(args.image)
    if orig is None:
        raise SystemExit(f"cannot read {args.image}")
    scale = min(1.0, MAX_SIDE / max(orig.shape[:2]))
    bgr = cv2.resize(orig, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else orig.copy()

    boxes = [parse_exemplar(s) for s in args.exemplar]
    boxes = [(n, tuple(int(v * scale) for v in b)) for n, b in boxes]
    for name in args.pick or []:
        b = cv2.selectROI(f"Draw a box around ONE {name}, then press Enter", bgr, showCrosshair=False)
        cv2.destroyAllWindows()
        boxes.append((name, tuple(int(v) for v in b)))
        print(f"--exemplar {name}={','.join(str(int(v / scale)) for v in b)}")
    if not boxes:
        raise SystemExit("give --exemplar name=x,y,w,h or --pick name ...")

    t0 = time.perf_counter()
    hsv = cv2.cvtColor(cv2.GaussianBlur(bgr, (5, 5), 0), cv2.COLOR_BGR2HSV)
    valid = valid_mask(hsv, args.min_v, args.min_s)
    exemplars = [make_exemplar(n, b, hsv, valid) for n, b in boxes]
    dets, maps = detect(bgr, exemplars, args)
    ms = (time.perf_counter() - t0) * 1000

    out, counts = draw(bgr, dets, exemplars, scale)
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    stem = Path(args.image).stem
    cv2.imwrite(str(outdir / f"{stem}_detections.jpg"), out)
    cv2.imwrite(str(outdir / f"{stem}_debug.jpg"), debug_panel(out, maps, exemplars))
    rows = [{k: v for k, v in d.items() if k != "contour"} for d in dets]
    for r in rows:  # report boxes in original-image pixels
        r["box"] = [int(round(v / scale)) for v in r["box"]]
    (outdir / f"{stem}_detections.json").write_text(json.dumps(
        {"image": args.image, "counts": counts, "ms": round(ms, 1), "detections": rows}, indent=2))
    print(f"{counts}  in {ms:.0f} ms at {bgr.shape[1]}x{bgr.shape[0]}  -> {outdir}/{stem}_detections.jpg")


if __name__ == "__main__":
    main()
