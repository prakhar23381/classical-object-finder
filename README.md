# Find every instance of a new product: classical CV, one example, no training

A new product arrives and there is no labelled data and no detector. This finds every instance of
it in a photo from **one example box per product**, using only OpenCV and NumPy: no YOLO, no
pre-trained network and no learning step. It runs in about 1–2.5 s on a 1024 px image on a
laptop CPU and needs a few MB of memory, so it suits an edge device.

```bash
pip install opencv-python numpy
# draw one box around ONE example of each product (a window opens per product):
python find_objects.py --image images/photo.jpg --pick apple orange
# or give the example boxes directly (x,y,w,h in image pixels), e.g. to re-run:
python find_objects.py --image images/photo.jpg --exemplar apple=410,620,180,170 --exemplar orange=900,600,190,190
```

Outputs, in `output/`:

* `<photo>_detections.jpg`: each instance outlined and labelled (`orange 3 (0.87)`), with the
  counts in the top bar. The thin white boxes are the examples used as queries.
* `<photo>_debug.jpg`: the "looks like product X" map for each product.
* `<photo>_detections.json`: label, score, box, relative size and solidity for every instance.

## Results

### Synthetic scenes with exact ground truth

`python -m pytest -q test_find_objects.py` draws three scenes with a known answer (shaded, noisy
discs of two colours on a table) and checks every detection against it:

| scene | instances | found | false | what it checks |
|---|---|---|---|---|
| spaced and touching apples and oranges, plus a blue disc of the same size | 10 | 10 | 0 | touching pairs and a chain are split; a decoy of another colour is ignored |
| apples and lemons, plus a yellow ellipse ("banana") of the lemons' colour | 8 | 8 | 0 | shape check rejects a decoy of the right colour |
| two 3 x 3 packed grids of limes and lemons | 18 | 18 | 0 | densely packed objects are separated |

### Real photos

No fruit was at hand on the day, so the test images are free stock photos (sources and licences
in `images/SOURCES.md`). Each run uses **one example box per product** (`images/exemplars.json`;
re-run all with `python run_examples.py`). Counts are instances found / instances in the photo,
counted by hand; "false" are detections that are not that product.

| photo | products | found / present | false | notes |
|---|---|---|---|---|
| fruit bowl, red tray (`stock_wikimedia_fruit49740`) | apple, mandarin | apples 4 / 8, mandarins 7 / 8 | 0 | bananas (same yellow as the apples) rejected by shape; the apples' red blush matches the red tray, so apples are only partly segmented |
| apples on dark grey (`stock_pexels_19583769`) | green, yellow, red apple | 2 / 3, 3 / 5, 2 / 2 | 0 | misses are apples cut by the image edge or merged with a touching apple of another colour |
| eggs on yellow (`stock_pexels_4045568`, `--min-s 0`) | brown, white egg | 7 / ~10, 5 / ~7 | 0 | white has no hue, so saturation carries it; outlines spill into the yellow-orange background, which shares the brown eggs' hue, and one brown region covers two eggs |
| lemons and limes, packed in boxes (`stock_wikimedia_29180496`) | lime, lemon | 7 / ~14, 7 / ~14 | 0 | colour alone merged the packed fruit (2-4 per region); circles with a colour-margin test separate them; the rest are hidden or cut by the frame |
| fruit in a red colander (`stock_pexels_5945877`) | orange, green apple | 3 / 4, 1-2 / 5 | 1 (a star fruit as orange) | the yellow star fruit is closer in colour to the orange than anything else; one apple region also covers part of the star fruit |
| shaded oranges and grapes on wood (`stock_3564355`) | orange, green grape | 1-2 / 3, ~8 / ~20 | 1 orange (board edge) | the hard case: the sunlit wood is a better colour match than the shaded oranges |

Speed: 1.2-2.4 s per image at 1024 px on an Apple M1 CPU in pure Python (the per-region
histogram step dominates; nothing is GPU or network based).

Splitting parameters are a precision/recall trade-off: `--peak-sep 0.6 --peak-depth 0.35` finds
more of the packed lemons, limes and colander fruit, but also adds false detections (5 "oranges"
in a photo with 4), so the defaults stay strict.

What this shows: colour back-projection with one example is precise (almost no false matches)
but its recall depends on how different the product's colour is from the background and from the
other products. Size and shape checks reject look-alike colours (bananas vs yellow apples).
Touching objects are separated well when they are round.

## How it works

**1. Describe the product (from one example).** Inside the example box, the pixels in a central
ellipse give a hue–saturation histogram (30 × 32 bins). Brightness is left out, so shading and
light level matter less. Pixels that are too dark or too grey (shadows, highlights) carry no
reliable hue and are ignored. The example box also gives the product's expected size.

**2. Search the image.** For each product, the example histogram is divided by the histogram of
the whole image (Swain & Ballard's *ratio histogram*) and back-projected. A colour that is common
everywhere (the table, the wall) gets a low weight; a colour that is typical of the product and
rare elsewhere gets a high weight. The result is a per-pixel "looks like product X" map, smoothed
at a scale set by the example's size.

**3. Form candidate regions.** Each pixel goes to the product whose map is strongest, if that is
above a threshold. Dark pixels (the shadowed gaps between packed objects) are kept out, because
they are often the only thing separating neighbours. Morphological opening, a light closing and
filling of *small* holes (a specular highlight, not the gap between packed objects) turn the
pixels into blobs.

**4. Separate touching objects.** A blob of several touching objects is split with a distance
transform. Peaks at least 0.45 example radii deep and 0.8 radii apart are object centres, and
each pixel goes to the centre with the smallest power distance |p − c|² − r_c² (for touching
discs the boundary falls on the line through the contact points). A blob far bigger than the example (objects merged with a
background of similar colour) is first cut along strong Canny edges, and the colour threshold is
raised inside it until pieces of the right size appear.

**5. Decide what counts as a match.** A region is accepted as product X only if all of these hold:

* its own hue–saturation histogram is closer to X's example than to any other product's
  (Bhattacharyya distance), and that distance is below 0.6;
* its area is between 0.3 and 2.5 times the example's;
* it is compact (solidity ≥ 0.7: a convex fruit, can or carton, not a sprawling stain);
* it is not much more elongated than the example (a banana is not an apple).

A region cut off by the photo's edge may be half as small and 1.5 times as elongated, but must
match the example's colour more closely (distance below 0.5). `--explain` prints, for every
candidate region, why it was kept or rejected.

The score shown is 1 minus the histogram distance.

**6. Shape cue for round products.** Colour alone merges packed fruit and misses fruit on a
background of the same colour. So Hough circles with the example's radius (±30 %) also propose
objects. A circle is kept if its disc is mostly that product's colour and its histogram is closest to
that product's example by a clear margin (at least 0.25 better than the next product), within the
usual 0.6 limit; a colour region mostly covered by accepted circles was a merge of them,
so the circles replace it. On the fruit bowl this turns ragged blobs into one clean circle per
fruit, and in the colander it finds the orange that colour alone missed. `--circles 0` turns
it off (for products that are not round).

## Why this design

* **One example instead of training:** the scenario has no labelled data and no time to train.
  Query-by-example is how you'd do it by hand: show it one, ask for all the others.
* **Colour first:** for fruit and most packaging, colour is the strongest cheap cue, and hue
  and saturation stay fairly stable under changes in brightness. The ratio histogram removes the
  background without needing to know what the background is.
* **Size and shape from the same example:** they turn "pixels of the right colour" into
  "objects", separate touching instances, and reject things of the right colour but the wrong
  size or shape.
* **White or grey products:** they have no hue; `--min-s 0` lets saturation alone carry them
  (used for the white eggs).
* **Light:** all steps are a few OpenCV calls on a downscaled image, with no network and no GPU.

## Limits

* Products that share a colour with each other or with the background are the hard case. The
  stock test photo in `images/` (shaded oranges on sunlit orange wood) shows this failure: the wood
  is a better colour match than the shaded fruit. Next steps would be a texture descriptor
  (local binary patterns or a gradient-orientation histogram), and, for products that are not
  round, template matching with the example's edges instead of Hough circles.
* Strong coloured light shifts hue; a grey-world white balance before step 1 would help.
* Heavily overlapping instances (one mostly hidden) may be merged or missed.
