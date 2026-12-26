"""Match two photos with LoFTR and save a picture of the matches.

    python demo.py                              # built-in example
    python demo.py photo1.jpg photo2.jpg        # your own photos
    python demo.py a.jpg b.jpg --weights scannet --out matches.jpg
"""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parent
WEIGHTS = {
    "megadepth": ROOT / "weights/megadepth/cp_megadepth.ckpt",  # outdoor
    "scannet": ROOT / "weights/scannet/cp_SCANNET.ckpt",        # indoor
    "nyu": ROOT / "weights/NYU/cp_nyu.ckpt",                    # indoor
}
SIZE = (640, 480)  # width, height the network runs at
MIN_FOR_GEOMETRY = 8


def load_image(path):
    image = cv.imread(str(path), cv.IMREAD_COLOR)
    if image is None:
        sys.exit(f"Could not read an image from {path}")
    return image


def load_matcher(name):
    from src.configs.getConfig import giveConfig
    from src.loftr.LoFTR_TF import LoFTR

    matcher = LoFTR(config=giveConfig()[1]["loftr"])
    matcher.load_weights(str(WEIGHTS[name])).expect_partial()
    return matcher


def match(matcher, image0, image1):
    """Return matched points in each photo's own pixels, and their confidence."""
    import tensorflow as tf

    def prepare(image):
        small = cv.resize(cv.cvtColor(image, cv.COLOR_BGR2GRAY), SIZE)
        return tf.convert_to_tensor(small)[None][None] / 255

    out = matcher({"image0": prepare(image0), "image1": prepare(image1)})
    points = []
    for key, image in (("mkpts0_f", image0), ("mkpts1_f", image1)):
        height, width = image.shape[:2]
        scale = np.array([width / SIZE[0], height / SIZE[1]])
        points.append(np.asarray(out[key], dtype=np.float64).reshape(-1, 2) * scale)
    return points[0], points[1], np.asarray(out["mconf"]).reshape(-1)


def consistent_matches(points0, points1):
    """Mark the matches that agree with one camera movement (RANSAC)."""
    keep = np.zeros(len(points0), dtype=bool)
    if len(points0) >= MIN_FOR_GEOMETRY:
        _, mask = cv.findFundamentalMat(points0, points1, cv.USAC_MAGSAC, 3.0, 0.999, 10000)
        if mask is not None:
            keep = mask.ravel().astype(bool)
    return keep


def draw(image0, image1, points0, points1, confidence, height=600, gap=12):
    """Put the photos side by side and join the matches, coloured by confidence."""
    scales = [height / image.shape[0] for image in (image0, image1)]
    small = [cv.resize(image, (round(image.shape[1] * s), height))
             for image, s in zip((image0, image1), scales)]
    offset = small[0].shape[1] + gap
    canvas = np.full((height, offset + small[1].shape[1], 3), 255, np.uint8)
    canvas[:, :small[0].shape[1]] = small[0]
    canvas[:, offset:] = small[1]

    levels = (np.clip(confidence, 0, 1) * 255).astype(np.uint8).reshape(-1, 1)
    colours = cv.applyColorMap(levels, cv.COLORMAP_TURBO).reshape(-1, 3) if len(levels) else []
    for p, q, colour in zip(points0 * scales[0], points1 * scales[1], colours):
        start = (round(p[0]), round(p[1]))
        end = (round(q[0]) + offset, round(q[1]))
        colour = tuple(int(c) for c in colour)
        cv.line(canvas, start, end, colour, 1, cv.LINE_AA)
        cv.circle(canvas, start, 3, colour, -1, cv.LINE_AA)
        cv.circle(canvas, end, 3, colour, -1, cv.LINE_AA)
    return canvas


def main():
    parser = argparse.ArgumentParser(description="Match two photos with LoFTR.")
    parser.add_argument("image0", nargs="?", default=ROOT / "other/capitolTest1.jpg")
    parser.add_argument("image1", nargs="?", default=ROOT / "other/capitolTest2.jpg")
    parser.add_argument("--weights", choices=WEIGHTS, default="megadepth",
                        help="megadepth for outdoor photos (default), scannet or nyu for indoor")
    parser.add_argument("--out", default="matches.jpg", help="where to save the picture")
    parser.add_argument("--all", action="store_true",
                        help="draw every match, not only those that fit one camera movement")
    args = parser.parse_args()

    image0, image1 = load_image(args.image0), load_image(args.image1)
    points0, points1, confidence = match(load_matcher(args.weights), image0, image1)
    keep = consistent_matches(points0, points1)
    print(f"{len(points0)} matches found, {keep.sum()} agree on one camera movement")

    if args.all:
        keep[:] = True
    elif not keep.any() and len(points0):
        print("Too few matches agree, so the picture shows all of them")
        keep[:] = True
    picture = draw(image0, image1, points0[keep], points1[keep], confidence[keep])
    if not cv.imwrite(args.out, picture):
        sys.exit(f"Could not write {args.out}")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
