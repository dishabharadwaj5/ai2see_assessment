"""Regression test for the Stage 2 failure: the center crop never sees objects near the edges.

No model weights needed: python -m pytest tests
"""
import sys
from pathlib import Path

import open_clip
import torch
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from retrieval import frame_views, tile_boxes


def frames():
    empty = Image.new("RGB", (1920, 1080), "green")
    edge = empty.copy()
    # same position as the V2 fire hydrant (about x=140)
    ImageDraw.Draw(edge).rectangle((125, 500, 160, 545), fill="red")
    return empty, edge


def encoded(image, tiles):
    preprocess = open_clip.image_transform(224, is_train=False)
    return torch.stack([preprocess(v) for v in frame_views(image, tiles)])


def test_center_crop_alone_cannot_see_the_edge_object():
    empty, edge = frames()
    assert torch.equal(encoded(empty, False), encoded(edge, False))


def test_tiles_see_the_edge_object():
    empty, edge = frames()
    assert not torch.equal(encoded(empty, True), encoded(edge, True))


def test_tiles_cover_every_pixel():
    for width, height in [(1920, 1080), (1920, 1072), (1080, 1920), (640, 640)]:
        mask = Image.new("1", (width, height), 0)
        for box in tile_boxes(width, height):
            mask.paste(1, box)
        assert mask.getextrema() == (255, 255) or mask.getextrema() == (1, 1)
