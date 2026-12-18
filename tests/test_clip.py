import numpy as np

from fashion_dl import clip
from fashion_dl.data import CLASS_NAMES


def test_prompts_cover_every_class():
    texts = clip.prompts("A photo of a {}")
    assert len(texts) == len(CLASS_NAMES)
    assert texts[0] == "A photo of a T-shirt/top"


def test_to_rgb_and_inversion():
    x = np.array([[[0, 255]]], dtype=np.uint8)
    rgb = clip.to_rgb(x, invert=False)
    assert rgb.shape == (1, 1, 2, 3) and rgb.dtype == np.uint8
    assert rgb[0, 0, :, 0].tolist() == [0, 255]
    assert clip.to_rgb(x, invert=True)[0, 0, :, 0].tolist() == [255, 0]


def test_variants_include_the_lab_setup():
    lab = {v.key: v for v in clip.VARIANTS}["lab"]
    assert lab.template == "A photo of a {}" and lab.invert is False
    assert len({v.key for v in clip.VARIANTS}) == len(clip.VARIANTS)
