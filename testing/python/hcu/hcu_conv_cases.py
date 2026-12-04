"""Shared HCU convolution regression geometries; transport and epilogue assertions are dtype-specific."""

import pytest

FILTER_SIZES = (1, 3, 5, 7)
STRIDES = (1, 2)
DILATIONS = (1, 2, 3)
STAGES = (0, 1, 2)
PADDINGS = (0, 1, 2, 3)
B8_NATIVE_SHAPE = (1, 4, 8, 64, 32)
B8_NATIVE_STAGES = (0, 2)
B8_FUSED_HW = (3, 8)
B8_REQUANT_HW = (8, 8)
B16_STORE_TILES = [(128, 128), (128, 256), (256, 128), (256, 256)]
B16_STAGGER_CASES = [(256, 1, False), (160, 3, True)]


def input_shape(filter_size, stride, dilation, padding, align):
    # Produce OH=4, OW=5, with output M and OC tails. Odd dimensions expose
    # the current PMD stride=2 carry issue; aligned cases preserve OH/OW.
    h = 3 * stride + dilation * (filter_size - 1) + 1 - 2 * padding
    w = 4 * stride + dilation * (filter_size - 1) + 1 - 2 * padding
    h, w = max(h, 3), max(w, 3)
    if align:
        h += (-h) % stride
        w += (-w) % stride
    return h, w


B16_CHANNEL_TAIL_CASES = [
    (16, 64, 3, False, True),
    (32, 64, 3, True, True),
    (48, 64, 1, False, True),
    (96, 64, 3, True, True),
    (80, 32, 5, False, True),
    (127, 64, 1, False, True),
    (129, 64, 3, False, False),
    (32, 64, 7, False, True),
    (63, 64, 3, False, True),
    (97, 64, 3, True, True),
]

B8_FUSED_CASES = [
    (1, 1, 64, 128, 272, 48, 0),
    (9, 3, 192, 128, 272, 48, 0),
    (9, 3, 128, 128, 273, 48, 0),
    (9, 3, 128, 64, 273, 48, 0),
    (13, 1, 64, 128, 272, 1, 0),
    (13, 3, 128, 128, 273, 2, 0),
    (13, 3, 256, 128, 273, 2, 0),
    (25, 1, 640, 128, 272, 5, 4),
]

B8_REQUANT_CASES = [
    (4, 1, 256, 256, 256, 48, False),
    (4, 3, 128, 128, 128, 48, False),
    pytest.param(4, 3, 96, 128, 128, 48, False, id="tls-inline-3x3"),
    pytest.param(5, 1, 128, 128, 128, 1, False, id="inline-m-tail"),
    pytest.param(4, 1, 128, 135, 128, 1, False, id="inline-oc-tail"),
    (5, 1, 128, 273, 256, 1, False),
    (1, 3, 64, 135, 128, 1, False),
    (8, 3, 128, 384, 128, 2, False),
    pytest.param(4, 1, 256, 256, 256, 48, True, id="dsl-1x1"),
    pytest.param(8, 3, 128, 384, 128, 2, True, id="dsl-3x3-changing-oc"),
    pytest.param(5, 1, 128, 273, 256, 1, True, id="dsl-tails"),
    pytest.param(5, 3, 96, 135, 128, 1, True, id="tls-dsl-tails"),
]
