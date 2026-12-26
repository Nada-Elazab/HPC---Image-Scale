"""Independent reference for the image shrinking algorithm (PLAN.md section 3).

It is written as a matrix product, not as the pixel loop used by the C code, so
that a mistake in one is unlikely to be repeated in the other.

Run this file directly to check the reference against hand-worked examples.
"""
import math

import numpy as np


def output_size(size, factor):
    return min(size, max(1, math.floor(size / factor + 1e-9)))


def overlap_matrix(src, dst):
    """Entry [x, i] is the overlap of output cell x and source cell i."""
    i = np.arange(src, dtype=np.int64)
    x = np.arange(dst, dtype=np.int64)[:, None]
    right = np.minimum((i + 1) * dst, (x + 1) * src)
    left = np.maximum(i * dst, x * src)
    return np.maximum(right - left, 0)


def shrink(image, factor):
    """image: uint8 array of shape (height, width, channels)."""
    height, width, channels = image.shape
    out_h, out_w = output_size(height, factor), output_size(width, factor)
    if (out_h, out_w) == (height, width):
        return image.copy()

    # The largest sum must fit in a signed 64-bit integer.
    assert 255 * 255 * width * height < 2**62
    wy, wx = overlap_matrix(height, out_h), overlap_matrix(width, out_w)

    def area_sum(plane):
        return wy @ plane.astype(np.int64) @ wx.T

    def rounded(numerator, denominator):
        return (numerator + denominator // 2) // denominator

    total = width * height
    out = np.zeros((out_h, out_w, channels), dtype=np.uint8)
    if channels in (1, 3):
        for c in range(channels):
            out[..., c] = rounded(area_sum(image[..., c]), total)
        return out

    alpha = image[..., -1].astype(np.int64)
    alpha_sum = area_sum(alpha)
    out[..., -1] = rounded(alpha_sum, total)
    visible = alpha_sum > 0
    for c in range(channels - 1):
        colour_sum = area_sum(image[..., c] * alpha)
        out[..., c][visible] = rounded(colour_sum[visible], alpha_sum[visible])
    return out


def self_check():
    def grey(rows):
        return np.array(rows, dtype=np.uint8)[..., None]

    # 2x2 to 1x1: (10 + 20 + 30 + 41) / 4 = 25.25 -> 25
    assert shrink(grey([[10, 20], [30, 41]]), 2).tolist() == [[[25]]]
    # Halves round up: (0 + 1) / 2 = 0.5 -> 1
    assert shrink(grey([[0, 1]]), 2).tolist() == [[[1]]]
    # 3 to 2 pixels: (2*0 + 1*90) / 3 = 30 and (1*90 + 2*240) / 3 = 190
    assert shrink(grey([[0, 90, 240]]), 1.5).tolist() == [[[30], [190]]]
    # An invisible red pixel must not tint the visible blue one.
    rgba = np.array([[[255, 0, 0, 0], [0, 0, 200, 255]]], dtype=np.uint8)
    assert shrink(rgba, 2).tolist() == [[[0, 0, 200, 128]]]
    # Factor 1 copies, including colours hidden under zero alpha.
    assert (shrink(rgba, 1) == rgba).all()
    # Sizes, including the decimal rounding case and clamping to one pixel.
    assert output_size(11, 1.1) == 10
    assert output_size(4000, 2.5) == 1600
    assert output_size(5, 100) == 1
    # Weights of every output cell add up to the source size.
    for src, dst in ((7, 3), (100, 91), (5, 5), (13, 1)):
        assert (overlap_matrix(src, dst).sum(axis=1) == src).all()


if __name__ == "__main__":
    self_check()
    print("reference: all hand-worked examples pass")
