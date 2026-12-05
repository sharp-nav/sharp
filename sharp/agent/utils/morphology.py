"""Binary dilation through OpenCV, with the same output as skimage.

skimage.morphology.binary_dilation (scipy underneath) takes about 7 ms on a
480x480 planning window, OpenCV about 0.2 ms. For a 2-D image and a footprint
that is symmetric with odd sides (every disk), the two give the same result:
nonzero pixels count as set, pixels outside the image count as unset, and the
reflection of the footprint that scipy applies does not change a symmetric
one. Any other input goes through skimage unchanged.
"""
from __future__ import annotations

import cv2
import numpy as np
import skimage.morphology


def binary_dilation(image, footprint) -> np.ndarray:
    """Boolean dilation of `image` by `footprint`, as skimage computes it."""
    img = np.asarray(image)
    fp = np.asarray(footprint)
    if (img.ndim != 2 or img.size == 0 or fp.ndim != 2
            or fp.shape[0] % 2 == 0 or fp.shape[1] % 2 == 0
            or not fp.any() or not np.array_equal(fp, fp[::-1, ::-1])):
        return skimage.morphology.binary_dilation(img, fp)
    src = (img != 0).astype(np.uint8)
    kernel = (fp != 0).astype(np.uint8)
    out = cv2.dilate(src, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    return out.astype(bool)
