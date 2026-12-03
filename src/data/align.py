"""Five-point similarity alignment to a 120x120 canvas.

The reference template is the standard 5-point ArcFace template defined on a
112x112 canvas, rescaled to the 120x120 input FaceMoE expects. Alignment uses
a similarity transform (rotation + uniform scale + translation) estimated by
the Umeyama method, so the face is not sheared.
"""

from __future__ import annotations

import numpy as np

# Standard 5-point template (left eye, right eye, nose, left mouth, right mouth)
# defined for a 112x112 crop.
ARCFACE_112 = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float64,
)


def reference_landmarks(output_size: int = 120) -> np.ndarray:
    return ARCFACE_112 * (output_size / 112.0)


def umeyama(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Least-squares similarity transform mapping src -> dst.

    Returns a 2x3 affine matrix. Implemented directly so the pipeline has no
    hard dependency on scikit-image.
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 2:
        raise ValueError("src and dst must both be (N, 2) with matching N")

    n = src.shape[0]
    src_mean, dst_mean = src.mean(axis=0), dst.mean(axis=0)
    src_c, dst_c = src - src_mean, dst - dst_mean

    cov = dst_c.T @ src_c / n
    u, s, vt = np.linalg.svd(cov)
    d = np.ones(2)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        d[-1] = -1
    r = u @ np.diag(d) @ vt

    var_src = (src_c**2).sum() / n
    scale = 1.0 if var_src < 1e-12 else (s * d).sum() / var_src

    t = dst_mean - scale * r @ src_mean
    m = np.zeros((2, 3))
    m[:, :2] = scale * r
    m[:, 2] = t
    return m


def align_face(image, landmarks: np.ndarray, output_size: int = 120):
    """Warp `image` (PIL.Image or HxWxC array) so landmarks hit the template."""
    import cv2  # imported lazily: only needed when actually warping pixels

    arr = np.asarray(image)
    m = umeyama(np.asarray(landmarks, dtype=np.float64), reference_landmarks(output_size))
    return cv2.warpAffine(
        arr, m, (output_size, output_size), flags=cv2.INTER_LINEAR, borderValue=0
    )


def inter_ocular_distance(landmarks: np.ndarray) -> float:
    """Pixels between eye centres: the honest measure of effective resolution.

    Report accuracy against this rather than against nominal image size; it is
    what makes SCface distances comparable to synthetic downsampling.
    """
    lm = np.asarray(landmarks, dtype=np.float64)
    return float(np.linalg.norm(lm[0] - lm[1]))
