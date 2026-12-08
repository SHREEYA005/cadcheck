"""Golden-reference mode.

When a verified good unit has been photographed from the same station, the
CAD-only decision can be sharpened by a direct differential test. This is what
a deployed AOI cell normally has: the CAD part-map says *where* each component
is and *what it is called*; the golden image says what a correctly built one
*looks like* under this station's lighting.

The golden image is registered to the image under test first, so the two need
not be the same photograph - only the same viewpoint and fixture.
"""
from __future__ import annotations
import cv2, numpy as np
from . import registration as reg_mod


def _ssim_map(a: np.ndarray, b: np.ndarray, win: int = 11) -> np.ndarray:
    a = a.astype(np.float32); b = b.astype(np.float32)
    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mu_a = cv2.boxFilter(a, -1, (win, win)); mu_b = cv2.boxFilter(b, -1, (win, win))
    saa = cv2.boxFilter(a * a, -1, (win, win)) - mu_a * mu_a
    sbb = cv2.boxFilter(b * b, -1, (win, win)) - mu_b * mu_b
    sab = cv2.boxFilter(a * b, -1, (win, win)) - mu_a * mu_b
    num = (2 * mu_a * mu_b + C1) * (2 * sab + C2)
    den = (mu_a ** 2 + mu_b ** 2 + C1) * (saa + sbb + C2)
    return num / (den + 1e-9)


def align_golden(golden: np.ndarray, test: np.ndarray,
                 roi: np.ndarray) -> tuple[np.ndarray, float]:
    reg = reg_mod.register(golden, test, roi.astype(np.uint8), scales=(0.25, 0.5))
    return cv2.warpAffine(golden, reg.warp, (test.shape[1], test.shape[0])), reg.ecc


def differential_scores(golden_aligned: np.ndarray, test: np.ndarray,
                        labels: np.ndarray, regions: dict) -> dict:
    """Per-part agreement with the golden unit, in [0,1]. Low => changed."""
    gL = cv2.cvtColor(golden_aligned, cv2.COLOR_BGR2LAB)[:, :, 0]
    tL = cv2.cvtColor(test, cv2.COLOR_BGR2LAB)[:, :, 0]
    S = _ssim_map(gL, tL)
    d = cv2.absdiff(gL, tL).astype(np.float32)
    # noise level of unchanged object surface
    on = labels > 0
    noise = float(np.median(d[on]) + 1.4826 * np.median(np.abs(d[on] - np.median(d[on])))) + 1.0
    out = {}
    for sv, R in regions.items():
        if not R.testable or R.component is None:
            continue
        inner = cv2.erode(R.component, np.ones((7, 7), np.uint8))
        ii = (inner if inner.sum() > 200 else R.component) > 0
        if ii.sum() < 50:
            continue
        ssim = float(np.clip(np.median(S[ii]), 0, 1))
        delta = float(np.median(d[ii]) / noise)
        changed_frac = float((d[ii] > 4 * noise).mean())
        agree = float(np.clip(0.5 * ssim + 0.5 * np.exp(-delta / 2.5) - 0.45 * changed_frac, 0, 1))
        out[sv] = dict(ssim=ssim, delta=delta, changed_frac=changed_frac, agreement=agree)
    return out
