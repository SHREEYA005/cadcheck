"""CAD -> photograph registration.

Two stages:
  1. GLOBAL  : multi-scale masked ECC on gradient-magnitude images, recovering an
               affine (or Euclidean) map from CAD pixel coordinates to photo
               coordinates. Gradient magnitude is used instead of intensity so
               that the very different CAD shading and real-world illumination
               do not matter -- only structure does.
  2. PER-PART: a small local search that refines each part independently. The
               residual offset it reports is the raw material for the
               positional-conformance check in Problem Statement 2.
"""
from __future__ import annotations
from dataclasses import dataclass
import cv2, numpy as np


@dataclass
class Registration:
    warp: np.ndarray                  # 2x3 affine, CAD -> real
    ecc: float                        # final correlation coefficient [0,1]
    per_scale: list                   # diagnostics
    model: str = "affine"

    @property
    def quality(self) -> str:
        return "good" if self.ecc >= 0.45 else ("fair" if self.ecc >= 0.25 else "poor")

    def decompose(self) -> dict:
        A = self.warp[:, :2]
        sx = float(np.hypot(*A[:, 0])); sy = float(np.hypot(*A[:, 1]))
        rot = float(np.degrees(np.arctan2(A[1, 0], A[0, 0])))
        return dict(scale_x=sx, scale_y=sy, rotation_deg=rot,
                    tx=float(self.warp[0, 2]), ty=float(self.warp[1, 2]))


def gradient_magnitude(img: np.ndarray, blur: int = 5) -> np.ndarray:
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    g = cv2.GaussianBlur(g, (blur, blur), 0)
    gx = cv2.Scharr(g, cv2.CV_32F, 1, 0); gy = cv2.Scharr(g, cv2.CV_32F, 0, 1)
    m = cv2.magnitude(gx, gy)
    return np.clip(m / (np.percentile(m, 99.5) + 1e-6), 0, 1)


def register(cad: np.ndarray, real: np.ndarray, cad_silhouette: np.ndarray,
             scales=(0.125, 0.25, 0.5), model: str = "affine") -> Registration:
    mm = cv2.MOTION_AFFINE if model == "affine" else cv2.MOTION_EUCLIDEAN
    W = np.eye(2, 3, dtype=np.float32)
    diag, last_cc, prev_s = [], 0.0, None
    for s in scales:
        h, w = int(real.shape[0] * s), int(real.shape[1] * s)
        A = gradient_magnitude(cv2.resize(cad, (w, h)))
        B = gradient_magnitude(cv2.resize(real, (w, h)))
        sil = cv2.resize(cad_silhouette, (w, h), interpolation=cv2.INTER_NEAREST)
        sil = cv2.dilate(sil, np.ones(((max(3, int(25 * s)) | 1),) * 2, np.uint8))
        A *= sil; B *= sil
        Ws = W.copy()
        if prev_s is not None:
            Ws[:, 2] *= s / prev_s          # translation lives in pixel units
        try:
            cc, Ws = cv2.findTransformECC(
                B, A, Ws, mm,
                (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 400, 1e-8), sil, 5)
            W, last_cc, prev_s = Ws.copy(), float(cc), s
            diag.append(dict(scale=s, ecc=float(cc), ok=True))
        except cv2.error as e:
            diag.append(dict(scale=s, ecc=None, ok=False, err=str(e)[:80]))
    Wf = W.copy()
    if prev_s:
        Wf[:, 2] /= prev_s
    return Registration(warp=Wf, ecc=last_cc, per_scale=diag, model=model)


def warp_labels(labels: np.ndarray, reg: Registration, shape) -> np.ndarray:
    return cv2.warpAffine(labels, reg.warp, (shape[1], shape[0]),
                          flags=cv2.INTER_NEAREST, borderValue=0)


def warp_image(img: np.ndarray, reg: Registration, shape) -> np.ndarray:
    return cv2.warpAffine(img, reg.warp, (shape[1], shape[0]), flags=cv2.INTER_LINEAR)


def refine_part(comp: np.ndarray, bbox, cad_gm: np.ndarray, real_gm: np.ndarray,
                radius: int = 18, step: int = 2):
    """Local search maximising oriented edge agreement. Returns (dx, dy, score)."""
    x, y, w, h = bbox
    cs, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return 0, 0, 0.0
    c = max(cs, key=cv2.contourArea).reshape(-1, 2)[::2]
    H, W = real_gm.shape
    best, bo = -1.0, (0, 0)
    for dy in range(-radius, radius + 1, step):
        for dx in range(-radius, radius + 1, step):
            xs = np.clip(c[:, 0] + dx, 0, W - 1); ys = np.clip(c[:, 1] + dy, 0, H - 1)
            s = float(np.median(real_gm[ys, xs]))
            if s > best:
                best, bo = s, (dx, dy)
    return bo[0], bo[1], best
