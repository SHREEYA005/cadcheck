"""Per-part visual evidence cues.

Every cue is computed inside the CAD-predicted region of one part and is
normalised by the *local parent surface* around that part, so none of them
depends on global exposure, white balance or the absolute colour of the paint.

Cue                 Rationale
-----------------   ----------------------------------------------------------
rel_struct          Mean edge energy inside the part / edge energy of the
                    surrounding surface. A fitted component carries facets,
                    threads and shadows; bare sheet metal does not.
edge_density        Fraction of interior pixels above the surface edge level.
rel_texture         Local standard deviation inside / outside. Same idea,
                    robust to soft focus.
highlight           (97th-pct lightness inside - median lightness of surround)
                    / surround spread. Machined metal throws specular
                    highlights; paint does not.
boundary_grad       Edge energy in the silhouette band. A real part has an
                    occluding contour exactly where CAD says it does.
silhouette_fit      Median gradient projected on the CAD contour normal, after
                    a small local search: geometric, not photometric, evidence.
non_flat            1 - fraction of interior that is flatter than the surround.
chroma_dev          Colour distance (a*,b*) between interior and surround.
"""
from __future__ import annotations
import cv2, numpy as np

CUES = ["rel_struct", "edge_density", "rel_texture", "highlight", "weber",
        "boundary_grad", "silhouette_fit", "non_flat", "chroma_dev"]

# how much each cue is trusted in the fusion
# Trust assigned to each cue, set from its measured single-cue separability.
WEIGHTS = dict(rel_struct=0.9, edge_density=1.1, rel_texture=1.1, highlight=1.3,
               weber=1.2, boundary_grad=1.0, silhouette_fit=1.4, non_flat=0.6,
               chroma_dev=0.9)

# Cues where only a shortfall indicates absence (monotone), versus cues where a
# deviation in either direction is anomalous: a scribbled-over or substituted
# part can carry MORE disorganised texture than the component it replaced.
MONOTONE = {"highlight", "weber", "silhouette_fit", "boundary_grad"}
TWO_SIDED = {"rel_struct", "rel_texture", "edge_density"}


class ImageFeatures:
    """Pre-computed dense feature maps for one image."""

    def __init__(self, bgr: np.ndarray, floor_mask: np.ndarray | None = None):
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        self.L, self.A, self.B = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
        Lb = cv2.GaussianBlur(self.L, (5, 5), 0)
        gx = cv2.Scharr(Lb, cv2.CV_32F, 1, 0) / 16.0
        gy = cv2.Scharr(Lb, cv2.CV_32F, 0, 1) / 16.0
        self.gx, self.gy = gx, gy
        self.gm = cv2.magnitude(gx, gy)
        mu = cv2.boxFilter(self.L, -1, (11, 11))
        self.sd = np.sqrt(np.maximum(cv2.boxFilter(self.L * self.L, -1, (11, 11)) - mu * mu, 0))
        # Sensor/texture noise floor of the inspected object. Without it, a
        # perfectly flat (inpainted) neighbourhood drives the local scale to
        # zero and every ratio explodes.
        sel = floor_mask if floor_mask is not None else np.ones(self.L.shape, bool)
        if sel.sum() < 1000:
            sel = np.ones(self.L.shape, bool)
        self.gm_floor = 0.18 * _robust_scale(self.gm[sel])
        self.sd_floor = 0.18 * _robust_scale(self.sd[sel])
        self.L_floor  = 0.18 * _mad(self.L[sel])


def _mad(v, floor=1e-3):
    v = np.asarray(v, dtype=np.float32)
    return float(max(np.median(np.abs(v - np.median(v))) * 1.4826, floor))


def _robust_scale(v, floor=1e-3):
    """Typical level of a noisy surface statistic: median + 1 robust sigma."""
    v = np.asarray(v, dtype=np.float32)
    med = float(np.median(v))
    return float(max(med + _mad(v, 0.0), floor))


def _contour_normals(comp: np.ndarray, stride: int = 2, k: int = 9):
    cs, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return None, None
    c = max(cs, key=cv2.contourArea).reshape(-1, 2).astype(np.float32)
    n = len(c)
    if n < 2 * k + 4:
        return None, None
    idx = np.arange(n)
    t = c[(idx + k) % n] - c[(idx - k) % n]
    nrm = np.stack([t[:, 1], -t[:, 0]], 1)
    nrm /= (np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-6)
    return c[::stride], nrm[::stride]


def part_masks(comp: np.ndarray, labels: np.ndarray, stencil: int):
    """Interior / silhouette band / surrounding-surface ring."""
    inner = cv2.erode(comp, np.ones((9, 9), np.uint8))
    if inner.sum() < 300:
        inner = comp
    band = (cv2.dilate(comp, np.ones((9, 9), np.uint8)) -
            cv2.erode(comp, np.ones((9, 9), np.uint8))) > 0
    ring = (cv2.dilate(comp, np.ones((51, 51), np.uint8)) -
            cv2.dilate(comp, np.ones((17, 17), np.uint8)))
    ring = (ring > 0) & (labels > 0) & (labels != stencil)
    if ring.sum() < max(400, 0.05 * comp.sum()):
        # structural member: its neighbourhood is the scene, not another part
        ring = (cv2.dilate(comp, np.ones((121, 121), np.uint8)) > 0) & (comp == 0)
    return inner > 0, band, ring


def compute(F: ImageFeatures, comp: np.ndarray, labels: np.ndarray, stencil: int,
            search_radius: int = 14) -> dict:
    ii, bb, rr = part_masks(comp, labels, stencil)
    if ii.sum() < 50 or rr.sum() < 100:
        return {c: np.nan for c in CUES}
    # robust scales: a few strong edges inside the ring must not inflate them
    gs = max(_robust_scale(F.gm[rr]), F.gm_floor)
    ls = max(_robust_scale(F.sd[rr]), F.sd_floor)
    surf_L = float(np.median(F.L[rr])); surf_s = max(_mad(F.L[rr]), F.L_floor)
    surf_ab = np.array([np.median(F.A[rr]), np.median(F.B[rr])])
    ab_s = max((_mad(F.A[rr]) + _mad(F.B[rr])) / 2, F.L_floor)

    out = dict(
        rel_struct   = float(min(F.gm[ii].mean() / gs, 6.0)),
        edge_density = float((F.gm[ii] > gs).mean()),
        rel_texture  = float(min(F.sd[ii].mean() / ls, 6.0)),
        highlight    = float((np.percentile(F.L[ii], 97) - surf_L) / surf_s),
        # Weber contrast: illumination-invariant for a Lambertian surround, so a
        # fastener in shadow is not punished for being dim.
        weber        = float((np.percentile(F.L[ii], 97) - surf_L) / max(surf_L, 1.0)),
        boundary_grad= float(min(F.gm[bb].mean() / gs, 6.0)) if bb.sum() > 30 else np.nan,
        non_flat     = float(1.0 - (F.sd[ii] < np.median(F.sd[rr])).mean()),
        _gs=gs, _ls=ls,
        chroma_dev   = float(np.hypot(np.median(F.A[ii]) - surf_ab[0],
                                      np.median(F.B[ii]) - surf_ab[1]) / ab_s),
    )
    out.pop('_gs', None); out.pop('_ls', None)
    pts, nrm = _contour_normals(comp)
    if pts is None:
        out["silhouette_fit"] = np.nan
    else:
        H, W = F.gm.shape; best = -1.0
        for dy in range(-search_radius, search_radius + 1, 2):
            for dx in range(-search_radius, search_radius + 1, 2):
                xs = np.clip((pts[:, 0] + dx).astype(int), 0, W - 1)
                ys = np.clip((pts[:, 1] + dy).astype(int), 0, H - 1)
                proj = np.abs(F.gx[ys, xs] * nrm[:, 0] + F.gy[ys, xs] * nrm[:, 1]) / gs
                s = float(np.median(np.clip(proj, 0, 1.5)))
                if s > best:
                    best = s
        out["silhouette_fit"] = best
    return out
