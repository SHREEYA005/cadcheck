"""Observability analysis.

A part that the camera cannot see must never be reported as missing. Before any
appearance test runs, every part in the catalogue is classified by how much of
it the CAD view actually exposes:

  NOT_IN_VIEW    zero stencil pixels - outside the frustum or fully occluded
  OCCLUDED       only anti-aliasing slivers survive; no coherent region to test
  MARGINAL       a small but coherent region; testable with reduced confidence
  OBSERVABLE     a region large enough for a reliable appearance test
"""
from __future__ import annotations
from dataclasses import dataclass
import cv2, numpy as np

NOT_IN_VIEW, OCCLUDED, MARGINAL, OBSERVABLE = \
    "NOT_IN_VIEW", "OCCLUDED", "MARGINAL", "OBSERVABLE"


@dataclass
class PartRegion:
    stencil: int
    status: str
    total_px: int
    n_components: int
    main_px: int
    bbox: tuple
    solidity: float
    component: np.ndarray | None = None    # uint8 mask of the main component

    @property
    def testable(self) -> bool:
        return self.status in (OBSERVABLE, MARGINAL)

    @property
    def power(self) -> float:
        """Statistical power of the appearance test, 0..1 (area-driven)."""
        if not self.testable:
            return 0.0
        return float(np.clip(np.log10(max(self.main_px, 1) / 400.0) / 2.0, 0.15, 1.0))


def analyse(mask: np.ndarray, stencils, min_main_px: int = 1200,
            marginal_px: int = 4000) -> dict[int, PartRegion]:
    out = {}
    for sv in stencils:
        bm = (mask == sv).astype(np.uint8)
        total = int(bm.sum())
        if total == 0:
            out[sv] = PartRegion(sv, NOT_IN_VIEW, 0, 0, 0, (0, 0, 0, 0), 0.0)
            continue
        n, lab, st, _ = cv2.connectedComponentsWithStats(bm, 8)
        i = 1 + int(np.argmax(st[1:, 4]))
        main = int(st[i, 4]); bbox = tuple(int(v) for v in st[i, :4])
        comp = (lab == i).astype(np.uint8)
        cs, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hull_a = cv2.contourArea(cv2.convexHull(cs[0])) if cs else 0
        sol = float(main / hull_a) if hull_a > 0 else 0.0
        if main < min_main_px:
            status, comp = OCCLUDED, None
        elif main < marginal_px:
            status = MARGINAL
        else:
            status = OBSERVABLE
        out[sv] = PartRegion(sv, status, total, n - 1, main, bbox, sol, comp)
    return out
