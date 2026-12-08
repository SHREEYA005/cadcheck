"""End-to-end inspection of one photograph against one CAD view."""
from __future__ import annotations
from dataclasses import dataclass
import time
import cv2, numpy as np

from .dataio import Scene, Part
from . import registration as reg_mod
from . import observability as obs_mod
from .cues import ImageFeatures, compute as compute_cues, CUES
from .decide import decide, Verdict, NOT_OBSERVABLE, PRESENT, ABSENT, UNCERTAIN


@dataclass
class InspectionResult:
    scene_name: str
    verdicts: list[Verdict]
    registration: reg_mod.Registration
    labels_warped: np.ndarray
    cad_warped: np.ndarray
    real: np.ndarray
    runtime_s: float

    def by_status(self, s):
        return [v for v in self.verdicts if v.status == s]

    def summary(self):
        from collections import Counter
        return Counter(v.status for v in self.verdicts)


def inspect(scene: Scene, real: np.ndarray | None = None,
            scene_name: str = "", verbose: bool = True,
            golden: np.ndarray | None = None) -> InspectionResult:
    t0 = time.time()
    real = real if real is not None else scene.real
    assert real is not None, "an image under test is required"
    H, W = real.shape[:2]

    # ---- 1. registration -------------------------------------------------
    sil = (scene.mask > 0).astype(np.uint8)
    reg = reg_mod.register(scene.cad, real, sil)
    labels = reg_mod.warp_labels(scene.mask, reg, real.shape)
    cadw = reg_mod.warp_image(scene.cad, reg, real.shape)
    if verbose:
        d = reg.decompose()
        print(f"  registration: ECC={reg.ecc:.3f} ({reg.quality})  "
              f"scale=({d['scale_x']:.4f},{d['scale_y']:.4f}) "
              f"rot={d['rotation_deg']:+.2f}deg t=({d['tx']:+.1f},{d['ty']:+.1f})px")

    # ---- 2. observability ------------------------------------------------
    regions = obs_mod.analyse(labels, [p.stencil for p in scene.parts])
    testable = [p for p in scene.parts if regions[p.stencil].testable]
    if verbose:
        print(f"  observability: {len(testable)}/{len(scene.parts)} parts testable in this view")

    # ---- 3. cues ---------------------------------------------------------
    F = ImageFeatures(real, floor_mask=(labels > 0))
    rows = {}
    for p in testable:
        rows[p.stencil] = compute_cues(F, regions[p.stencil].component, labels, p.stencil)

    # ---- 4. peer-group fusion -------------------------------------------
    cls_of = {p.stencil: p.part_class for p in scene.parts}
    verdicts = []
    for p in scene.parts:
        R = regions[p.stencil]
        if not R.testable:
            verdicts.append(Verdict(p.stencil, p.name, p.part_class, NOT_OBSERVABLE,
                                    float('nan'), {}, power=0.0, region=R,
                                    reason={'NOT_IN_VIEW': 'outside camera view / fully hidden',
                                            'OCCLUDED': 'occluded - no coherent visible region'}
                                           .get(R.status, R.status)))
            continue
        c = rows[p.stencil]
        # Peer group = other visible instances of the same class, restricted to
        # a comparable apparent size. Two criteria, both necessary: the same
        # class means the same component, and a similar projected area means a
        # comparable view of it. If the class has too few visible members we do
        # NOT borrow unrelated parts - a bolt in shadow judged against lit bolts
        # would be condemned unfairly - the decision falls back to absolute
        # evidence with a widened uncertainty band.
        area = max(R.main_px, 1)
        peers = [rows[q] for q in rows
                 if q != p.stencil and cls_of[q] == p.part_class
                 and 0.45 <= regions[q].main_px / area <= 2.2]
        structural = R.main_px > 0.20 * int((labels > 0).sum())
        d = decide(c, peers, R.power, structural=structural)
        verdicts.append(Verdict(p.stencil, p.name, p.part_class, d['status'],
                                d['confidence'], c, z=d['z'],
                                abs_evidence=d['abs_evidence'],
                                rel_evidence=d['rel_evidence'],
                                power=R.power, peers=len(peers),
                                reason=d['reason'], region=R))
    # ---- 5. optional golden-reference refinement -------------------------
    if golden is not None:
        from .differential import align_golden, differential_scores
        from .decide import PRESENT, ABSENT, UNCERTAIN
        ga, gecc = align_golden(golden, real, labels > 0)
        ds = differential_scores(ga, real, labels, regions)
        if verbose:
            print(f"  golden reference aligned (ECC={gecc:.3f}); "
                  f"differential available for {len(ds)} parts")
        for v in verdicts:
            d = ds.get(v.stencil)
            if d is None:
                continue
            v.cues.update({f"gold_{k}": val for k, val in d.items()})
            # agreement with a known-good unit is strong, but it only says
            # "changed", so it sharpens the CAD verdict rather than replacing it
            g = d["agreement"]
            v.confidence = float(np.clip(0.45 * v.confidence + 0.55 * g, 0, 1))
            # the differential is a sharper instrument, so its decision band
            # sits lower and narrower than the CAD-only one
            v.status = (PRESENT if v.confidence >= 0.52 else
                        ABSENT if v.confidence <= 0.33 else UNCERTAIN)
            v.reason += " | golden-reference differential applied"
    return InspectionResult(scene_name or scene.name, verdicts, reg,
                            labels, cadw, real, time.time() - t0)
