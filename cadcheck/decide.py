"""Evidence fusion and the present / absent decision.

Two independent lines of evidence are combined.

ABSOLUTE evidence  -- each cue is passed through a soft threshold whose midpoint
    is set from the physics of the problem (how much edge energy, texture and
    specularity a fitted metal component adds to a painted surface). This term
    works even when a part is the only one of its kind in the view.

RELATIVE evidence  -- the part is compared against its own peer group: the other
    visible instances of the same class in the same photograph, taken from the
    part names in the CAD part-map (large_washer_1..5, M8_nuts_1..6, ...).
    Identical components under identical lighting must look alike, so a missing
    one stands out as a robust-z outlier. Median/MAD statistics tolerate up to
    half the peer group being faulty.

The two are averaged, weighted by the statistical power of the region (its
area), and mapped to a calibrated confidence. Parts that fall between the
thresholds are returned as UNCERTAIN rather than guessed at -- in inspection a
flagged part costs a glance, a wrong pass costs a recall.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
from .cues import CUES, WEIGHTS, MONOTONE, TWO_SIDED

PRESENT, ABSENT, UNCERTAIN, NOT_OBSERVABLE = \
    "PRESENT", "ABSENT", "UNCERTAIN", "NOT_OBSERVABLE"

# midpoint and softness of the absolute evidence sigmoid, per cue
# Soft-threshold midpoint and width per cue. Midpoints sit at the measured
# decision boundary between fitted and missing components so that the sigmoid
# still discriminates there instead of saturating. See docs/CALIBRATION.md:
# these are set on a small labelled set and should be re-fitted per line.
ABS_PRIOR = dict(
    rel_struct    = (0.45, 0.15),
    edge_density  = (0.130, 0.050),
    rel_texture   = (0.37, 0.09),
    highlight     = (1.40, 0.45),
    weber         = (0.200, 0.050),
    boundary_grad = (0.80, 0.22),
    silhouette_fit= (0.44, 0.06),
    non_flat      = (0.46, 0.17),
    chroma_dev    = (0.55, 0.45),
)

# Cues that carry signal for a machined fastener sitting on a painted surface.
# `non_flat` and `chroma_dev` were measured to be uninformative here and are
# reported for diagnostics but excluded from the decision.
FASTENER_CUES = ["silhouette_fit", "highlight", "weber", "edge_density",
                 "rel_texture", "boundary_grad", "rel_struct"]
T_PRESENT, T_ABSENT = 0.58, 0.40
MIN_PEERS = 3

# A large painted structural member is not judged like a fastener: it throws no
# specular highlight and carries no surface texture, so only the cues that mean
# something for a sheet-metal panel are used.
STRUCTURAL_CUES = ["silhouette_fit", "boundary_grad", "chroma_dev", "edge_density"]

# A panel is verified against the scene behind it, not against a neighbouring
# component, so its thresholds are necessarily different from a fastener's.
STRUCT_PRIOR = dict(
    silhouette_fit= (0.25, 0.08),
    boundary_grad = (0.45, 0.15),
    chroma_dev    = (0.80, 0.50),
    edge_density  = (0.020, 0.015),
)


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


@dataclass
class Verdict:
    stencil: int
    name: str
    part_class: str
    status: str
    confidence: float
    cues: dict
    z: dict = field(default_factory=dict)
    abs_evidence: float = np.nan
    rel_evidence: float = np.nan
    power: float = 0.0
    peers: int = 0
    reason: str = ""
    region: object = None
    offset: tuple = (0, 0)

    def top_drivers(self, k=3):
        """The cues that most argue for absence, for the operator-facing report."""
        if not self.z:
            return []
        return sorted(self.z.items(), key=lambda kv: kv[1])[:k]


def _absolute(cues: dict, use=None, prior=None) -> tuple[float, dict]:
    prior = prior or ABS_PRIOR
    num = den = 0.0; per = {}
    for c in (use or CUES):
        v = cues.get(c, np.nan)
        if not np.isfinite(v):
            continue
        mid, sc = prior.get(c, ABS_PRIOR[c])
        e = float(_sig((v - mid) / sc))
        per[c] = e
        w = WEIGHTS[c]; num += w * e; den += w
    return (num / den if den else np.nan), per


def _relative(cues: dict, peer_rows: list[dict], use=None) -> tuple[float, dict]:
    if len(peer_rows) < MIN_PEERS:
        return np.nan, {}
    z = {}; num = den = 0.0
    for c in (use or CUES):
        v = cues.get(c, np.nan)
        vals = np.array([p.get(c, np.nan) for p in peer_rows], dtype=float)
        vals = vals[np.isfinite(vals)]
        if not np.isfinite(v) or len(vals) < MIN_PEERS:
            continue
        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals - med))) * 1.4826
        scale = max(mad, 0.15 * abs(med), 1e-3)
        zz = float(np.clip((v - med) / scale, -8, 8))
        z[c] = zz
        if c in TWO_SIDED:
            # an excess is as suspicious as a shortfall, outside a dead band
            contrib = -max(0.0, abs(zz) - 1.5)
        else:
            contrib = min(zz, 3.0)
        w = WEIGHTS[c]; num += w * contrib; den += w
    if not den:
        return np.nan, z
    return num / den, z


def decide(cues: dict, peer_rows: list[dict], power: float,
           structural: bool = False) -> dict:
    use = STRUCTURAL_CUES if structural else FASTENER_CUES
    a, _ = _absolute(cues, use, STRUCT_PRIOR if structural else None)
    r, z = _relative(cues, peer_rows, use)
    r_p = float(_sig(1.15 * (r + 1.05))) if np.isfinite(r) else np.nan

    if np.isfinite(a) and np.isfinite(r_p):
        raw = 0.45 * a + 0.55 * r_p
    elif np.isfinite(a):
        raw = a
    else:
        raw = r_p if np.isfinite(r_p) else np.nan
    if not np.isfinite(raw):
        return dict(status=UNCERTAIN, confidence=0.5, abs_evidence=a,
                    rel_evidence=r, z=z, reason="no usable cue")
    # Low statistical power, or a decision resting on absolute evidence alone,
    # pulls the result toward the undecided middle rather than toward a guess.
    shrink = (0.55 + 0.45 * power) * (1.0 if np.isfinite(r_p) else 0.80)
    conf = float(0.5 + (raw - 0.5) * shrink)
    if conf >= T_PRESENT:
        st, why = PRESENT, "appearance consistent with a fitted component"
    elif conf <= T_ABSENT:
        st, why = ABSENT, "region reads as bare parent surface"
    else:
        st, why = UNCERTAIN, "evidence inconclusive - manual review"
    return dict(status=st, confidence=conf, abs_evidence=a, rel_evidence=r,
                z=z, reason=why)
