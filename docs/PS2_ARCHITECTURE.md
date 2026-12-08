# Problem Statement 2 — Verifying *location* and *dimensions* against CAD

## 1. The step change from PS1

Presence is a **detection** problem: it only asks whether evidence of a component
exists where CAD says it should. Location and dimension are **metrology**
problems, and metrology has a hard precondition that detection does not:

> A measurement is only a measurement if it carries a unit and an uncertainty.

A single uncalibrated photograph cannot produce millimetres. It has no scale, an
unknown projective distortion, and an unknown lens model. Any architecture that
claims to measure dimensions from the PS1 input alone is really reporting
pixels dressed up as millimetres.

So the architecture below is organised around **what each sensing configuration
can honestly deliver**, and it degrades explicitly rather than silently.

| Configuration | Position | Dimension | Typical uncertainty |
|---|---|---|---|
| A. Single uncalibrated photo (PS1 input) | relative only, in units of a reference feature | ratios only | not traceable |
| B. Calibrated monocular + known part plane | in-plane, mm, via homography to the datum plane | in-plane features, mm | 0.1 – 0.3 mm |
| C. Calibrated monocular + CAD 6-DoF pose (render-and-compare) | full 3-D, mm | visible silhouette features | 0.2 – 0.8 mm |
| D. Stereo / structured-light / laser profile | full 3-D | full 3-D, including depth-direction | 10 – 100 µm |

The recommended production target is **C for 100 % of parts, with D on the
characteristics whose tolerance is tighter than ~0.3 mm**.

---

## 2. Architecture

```
                         ┌──────────────────────────── OFFLINE, once per CAD revision
                         │
  CAD (STEP / JT + PMI) ─┤  L1  RECIPE BUILDER
                         │      • tessellate; render nominal view
                         │      • emit RGB + stencil mask + DEPTH + NORMALS
                         │      • per part: 3-D bbox, principal axes, datum
                         │        features (cylinder axes, planes, hole centres)
                         │      • read GD&T / PMI → tolerance per characteristic
                         │      • observability map: which characteristic is
                         │        measurable from which view
                         └──────────► inspection recipe  (versioned, CAD-rev locked)

  ┌─────────────────────────────────── ONLINE, per unit
  │
  │  L0  ACQUISITION          calibrated camera(s), fixtured part, controlled
  │                           diffuse light + optional structured light
  │                           → intrinsics K, distortion, hand–eye, scale bar
  │                                   │
  │  L2  ASSEMBLY POSE        6-DoF pose of the assembly in camera frame
  │                           edge-based render-and-compare + PnP, refined by
  │                           photometric / chamfer ICP
  │                           → T_cam←asm  with covariance; reprojection RMS gate
  │                                   │
  │  L3  PART LOCALISATION    per part, seeded by the recipe:
  │                           2-D: sub-pixel contour alignment (Δx, Δy, Δθ, Δs)
  │                           3-D: ICP of the part mesh onto the depth segment
  │                           → measured part pose + residual + covariance
  │                                   │
  │  L4  FEATURE METROLOGY    sub-pixel edge extraction (Devernay / Steger)
  │                           robust primitive fitting (RANSAC + TLS):
  │                             circles → hole Ø, washer OD/ID
  │                             lines   → flat widths, across-flats of a hex
  │                             planes  → standoff, protrusion, seating gap
  │                           pixels → mm through L0 calibration and L2 depth
  │                                   │
  │  L5  CONFORMANCE          deviation = measured − nominal, in the DATUM frame
  │                           uncertainty budget (GUM) per characteristic
  │                           guard-banded decision (ISO 14253-1):
  │                             fail only when |dev| − U > tolerance
  │                           → PASS / FAIL / INCONCLUSIVE per characteristic
  │                                   │
  │  L6  REPORT + FEEDBACK    deviation heat-map, per-characteristic table,
  │                           SPC trend across units, next-best-view request
  │                           MES / PLM write-back
  └───────────────────────────────────
```

---

## 3. The modules that matter most

### L2 — Assembly pose by render-and-compare
The PS1 pipeline already estimates a 2-D affine between the CAD render and the
photograph. For metrology that is not enough: an affine cannot represent
perspective, so it absorbs real part deviations into a global fit and hides
them.

Replace it with a 6-DoF pose solve:

1. Initialise from the PS1 affine (or from a learned 6-D pose estimator).
2. Render the CAD at the current pose; extract silhouette and crease edges with
   their expected orientations.
3. Match each rendered edge point to the nearest photo edge **of compatible
   orientation** along its normal.
4. Minimise, over the pose `ξ ∈ se(3)`, a robust (Huber) sum of point-to-line
   distances, using the analytic Jacobian of the projection.
5. Iterate coarse-to-fine; report the pose covariance from the Hessian.

**Gate:** if the residual RMS exceeds a threshold, the unit is rejected for
*re-fixturing*, not reported as out-of-tolerance. Confusing a bad pose with a
bad part is the dominant failure mode of naive systems.

### L3 — Separating "part moved" from "assembly moved"
Deviations must be expressed in the **datum reference frame** defined by the
drawing, not the camera frame. After L2, the assembly datum is known, so each
part's measured pose is converted into datum coordinates before comparison.
Without this, tilting the fixture by 1° reads as every bolt being displaced.

### L4 — Why sub-pixel matters
At 4032 px across a ~250 mm field the sampling is ≈ 62 µm/px. A whole-pixel edge
estimate therefore quantises every dimension to 62 µm, and a hex across-flats
measurement built from two such edges carries ≈ 90 µm of quantisation noise
alone. Devernay sub-pixel refinement reaches ≈ 0.1–0.2 px, i.e. 6–12 µm, which
moves the error budget off quantisation and onto calibration and focus — where
it belongs and where it can be controlled.

### L5 — Guard-banded decisions
A measured deviation of 0.48 mm against a 0.50 mm tolerance is **not** a pass if
the expanded uncertainty is 0.1 mm. Following ISO 14253-1, the acceptance zone
is reduced by the uncertainty:

```
accept  if  |deviation| + U ≤ T
reject  if  |deviation| − U > T
else        INCONCLUSIVE  → escalate / re-measure with configuration D
```

This is the metrological analogue of the `UNCERTAIN` state already used in PS1,
and it is what keeps the system from either shipping defects or scrapping good
parts on noise.

### Observability, again
The PS1 observability analysis carries straight over and becomes more important:
a characteristic can be *visible* yet *unmeasurable*. A hole seen at 70° of
obliquity projects to an ellipse whose minor axis is poorly conditioned; its
diameter estimate has several times the uncertainty of a frontal view. The
recipe therefore stores, per characteristic, the **viewing-angle validity cone**,
and L5 marks anything outside it as `NOT_MEASURABLE_FROM_THIS_VIEW` and asks L6
for a next-best view rather than reporting a number nobody should trust.

---

## 4. What is reused from the PS1 implementation

| PS1 component | Role in PS2 |
|---|---|
| Stencil-mask part indexing | unchanged — the part-to-pixel map is the recipe backbone |
| Observability analysis | extended from "testable" to "measurable", with validity cones |
| Multi-scale ECC registration | initialiser for the 6-DoF pose solve |
| Per-part local contour search | already returns (Δx, Δy); becomes the raw positional measurement |
| Evidence fusion + UNCERTAIN state | becomes the guard-banded conformance decision |
| Report / overlay renderer | becomes the deviation heat-map |

The per-part local search in `registration.refine_part()` already emits the
pixel offset between where CAD puts a part and where the photograph finds it.
In PS1 that offset is only used to make the presence test robust; in PS2 it is
the measurement. The step from one to the other is calibration and
uncertainty, not a new pipeline.

---

## 5. Failure modes and the mitigations designed in

| Failure mode | Mitigation |
|---|---|
| Global pose error absorbed as part deviation | residual gate at L2; pose covariance propagated into every part's uncertainty |
| Specular highlight read as an edge | cross-polarised illumination; multi-exposure fusion; orientation-consistent edge matching |
| Occluded characteristic measured anyway | validity cones; `NOT_MEASURABLE` state; next-best-view planning |
| CAD revision drift | recipe is locked to a CAD revision hash; mismatch halts the line |
| Thermal / lens drift over a shift | periodic re-calibration with an on-fixture scale artefact; SPC on the artefact itself |
| Deviation within noise reported as a defect | ISO 14253-1 guard banding |
