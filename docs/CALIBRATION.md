# Calibrating CADCheck for a new line

Everything tunable lives in two dictionaries.

## 1. `cadcheck/decide.py` — `ABS_PRIOR`

One `(midpoint, width)` per cue. The midpoint is the cue value at which a part is equally likely
present or absent; the width is the softness of that transition.

**Procedure**

1. Collect photographs of units with known build state — ideally 30+ absences spread across part
   classes, lighting positions and shifts.
2. Run `python src/dump_cues.py` (adapted to the new paths) to emit `out/cues.csv`.
3. For each cue compute the present/absent distributions and set
   `midpoint = (median_absent + 5th-percentile_present) / 2`,
   `width ≈ (5th-percentile_present − median_absent) / 3`.
4. Re-run and check that no absence lands above `T_PRESENT`. Prefer extra `UNCERTAIN` escalations
   to any false pass: an escalation costs seconds, a false pass costs a recall.

## 2. `cadcheck/cues.py` — `WEIGHTS`

Trust per cue. Set each to the cue's measured single-cue AUC rescaled to roughly 0.5–1.5. A cue
below AUC 0.6 on your data should be moved out of `FASTENER_CUES` entirely rather than
down-weighted.

## 3. Decision thresholds

`T_PRESENT = 0.58`, `T_ABSENT = 0.40` in `decide.py`; Mode B uses `0.52 / 0.33` in
`pipeline.py` because the differential is a sharper instrument.

Choose them from the operating curve, not by eye: plot escalation rate against missed-defect
rate over the labelled set and pick the point where the escalation load is what the cell can
absorb. On the supplied four-image set the present/absent confidence distributions overlap by
0.02 in Mode A and are separated by 0.14 in Mode B.

## 4. Observability thresholds

`observability.analyse(min_main_px=1200, marginal_px=4000)` are in pixels and therefore depend
on sensor resolution and standoff. Scale them with the square of the pixels-per-millimetre ratio
when the station changes.

## 5. What not to tune

The robust scales (`_robust_scale`, `_mad`) and the noise floors in `ImageFeatures` are
structural, not tuning knobs. Lowering the floors reintroduces the divide-by-near-zero behaviour
that makes a perfectly flat inpainted region score as *infinitely* textured.
