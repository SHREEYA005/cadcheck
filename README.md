# CADCheck — CAD-to-Real part verification

**Problem Statement 1** — decide, for every part named in the CAD part-map, whether it is
present in a photograph of the physical assembly.
**Problem Statement 2** — see [`docs/PS2_ARCHITECTURE.md`](docs/PS2_ARCHITECTURE.md) for the
location- and dimension-conformance design.

![pipeline](docs/ps1_pipeline.png)

---

## Result on the supplied data

| | Mode A — CAD only | Mode B — CAD + golden sample |
|---|---|---|
| Part-level decisions | 56 (4 images x 14 testable parts) | 42 (3 test images; the reference *is* the golden) |
| Removed parts correctly flagged | **4 / 4** — 2 `ABSENT`, 2 `UNCERTAIN` | **4 / 4** — all `ABSENT` |
| Missing part wrongly passed as present | **0** | **0** |
| Present parts wrongly called `ABSENT` | **0** | **0** |
| Present parts escalated for review | 1 of 52 | 1 of 38 |
| Confidence: min(present) vs max(removed) | 0.560 vs 0.580 (overlap 0.02) | 0.397 vs 0.254 (margin 0.14) |
| Runtime | ~12 s per 12 MP image, CPU only | ~30 s |

The three supplied test images remove, respectively: a hex nut **and** its washer; a washer
only, leaving the nut; and a nut only, leaving the washer. The last two are the interesting
ones — they require the system to resolve two concentric, touching components independently.

![evaluation](docs/evaluation.png)

---

## The three ideas that make it work

### 1. Observability is decided before presence
Of the 32 parts in the catalogue, this camera view exposes only **14** as coherent regions.
Three have zero stencil pixels at all; fifteen survive only as anti-aliasing slivers a few
pixels wide. A system that tests all 32 will report eighteen false absences on a perfect unit.

CADCheck classifies every part first — `NOT_IN_VIEW`, `OCCLUDED`, `MARGINAL`, `OBSERVABLE` —
and only the last two reach the appearance test. The rest are reported as *not observable from
this view*, which is a different statement from *missing*, and the one an inspector can act on.

### 2. The CAD render is matched on structure, never on appearance
A rendered part and a photographed part share geometry and share nothing else: the CAD here is
dark teal plastic-looking, the real part is grey painted steel with specular highlights.
Registration therefore runs multi-scale ECC on **gradient magnitude** masked to the CAD
silhouette, and every per-part cue is a **ratio against the local parent surface** rather than
an absolute value — so exposure, white balance and paint colour drop out.

Measured registration on this data: ECC 0.48–0.52, residual affine ≈ 32 px translation,
1.8 % scale, 0.5° rotation. That is far from negligible at the 170 px scale of a nut, which is
why it is estimated rather than assumed.

### 3. Identical parts must look identical — in both directions
Each part is compared against its own **peer group**: other visible instances of the same class
(parsed from the part names — `large_washer_1..5`, `M8_nuts_1..6`) *and* of comparable projected
area. Median/MAD statistics tolerate up to half the group being faulty.

The subtlety is that the comparison must be **two-sided** for texture cues. A part that has been
scribbled over does not show *less* texture than its siblings — it shows *more*, and more
disorganised. Treating excess as innocent is what lets a crude cover-up pass. Treating deviation
in either direction as anomalous is what catches it.

---

## Cues

Every cue is measured inside the CAD-predicted region and normalised by a robust statistic of
the surrounding parent surface.

| Cue | What it means physically | Single-cue AUC |
|---|---|---|
| `silhouette_fit` | gradient projected on the CAD contour normal — is there an occluding boundary exactly where CAD says? | 0.98 |
| `weber` | Weber contrast of the brightest 3 % against the surround — illumination-invariant specularity | 0.97 |
| `highlight` | the same in robust-sigma units | 0.96 |
| `edge_density` | fraction of interior above the surface edge level | 0.93 |
| `rel_texture` | local standard deviation inside vs. outside | 0.91 |
| `boundary_grad` | edge energy in the silhouette band | 0.90 |
| `rel_struct` | mean edge energy inside vs. the surface | 0.83 |

No single cue separates the two hardest cases; the fusion does. Two further cues (`non_flat`,
`chroma_dev`) were measured, found uninformative for fasteners, and are reported for diagnostics
but excluded from the decision — except for large structural panels, which get their own cue
subset because a painted sheet-metal box throws no specular highlight and carries no texture.

---

## Honest limitations

- **Thresholds are calibrated on four labelled absences.** They are set from measured cue
  distributions rather than guessed, but four positives is a small sample. `docs/CALIBRATION.md`
  describes how to re-fit them on a production set; the code reads them from one dictionary.
- **TestImage3 sits on the decision boundary** in Mode A (confidence 0.58 against a 0.58
  threshold). It is correctly escalated rather than passed, but the margin is thin. Mode B
  resolves it decisively at 0.25.
- **One false flag**: `large_washer_3`, in deep shadow at the bottom-right of the face, is
  escalated as `UNCERTAIN` on the reference unit. Costs an operator glance; does not pass a defect.
- **Peer normalisation needs peers.** A part that is the only visible instance of its class
  (here `M8_nuts_3`) falls back to absolute evidence with a widened uncertainty band.
- **No metrology.** A single uncalibrated photo cannot yield millimetres. See PS2.

---

## Running it

```bash
pip install -r requirements.txt
# then put the dataset in data/case1/ - see data/README.md

# Mode A — CAD only, the general case
python run_ps1.py \
  --cad   data/case1/FG_00.png \
  --mask  data/case1/Mask_00_00.bmp \
  --parts data/case1/0000.json \
  --image data/case1/BG_00_TestImage.png \
  --out   results/

# Mode B — additionally use a photograph of a known-good unit
python run_ps1.py ... --golden data/case1/BG_00.png
```

Each run writes `<tag>_inspection.png` (the operator view), `<tag>_report.json`
(every cue, z-score and reason per part) and `<tag>_report.csv`.

---

## Layout

```
cadcheck/
  dataio.py          scene loading; part catalogue; class parsing
  registration.py    multi-scale masked ECC; per-part local refinement
  observability.py   what this view can honestly judge
  cues.py            dense feature maps; the seven evidence cues
  decide.py          absolute + peer-relative fusion; thresholds
  differential.py    Mode B golden-reference comparison
  visualize.py       operator report rendering
  pipeline.py        orchestration
run_ps1.py           CLI
docs/                PS2 architecture, calibration notes, figures
results/             generated reports
```

## Reproducing the figures

```bash
python tools/verify_fresh.py      # re-checks every claim in the results table above
python tools/eval_fig.py          # regenerates docs/evaluation.png
python tools/submission_sheet.py  # regenerates results/SUBMISSION_PS1_overview.png
```

## Input data note

The supplied folder names the CAD render `FG_00.png` and the photographs `BG_00*.png`
(foreground / background layers of the AR composite). `Mask_00_00.bmp` is a 4032×3024 BMP whose
**red channel** carries the stencil id, 0–32; `0000.json` maps each id to a part name. The
loader detects the carrying channel automatically rather than hard-coding it.
