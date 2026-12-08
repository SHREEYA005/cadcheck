#!/usr/bin/env python3
"""
CADCheck - Problem Statement 1
Determine, for every part named in the CAD part-map, whether it is present in a
photograph of the physical assembly.

  python run_ps1.py --cad FG_00.png --mask Mask_00_00.bmp --parts 0000.json \
                    --image BG_00_TestImage.png [--golden BG_00.png] --out results/
"""
import argparse, json, os, sys, csv
import cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cadcheck.dataio import load_scene
from cadcheck.pipeline import inspect
from cadcheck.visualize import build_report_image
from cadcheck.decide import PRESENT, ABSENT, UNCERTAIN, NOT_OBSERVABLE


def to_json(result):
    from collections import Counter
    c = Counter(v.status for v in result.verdicts)
    return dict(
        scene=result.scene_name,
        overall="PASS" if c.get(ABSENT, 0) == 0 and c.get(UNCERTAIN, 0) == 0
                else ("REVIEW" if c.get(ABSENT, 0) == 0 else "FAIL"),
        counts=dict(c), runtime_s=round(result.runtime_s, 2),
        registration=dict(ecc=round(result.registration.ecc, 4),
                          quality=result.registration.quality,
                          **{k: round(v, 4) for k, v in result.registration.decompose().items()}),
        parts=[dict(stencil=v.stencil, name=v.name, part_class=v.part_class,
                    status=v.status,
                    confidence=None if not np.isfinite(v.confidence) else round(v.confidence, 4),
                    visible_px=v.region.main_px if v.region else 0,
                    observability=v.region.status if v.region else "",
                    peers_used=v.peers, reason=v.reason,
                    cues={k: (None if not np.isfinite(x) else round(float(x), 4))
                          for k, x in v.cues.items()},
                    top_absence_drivers=[[k, round(z, 2)] for k, z in v.top_drivers()])
               for v in result.verdicts])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cad', required=True); ap.add_argument('--mask', required=True)
    ap.add_argument('--parts', required=True); ap.add_argument('--image', required=True)
    ap.add_argument('--golden', default=None)
    ap.add_argument('--out', default='results'); ap.add_argument('--tag', default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tag = a.tag or os.path.splitext(os.path.basename(a.image))[0]

    scene = load_scene(a.cad, a.mask, a.parts)
    img = cv2.imread(a.image)
    if img is None:
        sys.exit(f"cannot read {a.image}")
    gold = cv2.imread(a.golden) if a.golden else None
    print(f"\nCADCheck  {tag}   ({len(scene.parts)} parts in catalogue)")
    r = inspect(scene, img, tag, golden=gold)

    rep = to_json(r)
    json.dump(rep, open(f"{a.out}/{tag}_report.json", "w"), indent=2)
    with open(f"{a.out}/{tag}_report.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["stencil", "name", "class", "status", "confidence", "visible_px",
                    "observability", "reason"])
        for p in rep["parts"]:
            w.writerow([p["stencil"], p["name"], p["part_class"], p["status"],
                        p["confidence"], p["visible_px"], p["observability"], p["reason"]])
    cv2.imwrite(f"{a.out}/{tag}_inspection.png", build_report_image(r),
                [cv2.IMWRITE_PNG_COMPRESSION, 6])

    print(f"  verdict: {rep['overall']}")
    for v in r.verdicts:
        if v.status in (ABSENT, UNCERTAIN):
            drv = ", ".join(f"{k} z={z:+.1f}" for k, z in v.top_drivers(2))
            print(f"    {v.status:<9} {v.name[:42]:<44} conf={v.confidence:.2f}   {drv}")
    print(f"  wrote {a.out}/{tag}_inspection.png  (+ .json, .csv)")


if __name__ == "__main__":
    main()
