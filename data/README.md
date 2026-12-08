# Input data

The inspection dataset is **not redistributed in this repository** — it belongs to the party
that set the exercise. Place it here as:

```
data/case1/
  FG_00.png              CAD render                      4032 x 3024
  BG_00.png              photograph of a known-good unit 4032 x 3024
  BG_00_TestImage.png    unit with a nut and washer removed
  BG_00_TestImage2.png   unit with the washer removed, nut left in place
  BG_00_TestImage3.png   unit with the nut painted over, washer intact
  Mask_00_00.bmp         stencil mask; the part id is in the RED channel, 0-32
  0000.json              {"<assembly>": [{"NodeId":..,"Name":..,"StencilValue":..}, ...]}
```

Nothing is hard-coded to these filenames — `run_ps1.py` takes each path as an argument, and
`cadcheck/dataio.py` detects which channel of the mask carries the stencil ids rather than
assuming red.
