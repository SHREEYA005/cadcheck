"""Dataset loading and the part catalogue."""
from __future__ import annotations
import json, re, os
from dataclasses import dataclass, field
import cv2, numpy as np


@dataclass
class Part:
    stencil: int
    name: str
    node_id: int = 0

    @property
    def part_class(self) -> str:
        """Semantic class used for peer-group normalisation.

        'large_washer_3'                              -> 'large_washer'
        'M10_nuts_2'                                  -> 'M10_nuts'
        'hex nut style 1 gradeab_iso-7_BRep_1.019'    -> 'hex nut style 1 gradeab_iso-7_BRep'
        """
        n = self.name.strip()
        n = re.sub(r"[._-]?\d+(\.\d+)?$", "", n)      # trailing index / revision
        n = re.sub(r"_+$", "", n)
        return n or self.name


@dataclass
class Scene:
    """One CAD view: render + stencil mask + part catalogue, plus real photo(s)."""
    cad: np.ndarray                     # CAD render, BGR
    mask: np.ndarray                    # stencil label image, uint8/uint16
    parts: list[Part]
    real: np.ndarray | None = None      # photograph under test, BGR
    name: str = ""
    meta: dict = field(default_factory=dict)

    @property
    def by_stencil(self) -> dict[int, Part]:
        return {p.stencil: p for p in self.parts}


def _read_mask(path: str) -> np.ndarray:
    """Stencil masks store the part id in a single channel; find and return it."""
    m = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if m is None:
        raise FileNotFoundError(path)
    if m.ndim == 2:
        return m
    # pick the channel that actually carries the labels
    spread = [len(np.unique(m[:, :, c])) for c in range(m.shape[2])]
    return m[:, :, int(np.argmax(spread))]


def load_partmap(path: str) -> list[Part]:
    raw = json.load(open(path))
    entries = raw if isinstance(raw, list) else list(raw.values())[0]
    return [Part(stencil=int(e["StencilValue"]), name=str(e["Name"]),
                 node_id=int(e.get("NodeId", 0))) for e in entries]


def load_scene(cad_path: str, mask_path: str, json_path: str,
               real_path: str | None = None, name: str = "") -> Scene:
    cad = cv2.imread(cad_path)
    if cad is None:
        raise FileNotFoundError(cad_path)
    mask = _read_mask(mask_path)
    parts = load_partmap(json_path)
    real = cv2.imread(real_path) if real_path else None
    if real_path and real is None:
        raise FileNotFoundError(real_path)
    if real is not None and real.shape[:2] != cad.shape[:2]:
        real = cv2.resize(real, (cad.shape[1], cad.shape[0]))
    if mask.shape[:2] != cad.shape[:2]:
        mask = cv2.resize(mask, (cad.shape[1], cad.shape[0]),
                          interpolation=cv2.INTER_NEAREST)
    return Scene(cad=cad, mask=mask, parts=parts, real=real,
                 name=name or os.path.basename(real_path or cad_path))
