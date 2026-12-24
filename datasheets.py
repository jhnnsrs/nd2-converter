"""What the makers' data sheets say of the parts NIS-Elements names, where the file does not.

A value stands here only with a document for exactly that part. It fills a gap, is marked
``ASSUMED`` with the document as its reason, and never replaces what the file says. Left out,
though it would be easy to guess:

- a "Kinetix": its data sheet has 3200 pixels across, the Kinetix22's 2400, and the files, which
  say neither, read out 2400;
- an "Andor Zyla": sold with 2048 and with 2560 pixels across;
- what dims the lasers of an A1: an AOTF in an LU-N3/LU-N4 unit, "AO device or drive current"
  in an LU4A, and no file says which unit it was;
- the tube lens the objectives are made for: no path has one, so it would only make the
  magnification look less sure than the engraved one is.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from mikro.api.schema import KnownBy, NominalBasisInput


@dataclass(frozen=True)
class Sheet:
    """What one document says of one part, under the names mikro has for it."""

    source: str
    says: Mapping[str, Any] = field(default_factory=dict)


def filled(known: Mapping[str, Any], sheet: Sheet | None) -> dict[str, Any]:
    """The nominal values the file states, and those only the sheet has, with their basis."""
    stated = {name: value for name, value in known.items() if value is not None}
    if sheet is None:
        return stated
    added = {name: value for name, value in sheet.says.items() if name not in stated}
    if not added:
        return stated
    basis = tuple(
        NominalBasisInput(of=_camel(name), known_by=KnownBy.ASSUMED, reason=sheet.source)
        for name in added
    )
    return {**stated, **added, "basis": basis}


def _camel(name: str) -> str:
    first, *rest = name.split("_")
    return first + "".join(each.title() for each in rest)


def _chip(source: str, pixel_um: float, width: int, height: int) -> Sheet:
    return Sheet(source, {"pixel_size": f"{pixel_um:g} um", "width": width, "height": height})


_IXON = "Andor's brochure of the iXon cameras"
#: By how NIS begins or ends the camera's name.
_CAMERAS: tuple[tuple[str, float, Sheet], ...] = tuple(
    (name, pixel_um, _chip(source, pixel_um, width, height))
    for name, pixel_um, width, height, source in (
        (r"Flash4\.0, ", 6.5, 2048, 2048, "Hamamatsu's technical note on the ORCA-Flash4.0 V2 and V3"),
        (r"Fusion, ", 6.5, 2304, 2304, "Hamamatsu's product page of the ORCA-Fusion C14440-20UP"),
        (r"ORCA-R2, ", 6.45, 1344, 1024, "the ORCA-R2 C10600-10B's specifications, as its distributor lists them"),
        (r"Andor DU-897 ", 16, 512, 512, _IXON),
        (r"Andor DU-888 ", 13, 1024, 1024, _IXON),
        (r"(Camera )?Nikon DS-Qi2$", 7.3, 4908, 3264, "Nikon's specifications of the DS-Qi2"),
        (r"(Color Camera )?Nikon DS-Fi3$", 2.4, 2880, 2048, "Nikon's brochure of the Digital Sight cameras"),
        (r"QImaging Retiga 2000R\b", 7.4, 1600, 1200, "the Retiga 2000R's specifications, as its distributor lists them"),
    )
)


def camera_sheet(name: str | None, pixel_um: float | None) -> Sheet | None:
    """The sheet of this camera; none if the file's own pixel says that it is another."""
    for pattern, sold_um, sheet in _CAMERAS:
        if re.match(pattern, name or ""):
            return sheet if pixel_um is None or abs(pixel_um - sold_um) < 0.02 else None
    return None


_BROCHURE = "Nikon's brochure of the CFI60 objectives (2CE-MPHH-2)"
#: The aperture, the free working distance in mm, and where that is written. A correction ring
#: moves it a little: it is the middle one.
_OBJECTIVES: Mapping[str, tuple[float, float, str]] = {
    "Plan Fluor 10x Ph1 DLL": (0.3, 16.0, _BROCHURE),
    "Plan Fluor 40x Oil DIC H N2": (1.3, 0.2, _BROCHURE),
    "Plan Fluor 100x Oil Ph3 DLL": (1.3, 0.16, _BROCHURE),
    "Plan Apo λ 4x": (0.2, 20.0, _BROCHURE),
    "Plan Apo λ 10x": (0.45, 4.0, _BROCHURE),
    "Plan Apo λ 40x Ph2 DM": (0.95, 0.21, _BROCHURE),
    "Plan Apo λ 60x": (0.95, 0.15, _BROCHURE),
    "Plan Apo VC 20x DIC N2": (0.75, 1.0, _BROCHURE),
    "Plan Apo VC 100x Oil DIC N2": (1.4, 0.13, _BROCHURE),
    "Apo TIRF 100x Oil DIC N2": (1.49, 0.12, _BROCHURE),
    "Plan Apo Lambda S 40XC Sil": (1.25, 0.3, "Nikon's objective selector, MRD73400"),
}


def objective_sheet(name: str | None, aperture: float | None) -> Sheet | None:
    """The sheet of the objective of exactly this name and aperture."""
    # One file has the prism of its slot twice: "DIC N2 DIC N2".
    found = _OBJECTIVES.get(re.sub(r"( DIC N2)\1$", r"\1", " ".join((name or "").split())))
    if found is None or aperture is None or abs(aperture - found[0]) > 0.005:
        return None
    return Sheet(found[2], {"working_distance": f"{found[1]:g} mm"})


def lamp_sheet(name: str | None) -> Sheet | None:
    if name == "Sola":
        return Sheet("Nikon's specifications of the Sola: five solid-state sources", {"lamp_type": "solid-state"})
    return None
