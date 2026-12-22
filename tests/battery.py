"""Holds what this converter sends against Bio-Formats' own reading of the same file.

Both are reduced to the same facts: one record per image, in units a person reads. ``sent``
runs the whole action against a recording client, so what is checked is what mikro is given.
``bioformats`` reads an OME-XML Bio-Formats wrote; `make_golden.py` keeps those facts in
``tests/golden``. Shared, as it is, with the sibling converter.
"""

import datetime
import hashlib
import math
import os
import re
import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

Facts = dict[str, Any]

#: Micrometers per unit, and milliseconds per unit.
UM = {"m": 1e6, "mm": 1e3, "um": 1.0, "µm": 1.0, "μm": 1.0, "nm": 1e-3}
MS = {"s": 1e3, "ms": 1.0, "us": 1e-3, "µs": 1e-3, "μs": 1e-3}
OME = "{http://www.openmicroscopy.org/Schemas/OME/2016-06}"


def quantity(value: Any, units: dict[str, float]) -> float | None:
    """A quantity as the client dumps it (``"12.5 um"``), in this table's base unit."""
    if value is None:
        return None
    match = re.match(r"\s*(-?[\d.]+(?:e[-+]?\d+)?)\s*(\S+)", str(value))
    return float(match[1]) * units[match[2]] if match and match[2] in units else None


def plane(array: Any) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()[:16]


# --- what the converter sends ----------------------------------------------------------------


class _Space:
    def __init__(self, name: str, placed: dict[str, Any]) -> None:
        self.id = self.name = name
        self.placed = placed

    def register(self, dataset: Any, **placement: Any) -> None:
        self.placed[dataset.name] = placement


class _Dataset:
    def __init__(self, name: str, data: Any) -> None:
        self.id = self.name = name
        self.axis_names = [str(dim) for dim in data.dims]
        self.intrinsic_system = SimpleNamespace(id=name, name=name)

    def lens(self, **window: Any) -> Any:
        return SimpleNamespace(id=f"{self.name}{window}", dataset=self)


class _Client:
    """Takes everything the action sends and keeps the datasets."""

    def __init__(self) -> None:
        self.images: list[Facts] = []

    def create_array_dataset(self, data: Any, name: str, anchors: Any, **_: Any) -> _Dataset:
        first = data.isel({dim: 0 for dim in data.dims if dim not in ("y", "x")})
        last = data.isel({dim: -1 for dim in data.dims if dim not in ("y", "x")})
        self.images.append(
            {
                "name": name,
                "size": {str(dim): int(size) for dim, size in data.sizes.items()},
                "dtype": str(data.dtype),
                "planes": [plane(first), plane(last)],
                "anchors": [anchor.model_dump(mode="json", exclude_none=True) for anchor in anchors],
            }
        )
        return _Dataset(name, data)

    def create_scene(self, name: str = "", **_: Any) -> Any:
        return SimpleNamespace(id=name, name=name, world_coordinate_system=SimpleNamespace(id="w", name="w"))

    def __getattr__(self, name: str) -> Callable[..., Any]:
        return lambda *_, **__: SimpleNamespace(id=name, name=name)


def _elements(anchor: Facts, kind: str) -> Iterator[Facts]:
    """The elements of a kind on the anchor's light path, what each was sold as and set to beside its own fields."""
    path = (anchor.get("microscope") or {}).get("light_path") or {}
    waiting = list(path.get("elements", []))
    while waiting:
        element = waiting.pop(0)
        waiting += [element[held] for held in ("active", "holds") if element.get(held)]
        if element["kind"] == kind:
            yield {**element, **(element.get("nominal") or {}), **(element.get("config") or {})}


def _setting(anchor: Facts, name: str, *, device: str = "") -> Any:
    for entry in (anchor.get("microscope") or {}).get("devices", []):
        for setting in entry["settings"]:
            if setting["name"] == name and entry["label"].startswith(device):
                return next((setting[slot] for slot in ("quantity", "number", "text") if slot in setting), None)
    return None


def _channel(anchor: Facts) -> Facts:
    spectrum = (anchor.get("microscope") or {}).get("channel") or {}
    pinhole = next(_elements(anchor, "PINHOLE"), {})
    camera = next(_elements(anchor, "CCD"), {})
    return {
        "name": (anchor.get("label") or {}).get("label"),
        "emission_nm": _nm(quantity(spectrum.get("emission"), UM)),
        "excitation_nm": _nm(quantity(spectrum.get("excitation") or _setting(anchor, "excitation"), UM)),
        "exposure_ms": quantity(camera.get("exposure") or _setting(anchor, "exposure"), MS),
        "pinhole_um": quantity(pinhole.get("diameter"), UM),
    }


def _nm(micrometers: float | None) -> float | None:
    return None if micrometers is None else micrometers * 1e3


def _facts(image: Facts, placement: Facts) -> Facts:
    whole = next((a for a in image["anchors"] if not a["axis_anchors"]), {})
    channels = {
        a["axis_anchors"][0]["value"]: a for a in image["anchors"] if [x["axis"] for x in a["axis_anchors"]] == ["c"]
    }
    objective, stage = (
        next((e for a in (whole, *channels.values()) for e in _elements(a, kind)), {}) for kind in ("OBJECTIVE", "STAGE")
    )
    position = stage.get("position") or {}
    window = whole.get("acquisition_window")
    scale = placement.get("scale") or {}
    return {
        "name": image["name"],
        "size": {axis: image["size"].get(axis, 1) for axis in "tczyx"},
        "dtype": image["dtype"],
        "planes": image["planes"],
        "pixel_um": {axis: scale.get(axis) for axis in "zyx" if image["size"].get(axis, 1) > 1},
        "objective": {
            "magnification": objective.get("magnification"),
            "na": objective.get("numerical_aperture"),
            "immersion": objective.get("immersion"),
        },
        "stage_um": {axis: quantity(position.get(axis), UM) for axis in "xy"},
        "start": window["start"] if window else None,
        "spectral_nm": [
            None if (value := quantity(_setting(whole, f"{scan}-scan-{end}"), UM)) is None else round(value * 1e3, 6)
            for scan in ("emission", "excitation")
            for end in ("start", "step")
        ],
        "channels": [_channel(channels[index]) for index in sorted(channels)],
    }


def sent(action: Callable[..., Any], module: Any, path: Path, monkeypatch: Any, scratch: Path) -> list[Facts]:
    """Every image the action sends for a file, in the order it sends them."""
    placed: dict[str, Any] = {}
    client = _Client()
    monkeypatch.setattr(module, "space_3d", lambda mikro, name, **_: _Space(name, placed))
    monkeypatch.setenv("MIKRO_SCRATCH_DIR", str(scratch))

    def download(target: str) -> str:
        os.symlink(path.resolve(), target)
        return target

    file = SimpleNamespace(name=path.name, id="1", store=SimpleNamespace(download=download))
    action(file, client, SimpleNamespace(progress=lambda *_: None), snapshot=False)
    return [_facts(image, placed.get(image["name"], {})) for image in client.images]


# --- what Bio-Formats reads ------------------------------------------------------------------


def _number(element: ET.Element | None, name: str, units: dict[str, float] | None = None) -> float | None:
    """An attribute in this table's base unit; None when absent, or in a unit that is none."""
    if element is None or element.get(name) is None:
        return None
    value = float(element.get(name) or "nan")
    if not math.isfinite(value):
        return None
    if units is None:
        return value
    factor = units.get(element.get(f"{name}Unit") or ("µm" if units is UM else "s"))
    return None if factor is None else value * factor


def bioformats(xml: str, planes: list[list[str]]) -> list[Facts]:
    """The facts of every image in an OME-XML; ``planes``: each image's first and last plane."""
    root = ET.fromstring(xml)
    objectives = {o.get("ID"): o for i in root.iter(f"{OME}Instrument") for o in i.iter(f"{OME}Objective")}
    found = []
    for image, hashes in zip(root.findall(f"{OME}Image"), planes, strict=True):
        pixels = image.find(f"{OME}Pixels")
        assert pixels is not None
        settings = image.find(f"{OME}ObjectiveSettings")
        objective = objectives.get(settings.get("ID")) if settings is not None else None
        frames = pixels.findall(f"{OME}Plane")
        first = frames[0] if frames else None
        channels = []
        for index, channel in enumerate(pixels.findall(f"{OME}Channel")):
            frame = next((f for f in frames if f.get("TheC") == str(index)), None)
            pinhole = _number(channel, "PinholeSize", UM)
            channels.append(
                {
                    # Leica's dye names carry their database's.
                    "name": (channel.get("Name") or "").removeprefix("Leica/") or None,
                    "samples": int(channel.get("SamplesPerPixel") or 1),
                    "emission_nm": _nm(_number(channel, "EmissionWavelength", UM | {"": 1e-3})),
                    "excitation_nm": _nm(_number(channel, "ExcitationWavelength", UM)),
                    "exposure_ms": _number(frame, "ExposureTime", MS),
                    # It writes 0 or -1 for none.
                    "pinhole_um": pinhole if pinhole and pinhole > 0 else None,
                }
            )
        date = image.find(f"{OME}AcquisitionDate")
        size = {axis: int(pixels.get(f"Size{axis.upper()}") or 1) for axis in "tczyx"}
        found.append(
            {
                "name": image.get("Name"),
                "size": size,
                "dtype": {"float": "float32", "double": "float64"}.get(pixels.get("Type") or "", pixels.get("Type")),
                "planes": hashes,
                "pixel_um": {
                    axis: _number(pixels, f"PhysicalSize{axis.upper()}", UM) for axis in "zyx" if size[axis] > 1
                },
                "objective": {
                    "magnification": _number(objective, "NominalMagnification")
                    or _number(objective, "CalibratedMagnification"),
                    "na": _number(objective, "LensNA"),
                    "immersion": (objective.get("Immersion") or "").upper() or None if objective is not None else None,
                },
                "stage_um": {axis: _number(first, f"Position{axis.upper()}", UM) for axis in "xy"},
                "start": date.text if date is not None else None,
                "channels": channels,
            }
        )
    return found


# --- the comparison ---------------------------------------------------------------------------


def _same(ours: Any, theirs: Any, relative: float, absolute: float = 0.0) -> bool:
    return ours is not None and math.isclose(ours, theirs, rel_tol=relative, abs_tol=absolute)


def disagreements(ours: Facts, theirs: Facts) -> dict[str, str]:
    """What Bio-Formats states and the converter does not, by field. A fact only we have is no disagreement."""
    out: dict[str, str] = {}

    def say(field: str, mine: Any, wanted: Any) -> None:
        out[field] = f"{mine!r}, not {wanted!r}"

    for field in ("size", "dtype"):
        if ours[field] != theirs[field]:
            say(field, ours[field], theirs[field])
    # The channel order of a packed colour pixel is a choice: any of its planes will do.
    if theirs["planes"] and not set(ours["planes"]) & set(theirs["planes"]):
        say("planes", ours["planes"], theirs["planes"])
    # But a colour's plane is that colour's: red read as blue looks fine until it is a photo.
    if theirs["size"]["t"] == theirs["size"]["z"] == 1 and [c["name"] for c in ours["channels"]] == ["Red", "Green", "Blue"]:
        colours = [channel["name"] for channel in theirs["channels"]]
        if sorted(colours) == ["Blue", "Green", "Red"] and theirs["planes"]:
            where = {colours[0]: theirs["planes"][0], colours[-1]: theirs["planes"][-1]}
            if [where.get("Red"), where.get("Blue")] != ours["planes"]:
                say("colours", ours["planes"], where)
    for axis, wanted in theirs["pixel_um"].items():
        if wanted is not None and not _same(ours["pixel_um"].get(axis), wanted, 1e-4):
            say(f"pixel_um.{axis}", ours["pixel_um"].get(axis), wanted)
    for name in ("magnification", "na"):
        if theirs["objective"][name] and not _same(ours["objective"][name], theirs["objective"][name], 1e-3):
            say(f"objective.{name}", ours["objective"][name], theirs["objective"][name])
    immersion = theirs["objective"]["immersion"]
    if immersion not in (None, "OTHER") and ours["objective"]["immersion"] != immersion:
        say("objective.immersion", ours["objective"]["immersion"], immersion)
    for axis, wanted in theirs["stage_um"].items():
        if wanted is not None and not _same(ours["stage_um"][axis], wanted, 0, 0.15):
            say(f"stage_um.{axis}", ours["stage_um"][axis], wanted)
    if theirs["start"]:
        wanted = datetime.datetime.fromisoformat(theirs["start"]).replace(tzinfo=None)
        mine = datetime.datetime.fromisoformat(ours["start"]).replace(tzinfo=None) if ours["start"] else None
        if mine is None or abs((mine - wanted).total_seconds()) > 5:
            say("start", ours["start"], theirs["start"])
    for index, wanted in enumerate(theirs["channels"]):
        if wanted.get("samples", 1) > 1:
            continue
        mine = ours["channels"][index] if index < len(ours["channels"]) else {}
        if wanted["name"] and mine.get("name") != wanted["name"] and wanted["name"] not in ("Red", "Green", "Blue"):
            say(f"channel.{index}.name", mine.get("name"), wanted["name"])
        for name, relative in (("emission_nm", 2e-3), ("excitation_nm", 2e-3), ("exposure_ms", 1e-2), ("pinhole_um", 1e-2)):
            if wanted[name] and not _same(mine.get(name), wanted[name], relative):
                say(f"channel.{index}.{name}", mine.get(name), wanted[name])
    return out
