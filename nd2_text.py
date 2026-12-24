"""What NIS-Elements says of the light in prose alone: which light source was open, which
lines of it were on, and what each filter changer had in the beam.

``text_info["description"]`` describes every picture plane in lines such as::

    Nikon Ti2, FilterChanger(Turret-Lo): 4 (96375 - mCherry-C (mCherry))
    NIDAQ, Shutter(Agilent): Active
    NIDAQ, MultiLaser(Agilent):
         Line:3; ExW:561; Power: 10.0; On

A line that is not understood says nothing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

# Light engines NIS lists as a MultiLaser, though each line is an LED or a lamp's band.
_NO_LASER = re.compile(r"spectra|aura|lida|sola|\bled\b", re.IGNORECASE)

_CHANGER = re.compile(
    r"(?:FilterChanger\((?P<name>[^)]*)\)|(?P<old>Filter(?: Blocks)?(?: \([^)]*\))?))"
    r":\s*(?P<slot>\d+)(?:\s*\((?P<label>.*)\))?$"
)
_SHUTTER = re.compile(r"Shutter\((?P<name>.*)\):\s*(?P<state>\w+)$")
_ENGINE = re.compile(r"MultiLaser\((?P<name>[^)]*)\):$")
_OLD_ENGINE = re.compile(r"(?P<name>\w+ Lasers) \(active\):$")
_LINE = re.compile(
    r"Line:\s*\d+;\s*ExW:\s*(?P<nm>[\d.]+)(?:;\s*Power:\s*(?P<power>[\d.]+))?;\s*(?P<state>On|Active)\b"
)
_GAIN = re.compile(r"(?:Multiplier|Gain):\s*([\d.]+)x?$")
_BRACED = re.compile(r"\{(?P<name>[^}]+)\}:\s*(?P<value>[^\t]*\S)")
_LOOPS = re.compile(r"^\s*Dimensions:\s*(.+)$", re.MULTILINE)
_LOOP = re.compile(r"([^\W\d_]+)'?\(\d+\)")


@dataclass(frozen=True)
class FilterSlot:
    """Where one filter changer stood, and what that slot held, if the user named it."""

    device: str | None
    name: str
    slot: str
    label: str | None = None

    @property
    def title(self) -> str:
        """``Nikon Ti2 Turret-Lo``; the device once where the name opens with it."""
        if self.device is None or self.name.startswith(self.device):
            return self.name
        return f"{self.device} {self.name}"

    @property
    def empty(self) -> bool:
        return (self.label or "").lower() == "empty"

    @property
    def place(self) -> str | None:
        """Where it sits: ``turret`` and ``dichroic`` are crossed both ways, ``excitation``
        and ``emission`` one way. None where the name does not say."""
        name = self.name.lower()
        if "turret" in name or name == "filter blocks":
            return "turret"
        if re.search(r"\bdm\b", name):
            return "dichroic"
        if re.search(r"\b(ex|excitation)\b", name):
            return "excitation"
        if re.search(r"\b(em|ba|emission)\b", name) or (self.label or "").endswith(
            "(Em)"
        ):
            return "emission"
        return None


@dataclass(frozen=True)
class LightSource:
    """One line of an open light source, or the source as a whole where it has none."""

    name: str
    laser: bool = False
    wavelength_nm: float | None = None
    intensity_percent: float | None = None

    @property
    def transmits(self) -> bool:
        """Whether it lights the sample from behind: the stand's DIA lamp, or a Lida."""
        return bool(re.search(r"\bdia\b|\blida\b", self.name, re.IGNORECASE))


@dataclass(frozen=True)
class ScanText:
    """How a point scanner went over the picture."""

    #: Whether the channels were scanned one after the other: "None", "Line 1->4", ….
    series: str | None = None
    bidirectional: bool | None = None
    speed: float | None = None
    average_mode: str | None = None
    average_count: int = 0


@dataclass(frozen=True)
class PlaneText:
    """What the prose of one picture plane adds."""

    filters: tuple[FilterSlot, ...] = ()
    sources: tuple[LightSource, ...] = ()
    #: The camera's gain, or its electron multiplication where it has that.
    gain: float | None = None
    dichroic: str | None = None
    scan: ScanText = ScanText()


def loop_order(description: str) -> tuple[str, ...]:
    """What the run went through, the slowest first, by nd2's names of the axes.

    "T(3) x XY(4) x λ(2) x Z(5)" took a whole stack of one channel before the next, and
    "Z(5) x λ(2)" every channel at each plane.
    """
    found = _LOOPS.search(description)
    names: dict[str, str] = {"XY": "P", "λ": "C"}
    said: list[str] = _LOOP.findall(found[1]) if found else []
    return tuple(names.get(name, name) for name in said)


def read_plane(text: str) -> PlaneText:
    """What one plane's description says."""
    filters: list[FilterSlot] = []
    shutters: dict[tuple[str | None, str], str] = {}
    engines: dict[tuple[str | None, str], list[LightSource]] = {}
    lines: list[LightSource] = []
    gain = None
    braced: dict[str, str] = {}

    for raw in text.splitlines():
        line = re.sub(r"^(Microscope|Camera) Settings:\s*", "", raw.strip())

        def owner(found: re.Match[str], line: str = line) -> str | None:
            return line[: found.start()].rstrip(", ") or None

        if found := _LINE.match(line):
            lines.append(
                LightSource(
                    "", True, float(found["nm"]), float(found["power"] or 0) or None
                )
            )
        elif found := _ENGINE.search(line):
            lines = engines[owner(found), found["name"]] = []
        elif found := _OLD_ENGINE.search(line):
            lines = engines[None, found["name"]] = []
            shutters[None, found["name"]] = "Active"
        elif found := _SHUTTER.search(line):
            shutters[owner(found), found["name"]] = found["state"]
        elif found := _CHANGER.search(line):
            label = (found["label"] or "").strip() or None
            name = found["name"] or found["old"]
            filters.append(FilterSlot(owner(found), name, found["slot"], label))
        elif found := _GAIN.match(line):
            gain = float(found[1])
        else:
            for found in _BRACED.finditer(line):
                # The stimulation settings further down use the same names.
                braced.setdefault(found["name"], found["value"])
    return PlaneText(
        tuple(filters),
        tuple(_open_sources(shutters, engines)),
        gain,
        braced.get("First Dichroic Mirror"),
        _scan(braced),
    )


def _scan(said: dict[str, str]) -> ScanText:
    direction = said.get("Scan Direction", "").lower()
    count = said.get("Line Average/Integrate Count", "")
    speed = re.match(r"[\d.]+$", said.get("Scan Speed", ""))
    return ScanText(
        series=said.get("Channel Series Mode"),
        bidirectional=(not direction.startswith("one")) if direction else None,
        speed=float(speed[0]) if speed else None,
        average_mode=said.get("Line Average Mode"),
        average_count=int(count) if count.isdigit() else 0,
    )


def _open_sources(
    shutters: dict[tuple[str | None, str], str],
    engines: dict[tuple[str | None, str], list[LightSource]],
) -> list[LightSource]:
    """The sources whose shutter let light out. "Active" is the shutter that opens for the
    exposure; "Open" stood open all along, which says nothing unless it is an engine's."""
    found: list[LightSource] = []
    owners = [owner for owner, _ in engines]
    for (owner, name), lines in engines.items():
        states = [
            state
            for (device, shutter), state in shutters.items()
            if (device, shutter) == (owner, name)
            or (
                device == owner
                and owners.count(owner) == 1
                and (owner, name) not in shutters
            )
        ]
        if any(state in ("Active", "Open", "Opened") for state in states):
            laser = not _NO_LASER.search(name)
            found += [replace(line, name=name, laser=laser) for line in lines]
    found += [
        LightSource(name)
        for (device, name), state in shutters.items()
        if state == "Active" and device not in owners
    ]
    return found
