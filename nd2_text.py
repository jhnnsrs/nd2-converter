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
    r"(?:.*;\s*Head Power:\s*(?P<head>[\d.]+))?"
)
_ILLUMINATOR = re.compile(
    r"Illuminator\((?P<name>[^)]*)\) (?P<what>Voltage|Iris intensity): (?P<value>[\d.]+)$"
)
_PATTERN = re.compile(r"DMD\([^)]*\) pattern:\s*(?P<pattern>.*\S)$")
_FOCUS_LOCK = re.compile(r"(?P<name>PFS(?:-S)?), (?P<what>state|offset): (?P<value>\S+)$")
_CONDENSER = re.compile(r"Condenser: (?P<slot>\d+)(?: \((?P<label>.*)\))?$")
_TIRF = re.compile(r"TIRF(?P<what>Mirror State|Position Position): (?P<value>\S+)$")
_SAID = re.compile(r"(?P<name>[A-Z][\w ]*?): ?(?P<value>.*\S)$")
_QUANTITY = re.compile(r"(-?[\d.]+) ?(MHz|kHz|ms|µs|us|°C)$")
_UNITS = {"µs": "us", "°C": "degC"}

#: What NIS says of how a camera was set, by its own names; the exposure, the binning and the
#: gain have fields of their own.
CAMERA_SAYS = frozenset(
    (
        "Bit Depth",
        "Brightness",
        "Calibrated Gain",
        "Camera Mode",
        "Contrast Gain",
        "Conversion Gain",
        "Denoising",
        "Hardware Gain",
        "Hardware Offset",
        "Hue",
        "Low Light Mode",
        "Readout Mode",
        "Readout Rate",
        "Readout Speed",
        "Saturation",
        "Scan Mode",
        "Scene Mode",
        "Sensor Mode",
        "Sharpness",
        "Software Gain",
        "Spurious Noise Filter",
        "Trigger Mode",
        "Vertical Clock Voltage Amplitude",
        "Vertical Shift Speed",
        "Visual Gain",
        "WB Blue",
        "WB Red",
    )
)

# A filter named after what it lets through, by centre and width: "ET600/50", "680/42",
# "ET455/50m". Two lines ("405/488") are no band.
_BAND = re.compile(r"(?:[A-Z]{2,3})?(\d{3})/(\d{2,3})(?:m|x|bp)?", re.IGNORECASE)
_WIDEST_NM = 150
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
        return (self.label or "").lower() in ("empty", "open")

    @property
    def band_nm(self) -> tuple[float, float] | None:
        """What it lets through, where that is what it is called."""
        found = _BAND.fullmatch(self.label or "")
        if not found:
            return None
        centre, width = float(found[1]), float(found[2])
        return (centre - width / 2, centre + width / 2) if width <= _WIDEST_NM else None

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
    #: The laser's own output, where the power above is what was let through of it.
    head_percent: float | None = None
    #: What let that much through, where NIS names it: "AOTF".
    modulator: str | None = None
    #: How a lamp was turned up, on scales NIS gives no unit of: "Voltage", "Iris intensity".
    dials: tuple[tuple[str, float], ...] = ()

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
    #: The mirrors it scanned with: "Galvano", "Resonant".
    mirrors: str | None = None
    average_mode: str | None = None
    average_count: int = 0


@dataclass(frozen=True)
class FocusLock:
    """The Perfect Focus System, while it was on."""

    name: str = "PFS"
    offset: float | None = None


@dataclass(frozen=True)
class PlaneText:
    """What the prose of one picture plane adds."""

    filters: tuple[FilterSlot, ...] = ()
    sources: tuple[LightSource, ...] = ()
    #: The camera's gain, or its electron multiplication where it has that.
    gain: float | None = None
    dichroic: str | None = None
    scan: ScanText = ScanText()
    #: How the camera was set, by NIS's names: a number, a quantity ("10 MHz") or a word.
    camera: tuple[tuple[str, float | str], ...] = ()
    #: What the camera's chip was cooled to, in °C.
    camera_celsius: float | None = None
    #: The spinning disk's turns a minute, and the slit or pinhole of a swept-field unit.
    disk_rpm: float | None = None
    aperture: str | None = None
    #: Where the TIRF illuminator's mirror stood, on its motor's scale, while it was in.
    tirf_position: float | None = None
    condenser: FilterSlot | None = None
    polarizer: bool = False
    #: A digital mirror device, and the pattern it had: ("Polygon400", "Grid").
    pattern: tuple[str | None, str] | None = None
    focus_lock: FocusLock | None = None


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
    dials: dict[tuple[str | None, str], dict[str, float]] = {}
    camera: dict[str, float | str] = {}
    said: dict[str, str] = {}
    lock: dict[str, str] = {}
    tirf: dict[str, str] = {}
    condenser = pattern = None

    for raw in text.splitlines():
        line = re.sub(r"^(Microscope|Camera) Settings:\s*", "", raw.strip())

        def owner(found: re.Match[str], line: str = line) -> str | None:
            return line[: found.start()].rstrip(", ") or None

        if found := _LINE.match(line):
            lines.append(
                LightSource(
                    "",
                    True,
                    float(found["nm"]),
                    float(found["power"] or 0) or None,
                    float(found["head"] or 0) or None,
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
        elif found := _ILLUMINATOR.search(line):
            own = dials.setdefault((owner(found), found["name"]), {})
            own[found["what"]] = float(found["value"])
        elif found := _PATTERN.search(line):
            pattern = (owner(found), found["pattern"])
        elif found := _FOCUS_LOCK.match(line):
            lock |= {"name": found["name"], found["what"]: found["value"]}
        elif found := _CONDENSER.match(line):
            label = (found["label"] or "").strip() or None
            condenser = FilterSlot(None, "Condenser", found["slot"], label)
        elif found := _TIRF.match(line):
            tirf[found["what"]] = found["value"]
        elif (found := _SAID.match(line)) and found["name"] in CAMERA_SAYS:
            camera.setdefault(found["name"], _spelled(found["value"]))
        else:
            name, _, value = line.partition(": ")
            said.setdefault(name, value)
            for found in _BRACED.finditer(line):
                # The stimulation settings further down use the same names.
                braced.setdefault(found["name"], found["value"])
    return PlaneText(
        tuple(filters),
        tuple(_dialled(each, dials) for each in _open_sources(shutters, engines)),
        gain,
        braced.get("First Dichroic Mirror"),
        _scan(braced),
        camera=tuple(camera.items()),
        camera_celsius=_celsius(said.get("Temperature")),
        disk_rpm=_float(said.get("CSU, RPM")),
        aperture=said.get("Aperture Position"),
        tirf_position=_float(tirf.get("Position Position"))
        if tirf.get("Mirror State") == "On"
        else None,
        condenser=condenser,
        polarizer=said.get("Polarizer, position") == "In",
        pattern=pattern,
        focus_lock=FocusLock(lock["name"], _float(lock.get("offset")))
        if lock.get("state") == "On"
        else None,
    )


def _float(value: str | None) -> float | None:
    try:
        return float(value or "")
    except ValueError:
        return None


def is_quantity(value: float | str) -> bool:
    """Whether `PlaneText.camera` says this in a unit."""
    return isinstance(value, str) and bool(re.fullmatch(r"-?[\d.]+ (MHz|kHz|ms|us)", value))


def _spelled(value: str) -> float | str:
    """What a setting was: a number, a quantity in units mikro reads, or a word."""
    if found := _QUANTITY.match(value):
        return f"{float(found[1]):.12g} {_UNITS.get(found[2], found[2])}"
    number = _float(value)
    return value if number is None else number


def _celsius(value: str | None) -> float | None:
    """The chip's temperature; a camera that does not know it says exactly zero."""
    found = _QUANTITY.match(value or "")
    return float(found[1]) or None if found and found[2] == "°C" else None


def _dialled(
    source: LightSource, dials: dict[tuple[str | None, str], dict[str, float]]
) -> LightSource:
    """The source, and how it was turned up. The stand's lamp goes by "DIA", "DIA LED" or
    "Illuminator-DIA"; any other by the name of its shutter."""
    dia = "dia" in source.name.lower()
    for (_, name), own in dials.items():
        if name == source.name or (dia and "dia" in name.lower()):
            return replace(source, dials=tuple(own.items()))
    return source


def _scan(said: dict[str, str]) -> ScanText:
    direction = said.get("Scan Direction", "").lower()
    count = said.get("Line Average/Integrate Count", "")
    speed = re.match(r"[\d.]+$", said.get("Scan Speed", ""))
    return ScanText(
        series=said.get("Channel Series Mode"),
        bidirectional=(not direction.startswith("one")) if direction else None,
        speed=float(speed[0]) if speed else None,
        mirrors=said.get("Scanner Selection"),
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
