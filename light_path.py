"""What one channel's light went through, from what NIS-Elements wrote of it.

Only what the file states becomes an element. A modality flag states one too: a channel
flagged ``spinningDiskConfocal`` went through a spinning disk, wherever its pinhole size
was not recorded.
"""

from __future__ import annotations

import re

from mikro.api.schema import (
    ApertureConfigInput,
    ChannelSpectrumInput,
    DetectorConfigInput,
    FilterConfigInput,
    LightPathInput,
    LightRole,
    ObjectiveImmersion,
    ObjectiveNominalInput,
    PartScope,
    PathBeamSplitterInput,
    PathCameraInput,
    PathChangerInput,
    PathDetectorInput,
    PathFilterInput,
    PathLampInput,
    PathLaserInput,
    PathObjectiveInput,
    PathPinholeInput,
    PathSampleInput,
    PathScannerInput,
    PathStageInput,
    ScannerConfigInput,
    SourceConfigInput,
    SourceNominalInput,
    SpectrumInput,
    StageConfigInput,
    StageStateInput,
)

from converter_metadata import PathBuilder, identifier, slug
from nd2_metadata import NikonCamera, NikonChannel, NikonScope, nm, um
from nd2_text import FilterSlot, LightSource

EXCITATION, EMISSION, ILLUMINATION = (
    LightRole.EXCITATION,
    LightRole.EMISSION,
    LightRole.ILLUMINATION,
)

#: The camera confocals, by their modality flag: the light crosses the unit both ways.
DISKS = {
    "sora": "SoRa disk",
    "spinningDiskConfocal": "Spinning disk",
    "dsdConfocal": "Spinning disk",
    "sweptFieldConfocalPinhole": "Swept-field unit",
    "sweptFieldConfocalSlit": "Swept-field unit",
    "RCM": "Re-scan unit",
    "iSIM": "Instant SIM unit",
    "liveSR": "Instant SIM unit",
}

# Nikon's own numbers, as they stand in names: an objective's order code, a filter block's
# catalogue number ("96372 - GFP-4050B").
_OBJECTIVE_CODE = re.compile(r"M[A-Z]{2}\d{5}")
_BLOCK_CODE = re.compile(r"(9\d{4}|MXR\d{5}) - ")
_CAMERA_SERIAL = re.compile(r"\bSN:\s*\w+")


def _band(channel: NikonChannel) -> SpectrumInput | None:
    if channel.emission_band is None:
        return None
    low, high = channel.emission_band
    return SpectrumInput(min=nm(low), max=nm(high))


def spectrum(channel: NikonChannel) -> ChannelSpectrumInput | None:
    """What a fluorescence channel excited and detected."""
    if channel.transmitted:
        return None
    lines = channel.excitation_lines
    if not lines:
        lines = (channel.excitation_nm,) if channel.excitation_nm else ()
    if not lines:
        lines = tuple(s.wavelength_nm for s in channel.text.sources if s.wavelength_nm)
    excitation = lines[0] if len(lines) == 1 else None
    if excitation is None and channel.excitation_nm in lines:
        excitation = (
            channel.excitation_nm
        )  # of several lines, the one NIS says is its own
    band = channel.emission_band
    emission = sum(band) / 2 if band else channel.emission_nm
    if excitation is None and emission is None:
        return None
    return ChannelSpectrumInput(
        excitation=nm(excitation), emission=nm(emission), detection=_band(channel)
    )


# ---- What every path has ----


def _stage(path: PathBuilder, position: StageStateInput | None) -> str:
    return path.add(
        PathStageInput(
            id="stage",
            config=StageConfigInput(position=position) if position else None,
            holds=PathSampleInput(id="sample"),
        )
    )


def _objective(path: PathBuilder, scope: NikonScope) -> str | None:
    if not (scope.objective_name or scope.numerical_aperture or scope.magnification):
        return None
    code = scope.objective_code or ""
    immersion = scope.immersion
    return path.add(
        PathObjectiveInput(
            id="objective",
            label=scope.objective_name,
            identifiers=tuple(identifier(PartScope.PRODUCT, code))
            if _OBJECTIVE_CODE.fullmatch(code)
            else None,
            nominal=ObjectiveNominalInput(
                magnification=scope.magnification,
                numerical_aperture=scope.numerical_aperture,
                immersion=immersion.value if immersion else None,
            ),
        )
    )


def _medium(scope: NikonScope) -> str | None:
    immersion = scope.immersion
    if immersion in (None, ObjectiveImmersion.OTHER):
        return None
    return immersion.value.lower()


def image_path(
    scope: NikonScope, position: StageStateInput | None
) -> LightPathInput | None:
    """What holds for the whole image, where no channel says more."""
    path = PathBuilder()
    objective = _objective(path, scope)
    if objective is None and position is None:
        return None
    path.way([_stage(path, position), objective], medium=_medium(scope))
    return path.path()


# ---- Sources and filters ----


def _sources(channel: NikonChannel, lasers: bool) -> list[LightSource]:
    """The light that made the channel: the source that was open, else, on a laser system,
    the lines of its filter path."""
    fitting = [s for s in channel.text.sources if s.transmits == channel.transmitted]
    if fitting or not lasers:
        return fitting
    lines = channel.excitation_lines
    if not lines:
        lines = (channel.excitation_nm,) if channel.excitation_nm else ()
    power = channel.detector.laser_power if channel.detector else None
    own = {channel.excitation_nm} if len(lines) > 1 else set(lines)
    return [
        LightSource("", True, line, power if line in own else None) for line in lines
    ]


def _source(path: PathBuilder, source: LightSource) -> str:
    kind = PathLaserInput if source.laser else PathLampInput
    name = "laser" if source.laser else "lamp"
    wavelength, intensity = source.wavelength_nm, source.intensity_percent
    return path.add(
        kind(
            id=f"{name}-{wavelength:.4g}" if wavelength else name,
            label=source.name or None,
            nominal=SourceNominalInput(wavelength=nm(wavelength))
            if wavelength
            else None,
            config=SourceConfigInput(intensity=round(min(intensity / 100, 1), 6))
            if intensity
            else None,
        )
    )


def _changer(path: PathBuilder, slot: FilterSlot) -> str:
    """A turret or wheel, where it stood, and what it held there."""
    name = slug(slot.name)
    held = None
    if slot.label and not slot.empty:
        kind = PathBeamSplitterInput if slot.place == "dichroic" else PathFilterInput
        number = _BLOCK_CODE.match(slot.label)
        held = kind(
            id=f"{name}-{slug(slot.slot)}",
            label=slot.label,
            behaviour="nikon/filter-block" if slot.place == "turret" else None,
            identifiers=tuple(identifier(PartScope.PRODUCT, number[1]))
            if number
            else None,
        )
    return path.add(
        PathChangerInput(
            id=name,
            label=slot.title,
            behaviour="nikon/filter-changer",
            slot=slot.slot,
            active=held,
            empty=slot.empty or None,
        )
    )


def _changers(path: PathBuilder, channel: NikonChannel, place: str) -> list[str]:
    return [
        _changer(path, slot) for slot in channel.text.filters if slot.place == place
    ]


def _turrets(path: PathBuilder, channel: NikonChannel) -> tuple[list[str], list[str]]:
    """The turrets below the objective, and those of them that send the excitation up."""
    slots = [slot for slot in channel.text.filters if slot.place == "turret"]
    turrets = [_changer(path, slot) for slot in slots]
    if not slots and channel.filter_name:
        only = path.add(PathFilterInput(id="filter", label=channel.filter_name))
        return [only], [only]
    filled = [t for t, slot in zip(turrets, slots, strict=True) if not slot.empty]
    named = [
        t
        for t, slot in zip(turrets, slots, strict=True)
        if slot.label and not slot.empty
    ]
    return turrets, named if len(filled) > 1 and named else filled


# ---- A camera ----


def _camera(path: PathBuilder, camera: NikonCamera | None, gain: float | None) -> str:
    name = camera.name if camera else None
    binning = re.match(r"(\d+)x\1$", (camera.binning if camera else None) or "")
    exposure = camera.exposure_ms if camera else None
    config = DetectorConfigInput(
        exposure=f"{exposure:.12g} ms" if exposure else None,
        gain=gain,
        binning=int(binning[1]) if binning else None,
    )
    return path.add(
        PathCameraInput(
            id="camera",
            label=name,
            # Every maker counts for itself: the name goes with the number.
            identifiers=tuple(identifier(PartScope.UNIT, name))
            if name and _CAMERA_SERIAL.search(name)
            else None,
            config=config if config.model_dump(exclude_none=True) else None,
        )
    )


def _disk(path: PathBuilder, channel: NikonChannel) -> str | None:
    label = next((DISKS[f] for f in DISKS if f in channel.modalities), None)
    if label is None:
        return None
    diameter = um(channel.pinhole_um)
    return path.add(
        PathPinholeInput(
            id="disk",
            label=label,
            behaviour=f"nikon/{slug(label)}",
            config=ApertureConfigInput(diameter=diameter) if diameter else None,
        )
    )


def camera_path(
    channel: NikonChannel,
    scope: NikonScope,
    position: StageStateInput | None = None,
    *,
    lasers: bool = False,
) -> LightPathInput | None:
    """Source → filters → objective → sample → objective → filters → camera; the lamp of a
    transmitted channel stands behind the sample."""
    path = PathBuilder()
    camera = channel.camera or scope.camera
    medium = _medium(scope)
    sources = [_source(path, source) for source in _sources(channel, lasers)]
    turrets, exciting = _turrets(path, channel)
    disk = _disk(path, channel)
    dichroics = _changers(path, channel, "dichroic")
    objective = _objective(path, scope)
    if not path.elements and camera is None:
        return None
    stage = _stage(path, position)

    if channel.transmitted:
        for source in sources:
            path.way([source, stage], ILLUMINATION)
    else:
        way = [
            *_changers(path, channel, "excitation"),
            *reversed(dichroics),
            disk,
            *reversed(exciting),
            objective,
            stage,
        ]
        for source in sources or [None]:
            path.way([source, *way], EXCITATION, medium=medium)

    sensor = _camera(path, camera, channel.text.gain)
    path.way(
        [
            stage,
            objective,
            *turrets,
            disk,
            *dichroics,
            *_changers(path, channel, "emission"),
            sensor,
        ],
        ILLUMINATION if channel.transmitted else EMISSION,
        medium=medium,
    )
    return path.path()


# ---- A point scanner ----


def scanned_path(
    channel: NikonChannel,
    scope: NikonScope,
    position: StageStateInput | None = None,
) -> LightPathInput | None:
    """Lines → splitter → scanner → objective → sample, and back as far as the detector sits:
    behind the pinhole, beside the objective, or on the sample's other side."""
    path = PathBuilder()
    flags = set(channel.modalities)
    descanned = not channel.transmitted and not (
        {"multiphoton", "nonDescannedDetector"} & flags
    )
    medium = _medium(scope)
    role = ILLUMINATION if channel.transmitted else EXCITATION
    sources = [_source(path, source) for source in _sources(channel, True)]
    turrets, _ = _turrets(path, channel) if channel.text.filters else ([], [])
    objective = _objective(path, scope)
    scanner = path.add(
        PathScannerInput(
            id="scanner",
            label=scope.camera.name if scope.camera else None,
            config=ScannerConfigInput(zoom=scope.zoom) if scope.zoom else None,
        )
    )
    dichroic = channel.text.dichroic
    splitter = dichroic and path.add(
        PathBeamSplitterInput(id="first-dichroic", label=dichroic)
    )
    stage = _stage(path, position)
    for source in sources:
        path.way(
            [source, splitter, scanner, *reversed(turrets), objective, stage],
            role,
            medium=medium,
        )

    back: list[str | None] = [stage]
    if not channel.transmitted:
        back += [objective, *turrets]
    if descanned:
        back += [scanner, splitter]
        if channel.pinhole_um:
            back.append(
                path.add(
                    PathPinholeInput(
                        id="pinhole",
                        config=ApertureConfigInput(diameter=um(channel.pinhole_um)),
                    )
                )
            )
    band = _band(channel)
    if not channel.transmitted and (band or channel.filter_name):
        back.append(
            path.add(
                PathFilterInput(
                    id="detection-band",
                    label=channel.filter_name,
                    config=FilterConfigInput(band=band) if band else None,
                )
            )
        )
    detector = channel.detector
    model = next((m for m in ("gaasp", "pmt") if m in flags), None)
    back.append(
        path.add(
            PathDetectorInput(
                id="detector",
                label=detector.name if detector else None,
                behaviour=f"nikon/{model}" if model else None,
                # NIS calls it a high voltage, but on a scale of its own, not in volts.
                config=DetectorConfigInput(
                    gain=detector.high_voltage, offset=detector.offset
                )
                if detector
                else None,
            )
        )
    )
    path.way(back, ILLUMINATION if channel.transmitted else EMISSION, medium=medium)
    return path.path()
