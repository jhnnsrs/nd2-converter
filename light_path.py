"""What one channel's light went through, from what NIS-Elements wrote of it.

Only what the file states becomes an element. A modality flag states one too: a channel
flagged ``spinningDiskConfocal`` went through a spinning disk, wherever its pinhole size
was not recorded.
"""

from __future__ import annotations

import re

from mikro.api.schema import (
    ChangerSlotInput,
    LightRole,
    ObjectiveImmersion,
    ObjectiveNominalInput,
    PartIdentifierInput,
    PartScope,
    PathBeamSplitterInput,
    PathCameraInput,
    PathChangerInput,
    PathCustomInput,
    PathDetectorInput,
    PathFilterInput,
    PathLampInput,
    PathLaserInput,
    PathObjectiveInput,
    PathPinholeInput,
    PathSampleInput,
    PathScannerInput,
    PathStageInput,
    SourceNominalInput,
)

from nd2_metadata import NikonCamera, NikonChannel, NikonScope, nm, um
from nd2_text import FilterSlot, LightSource
from recorded import Light, PathBuilder, identifier, slug, word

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


def lines_of(channel: NikonChannel) -> tuple[float, ...]:
    """The lines the channel was excited with, as far as NIS lists them."""
    if channel.excitation_lines:
        return channel.excitation_lines
    if channel.excitation_nm:
        return (channel.excitation_nm,)
    return tuple(s.wavelength_nm for s in channel.text.sources if s.wavelength_nm)


def excitation_of(channel: NikonChannel) -> float | None:
    """The wavelength a fluorescence channel was excited with; of several lines, the one NIS
    says is its own."""
    lines = lines_of(channel)
    if channel.transmitted:
        return None
    if len(lines) == 1:
        return lines[0]
    return channel.excitation_nm if channel.excitation_nm in lines else None


# ---- What every path has ----


def _stage(path: PathBuilder) -> str:
    return path.add(PathStageInput(id="stage", holds=PathSampleInput(id="sample")))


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


def stand(scope: NikonScope) -> list[PartIdentifierInput]:
    return identifier(PartScope.PRODUCT, scope.microscope)


def image_light(scope: NikonScope) -> Light:
    """What holds for the whole image, where no channel says more."""
    path = PathBuilder()
    path.way([_stage(path), _objective(path, scope)], medium=_medium(scope))
    return path.light(identifiers=stand(scope))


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
        ),
        intensity=round(min(intensity / 100, 1), 6) if intensity else None,
    )


def _changer(path: PathBuilder, slot: FilterSlot) -> str:
    """A turret or wheel, where it stood, and what it held there."""
    name = slug(slot.name)
    held = None
    if not slot.empty and not slot.label:  # the user gave what stood there no name
        held = PathCustomInput(
            id=f"{name}-{slug(slot.slot)}", label="not named", custom_kind="unknown"
        )
    elif not slot.empty:
        kind = PathBeamSplitterInput if slot.place == "dichroic" else PathFilterInput
        number = _BLOCK_CODE.match(slot.label or "")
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
            slots=(ChangerSlotInput(name=slot.slot, holds=held),),
        ),
        slot=word(slot.slot),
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


def _camera(
    path: PathBuilder, camera: NikonCamera | None, channel: NikonChannel
) -> str | None:
    """The camera, where the file speaks of one: images NIS calculated name none."""
    gain = channel.text.gain
    if camera is None and gain is None and "camera" not in channel.modalities:
        return None
    name = camera.name if camera else None
    binning = re.match(r"(\d+)x\1$", (camera.binning if camera else None) or "")
    return path.add(
        PathCameraInput(
            id="camera",
            label=name,
            # Every maker counts for itself: the name goes with the number.
            identifiers=tuple(identifier(PartScope.UNIT, name)) or None
            if name and _CAMERA_SERIAL.search(name)
            else None,
        ),
        gain=gain,
        binning=int(binning[1]) if binning else None,
    )


def _disk(path: PathBuilder, channel: NikonChannel) -> str | None:
    label = next((DISKS[f] for f in DISKS if f in channel.modalities), None)
    if label is None:
        return None
    return path.add(
        PathPinholeInput(id="disk", label=label, behaviour=f"nikon/{slug(label)}"),
        diameter=um(channel.pinhole_um),
    )


def camera_light(
    channel: NikonChannel, scope: NikonScope, *, lasers: bool = False
) -> Light | None:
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
    sensor = _camera(path, camera, channel)
    if not path.elements:
        return None
    stage = _stage(path)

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
    return path.light(sensor, stand(scope))


# ---- A point scanner ----


def _scanner(path: PathBuilder, channel: NikonChannel, scope: NikonScope) -> str:
    """The scan head, which NIS calls the camera: its exposure is the time a frame took."""
    frame = channel.camera.exposure_ms if channel.camera else None
    return path.add(
        PathScannerInput(id="scanner", label=scope.camera.name if scope.camera else None),
        zoom=scope.zoom,
        bidirectional=channel.text.scan.bidirectional,
        named={
            "Scan Speed": channel.text.scan.speed,
            "Frame Time": f"{frame:.12g} ms" if frame else None,
        },
    )


def scanned_light(channel: NikonChannel, scope: NikonScope) -> Light:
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
    scanner = _scanner(path, channel, scope)
    dichroic = channel.text.dichroic
    splitter = dichroic and path.add(
        PathBeamSplitterInput(id="first-dichroic", label=dichroic)
    )
    stage = _stage(path)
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
                path.add(PathPinholeInput(id="pinhole"), diameter=um(channel.pinhole_um))
            )
    detector = channel.detector
    name = _detector_name(channel)
    band = channel.emission_band
    if not channel.transmitted and (band or channel.filter_name):
        low, high = band or (None, None)
        back.append(
            path.add(
                PathFilterInput(id=f"{name}-band", label=channel.filter_name),
                band_min=nm(low),
                band_max=nm(high),
            )
        )
    model = next((m for m in ("gaasp", "pmt") if m in flags), None)
    path.add(
        PathDetectorInput(
            id=name,
            label=detector.name if detector else None,
            behaviour=f"nikon/{model}" if model else None,
        ),
        # NIS calls it a high voltage, but on a scale of its own, not in volts.
        gain=detector.high_voltage if detector else None,
        offset=detector.offset if detector else None,
    )
    path.way(
        [*back, name], ILLUMINATION if channel.transmitted else EMISSION, medium=medium
    )
    return path.light(name, stand(scope))


def _detector_name(channel: NikonChannel) -> str:
    if channel.detector:
        return slug(channel.detector.name)
    if channel.transmitted:
        return "transmitted-detector"
    return f"detector-{channel.index + 1}" if channel.index else "detector"
