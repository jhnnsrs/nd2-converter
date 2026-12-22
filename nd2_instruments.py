"""Nikon instrument models: what kind of microscope recorded a file.

NIS-Elements tags every channel with modality flags (``camera``, ``fluorescence``,
``laserScanConfocal``, ``spinningDiskConfocal``, ``gaasp``, ``TIRF``, …), and those decide
the model. Unlike a LIF there is no system name to match: the flags are the only
statement of how the instrument is built.

The first matching row of `INSTRUMENTS` wins. The model says which way to read the light
path (`light_path`): scanned, or taken with a camera, and then whether by laser. It names no
one design, so it is no identifier; it rides on the ``microscope`` device:
``instrument-model``, ``family``, ``modalities``, the stand as ``model``.
"""

from __future__ import annotations

from dataclasses import dataclass

from mikro.api.schema import (
    DeviceStateInput,
    LightPathInput,
    OptikitStateInput,
    StageStateInput,
)

from converter_metadata import device, devices, setting
from light_path import DISKS, camera_path, scanned_path, spectrum
from nd2_metadata import NikonChannel, NikonScope


@dataclass(frozen=True)
class NikonInstrument:
    key: str = "nikon.generic"
    family: str = "Nikon"
    flags: tuple[str, ...] = ()
    #: Whether its fluorescence channels are excited by laser lines rather than a lamp.
    lasers: bool = False
    #: Whether it scans a point: NIS's "camera" is then the scan head.
    scans: bool = False

    def matches(self, scope: NikonScope) -> bool:
        return bool(set(self.flags) & set(scope.modalities))


GENERIC = NikonInstrument()
# The most specific first: a spinning-disk system's channels are also "camera" and
# "fluorescence", a point scanner's TD channel also "brightfield".
INSTRUMENTS: tuple[NikonInstrument, ...] = (
    NikonInstrument(
        "nikon.point-scanning",
        "Point-scanning confocal",
        ("laserScanConfocal", "pmt", "gaasp", "multiphoton", "nonDescannedDetector"),
        lasers=True,
        scans=True,
    ),
    NikonInstrument(
        "nikon.spinning-disk", "Spinning-disk confocal", tuple(DISKS), lasers=True
    ),
    NikonInstrument("nikon.sim", "SIM", ("SIM",), lasers=True),
    NikonInstrument("nikon.tirf", "TIRF", ("TIRF",), lasers=True),
    NikonInstrument(
        "nikon.widefield",
        "Widefield",
        ("camera", "fluorescence", "brightfield", "diContrast", "phaseContrast"),
    ),
)


def identify(scope: NikonScope) -> NikonInstrument:
    """The model for this file's modality flags; the generic one when none matches."""
    return next((each for each in INSTRUMENTS if each.matches(scope)), GENERIC)


def _numbers(values: tuple[float, ...] | None) -> str | None:
    return " ".join(f"{v:g}" for v in values) if values else None


@dataclass(frozen=True)
class NikonAcquisition:
    """Everything one file says about the instrument, and the model that reads it."""

    instrument: NikonInstrument
    scope: NikonScope

    def devices(self) -> list[DeviceStateInput]:
        """What the instrument is, and what no element of a light path holds."""
        scope, scans = self.scope, self.instrument.scans
        return devices(
            device(
                "microscope",
                "microscope",
                setting("manufacturer", string="Nikon"),
                setting("model", string=scope.microscope),
                setting("instrument-model", string=self.instrument.key),
                setting("family", string=self.instrument.family),
                setting("modalities", string=", ".join(scope.modalities) or None),
                setting("software", string=scope.software),
                setting("z-device", string=scope.z_device),
            ),
            # Between objective and camera, as NIS was told. It does not always agree with
            # the pixel size, so it is recorded and not made a lens.
            device(
                "relay",
                "optics",
                setting("zoom", number=None if scans else scope.zoom),
                setting(
                    "projective-magnification", number=scope.projective_magnification
                ),
            ),
            device(
                "scan-head" if scans else "camera",
                "scanner" if scans else "camera",
                setting("model", string=scope.camera.family),
                setting("format", string=scope.camera.format),
            )
            if scope.camera
            else None,
            # How the camera's axes sit against the stage's. Recorded, not applied: a
            # placement by stage centre has no rotation to put it in.
            device(
                "camera-orientation",
                "transform",
                setting("rotation-deg", number=scope.camera_rotation_deg),
                setting("camera-matrix", string=_numbers(scope.camera_matrix)),
                setting("pixel-to-stage", string=_numbers(scope.pixel_to_stage)),
            ),
        )

    def channel_devices(self, channel: NikonChannel) -> list[DeviceStateInput]:
        frame = channel.camera.exposure_ms if channel.camera else None
        return devices(
            device(
                f"channel-{channel.index}",
                "channel",
                setting("name", string=channel.name),
                setting(
                    "color",
                    string="#{:02x}{:02x}{:02x}".format(*channel.color)
                    if channel.color
                    else None,
                ),
                setting("modalities", string=", ".join(channel.modalities) or None),
                setting("bits", number=float(channel.bits) if channel.bits else None),
            ),
            # Changers whose name does not say where in the light they stand.
            device(
                f"filters-{channel.index}",
                "filter",
                *(
                    setting(
                        slot.title,
                        string=": ".join(filter(None, (slot.slot, slot.label))),
                    )
                    for slot in channel.text.filters
                    if slot.place is None
                ),
            ),
            device(
                f"scan-{channel.index}",
                "scanner",
                setting("frame-time", quantity=f"{frame:.12g} ms" if frame else None),
            )
            if self.instrument.scans
            else None,
        )

    def channel_path(
        self, channel: NikonChannel, position: StageStateInput | None = None
    ) -> LightPathInput | None:
        if self.instrument.scans:
            return scanned_path(channel, self.scope, position)
        return camera_path(channel, self.scope, position, lasers=self.instrument.lasers)

    def channel_microscope(
        self, channel: NikonChannel, position: StageStateInput | None = None
    ) -> OptikitStateInput | None:
        """The channel anchor's microscope state: its light path, and what no element holds."""
        path = self.channel_path(channel, position)
        found = self.channel_devices(channel)
        seen = spectrum(channel)
        if path is None and seen is None and not found:
            return None
        return OptikitStateInput(
            light_path=path, channel=seen, devices=tuple(found) or None
        )


def acquisition_of(scope: NikonScope) -> NikonAcquisition:
    return NikonAcquisition(identify(scope), scope)
