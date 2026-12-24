"""Nikon instrument models: what kind of microscope recorded a file.

NIS-Elements tags every channel with modality flags (``camera``, ``fluorescence``,
``laserScanConfocal``, ``spinningDiskConfocal``, ``gaasp``, ``TIRF``, …), and those decide
the model. Unlike a LIF there is no system name to match: the flags are the only
statement of how the instrument is built.

The first matching row of `INSTRUMENTS` wins. The model says which way to read the light
path (`light_path`): scanned, or taken with a camera, and then whether by laser. It names no
one design, so it is no identifier of the path; the stand is.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from light_path import (
    DISKS,
    camera_light,
    image_light,
    scanned_light,
    stimulation_light,
)
from nd2_metadata import NikonChannel, NikonScope
from recorded import Light


@dataclass(frozen=True)
class NikonInstrument:
    key: str = "nikon.generic"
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
        ("laserScanConfocal", "pmt", "gaasp", "multiphoton", "nonDescannedDetector"),
        lasers=True,
        scans=True,
    ),
    NikonInstrument("nikon.spinning-disk", tuple(DISKS), lasers=True),
    NikonInstrument("nikon.sim", ("SIM",), lasers=True),
    NikonInstrument("nikon.tirf", ("TIRF",), lasers=True),
    NikonInstrument(
        "nikon.widefield",
        ("camera", "fluorescence", "brightfield", "diContrast", "phaseContrast"),
    ),
)


def identify(scope: NikonScope) -> NikonInstrument:
    """The model for this file's modality flags; the generic one when none matches."""
    return next((each for each in INSTRUMENTS if each.matches(scope)), GENERIC)


@dataclass(frozen=True)
class NikonAcquisition:
    """Everything one file says about the instrument, and the model that reads it."""

    instrument: NikonInstrument
    scope: NikonScope

    @property
    def scans(self) -> bool:
        return self.instrument.scans

    def lights(self, channels: Sequence[NikonChannel | None]) -> list[Light | None]:
        """What each channel's light went through."""
        return [channel and self._light(channel) for channel in channels]

    def _light(self, channel: NikonChannel) -> Light | None:
        if self.scans:
            return scanned_light(channel, self.scope)
        return camera_light(channel, self.scope, lasers=self.instrument.lasers)

    def image_light(self) -> Light:
        return image_light(self.scope)

    def stimulation_light(self) -> Light | None:
        return stimulation_light(self.scope)


def acquisition_of(scope: NikonScope) -> NikonAcquisition:
    return NikonAcquisition(identify(scope), scope)
