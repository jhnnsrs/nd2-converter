"""Instrument metadata builders for the converters here: settings, device states and light paths.

A converter reads a pile of loosely-typed header fields and has to turn them into
`SettingInput`s and `DeviceStateInput`s. The server enforces that a `SettingInput` fills
exactly one of its four value slots and that a device carries at least one setting; what
these helpers add is the convenience an absent header field needs: `setting` and `device`
return ``None`` when there is nothing to say, and `settings` / `devices` drop the ``None``s,
so no device ends up asserting ``model = "None"``.

Used to be ``mikro.metadata``; it is converter tooling, not client API, so it lives here.

    devices(
        device("objective", "OBJECTIVE",
               setting("magnification", number=60.0),
               setting("immersion", string="Oil")),
        device("camera", "DETECTOR", setting("exposure", quantity="50 ms")),
    )
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from typing import TYPE_CHECKING, Any

import numpy as np
from kanne.scalars import GenericQuantity

if TYPE_CHECKING:
    from mikro.api.schema import (
        DeviceStateInput,
        LightPathElementInput,
        LightPathInput,
        LightRole,
        PartIdentifierInput,
        PartScope,
        SettingInput,
        StatedValueInput,
    )

__all__ = [
    "PathBuilder",
    "device",
    "devices",
    "identifier",
    "seconds",
    "setting",
    "settings",
    "slug",
    "text",
]


def text(value: object) -> str | None:
    """A None-safe string, unwrapping enums and decoding fixed-width byte fields.

    An enum serialises as ``"UnitsLength.MICROMETER"`` rather than ``"µm"``; a NUL-padded char
    field out of a binary header yields the text followed by sixty NULs; an empty or
    whitespace-only string becomes a setting that says nothing. All three are quiet, so all
    three are handled here.
    """
    if value is None:
        return None
    if isinstance(value, np.ndarray) and value.dtype.kind == "S":
        value = value.item()
    if isinstance(value, bytes):
        # Fixed-width char fields are NUL-padded; truncating at the first NUL is what the format means.
        value = value.split(b"\x00")[0].decode("latin-1", "replace")
    rendered = str(getattr(value, "value", value)).strip()
    return rendered or None


def setting(
    name: str,
    *,
    quantity: str | GenericQuantity | None = None,
    number: float | None = None,
    string: str | None = None,
    flag: bool | None = None,
) -> SettingInput | None:
    """One named value, or ``None`` when there is no value to name.

    Raises:
        ValueError: If more than one value slot is filled (the server refuses it too).
    """
    from mikro.api.schema import SettingInput

    filled = [v for v in (quantity, number, string, flag) if v is not None]
    if len(filled) > 1:
        raise ValueError(f"setting {name!r} fills {len(filled)} value slots, not 1: a SettingInput carries exactly one of quantity/number/string/flag")
    if not filled:
        return None
    return SettingInput(
        name=name,
        # A `GenericQuantity` is a pint-backed scalar, not a plain string; the wire rejects the bare `"50 ms"`.
        quantity=None if quantity is None else GenericQuantity(quantity),
        number=number,
        text=string,
        flag=flag,
    )


def settings(*items: SettingInput | None) -> list[SettingInput]:
    """The settings that actually carry a value."""
    return [item for item in items if item is not None]


def device(label: str, kind: str, *items: SettingInput | None) -> DeviceStateInput | None:
    """A device state, or ``None`` when the file said nothing about it."""
    from mikro.api.schema import DeviceStateInput

    kept = settings(*items)
    if not kept:
        return None
    return DeviceStateInput(label=label, kind=kind, settings=tuple(kept))


def devices(*items: DeviceStateInput | None) -> list[DeviceStateInput]:
    """The device states that actually say something."""
    return [item for item in items if item is not None]


@dataclass
class PathBuilder:
    """What one channel's light went through, put together element by element."""

    elements: list[LightPathElementInput] = field(default_factory=list)
    edges: dict[tuple[str, str], dict[str, Any]] = field(default_factory=dict)

    def add(self, element: LightPathElementInput) -> str:
        self.elements.append(element)
        return element.id

    def way(
        self,
        stations: Sequence[str | None],
        role: LightRole | None = None,
        *,
        medium: str | None = None,
    ) -> None:
        """Send light through these stations, in order; None stands for one there is not.

        Beams that share a hop share its edge. Between objective and stage the light is
        focused, and went through `medium`.
        """
        kinds = {element.id: element.kind for element in self.elements}
        for hop in pairwise(station for station in stations if station is not None):
            edge = self.edges.setdefault(hop, {"roles": []})
            if role is not None and role not in edge["roles"]:
                edge["roles"].append(role)
            if {kinds[hop[0]], kinds[hop[1]]} == {"OBJECTIVE", "STAGE"}:
                edge |= {"focused": True, "medium": medium}

    def path(
        self,
        identifiers: Sequence[PartIdentifierInput] = (),
        stated: Sequence[StatedValueInput] = (),
    ) -> LightPathInput:
        from mikro.api.schema import LightPathEdgeInput, LightPathInput

        return LightPathInput(
            identifiers=tuple(identifiers) or None,
            elements=tuple(self.elements),
            edges=tuple(
                LightPathEdgeInput(
                    source=source,
                    target=target,
                    **{**edge, "roles": tuple(edge["roles"]) or None},
                )
                for (source, target), edge in self.edges.items()
            ),
            stated=tuple(stated) or None,
        )


def identifier(scope: PartScope, value: str | None) -> list[PartIdentifierInput]:
    """The identifier, as a list to add to others; empty for a placeholder such as "0"."""
    from mikro.api.schema import PartIdentifierInput

    value = (value or "").strip()
    if not value.strip("0-. "):
        return []
    return [PartIdentifierInput(scope=scope, value=value)]


def seconds(value: float | None) -> str | None:
    """A time in seconds, as a Duration in the unit it reads best in."""
    if value is None:
        return None
    size, unit = next(
        (each for each in ((1.0, "s"), (1e-3, "ms"), (1e-6, "us"), (1e-9, "ns")) if abs(value) >= each[0]),
        (1e-12, "ps"),
    )
    return f"{value / size:.9g} {unit}"


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
