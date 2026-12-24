"""How an image was recorded: its channels' light paths as one, and what the microscope did.

NIS-Elements lists what a run went through, the slowest first: "T(3) x λ(2) x Z(5)". That is
the order of the blocks here:

    a camera, λ before Z    timepoints > channels in turn > planes > one read of the picture
    a camera, Z before λ    timepoints and planes > channels in turn > one read of the picture
    a point scanner         timepoints and planes > one picture > lines > pixels > detectors
                            together
    … "Line" series         timepoints and planes > lines > channels in turn > pixels > detector

What every channel had alike is held around it all, with where the stage was; what one had of
its own is held around that one.
"""

from __future__ import annotations

import datetime
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from mikro.api.schema import (
    ClaimInput,
    ClaimKind,
    Combination,
    HoldInput,
    HoldRole,
    KnownBy,
    LightPathInstrumentInput,
    ReadInput,
    RoutineInput,
    SumValueInput,
)

from light_path import excitation_of
from nd2_instruments import NikonAcquisition
from nd2_metadata import FrameTable, NikonChannel, Position, um
from nd2_text import FocusLock
from recorded import (
    IN_TURN,
    MEAN,
    SUM,
    TOGETHER,
    UNKNOWN,
    Block,
    Do,
    Light,
    Set,
    Value,
    along,
    around,
    combine,
    constant,
    grouped,
    instrument,
    kinds_of,
    listed,
    merged,
    only,
    over,
    repeated,
    seconds,
    settings,
    share,
    steady,
    timed,
    word,
)

logger = logging.getLogger(__name__)

#: Two focus readings no further apart than this, in um, are one.
SAME_FOCUS = 1e-4


@dataclass(frozen=True)
class Recorded:
    """What `create_array_dataset` takes of how a dataset came to be."""

    recorded_with: LightPathInstrumentInput | None = None
    recording: Block | None = None
    started_at: datetime.datetime | None = None
    stated: tuple[ClaimInput, ...] | None = None


# ---- When, and at what focus ----


@dataclass(frozen=True)
class Frames:
    """The axes a frame is one position of, the slowest first, and what is known of each."""

    axes: tuple[str, ...] = ()
    #: Seconds since `started_at`, over the axes. All channels of a frame share its stamp.
    starts: np.ndarray | None = None
    #: The focus in um, over the axes.
    focus: np.ndarray | None = None
    started_at: datetime.datetime | None = None
    #: When each stimulation began, and how long it took, in seconds since `started_at`.
    stimulated: tuple[tuple[float, float], ...] = ()


def utc(stamp: np.datetime64) -> datetime.datetime:
    """A frame stamp as an aware datetime: NIS stamps frames in UTC (`nd2_metadata`)."""
    return stamp.astype("datetime64[us]").item().replace(tzinfo=datetime.UTC)


def frames_of(
    table: FrameTable,
    position: int | None,
    sizes: Mapping[str, int],
    dims: Sequence[str],
    *,
    descending_z: bool = False,
) -> Frames:
    """When each frame of one point was taken, and at what focus.

    ``sizes``: the file's, in the order it loops; ``dims``: the dataset's axes. A stack taken
    from the top (``descending_z``) was turned over, so its last plane came first.
    """
    seqs = table.select(P=position) if position is not None else np.arange(len(table))
    names = [str(n) for n in sizes if str(n) not in "PCSYX" and name_of(str(n)) in dims]
    axes = tuple(name_of(name) for name in names)
    at = tuple(table.axis(name)[seqs] for name in names)

    def grid(values: np.ndarray) -> np.ndarray | None:
        out = np.full([int(sizes[name]) for name in names], np.nan)
        out[at] = values if names else values[0]
        if descending_z and "z" in axes:
            out = np.flip(out, axes.index("z"))
        return out if np.isfinite(out).any() else None

    focus = table.z_um[seqs]
    kept = grid(focus) if np.any(np.nan_to_num(focus)) else None
    times = table.times[seqs]
    known = times[~np.isnat(times)]
    if not known.size:
        return Frames(axes, None, kept)
    first = known.min()
    since = (times - first) / np.timedelta64(1, "us") * 1e-6
    # Of several points it does not say which were stimulated.
    alone = int(sizes.get("P", 1)) == 1
    second = np.timedelta64(1, "s")
    return Frames(
        axes,
        grid(np.where(np.isnat(times), np.nan, since)),
        kept,
        utc(first),
        tuple(
            (float((begun - first) / second), float((ended - begun) / second))
            for begun, ended in (table.stimulated if alone else ())
        ),
    )


def name_of(dim: str) -> str:
    """What `app.field_array` calls one of the file's dimensions."""
    return dim.lower() if dim in "TCZYX" else dim


def _focus(frames: Frames, position: Position) -> Value:
    """Where the focus was. The one a frame's metadata states is constant over a stack, so it
    is not where the planes of one were."""
    if frames.focus is None:
        return None if "z" in frames.axes else constant(um(position.focus_um or None))
    if (whole := listed(frames.focus, frames.axes, within=SAME_FOCUS, unit="um")) is not None:
        return whole
    if len(frames.axes) < 2:
        return None
    # Too many to list each: where every turn began, and how it went on from there.
    first = frames.focus.reshape(len(frames.focus), -1)[:, 0]
    on = steady(
        frames.focus - first.reshape(-1, *[1] * (frames.focus.ndim - 1)),
        frames.axes[1:],
        unit="um",
    )
    began = listed(first, frames.axes[:1], within=SAME_FOCUS, unit="um")
    return None if on is None or began is None else SumValueInput(values=(began, on))


# ---- What the file claims ----


def _claims(
    channels: Sequence[NikonChannel | None], lights: Sequence[Light | None], packed: bool
) -> tuple[ClaimInput, ...] | None:
    """The wavelengths NIS states of a channel where no part of its light path shows them."""
    out = []
    for name, said in (
        ("Emission wavelength", [_emission(channel) for channel in channels]),
        (
            "Excitation wavelength",
            [_excitation(*each) for each in zip(channels, lights, strict=True)],
        ),
    ):
        if any(said):
            value = constant(f"{said[0]:.12g} nm") if packed else along("c", said, "nm")
            out.append(ClaimInput(kind=ClaimKind.OTHER, name=name, value=value))
    return tuple(out) or None


def _emission(channel: NikonChannel | None) -> float | None:
    if channel is None or channel.transmitted or channel.emission_band:
        return None
    return channel.emission_nm


def _excitation(channel: NikonChannel | None, light: Light | None) -> float | None:
    if channel is None:
        return None
    lasers = [e for e in light.path.elements if e.kind == "LASER"] if light else []
    if len(lasers) == 1 and lasers[0].nominal is not None:
        return None
    return excitation_of(channel)


# ---- What was set, one step after the other ----


@dataclass
class Step:
    """Channels made all at once."""

    channels: list[int]
    set: Set


def _grouping(
    channels: Sequence[NikonChannel | None], acquisition: NikonAcquisition
) -> tuple[list[list[int]], Any]:
    """Which channels were made together, and in what order those groups were."""
    everyone = [[n] for n in range(len(channels))]
    if len(channels) == 1:
        return everyone, None
    if acquisition.scans:
        series = _series(channels)
        if series == "none":
            return [list(range(len(channels)))], TOGETHER
        return everyone, IN_TURN if series.startswith("line") else UNKNOWN
    # Where NIS lists no λ the images were calculated, or it does not say.
    return everyone, IN_TURN if "C" in acquisition.scope.loops else UNKNOWN


def _series(channels: Sequence[NikonChannel | None]) -> str:
    """How a point scanner changed channels: "none" took them at once, "line 1->4" in turn."""
    said = {c.text.scan.series for c in channels if c is not None}
    return (said.pop() or "").lower() if len(said) == 1 else ""


def _nested(
    frames: Frames, acquisition: NikonAcquisition, steps: int
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The axes around the channels, and those each channel goes through by itself."""
    loops = [name_of(axis) for axis in acquisition.scope.loops]
    if steps == 1 or "c" not in loops:
        return frames.axes, ()
    inner = loops[loops.index("c") + 1 :]
    at = next((n for n, axis in enumerate(frames.axes) if axis in inner), len(frames.axes))
    return frames.axes[:at], frames.axes[at:]


def _looped(axes: Sequence[str], do: Do, how: Any, starts: Any, *, turned: bool) -> Block:
    """Blocks run over these axes; ``turned``: through z from its last position to its first."""
    if not turned or "z" not in axes:
        return timed(axes, starts, do, how)
    if starts is not None:
        return timed(axes, starts, do, how, ordered=False)
    at = axes.index("z")
    return over(axes[:at], over(axes[at:], do, how, ordered=False))


def recorded(
    dims: Sequence[str],
    frames: Frames,
    position: Position,
    acquisition: NikonAcquisition,
    channels: Sequence[NikonChannel | None],
    *,
    packed: bool = False,
    descending_z: bool = False,
) -> Recorded:
    """How this point was recorded.

    ``dims``: the dataset's axes. ``channels``: along its ``c``; the one a colour picture was
    made as, where that holds the samples of one pixel (``packed``).
    """
    lights = acquisition.lights(channels)
    stated = _claims(channels, lights, packed)
    stimulation = acquisition.stimulation_light() if frames.stimulated else None
    path, lights = combine([*lights, stimulation])
    stimulation = lights.pop()
    around_all: Set = {
        "stage": {
            name: value
            for name, value in (
                ("x", constant(um(position.x_um))),
                ("y", constant(um(position.y_um))),
                ("z", _focus(frames, position)),
            )
            if value is not None
        }
    }
    if "z" in frames.axes and acquisition.scope.z_device:
        around_all["stage"]["named"] = {"Z Drive": word(acquisition.scope.z_device)}
    if path is None:
        plain = acquisition.image_light()
        path, around_all = plain.path, merged([plain.set, around_all])
        if len(path.elements) == 1 and not (around_all["stage"] or frames.axes):
            return Recorded(started_at=frames.started_at, stated=stated)

    groups, order = _grouping(channels, acquisition)
    steps = [
        Step(
            group,
            merged(
                {part: own for part, own in light.set.items() if part != light.detector}
                for n in group
                if (light := lights[n]) is not None
            ),
        )
        for group in groups
    ]
    common, own = share([step.set for step in steps])
    kinds = kinds_of(path)
    around_all = merged([common, around_all])
    pointwise = "scanner" in kinds
    line, pixel = dims[-2:]
    gives = None if pointwise else (("c", line, pixel) if packed else (line, pixel))

    def reads(step: Step) -> list[Block]:
        return [
            _read(channels[n], lights[n], kinds, gives, None if packed or "c" not in dims else n)
            for n in step.channels
        ]

    def in_turn(blocks: Sequence[Block]) -> list[Block]:
        return [around(set_, kinds, block) for set_, block in zip(own, blocks, strict=True)]

    outer, inner = _nested(frames, acquisition, len(steps))
    if not pointwise:
        blocks = [grouped(reads(step), TOGETHER) for step in steps]
        do = in_turn([_looped(inner, b, None, None, turned=descending_z) for b in blocks])
    else:
        name, times, combined = _averaged(channels)
        lines = [
            repeated(name, times, over([pixel], reads(step), TOGETHER), combined=combined)
            for step in steps
        ]
        if len(steps) > 1 and order == IN_TURN:
            do, order = [over([line], in_turn(lines), IN_TURN)], None
        else:
            blocks = [over([line], each) for each in lines]
            if len(steps) == 1 and times == 1:
                blocks = [_picture(blocks[0], around_all, kinds)]
            do = in_turn(
                [_looped(inner, b, None, None, turned=descending_z) for b in blocks]
            )

    starts = frames.starts
    if starts is not None:
        starts = np.nanmin(starts.reshape(*starts.shape[: len(outer)], -1), axis=-1)
    tree = _looped(outer, do, order, starts, turned=descending_z)
    recording = around(around_all, kinds, tree)
    if stimulation is not None:
        recording = _stimulated(recording, frames.stimulated, stimulation, kinds)
    if (lock := acquisition.scope.focus_lock) is not None and "stage" in kinds:
        recording = _locked(recording, lock, "z" in frames.axes, frames.started_at is not None)
    return Recorded(instrument(path), recording, frames.started_at, stated)


def _picture(lines: Block, around_all: Set, kinds: Mapping[str, str]) -> Block:
    """The lines of one picture, and how long the scan head took for them. Its settings go from
    ``around_all`` to there. Of lines taken several times, or channel by channel, NIS does not
    say whether its time is that of all of them: there it stays a setting under its own name."""
    scanner = around_all.get("scanner", {})
    named = dict(scanner.get("named", {}))
    took = named.pop("Frame Time", None)
    own = {"scanner": {name: value for name, value in scanner.items() if name != "named"}}
    if named:
        own["scanner"]["named"] = named
    held = settings(own, kinds)
    if took is None or not held:
        return lines
    del around_all["scanner"]
    return HoldInput(settings=held, duration=took, do=(lines,))


def _stimulated(
    recording: Block,
    stimulated: Sequence[tuple[float, float]],
    light: Light,
    kinds: Mapping[str, str],
) -> Block:
    """The recording, and beside it what the sample was stimulated with, and when."""
    lit = {part: own for part, own in light.set.items() if kinds[part] == "MODULATOR"}
    holds = [
        HoldInput(
            role=HoldRole.MANIPULATION,
            settings=settings(lit, kinds),
            at=constant(seconds(round(begun, 6)), KnownBy.MEASURED),
            duration=constant(seconds(round(took, 6)), KnownBy.MEASURED),
        )
        for begun, took in stimulated
    ]
    return grouped([grouped(recording, at=constant("0 s")), *holds], TOGETHER)


def _locked(recording: Block, lock: FocusLock, stack: bool, dated: bool) -> Block:
    """The recording, with the Perfect Focus System that was on. It holds one focus, so through
    a stack it cannot have been at work all along, and NIS does not say when it was."""
    description = "The Perfect Focus System was on"
    if lock.offset is not None and lock.offset >= 0:
        description += f", at an offset of {lock.offset:g}"
    routine = RoutineInput(
        name="Perfect Focus",
        parts=("stage",),
        description=f"{description}.",
        do=None if stack else (recording,),
    )
    if not stack:
        return routine
    first = grouped(recording, at=constant("0 s")) if dated else recording
    return grouped([routine, first], UNKNOWN)


#: What NIS calls what it did with a line it scanned several times.
_LINES = {"average": MEAN, "integrate": SUM}


def _averaged(
    channels: Sequence[NikonChannel | None],
) -> tuple[str, int, Combination | None]:
    """What a point scanner did with every line, and how often."""
    scan = next((c.text.scan for c in channels if c is not None), None)
    mode = ((scan.average_mode if scan else None) or "none").lower()
    if scan is None or mode == "none":
        return "line average", 1, None
    return f"line {mode}", scan.average_count or 1, _LINES.get(mode)


def _read(
    channel: NikonChannel | None,
    light: Light | None,
    kinds: Mapping[str, str],
    gives: tuple[str, ...] | None,
    into: int | None,
) -> ReadInput:
    part = light.detector if light else None
    own: Set = {part: light.set[part]} if light and part else {}
    exposure = channel.camera.exposure_ms if channel and channel.camera else None
    camera = part is not None and kinds[part] == "CCD"
    return ReadInput(
        part=part,
        gives=gives,
        into=None if into is None else (only("c", into),),
        settings=settings(own, kinds) or None,
        # A scan head's is the time a whole frame took.
        duration=constant(seconds(exposure / 1e3)) if exposure and camera else None,
    )
