"""Offline checks of the recording: the order of its blocks, and when each began."""

import datetime
from dataclasses import replace

import numpy as np
import pytest

import nd2_instruments as I
import nd2_recording as R
from nd2_metadata import (
    FrameTable,
    NikonCamera,
    NikonChannel,
    NikonDetector,
    NikonScope,
    Position,
)
from nd2_text import loop_order, read_plane

START = np.datetime64("2026-10-08T16:00:00", "us")
HERE = Position(None, None, 10.0, 20.0, 5.0)


def table(loops, times=None, z=None):
    stamps = None if times is None else [START + np.timedelta64(int(s * 1e6), "us") for s in times]
    return FrameTable.of_loops(loops, stamps, z)


def stack(timepoints, planes, *, z=None, pace=1.0):
    loops = [{"T": t, "Z": n} for t in range(timepoints) for n in range(planes)]
    return table(loops, [pace * n for n in range(len(loops))], z)


def camera_channel(index, slot, exposure=100.0):
    return NikonChannel(
        index,
        f"channel {index}",
        None,
        500.0 + index,
        None,
        modalities=("fluorescence",),
        camera=NikonCamera(name="Flash4.0", exposure_ms=exposure),
        text=read_plane(f"Nikon Ti2, FilterChanger(Turret-Lo): {slot} (block {slot})"),
    )


def scanned_channel(index, series, lines="Average"):
    return NikonChannel(
        index,
        f"dye {index}",
        None,
        500.0,
        488.0,
        modalities=("fluorescence", "laserScanConfocal"),
        detector=NikonDetector(f"CH{index + 1}", 40.0, 0.0, 1.0),
        text=read_plane(
            f"{{Channel Series Mode}}: {series}\n{{Scan Direction}}: One way\n"
            f"{{Line Average Mode}}: {lines}\n{{Line Average/Integrate Count}}: 4"
        ),
    )


def recorded(channels, frames, sizes, loops=(), dims=("t", "c", "z", "y", "x"), **more):
    flags = tuple(flag for channel in channels for flag in channel.modalities)
    scope = NikonScope(objective_name="Plan Apo 60x Oil", modalities=flags, loops=loops)
    kept = tuple(d for d in dims if d in "cyx" or d.upper() in sizes)
    found = R.frames_of(frames, None, sizes, kept, descending_z=more.get("descending_z", False))
    return R.recorded(kept, found, HERE, I.acquisition_of(scope), channels, **more)


def spine(block):
    """The first way down the tree: what every block on it loops over, or its kind."""
    out = []
    while block is not None:
        if block.kind == "LOOP":
            out.append(",".join(each.axis for each in block.over) if block.over else block.name)
        else:
            out.append(block.kind)
        do = getattr(block, "do", None)
        block = do[0] if do else None
    return out


@pytest.mark.parametrize(
    ("text", "loops"),
    [
        ("Metadata:\r\nDimensions: T(3) x XY(4) x λ(2) x Z(5)\r\n", ("T", "P", "C", "Z")),
        ("Dimensions: T'(7) x Z(3) x λ(2)", ("T", "Z", "C")),
        ("Camera Name: Nikon A1plus", ()),
    ],
)
def test_the_order_of_the_loops_is_nis_own(text, loops):
    assert loop_order(text) == loops


def test_a_stack_per_channel():
    channels = [camera_channel(0, 3), camera_channel(1, 4)]
    how = recorded(channels, stack(2, 3), {"T": 2, "C": 2, "Z": 3}, ("T", "C", "Z"))
    assert spine(how.recording) == ["HOLD", "t", "HOLD", "z", "READ"]
    over_t = how.recording.do[0]
    assert over_t.how == "IN_TURN" and over_t.starts.numbers == (0.0, 3.0)
    # Every channel went through the stack, but only the frame has a stamp.
    assert [hold.settings[0].slot.text for hold in over_t.do] == ["3", "4"]
    assert all(hold.do[0].starts is None for hold in over_t.do)


def test_every_channel_at_each_plane():
    channels = [camera_channel(0, 3), camera_channel(1, 4, 50.0)]
    how = recorded(channels, stack(2, 3), {"T": 2, "Z": 3, "C": 2}, ("T", "Z", "C"))
    assert spine(how.recording) == ["HOLD", "t,z", "HOLD", "READ"]
    reads = [hold.do[0] for hold in how.recording.do[0].do]
    assert [read.duration.quantity.to_pint_string() for read in reads] == ["100 ms", "50 ms"]
    assert [read.into[0].start for read in reads] == [0, 1]
    assert reads[0].gives == ("y", "x")


def test_no_order_is_made_up():
    channels = [camera_channel(0, 3), camera_channel(1, 4)]
    how = recorded(channels, stack(2, 3), {"T": 2, "Z": 3, "C": 2})
    assert how.recording.do[0].how == "UNKNOWN"


@pytest.mark.parametrize(
    ("series", "blocks", "order"),
    [
        ("None", ["HOLD", "t,z", "y", "line average", "x", "READ"], "TOGETHER"),
        ("Line 1->4", ["HOLD", "t,z", "y", "HOLD", "line average", "x", "READ"], "IN_TURN"),
        ("Custom", ["HOLD", "t,z", "HOLD", "y", "line average", "x", "READ"], "UNKNOWN"),
    ],
)
def test_a_scanner_reads_at_once_or_line_by_line(series, blocks, order):
    channels = [scanned_channel(0, series), scanned_channel(1, series)]
    # One laser of its own each, so that there is something to change.
    channels[1] = replace(channels[1], excitation_nm=561.0)
    how = recorded(channels, stack(2, 3), {"T": 2, "Z": 3, "C": 2})
    assert spine(how.recording) == blocks
    block, orders = how.recording, []
    while getattr(block, "do", None):
        orders += [block.how.value] if block.how else []
        block = block.do[0]
    assert orders == [order]


@pytest.mark.parametrize(("did", "combined"), [("Average", "MEAN"), ("Integrate", "SUM")])
def test_repeated_lines_say_what_became_of_them(did, combined):
    how = recorded([scanned_channel(0, "None", did)], stack(2, 3), {"T": 2, "Z": 3, "C": 1})
    block = how.recording
    while block.kind != "LOOP" or block.over:
        block = block.do[0]
    assert (block.name, block.times, block.combined.value) == (
        f"line {did.lower()}",
        4,
        combined,
    )


def test_a_top_down_stack_ran_backwards():
    how = recorded(
        [camera_channel(0, 3)],
        table([{"Z": n} for n in range(3)], [0, 1, 2], [9.0, 8.0, 7.0]),
        {"Z": 3},
        descending_z=True,
    )
    [loop] = how.recording.do
    assert loop.ordered is False and loop.starts.numbers == (2.0, 1.0, 0.0)
    stage = next(s for s in how.recording.settings if s.part == "stage")
    assert stage.z.numbers == (7.0, 8.0, 9.0)


def test_the_focus_of_a_stack_is_only_what_was_read_out():
    unread = recorded([camera_channel(0, 3)], stack(2, 3), {"T": 2, "Z": 3})
    stage = next(s for s in unread.recording.settings if s.part == "stage")
    assert stage.z is None and stage.x is not None
    flat = recorded([camera_channel(0, 3)], table([{}], [0]), {})
    stage = next(s for s in flat.recording.settings if s.part == "stage")
    assert stage.z.quantity.to_pint_string() == "5 μm"


def test_a_long_run_says_its_focus_per_turn():
    timepoints, planes = 400, 5
    z = [t * 0.01 + n for t in range(timepoints) for n in range(planes)]
    how = recorded([camera_channel(0, 3)], stack(timepoints, planes, z=z), {"T": 400, "Z": 5})
    stage = next(s for s in how.recording.settings if s.part == "stage")
    drift, planes_ = stage.z.values
    assert (drift.axes, planes_.axes) == (("t",), ("z",))
    assert drift.numbers[-1] + planes_.numbers[-1] == pytest.approx(z[-1])


def test_the_first_stamp_is_the_start():
    how = recorded([camera_channel(0, 3)], stack(2, 1), {"T": 2})
    assert how.started_at == datetime.datetime(2026, 10, 8, 16, tzinfo=datetime.UTC)
    unstamped = recorded([camera_channel(0, 3)], table([{"T": 0}, {"T": 1}]), {"T": 2})
    assert unstamped.started_at is None and unstamped.recording.do[0].starts is None


def test_a_colour_picture_is_one_read():
    how = recorded([camera_channel(0, 3)], table([{}], [0]), {}, packed=True)
    [read] = how.recording.do
    assert read.gives == ("c", "y", "x") and read.into is None


def test_every_point_of_a_large_run_in_good_time():
    """96 wells × 500 timepoints × 3 planes."""
    import time

    points, timepoints, planes = 96, 500, 3
    t, p, z = np.meshgrid(np.arange(timepoints), np.arange(points), np.arange(planes), indexing="ij")
    frames = FrameTable(
        {"T": t.ravel(), "P": p.ravel(), "Z": z.ravel()},
        START + np.arange(t.size).astype("timedelta64[s]"),
        np.full(t.size, np.nan),
    )
    begun = time.perf_counter()
    for point in range(points):
        found = R.frames_of(frames, point, {"T": 500, "P": 96, "Z": 3}, ("t", "c", "z", "y", "x"))
    assert found.starts.shape == (timepoints, planes)
    assert time.perf_counter() - begun < 5.0
