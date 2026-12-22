"""Offline checks of the instrument models and the light paths: which model a file's flags
pick, and what each channel's light went through.

The channels are shaped like the sample files' (``cluster.nd2`` for the A1,
``1_noadd_020.nd2`` for the spinning disk), and the prose is theirs.
"""

import pytest

import nd2_instruments as I
from nd2_metadata import NikonCamera, NikonChannel, NikonDetector, NikonScope
from nd2_text import read_plane

OBJECTIVE = {
    "objective_name": "Plan Apo λ 60x Oil",
    "objective_code": "MRD00105",
    "magnification": 60.0,
    "numerical_aperture": 1.4,
}

SPINNING = """
Nikon Ti, FilterChanger(Turret1): 1
LU-NV NIDAQ, Shutter(LU-NV): Active
LU-NV NIDAQ, MultiLaser(LU-NV NIDAQ):
     Line:5; ExW:561; Power:  0.0; Off; Head Power:100.0
     Line:6; ExW:594; Power: 23.0; On; Head Power:100.0
CSU, FilterChanger(CSU DM): 2 (Empty)
CSU, FilterChanger(CSU BA): 3 (Texas Red HYQ (Em))
CSU, Shutter(CSU): Opened
"""

WIDEFIELD = """
Camera Settings:   Gain: 6.2x
Microscope Settings:   Nikon Ti2, FilterChanger(Turret-Lo): 4 (96375 - mCherry-C (mCherry))
Nikon Ti2, Shutter(FL-Lo): Open
Prior ProScan II, FilterChanger(Filter2): 5 (ET600/50)
Lida, Shutter(Lida): Closed
Lida, MultiLaser(Lida):
     Line:1; ExW:450; Power:100.0; On; ND:0
Sola, Shutter(Sola): Active
"""


def a1_channel(**kw):
    values = dict(
        index=0,
        name="5-FAM/pH 9.0",
        color=(120, 233, 15),
        emission_nm=525.0,
        excitation_nm=488.0,
        modalities=("fluorescence", "laserScanConfocal", "gaasp"),
        pinhole_um=38.3,
        excitation_lines=(488.0, 561.0),
        emission_band=(500.0, 550.0),
        camera=NikonCamera(name="Nikon A1plus", family="Nikon A1", exposure_ms=997.0),
        detector=NikonDetector("CH2", 37.0, -29.0, 0.5),
    )
    values.update(kw)
    return NikonChannel(**values)


def light(channel, **scope):
    """The channel's light path: its elements by id, and its hops by role."""
    values = {"modalities": channel.modalities, **OBJECTIVE, **scope}
    path = I.acquisition_of(NikonScope(**values)).channel_path(channel)
    hops: dict[str, list[tuple[str, str]]] = {}
    for edge in path.edges:
        for role in edge.roles:
            hops.setdefault(role.value, []).append((edge.source, edge.target))
    return {element.id: element for element in path.elements}, hops


def stations(hops):
    return [hops[0][0], *(target for _, target in hops)]


@pytest.mark.parametrize(
    ("flags", "key"),
    [
        (("fluorescence", "laserScanConfocal", "pmt"), "nikon.point-scanning"),
        (("fluorescence", "multiphoton"), "nikon.point-scanning"),
        (("brightfield", "spinningDiskConfocal"), "nikon.spinning-disk"),
        (("fluorescence", "camera", "sora"), "nikon.spinning-disk"),
        (("fluorescence", "camera", "SIM"), "nikon.sim"),
        (("fluorescence", "camera", "TIRF"), "nikon.tirf"),
        (("fluorescence", "camera"), "nikon.widefield"),
        (("brightfield",), "nikon.widefield"),
        ((), "nikon.generic"),
    ],
)
def test_the_flags_pick_the_model(flags, key):
    assert I.identify(NikonScope(modalities=flags)).key == key


def test_an_a1_channel_is_scanned_pinholed_and_detected():
    elements, hops = light(a1_channel(), zoom=2.5)
    assert stations(hops["EMISSION"]) == [
        "stage",
        "objective",
        "scanner",
        "pinhole",
        "detection-band",
        "detector",
    ]
    assert ("laser-488", "scanner") in hops["EXCITATION"]
    assert ("laser-561", "scanner") in hops["EXCITATION"]
    # The channel's own line has the power NIS states for it, the other none.
    assert elements["laser-488"].config.intensity == 0.005
    assert elements["laser-561"].config is None
    assert elements["scanner"].config.zoom == 2.5
    assert elements["detector"].behaviour == "nikon/gaasp"
    assert (elements["detector"].config.gain, elements["detector"].config.offset) == (
        37.0,
        -29.0,
    )
    assert elements["objective"].identifiers[0].value == "MRD00105"


def test_a_non_descanned_detector_takes_the_light_off_the_objective():
    _, hops = light(
        a1_channel(
            modalities=("fluorescence", "multiphoton"), excitation_lines=(920.0,)
        )
    )
    assert stations(hops["EMISSION"]) == [
        "stage",
        "objective",
        "detection-band",
        "detector",
    ]


def test_a_transmitted_a1_channel_ends_behind_the_sample():
    channel = a1_channel(
        modalities=("transmitDetector", "laserScanConfocal"), name="TD"
    )
    _, hops = light(channel)
    assert set(hops) == {"ILLUMINATION"}
    assert ("stage", "detector") in hops["ILLUMINATION"]


def test_a_spinning_disk_channel_crosses_the_disk_both_ways():
    channel = NikonChannel(
        0,
        "mCherry",
        None,
        594.0,
        None,
        modalities=("fluorescence", "spinningDiskConfocal"),
        camera=NikonCamera(
            name="Flash4.0, SN:101412", exposure_ms=300.0, binning="2x2"
        ),
        text=read_plane(SPINNING),
    )
    elements, hops = light(channel)
    assert stations(hops["EXCITATION"]) == [
        "laser-594",
        "csu-dm",
        "disk",
        "turret1",
        "objective",
        "stage",
    ]
    assert stations(hops["EMISSION"]) == [
        "stage",
        "objective",
        "turret1",
        "disk",
        "csu-dm",
        "csu-ba",
        "camera",
    ]
    assert elements["laser-594"].config.intensity == 0.23
    assert (
        elements["csu-dm"].empty
        and elements["csu-ba"].active.label == "Texas Red HYQ (Em)"
    )
    # The slot is known, what stood in it is not.
    assert (
        elements["turret1"].slot,
        elements["turret1"].active,
        elements["turret1"].empty,
    ) == ("1", None, None)
    assert elements["camera"].identifiers[0].value == "Flash4.0, SN:101412"
    assert elements["camera"].config.binning == 2


def test_a_widefield_channel_is_lit_by_the_source_that_was_open():
    channel = NikonChannel(
        0,
        "mCherry",
        None,
        642.0,
        562.0,
        modalities=("fluorescence",),
        camera=NikonCamera(),
        text=read_plane(WIDEFIELD),
    )
    elements, hops = light(channel)
    assert [e.label for e in elements.values() if e.kind in ("LAMP", "LASER")] == [
        "Sola"
    ]
    assert stations(hops["EXCITATION"]) == ["lamp", "turret-lo", "objective", "stage"]
    block = elements["turret-lo"].active
    assert (block.label, block.identifiers[0].value) == (
        "96375 - mCherry-C (mCherry)",
        "96375",
    )
    assert elements["camera"].config.gain == 6.2
    # Where in the light "Filter2" stands is not said.
    [filters] = [
        d
        for d in I.acquisition_of(NikonScope()).channel_devices(channel)
        if d.kind == "filter"
    ]
    assert [(s.name, s.text) for s in filters.settings] == [
        ("Prior ProScan II Filter2", "5: ET600/50")
    ]


def test_a_brightfield_channel_is_lit_from_behind():
    channel = NikonChannel(
        0,
        "BF",
        None,
        None,
        None,
        modalities=("brightfield",),
        text=read_plane("Nikon Ti2, Shutter(DIA LED): Active"),
    )
    _, hops = light(channel, camera=NikonCamera(name="Kinetix"))
    assert stations(hops["ILLUMINATION"]) == ["lamp", "stage", "objective", "camera"]
    # An epi source left on is no light of it.
    channel = NikonChannel(
        0,
        "BF",
        None,
        None,
        None,
        modalities=("brightfield",),
        text=read_plane("Sola, Shutter(Sola): Active"),
    )
    elements, _ = light(channel)
    assert "lamp" not in elements


def test_a_scan_heads_frame_time_is_no_exposure():
    scope = NikonScope(
        modalities=("laserScanConfocal",), camera=NikonCamera(family="Nikon A1")
    )
    acquisition = I.acquisition_of(scope)
    found = {d.label: {s.name for s in d.settings} for d in acquisition.devices()}
    assert "scan-head" in found and "camera" not in found
    assert {
        s.name
        for d in acquisition.channel_devices(a1_channel())
        for s in d.settings
        if d.label == "scan-0"
    } == {"frame-time"}
