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
    """The channel's light: its elements by id, those in a changer included, how each was set,
    and its hops by role."""
    values = {"modalities": channel.modalities, **OBJECTIVE, **scope}
    [made] = I.acquisition_of(NikonScope(**values)).lights([channel])
    path = made.path
    hops: dict[str, list[tuple[str, str]]] = {}
    for edge in path.edges:
        for role in edge.roles:
            hops.setdefault(role.value, []).append((edge.source, edge.target))
    elements = {element.id: element for element in path.elements}
    for element in path.elements:
        for slot in getattr(element, "slots", None) or ():
            if slot.holds:
                elements[slot.holds.id] = slot.holds
    return elements, made.set, hops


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
    elements, set_, hops = light(a1_channel(), zoom=2.5)
    assert stations(hops["EMISSION"]) == [
        "stage",
        "objective",
        "scanner",
        "pinhole",
        "ch2-band",
        "ch2",
    ]
    assert ("laser-488", "scanner") in hops["EXCITATION"]
    assert ("laser-561", "scanner") in hops["EXCITATION"]
    # The channel's own line has the power NIS states for it, the other none.
    assert set_["laser-488"]["intensity"].number == 0.005
    assert set_["laser-561"] == {}
    assert set_["scanner"]["zoom"].number == 2.5
    assert elements["ch2"].behaviour == "nikon/gaasp"
    assert (set_["ch2"]["gain"].number, set_["ch2"]["offset"].number) == (37.0, -29.0)
    assert elements["objective"].identifiers[0].value == "MRD00105"


def test_a_non_descanned_detector_takes_the_light_off_the_objective():
    _, _, hops = light(
        a1_channel(
            modalities=("fluorescence", "multiphoton"), excitation_lines=(920.0,)
        )
    )
    assert stations(hops["EMISSION"]) == [
        "stage",
        "objective",
        "ch2-band",
        "ch2",
    ]


def test_a_transmitted_a1_channel_ends_behind_the_sample():
    channel = a1_channel(
        modalities=("transmitDetector", "laserScanConfocal"), name="TD", detector=None
    )
    _, _, hops = light(channel)
    assert set(hops) == {"ILLUMINATION"}
    assert ("stage", "transmitted-detector") in hops["ILLUMINATION"]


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
    elements, set_, hops = light(channel)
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
    assert set_["laser-594"]["intensity"].number == 0.23
    [slot] = elements["csu-dm"].slots
    assert (slot.name, slot.holds) == ("2", None)
    assert elements["csu-ba"].slots[0].holds.label == "Texas Red HYQ (Em)"
    # The slot is known, what stood in it is not.
    assert set_["turret1"]["slot"].text == "1"
    assert elements["turret1"].slots[0].holds.kind == "CUSTOM"
    assert elements["camera"].identifiers[0].value == "Flash4.0, SN:101412"
    assert set_["camera"]["binning"].number == 2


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
    elements, set_, hops = light(channel)
    assert [e.label for e in elements.values() if e.kind in ("LAMP", "LASER")] == [
        "Sola"
    ]
    assert stations(hops["EXCITATION"]) == ["lamp", "turret-lo", "objective", "stage"]
    block = elements["turret-lo-4"]
    assert (block.label, block.identifiers[0].value) == (
        "96375 - mCherry-C (mCherry)",
        "96375",
    )
    assert set_["camera"]["gain"].number == 6.2
    # Where in the light "Filter2" stands is not said.
    assert "filter2" not in elements


def test_an_image_nis_calculated_names_no_camera():
    channel = NikonChannel(0, "YFP only", None, 530.0, None, modalities=("fluorescence",))
    elements, _, _ = light(channel)
    assert "camera" not in elements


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
    _, _, hops = light(channel, camera=NikonCamera(name="Kinetix"))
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
    elements, _, _ = light(channel)
    assert "lamp" not in elements


def test_a_scan_heads_frame_time_is_no_exposure():
    _, set_, _ = light(a1_channel())
    assert set_["scanner"]["named"]["Frame Time"].quantity.to_pint_string() == "997 ms"
    assert "exposure" not in set_["ch2"]
