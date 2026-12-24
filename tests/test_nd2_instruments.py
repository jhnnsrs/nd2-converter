"""Offline checks of the instrument models and the light paths: which model a file's flags
pick, and what each channel's light went through.

The channels are shaped like the sample files' (``cluster.nd2`` for the A1,
``1_noadd_020.nd2`` for the spinning disk), and the prose is theirs.
"""

from dataclasses import replace

import pytest

import nd2_instruments as I
from nd2_metadata import NikonCamera, NikonChannel, NikonDetector, NikonScope
from nd2_text import FilterSlot, read_plane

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
        "modulator-594",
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
    # The head gave all it had, and 23 % of that was let through; by what is not said.
    assert set_["laser-594"]["intensity"].number == 1.0
    assert set_["modulator-594"]["transmission"].number == 0.23
    assert (elements["modulator-594"].label, elements["modulator-594"].subkind) == (None, None)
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


def camera_channel(text, *flags, **camera):
    return NikonChannel(
        0,
        "one",
        None,
        600.0,
        None,
        modalities=flags or ("fluorescence",),
        camera=NikonCamera(name="Andor DU-897", **camera),
        text=text if not isinstance(text, str) else read_plane(text),
    )


def test_an_aotf_lets_through_what_the_engine_states_as_power():
    text = read_plane(
        "NIDAQ, Shutter(Omicron): Active\nNIDAQ, MultiLaser(Omicron):\n"
        "     Line:1; ExW:405; Power: 30.0; On"
    )
    text = replace(text, sources=tuple(replace(s, modulator="AOTF") for s in text.sources))
    elements, set_, hops = light(camera_channel(text))
    assert stations(hops["EXCITATION"])[:2] == ["laser-405", "aotf-405"]
    assert elements["aotf-405"].subkind == "AOM"
    # What the laser itself gave is not said.
    assert set_["laser-405"] == {} and set_["aotf-405"]["transmission"].number == 0.3


def test_a_lamps_voltage_is_only_taken_for_its_intensity():
    said = "Sola, Shutter(Sola): Active\nSola, Illuminator(Sola) Voltage: 50.0"
    _, set_, _ = light(camera_channel(said))
    intensity = set_["lamp"]["intensity"]
    assert (intensity.number, intensity.known_by) == (0.5, "INFERRED")
    assert "scale to 100" in intensity.reason
    # Of the stand's own lamp nobody says how far it goes.
    said = "Nikon Ti, Shutter(DIA): Active\nNikon Ti, Illuminator(Illuminator-DIA) Voltage: 5.5"
    _, set_, _ = light(camera_channel(said, "brightfield"))
    assert set_["lamp"] == {}


def test_light_from_behind_crosses_the_polarizer_and_the_condenser():
    said = (
        "Nikon Ti2, Shutter(DIA LED): Active\nNikon Ti2, Illuminator(DIA) Iris intensity: 3.0\n"
        "Condenser: 5 (OPEN)\nPolarizer, position: In"
    )
    elements, set_, hops = light(camera_channel(said, "brightfield"))
    way = stations(hops["ILLUMINATION"])
    assert way[:4] == ["lamp", "polarizer", "condenser", "stage"]
    assert elements["condenser"].slots[0].holds is None
    # A lamp with a setting that is no power would not be said to have been on.
    assert set_["lamp"]["stated"]["iris"].value.number == 3.0 and len(set_["lamp"]) == 1
    # They stand on the other side of the sample from an epi channel's light.
    elements, _, _ = light(camera_channel(said))
    assert not {"polarizer", "condenser"} & set(elements)


def test_the_camera_and_what_stands_before_it():
    said = (
        "Readout Speed: 10 MHz\nConversion Gain: Gain 3\nTemperature: -79.7\u00b0C\n"
        "Vertical Shift Speed: 3.3 \u00b5s\nSoftware Gain: 1.0"
    )
    elements, set_, hops = light(camera_channel(said, pixel_um=13.0), zoom=1.5)
    named = set_["camera"]["named"]
    assert named["Readout Speed"].quantity.to_pint_string() == "10 MHz"
    assert named["Conversion Gain"].text == "Gain 3"
    assert named["Software Gain"].number == 1.0
    assert named["Temperature"].known_by == "MEASURED"
    assert elements["camera"].nominal.pixel_size.to_pint_string() == "13 \u03bcm"
    assert elements["relay-lens"].nominal.magnification == 1.5
    assert ("relay-lens", "camera") in hops["EMISSION"]


def test_no_temperature_is_exactly_zero():
    assert read_plane("Temperature: 0.0\u00b0C").camera_celsius is None


def test_the_tirf_mirror_stands_before_the_turret():
    said = "Nikon Ti, FilterChanger(Turret1): 3 (TIRF)\nTIRFMirror State: {}\nTIRFPosition Position: 2290.0"
    _, set_, hops = light(camera_channel(said.format("On")))
    assert stations(hops["EXCITATION"])[:2] == ["tirf-mirror", "turret1"]
    assert set_["tirf-mirror"]["named"]["Position"].number == 2290.0
    elements, _, _ = light(camera_channel(said.format("Off")))
    assert "tirf-mirror" not in elements


@pytest.mark.parametrize(
    ("label", "band"),
    [
        ("680/42", (659.0, 701.0)),
        ("ET600/50", (575.0, 625.0)),
        ("ET455/50m", (430.0, 480.0)),
        ("405/488", None),
        ("96372 - GFP-4050B", None),
        ("FF409/493/573", None),
        (None, None),
    ],
)
def test_a_filter_named_after_its_band(label, band):
    assert FilterSlot("Nikon Ti2", "EM Wheel1", "4", label).band_nm == band


def test_a_wheels_filter_has_its_band():
    elements, _, _ = light(camera_channel("Nikon Ti2, FilterChanger(EM Wheel1): 4 (680/42)"))
    [band] = elements["em-wheel1-4"].nominal.bands
    assert (band.min.to_pint_string(), band.max.to_pint_string()) == ("659 nm", "701 nm")
