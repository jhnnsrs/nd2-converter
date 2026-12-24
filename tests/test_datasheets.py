"""What is taken from the makers' data sheets: only of exactly that part, and marked as such."""

import pytest

from datasheets import camera_sheet, filled, lamp_sheet, objective_sheet


def test_a_sheet_fills_a_gap_and_says_where_from():
    nominal = filled({"pixel_size": "13 um"}, camera_sheet("Andor DU-888 X-10169", 13.0))
    assert (nominal["pixel_size"], nominal["width"], nominal["height"]) == ("13 um", 1024, 1024)
    assert [(b.of, b.known_by.value) for b in nominal["basis"]] == [
        ("width", "ASSUMED"), ("height", "ASSUMED"),
    ]
    assert all("Andor" in b.reason for b in nominal["basis"])


def test_the_pixel_nis_writes_wrongly_is_the_data_sheet_s():
    nominal = filled({"pixel_size": None}, camera_sheet("Camera Nikon DS-Qi2", None))
    assert nominal["pixel_size"] == "7.3 um"
    assert nominal["basis"][0].of == "pixelSize"


def test_a_camera_whose_pixel_is_another_is_another_camera():
    assert camera_sheet("Andor DU-888 X-10169", 16.0) is None


@pytest.mark.parametrize(
    "name",
    [
        None, "Kinetix, A23J723006", "Andor Zyla VSC-07296", "Flash4.0 LT, SN:1",
        "Fusion BT, SN:1", "Nikon A1plus",
    ],
)
def test_a_name_that_fits_several_models_or_none_gets_nothing(name):
    assert camera_sheet(name, None) is None


@pytest.mark.parametrize(
    ("name", "aperture", "distance"),
    [
        ("Plan Apo \u03bb 10x", 0.45, "4 mm"),
        ("Plan Apo VC 100x Oil DIC N2 DIC N2", 1.4, "0.13 mm"),
        ("Plan Apo \u03bb 60x", 1.4, None),  # the oil one goes by another name
        ("Plan Apo 100x Oil DIC H", 1.4, None),
        (None, None, None),
    ],
)
def test_an_objective_is_known_by_name_and_aperture(name, aperture, distance):
    sheet = objective_sheet(name, aperture)
    assert (sheet and sheet.says["working_distance"]) == distance


def test_a_lamp():
    assert lamp_sheet("Sola").says == {"lamp_type": "solid-state"}
    assert lamp_sheet("Lida") is None
