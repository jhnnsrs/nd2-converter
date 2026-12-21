"""What the converter sends for real files, against the golden files in ``tests/golden``.

Each holds two readings of one sample. ``bioformats`` is an independent one: where the
converter says otherwise, `known.KNOWN` has to say why. ``ours`` is what the converter sent
when it was last reviewed: anything that changes it is to be looked at, and, if meant, written
anew with `make_golden.py`.

The samples in ``tests/data`` run everywhere. The others run where the folder `known.SAMPLES`
names holds them.
"""

import json
import tarfile
from fnmatch import fnmatch
from pathlib import Path

import battery
import pytest
from known import ACTION, APP, BLANKED, KNOWN, SAMPLES

HERE = Path(__file__).resolve().parent
GOLDEN = {path.name.removesuffix(".json"): path for path in sorted((HERE / "golden").glob("*.json"))}


@pytest.fixture(scope="module")
def packed(tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("samples")
    for archive in sorted((HERE / "data").glob("*.tar.xz")):
        with tarfile.open(archive) as members:
            members.extractall(folder, filter="data")
    return folder


@pytest.mark.parametrize("name", GOLDEN)
def test_a_sample_is_sent_as_its_golden_file_says(
    name: str, packed: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    folders = [folder for folder in (SAMPLES, packed) if folder is not None and (folder / name).exists()]
    if not folders:
        pytest.skip(f"{name} is not packed, and not in the samples folder")
    golden = json.loads(GOLDEN[name].read_text())
    ours = battery.sent(ACTION, APP, folders[0] / name, monkeypatch, tmp_path)
    theirs = golden["bioformats"]["images"]
    reviewed = golden["ours"]
    if folders[0] == packed and name in BLANKED:  # its pixels are not in the repository
        for image in (*ours, *theirs, *reviewed):
            image["planes"] = []

    reasons = [field for (sample, field) in KNOWN if fnmatch(name, sample)]
    if "images" not in reasons:
        assert len(ours) == len(theirs)
        unexplained = [
            f"image {index}, {field}: {said}"
            for index, (mine, wanted) in enumerate(zip(ours, theirs, strict=True))
            for field, said in battery.disagreements(mine, wanted).items()
            if not any(fnmatch(field, reason) for reason in reasons)
        ]
        assert unexplained == []

    assert json.loads(json.dumps(ours)) == reviewed
