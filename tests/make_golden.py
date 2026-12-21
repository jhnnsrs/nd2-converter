"""Writes ``tests/golden``: per sample, Bio-Formats' facts and this converter's, once reviewed.

    uv run --with bffile python tests/make_golden.py SAMPLE...            # needs Java
    uv run --with bffile python tests/make_golden.py --ours SAMPLE...     # keep Bio-Formats' part

Look at the diff before committing it: ``ours`` is what the tests will hold the converter to.
"""

import json
import logging
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]

import battery
from known import ACTION, APP

GOLDEN = HERE / "golden"
#: A plane larger than this is not read.
LARGEST = 3e7


class _Patch:
    def setattr(self, target: Any, name: str, value: Any) -> None:
        setattr(target, name, value)

    def setenv(self, name: str, value: str) -> None:
        os.environ[name] = value


def bioformats(path: Path) -> dict[str, Any]:
    import bffile

    with bffile.BioFile(str(path)) as file:
        planes = []
        for series in range(file.series_count()):
            shape = file.core_metadata(series).shape
            ends = [{"t": 0, "c": 0, "z": 0}, {"t": shape.t - 1, "c": shape.c - 1, "z": shape.z - 1}]
            planes.append(
                [battery.plane(file.read_plane(**at, series=series)) for at in ends] if shape.y * shape.x < LARGEST else []
            )
        return {
            "version": bffile.BioFile.bioformats_version(),
            "images": battery.bioformats(file.ome_xml, planes),
        }


def main() -> None:
    logging.disable(logging.CRITICAL)
    keep = "--ours" in sys.argv
    GOLDEN.mkdir(exist_ok=True)
    for path in map(Path, (argument for argument in sys.argv[1:] if not argument.startswith("--"))):
        target = GOLDEN / f"{path.name}.json"
        theirs = json.loads(target.read_text())["bioformats"] if keep and target.exists() else bioformats(path)
        with tempfile.TemporaryDirectory() as scratch:
            ours = battery.sent(ACTION, APP, path, _Patch(), Path(scratch))
        target.write_text(json.dumps({"bioformats": theirs, "ours": ours}, indent=1, ensure_ascii=False) + "\n")
        print(path.name, len(theirs["images"]), "images, ours", len(ours))


if __name__ == "__main__":
    main()
