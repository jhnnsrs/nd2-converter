"""What the battery needs to know of this converter, and where it knowingly says otherwise."""

import os
from pathlib import Path

import app as APP

ACTION = APP.convert_nd2_file_to_datasets

#: The nd2 project's own samples: https://github.com/tlambert03/nd2/releases/tag/test-data
SAMPLES = Path(os.environ["ND2_SAMPLES"]).expanduser() if os.environ.get("ND2_SAMPLES") else None
#: Samples whose pixels were blanked to be packed: none, they are small.
BLANKED: frozenset[str] = frozenset()

#: ``(sample, field)``, both as patterns, and why Bio-Formats is not followed there.
KNOWN: dict[tuple[str, str], str] = {
    ("JOBS_*", "size"): "Bio-Formats finds three channels in a file of one; nd2's own published shapes say one",
    ("JOBS_*", "planes"): "as above: it reads its three channels out of one frame",
    ("JOBS_*", "channel.[12].*"): "as above",
    ("dims_t3y32x32.nd2", "size"): "as JOBS",
    ("dims_t3y32x32.nd2", "planes"): "as JOBS",
    ("dims_t3y32x32.nd2", "channel.[12].*"): "as JOBS",
    ("dims_rgb_*c2*", "images"): "each colour picture is a dataset of its own; Bio-Formats gives one image of both",
    ("t?p3*", "stage_um.*"): "a stage at exactly (0, 0) was not read out",
    ("t1t1t1p3c3z5.nd2", "stage_um.*"): "as above",
    ("*audrosophila.nd2", "channel.*.exposure_ms"): "a scan head's frame time is no exposure: it is how long a picture was scanned",
    ("cluster.nd2", "channel.*.exposure_ms"): "as above",
    ("jonas_*Exception*", "objective.*"): "this old file states it in prose only, or as -1",
    ("jonas_*Exception*", "channel.*.emission_nm"): "as above",
    ("jonas_*Exception*", "pixel_um.z"): "the file calls its z uncalibrated",
    ("jonas_header_test2.nd2", "channel.0.name"): "NIS lists two channels for one: nd2 and Bio-Formats pick differently",
}
