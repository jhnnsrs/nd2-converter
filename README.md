# nd2-converter

<!-- arkitekt:badge -->
[![Open in Arkitekt](https://arkitekt.live/img/badge/open-in-arkitekt.svg)](https://arkitekt.live/deeplink?orkestrator=%2Fdo%2Fv1%2Frepo.install%3Fsource%3Doci%253Aghcr.io%252Fjhnnsrs%252Fnd2-converter)
<!-- /arkitekt:badge -->

Converts Nikon ND2 files into mikro datasets **natively**: no Bio-Formats, no JVM, no
OME in between. One pyramided `ArrayDataset` per stage position.

It is the sibling of `lif-converter` and `ome-converter`, with the same output contract,
and reads the file with [nd2](https://pypi.org/project/nd2/):

- **Lazy reads.** Each frame is read out of the file when a chunk of it is uploaded,
  one frame per chunk. Nothing is decoded up front, and the file is never copied to a
  scratch Zarr. Only pyramid level 1 (¼ of the base, ⅛ for a z-stack) is persisted,
  next to the download, so that the coarser levels do not each re-read the base.
- **NIS-Elements' own metadata.** nd2's typed record of the run (attributes, text info,
  the experiment's loops, per-channel metadata) is kept verbatim with the file, under
  the point's identifier (`setFileMetadata`, `format: "nikon-nd2"`).
  - What the microscope was and did is the dataset's [recording](#recordings).
  - `nd2_metadata.py` documents where each of these lives. The camera, filter and
    detector details come from nd2's *unstructured* metadata, which nd2 calls
    experimental, so they degrade to absent rather than fail.
- **NIS-derived display.** Each channel is drawn in the colour NIS displayed it in, or,
  failing that, in the colour its emission implies. It opens on p1/p99 of what its layer
  shows: NIS keeps no display window this converter reads.
- **Tuned pyramids.** `levels=0` (the default) halves until the coarsest level is
  ≤ 512 px.

## Recordings

A dataset says once what it was recorded with and how, over all its axes:

- **`recordedWith`** is the light path of all channels as one (`light_path.py`): the source,
  the filters, the objective with its order code, the sample on the stage, and back to the
  camera with its serial number, or to the pinhole, the band and the detector. Every hop says
  what the light is there for: excitation, emission or illumination.
- **`recording`** is what was done, as blocks in blocks (`nd2_recording.py`): loops over the
  timepoints and planes, what was held meanwhile (slots, powers, gains, where the stage was),
  and which detector read which channel for how long.
- **`startedAt`** is the point's first frame stamp (UTC). Every other frame's is a `starts` of
  its loop, in seconds from there.

NIS lists what a run went through, the slowest first ("T(3) x XY(4) x λ(2) x Z(5)"), and says
of a scan head whether its channels were a series. That is the order of the blocks:

| NIS says | Blocks, from the outside in |
|---|---|
| `λ` before `Z` | timepoints, channels in turn, planes, one read of the picture |
| `Z` before `λ` | timepoints and planes, channels in turn, one read of the picture |
| no `λ` for several channels | the same, in an order that is not known |
| Channel Series Mode: None | timepoints and planes, one picture, lines, pixels, detectors together |
| Channel Series Mode: Line | timepoints and planes, lines, channels in turn, pixels, detector |

- **Only what the file states is there.** An image NIS calculated (spectral unmixing) names no
  camera, and gets none.
- **All channels of a frame share its stamp**, so when each channel began within a frame, or
  within a stack taken per channel, is not said.
- **The focus** is what was read out per plane (`Z Coord [µm]`), so a drift shows. A stack
  taken top-down is turned over, and its loop says that it ran the other way.
- **Lines scanned several times** are a loop the data does not show. It says whether they were
  averaged or integrated.
- **A scan head's exposure** is the time a frame took: how long the scanner was held for the
  lines of one picture. Where the channels were a series, or lines were scanned several times,
  NIS does not say whether that is the time of all of them, and it stays a setting of the
  scanner ("Frame Time"). No file says how long a pixel took.
- **The Perfect Focus System** that was on is a routine of the stage around the recording, or
  beside it where there is a stack: it holds one focus, so it was not at work all along.
- **A stimulation** in the events table is what the sample was manipulated with, beside the
  recording, with when it began and how long it took. Only where the file names what did it (a
  digital mirror device), and not of a run over several points: it does not say whose it was.
- **Wavelengths** NIS states of a channel without a part that shows them are what the file
  claims (`stated`).
- **Not told apart:** a run set to skip a channel at some timepoints or planes. NIS writes
  black pictures there, and the recording says they were read.

NIS keeps part of this in prose alone, which `nd2_text.py` reads:

- **The light source** is the one whose shutter opened for the exposure, with the lines that
  were on and their power. Where the text names none, a laser system's lines come from the
  filter path. A brightfield, DIC or phase channel is lit from behind the sample, so an epi
  source left on is not its light.
- **What a power is of.** An engine NIS calls an "AOTF Multilaser" states what the AOTF let
  through, so that is a part of its own behind each line, and an LU-NV states the laser head's
  output beside it. An A1 only says "Laser Power", which stays with the laser. A Sola's
  voltage on a scale to 100 is taken for its intensity, and marked as inferred.
- **The camera** has its settings under NIS's names, the temperature it had, and the size of
  its pixel. Not that of a DS-Qi2, which NIS writes with the zoom already in it. Not how many
  pixels either: NIS counts those of the readout format.
- **From data sheets** come a few things the parts are sold as (`datasheets.py`): how many pixels
  a camera has and how large a DS-Qi2's are, the working distance of an objective, what a Sola
  is. They are marked `ASSUMED`, with the document as the reason, and only fill what the file
  leaves open. A name that fits several models ("Kinetix", "Andor Zyla") gets nothing.
- **Between them** stand the TIRF mirror, a zoom lens before the camera, and for light from
  behind the polarizer and the condenser, where the file has them.
- **Filter turrets and wheels** are changers: the slot each stood at, and the filter in it
  where the user named it, with its band where it is named after that ("680/42"). A changer whose name does not say where in the light it stands
  ("Filter2") is left to the file's metadata, which keeps the text verbatim.

The channels' modality flags decide how the path is read (`nd2_instruments.py`). There is no
system name to match, as there is in a LIF.

| Model | Flags | Light path |
|---|---|---|
| `nikon.point-scanning` | laserScanConfocal, pmt, gaasp, multiphoton, nonDescannedDetector | lines → dichroic → scanner → objective → sample, and back → pinhole → band → PMT/GaAsP (A1, AX, C2). A non-descanned detector takes the light off the objective, the transmitted detector sits behind the sample. |
| `nikon.spinning-disk` | spinningDiskConfocal, sora, dsdConfocal, sweptField…, RCM, iSIM, liveSR | lines → disk → objective → sample → objective → disk → camera |
| `nikon.sim`, `nikon.tirf` | SIM, TIRF | lines → objective → sample → objective → camera |
| `nikon.widefield` | camera, fluorescence, brightfield, DIC, phase | source → filters → objective → sample → objective → filters → camera |
| `nikon.generic` | none | what the file names |

The first matching row wins. The path's identifier is the stand, by its product name. The
model, the zoom and the relay magnification of a camera system are in the file's metadata:
the zoom does not always agree with the pixel size NIS calibrated.

Only the files of the nd2 project's test set have been checked: Ti, Ti2, A1, spinning
disk, DS-Fi3/Qi2 colour cameras, Flash4.0, Kinetix, Andor. SIM and TIRF are read from the
flags alone.

## Placement

Every calibrated point is registered into one micrometer world. An axis NIS did not
calibrate (`axesCalibrated`) is not given a scale. `voxel_size()` answers 1.0 for such
an axis, which would claim one pixel is one micrometer. An uncalibrated image is staged
in its own pixel grid.

- **x/y**: NIS records each point's stage position as the centre of its field, read
  here from that point's first frame. The world is laid out the way the pixels are, so
  each stage centre is carried into it by the nearest axis-aligned orientation the file
  records. That is the pixel → stage matrix where NIS calibrated one, else the camera
  matrix, which on most Nikon cameras is a 180° turn. Without this, a grid of fields
  would be mirrored. The degree or two of rotation left over cannot be expressed by a
  scale-and-offset placement, so it is recorded in the file's metadata and not applied.
- **z**: a stack is placed at its lowest plane, from the per-plane `Z Coord [µm]` NIS
  recorded. The frame metadata's stage z is not used: it is constant over a stack, and
  is the bottom plane in some files and the home plane in others. A stack NIS acquired
  top-down is turned over, so that z grows with the index.
- **All or nothing**: an image shares the world only where every spatial axis it has is
  placed. A stack whose planes were driven by a piezo NIS did not read out has no
  `Z Coord`, so it is registered, calibrated, into a micrometer space of its own. A
  stage at exactly (0, 0) is a system without an encoded stage, not a position.

## Multipoint runs and scenes

A multipoint run is one ND2 with a `P` axis. Every point is uploaded and registered.
Points whose fields touch share one mosaic scene: a grid NIS acquired but did not
stitch. Points that do not touch (the wells of a plate, or points picked across a
slide) each get a scene of their own, since a scene over them would be mostly empty
space. A mosaic is capped at 48 layers, so a larger touching grid also gets a scene per
point rather than none. Whether the points will share a scene is decided from the header
before any pixel is read, so each snapshot is rendered at the size of its scene. An
image NIS stitched itself is one field.

A colour camera with several channels (`C` × `S`, e.g. two DS-Fi3 exposures) becomes one
packed-RGB dataset per channel, and they share their point's scene.

## The action

**Convert Nikon ND2 file to Datasets** (`convert_nd2_file_to_datasets`) takes a mikro
`File`, plus `levels` (0 = auto), `method`, `stage_scene`, `world_name` and `snapshot`.
`snapshot` is on by default: each staged scene gets a maximum projection of its layers
as its snapshot. Each staged scene is also set as the default scene of every dataset in
it. It returns the datasets it made. If one point fails, it is logged and the rest still
convert. Legacy (JPEG 2000) ND2 files are refused.

## Checked against

`tests/golden` holds two readings of each real sample file: Bio-Formats', which this converter does
not use, and what the converter sent when it was last reviewed. The tests run the whole action and
compare every image: size, type, pixels, pixel size, objective, stage, time, and per channel its
name, wavelengths, exposure and pinhole. Where the two readers differ on purpose,
`tests/known.py` says why.

- `uv run pytest` checks the 32 smaller samples of the nd2 project, packed in `tests/data`.
- `ND2_SAMPLES=/folder uv run pytest` checks all 56 that have a golden file.
- `uv run --with bffile python tests/make_golden.py FILE...` writes a golden file (needs Java).

## Developing

```sh
uv run pytest                              # offline: no server, no file
ND2_SAMPLES=~/nd2-samples uv run pytest    # also against nd2's sample files (see tests/test_samples.py)
uv run arkitekt check
uv run arkitekt plugin build -p linux/amd64
```
