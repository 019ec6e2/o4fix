# Research scripts

Exploratory scripts used to reverse-engineer the O4 Pro telemetry format,
characterize the gyro artifacts, and validate the repair algorithms that were
then consolidated into the `o4fix` package. Kept for reference; they are not
needed to run the tool.

Notes:

- Run them from the repository root (`python research/<script>.py`); they
  expect test clips under `data/` and read/write their `.npz` intermediates
  relative to the working directory.
- Source file paths are hardcoded at the top of each script.
- Some need extra dependencies: `pip install -e .[research]`
  (matplotlib for the plots, OpenCV for the optical-flow cross-check).
  `dump_djmd.py` additionally shells out to `ffprobe`.

Rough map:

| script | purpose |
|---|---|
| `walk_boxes.py`, `read_dbgi.py`, `dump_djmd.py` | MP4 box / protobuf wire exploration |
| `extract_dbgi_quats.py`, `extract20.py` | attitude extraction (EIS-on / EIS-off layouts) |
| `analyze_gyro.py`, `detect_*.py`, `census20.py`, `analyze20.py` | artifact detection experiments and censuses |
| `flow_check.py` | optical-flow vs gyro cross-validation |
| `repair_gyro.py`, `repair_iterate.py`, `repair20.py` | repair algorithm development |
| `patch_mp4.py`, `patch20.py` | in-place MP4 patchers |
| `plot_*.py`, `final_report.py` | figures |
