# o4fix

Repair gyro/attitude artifacts — jitters and stumbles — in **DJI O4 Pro** air unit footage.

Some O4 Pro firmware revisions record corrupted attitude samples in the MP4
telemetry: impulse spikes, short stalls followed by catch-up jumps, and
multi-hundred-millisecond bursts of fake rotation. Any gyro-based stabilizer
that consumes this telemetry (Gyroflow, or the in-camera EIS pipeline)
reproduces the fake motion as visible jitter in the output.

`o4fix` extracts the attitude quaternion stream from the MP4, detects the
corrupted samples, repairs them, and **writes the cleaned quaternions back
into a copy of the file in place** — no remuxing, the video bits are
untouched. Gyroflow then reads the repaired telemetry from the patched MP4
transparently. It can also export the repaired gyro as a Gyroflow `gcsv` log.

> [!IMPORTANT]
> **Record with in-camera stabilization turned off** (RockSteady /
> HorizonSteady OFF). Only then does the O4 Pro write the full-rate gyro
> stream unbaked, with the video pixels unwarped — which is what makes a
> clean repair + Gyroflow stabilization possible. With RockSteady on, the
> corrupted motion is already rendered into the video and cannot be fully
> undone (see [Recording modes](#recording-modes-and-what-gets-repaired)).

## Install

```bash
# as a tool (recommended)
uv tool install git+https://github.com/019ec6e2/o4fix
# or
pipx install git+https://github.com/019ec6e2/o4fix
# or plain pip
pip install git+https://github.com/019ec6e2/o4fix
```

Dependencies: Python ≥ 3.10, numpy, scipy. No ffmpeg required.

## Usage

```bash
# analyze only: census of artifacts, writes nothing
o4fix DJI_20260731132849_0020_D.MP4 --analyze

# repair: writes DJI_..._0020_D_FIXED.MP4 next to the input
o4fix DJI_20260731132849_0020_D.MP4

# custom output path + Gyroflow gcsv log of the repaired gyro
o4fix DJI_..._0020_D.MP4 -o clean.MP4 --gcsv clean.gcsv
```

Then stabilize the `_FIXED.MP4` in Gyroflow as usual (or load the `.gcsv` as
an external gyro source against the original file).

Example output on a real 96 s EIS-off clip:

```
DJI_20260731132849_0020_D.MP4: DJI O4P (dvtm_O4P.proto)
  video: 2688x1512 @ 48.00 fps, EIS off, focal 1020.0 px, IMU 2000 Hz
  attitude: high-rate stream in djmd, 96586 samples @ 1000 Hz (deduplicated 2x)

artifacts: 1248 events in 96.6s (775.3/min)
  duration ms: median 11, p90 48, max 1013
  screen displacement px: median 11.4, p90 71.4, max 344
  events > 1px: 719   events > 5px: 675   events >10px: 651   events >50px: 192

repairing (robust increment filter + re-integration)...
masked steps: 29321 (30.4% of stream)
steps still above artifact threshold after repair: 60
djmd: patched 193171 quats
dbgi: patched 13911 quats in 4637 samples
```

## Recording modes and what gets repaired

The O4 Pro stores attitude differently depending on whether in-camera EIS
(RockSteady/HorizonSteady) was enabled, and `o4fix` picks the pipeline
automatically:

| mode | attitude stream | repair strategy |
|---|---|---|
| **EIS off** | full-rate quaternions (1000 Hz unique) in the `djmd` track | robust increment filter + re-integration |
| **EIS on** | per-frame quaternions (video fps) in the `dbgi` track | rotation-spline inpainting with per-window validation |

**EIS off (RockSteady/HorizonSteady disabled) is the required setup for the
full fix.** The gyro data is written unbaked at full rate and the video is
unwarped, so feeding Gyroflow clean telemetry gives artifact-free
stabilization.

**EIS on:** the fake motion was already rendered into the video by the
in-camera stabilizer, so repairing the telemetry cannot undo warping that is
baked into the pixels. The repair still cleans what Gyroflow sees, but expect
limited improvement on such clips — for future flights, turn RockSteady off.

### EIS off: dense pipeline

Per-step rotation increments (1 ms apart) are compared against a local median
trend. Real motion — even aggressive freestyle at >1000 °/s — is continuous at
this timescale; the artifacts are impulses and stall/catch-up pairs that
deviate by orders of magnitude. Increments beyond 8× the noise MAD are
replaced with the trend and the attitude is re-integrated:

![dense repair](docs/img/dense_repair.png)

The detection was cross-validated against optical flow of the actual video
frames: the flagged bursts do **not** correspond to real camera motion (the
video is smooth where the gyro reports hundreds of °/s), and after repair the
gyro matches the measured per-frame video rotation at those windows.

### EIS on: sparse pipeline

Stumbles appear as V-shaped excursions of the band-passed integrated step
residual ("angle lag" — the sensor stalls, then catches up):

![sparse census](docs/img/sparse_census.png)

Detected windows are re-inpainted with a `RotationSpline` fitted through the
surrounding clean samples. Every window repair is validated: it is accepted
only if it reduces the local lag metric and stays under a 3° correction bound,
so genuine hard maneuvers are never rewritten:

![sparse repair](docs/img/sparse_repair.png)

## How the MP4 is patched

All attitude quaternions in the DJI telemetry are fixed-size `float32[4]`
payloads inside protobuf messages, so they can be overwritten byte-for-byte at
their original offsets:

- the file is **copied** first; the original is never modified,
- video/audio tracks and every other metadata field keep their exact bytes,
- the stored quaternion double-cover sign convention is preserved.

## Reverse-engineered format notes (dvtm_O4P.proto)

DJI does not publish the schema; these field numbers were recovered by wire
inspection and are documented here for other tools:

```
djmd track (handler "DJI meta"), first sample = clip header:
  1.1.1    proto name "dvtm_O4P.proto"     1.1.10  product "DJI O4P"
  1.8.1    lens focal length (px, f32)     1.9.1   EIS enabled flag
  1.10.1   IMU sampling rate (Hz)          2.3.1/2/3  width/height/fps

djmd per-frame samples (EIS off):
  3.1.1    frame sequence                  3.1.2   frame timestamp (µs)
  3.3.2.1  attitude block timestamp (µs)   3.3.2.3 repeated quat {w,x,y,z f32}
  (raw 2000 Hz stream duplicates each unique 1000 Hz sample)

dbgi track (handler "DJI dbgi"), per-frame samples:
  2.1.1.2  frame timestamp (µs)
  2.1.11.2 attitude quat (w,x,y,z f32)     2.1.11.7.3/.4  same + adjacent quat
```

## Repository layout

- `o4fix/` — the tool.
- `research/` — the exploratory scripts used to reverse-engineer the format,
  characterize the artifacts and validate the repair (optical-flow
  cross-check, plots). Not needed to run the tool;
  `pip install -e .[research]` for their extra dependencies.

## Limitations

- Tested on O4 Pro (`dvtm_O4P.proto`, firmware 01.00.07.00) clips at
  1440×1080@120 (EIS on) and 2688×1512@48 (EIS off). Other firmware or
  products may use different field layouts — run `--analyze` first and check
  that the census looks sane.
- On EIS-off clips the repaired stream removes the fake transients but keeps
  DJI's own low-frequency drift/gravity correction untouched; this is what
  smoothing-based stabilizers expect.
- Accelerometer data is not touched.

## Disclaimer

This is an unofficial community tool, not affiliated with DJI. It always
writes to a copy of your file, but keep your originals anyway.

## License

MIT
