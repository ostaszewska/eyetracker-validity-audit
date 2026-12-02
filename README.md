# Validity flags of a video eye-tracker: data, analysis code and figures

Raw recordings of a Gazepoint GP3 HD video eye-tracker aimed at a model eye moved by a two-axis robotic drive,
and the code that computes, from these recordings, the checks of the tracker's validity flags and the figures.

## Contents

| Path | Contents |
|---|---|
| `data/raw/gaze/<session>/<series>_all_gaze.csv` | 36 recording series exported by Gazepoint Analysis (4 sessions: 16, 20 and 28 February and 3 April 2024) |
| `data/raw/video/*-face.avi` | control-panel video (192 × 144 px, 10 fps) of four series of the session of 16 February 2024 |
| `data/manifest.csv` | every series and video file with its session, group, configuration, pupil diameter and SHA-256 checksum; the scripts read the raw files only through it |
| `src/` | analysis steps (below) |
| `LICENSE`, `data/LICENSE` | licences of the code (MIT) and of the data and figures (CC BY 4.0) |
| `figures/` | the four figures, as PDF, SVG and PNG (400 dpi), as produced by `src/04_figures.py` |

### Series (`data/manifest.csv`)

| Column | Contents |
|---|---|
| `kind` | `gaze` (recording series) or `video` (control-panel video of a series) |
| `run_id` | series identifier, the original file name of the export |
| `session` | date of the recording session; the tracker was calibrated once at the start of each session |
| `path` | file path relative to `data/` |
| `sha256` | SHA-256 checksum of the file, checked by `verify_data.py` |
| `group` | `baseline` (30 series), `drooping eyelid` (3) or `negative control` (3) |
| `configuration` | overlays of the model eye in the series (eyelid, eyelashes) and pupil insert; for the negative controls, the retina element and filling |
| `pupil_mm` | diameter of the pupil insert [mm] |

Series identifiers are the original file names and are partly Polish: `bez_powieki` = no eyelid, `powieka_norm` = normal
eyelid, `powieka_sz` / `pow_szer` = wide-open eyelid, `powieka_opadajaca` / `pow_opad` = drooping eyelid, `rzesy_norm` /
`rz_norm` = normal eyelashes, `rzesy_dlugie` = long eyelashes, `rz_XL` = extra-long eyelashes, `rz_brak` = no eyelashes,
`XL_pupil` / `7mm` = 7 mm pupil, `gliceryna` = glycerine; the prefixes `2_conf_02_calib` and `2_conf(ig)_03_calib` mark
the sessions of 28 February and 3 April. `rzesy_dugie_2` keeps a typing error of the original file name.
The three negative controls are `2_config_03_calib_OEMI_orig` (original retina element, water filling),
`2_config_03_calib_OEMI gliceryna` (original retina element, glycerine filling) and `2_conf_03_calib_3mm` (3 mm pupil
insert with the 3D-printed retina element of the other series).

### Figures of the paper

| Paper | File in `figures/` |
|---|---|
| Fig. 1 | `rotation_response` |
| Fig. 2a, 2b | `series_checks` (left and right panel) |
| Fig. 3 | `eye_images` |
| Fig. 4a, 4b | `out_of_bounds_cells` (left and right panel) |

## Running

Tested with Python 3.13.

```
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt     # Windows: .venv\Scripts\python
python verify_data.py                                    # files present, checksums match
python run_all.py                                        # about 1 min
```

`run_all.py` writes `results/` and `figures/` and saves the log of each step as `results/log_*.txt`. The bootstrap and
Monte Carlo draws come from one seeded generator, so a rerun gives identical numbers; with the package versions of
`requirements.txt` it also gives byte-identical figures (other versions of matplotlib may change the files but not the
plotted values).

## Set-up and protocol (`src/common.py`)

* display 345.4 × 194.3 mm; measured (left) model eye 800 mm from it, 31.5 mm left of the display centre, at its height;
  a second model eye, 63 mm to the right, is moved by the same drive;
* 25 targets on a 5 × 5 grid, 10 s each, in row order from the upper left; the analysis window of each target is
  5.0–9.5 s; flag proportions refer to the 250 s sweep;
* out of bounds: outside the display expanded by 10 % on each side; isolated deviation: more than 5° from the median of
  its cell; impossible motion: more than 5° between adjacent samples (counters differing by one);
* cells need at least 10 valid samples, cell means at least 30 (before and after filtering).

## Analysis steps

| Script | What it computes | Outputs (`results/`) |
|---|---|---|
| `01_flags_and_checks.py` | flag proportions (FPOGV, BPOGV, LPV); out-of-bounds samples, jumps, isolated deviations, pupil-scale value; response of the pupil image to the commanded rotation and jitter; expected positions (affine map per session) and cell errors; boundary and cluster-based filters; sensitivity to the margin and the flag; pupil centre reported on the second model eye; position of the reported pupil centre in the camera image relative to the baseline series of the session; cell errors by session; discrete steps of the pupil-scale value; timing of the pupil movement | `series.csv`, `cells.csv`, `challenge_series.csv`, `summary.json` |
| `02_uncertainty.py` | expected positions fitted without the series concerned; spread of a target across series; Monte Carlo propagation of the geometry; angles referred to the centre of rotation; moving-block bootstrap of the filter shifts; bootstrap intervals of the rotation response; slopes of the first drooping-eyelid series | `uncertainty.json` |
| `03_video_check.py` | position of both model eyes in the video frames against the pupil-centre coordinate LPCX | `video_check.json` |
| `04_figures.py` | figures `rotation_response`, `series_checks`, `eye_images`, `out_of_bounds_cells` | `figures/`, `eye_image_values.json` |

`challenge_series.csv` lists the six challenge series and the extremes over the baseline series; `series.csv` gives,
for every series, the counts and denominators of all proportions, the start time of the recording and the median and
10th–90th percentiles of the reported pupil-centre position (LPCX, LPCY).

## Licence

* Code (`src/`, `run_all.py`, `verify_data.py`): MIT License, see `LICENSE`.
* Data (`data/`) and figures (`figures/`): Creative Commons Attribution 4.0 International (CC BY 4.0), see `data/LICENSE`.
