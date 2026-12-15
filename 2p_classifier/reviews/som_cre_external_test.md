# SOM-Cre mice: external test of the PV / SST classifiers

Four SOM-Cre mice (2306, 2307, 2308, 2310) are used as an external test of the PV / SST classifiers. In a SOM-Cre
mouse every GCaMP-expressing cell is SST, so every one of the 121 curated cells has the known label **SST**.

**2311 is excluded from all validations** (decision of 2026-11-24). It is the only SOM-Cre mouse recorded at 7.74 Hz
(2 planes), and its per-plane `iscell.npy` was never curated: the hand-curated list is in `suite2p/combined/iscell.npy`
(81 cells, only 12 of them among the 57 used before). The loaders drop it (`EXCLUDE_MICE` in
`utils/som_cre_windows.py`). Sections 1–4 still describe its data for reference.

**Models tested, all trained once on the 5 training mice:**
- iteration 3: 6 features, logistic regression, open-set layers;
- InceptionTime variants (experiment 3).

No SOM-Cre cell is used for training, calibration or any choice of setting, except in experiments 4 and 4a, which add
SOM-Cre mice to training on purpose.

**Layout of this file:**
- The comparison comes first.
- Then how sessions, days and mice are handled.
- Then the data in detail (sections 1–4) and the iteration-3 test setup and figures (section 5).

## Results: share of SOM-Cre cells called SST

`tau` = 0.7 s. All networks use seed 0.

**What "called SST" means**
- Networks: cell score (logit) > 0.
- Iteration 3: P(SST) > 0.5.

**Reference column:** the same rule on the 109 SST cells of the training mice, under leave-one-mouse-out (LOMO). That's
what to expect if SOM-Cre cells look like the training SST cells.

**Primary scaling: within each SOM-Cre mouse** (how the model is used on any new mouse)

| Approach | All 121 | 2306 (35) | 2307 (27) | 2308 (15) | 2310 (44) | Training SST cells, LOMO |
|---|---|---|---|---|---|---|
| Iteration 3 (6 features) | **69%** | **69%** | **70%** | **67%** | **68%** | 90% |
| InceptionTime 256 frames, window scoring | 16% | 3% | 11% | 13% | 30% | 94% |
| InceptionTime 256 frames, whole-run scoring | 16% | 6% | 7% | 7% | 32% | 95% |
| InceptionTime 128 frames, window scoring | 21% | 11% | 11% | 13% | 36% | 94% |
| InceptionTime 128 frames, whole-run scoring | 21% | 9% | 11% | 13% | 39% | 95% |
| InceptionTime 64 frames, window scoring | 17% | 9% | 11% | 13% | 30% | 95% |
| InceptionTime 64 frames, whole-run scoring | 18% | 9% | 11% | 13% | 32% | 95% |
| InceptionTime 256 frames, **without `pop`** | 36% | 34% | 30% | 13% | 48% | 94% |
| *Exp4: + 3 SOM-Cre mice in training, held-out mouse* | *100%* | *100%* | *100%* | *100%* | *100%* | *88%* (control) |
| *Exp4a: + 1 SOM-Cre mouse in training, each of the other 3* | *100%* | *100%* | *100%* | *100%* | *100%* | *93%* (control) |

The exp4 / exp4a rows (italic) aren't an external test: other SOM-Cre mice were in training. Their training-SST column
is the SST recall of the held-out training mice in their control runs. Window and whole-run scoring give the same
shares. See the Experiment 4 subsection below for why these 100% are probably a shortcut.

**Diagnostic scaling: against the training mice's average scale**

| Approach | All 121 | 2306 | 2307 | 2308 | 2310 |
|---|---|---|---|---|---|
| Iteration 3 (6 features) | **92%** | **89%** | **100%** | **100%** | **86%** |
| InceptionTime 256 frames, window / whole-run | 14% / 14% | 0% / 6% | 7% / 7% | 13% / 7% | 30% / 27% |
| InceptionTime 128 frames, window / whole-run | 17% / 19% | 6% / 11% | 15% / 11% | 13% / 13% | 27% / 32% |
| InceptionTime 64 frames, window / whole-run | 16% / 18% | 9% / 11% | 11% / 15% | 13% / 7% | 25% / 30% |
| InceptionTime 256 frames, without `pop` | 26% | 23% | 26% | 13% | 34% |

**Open-set decisions** (InceptionTime: 256-frame model with Platt calibration and conformal sets, α = 0.1).
Calibration is fitted on the training mice's LOMO scores. A good result is SST or Other, never PV. All 121 cells.

| Approach, scaling | SST | PV (wrong) | Unsure | Other | SST in the conformal set (target 90%) |
|---|---|---|---|---|---|
| Iteration 3, within mouse | **38%** | 31% | 27% | 3% | **69%** |
| InceptionTime, no novelty, within mouse | 1% | 93% | 7% | 0% | 7% |
| InceptionTime, novelty on raw embedding, within mouse | 0% | 1% | 0% | 99% | 7% |
| InceptionTime, novelty on mouse-centered embedding, within mouse | 1% | 74% | 3% | 22% | 7% |
| Iteration 3, training reference | 42% | **4%** | 10% | 44% | **91%** |
| InceptionTime, no novelty, training reference | 1% | 93% | 7% | 0% | 7% |

**What the results say**

1. **Iteration 3 generalizes far better.**
   - Within-mouse scaling: it calls 67–70% of the cells SST in every SOM-Cre mouse.
   - Training-reference scaling: 86–100%, with only 4% firm PV calls.
   - That is below its 90% on the training SST cells within mouse, as expected from the within-mouse bias (section 4,
     issue 4), but similar across all four mice.
2. **InceptionTime calls most SOM-Cre cells PV** (3–39% SST per mouse, 16–21% overall).
   - Window length and scoring rule change this by only a few percentage points.
   - These four mice have hand-drawn ROIs, partly including dendrites (section 4, issue 8).
   - (Before the exclusion, 2311, with suite2p-detected ROIs, was 96–100% SST under InceptionTime. Those were the
     uncurated ROIs, so that contrast is no longer used as evidence.)
3. **The population channel drives most of the wrong PV calls.**
   - Without `pop`, the mice rise to 13–48% SST, and all 121 cells to 36%.
   - **A likely cause, not yet checked:** in the hand-drawn recordings the "non-cell" ROIs are suite2p's own detections,
     which include the somata of other SST cells. Each SST cell is then compared to a population of mostly SST cells,
     so it looks highly coupled. High coupling is what the network reads as PV (exp3 FINDINGS section 5).
   - Large ROIs that include dendrites and neuropil would also raise the coupling.
4. **The open-set layers don't rescue the network on these mice.**
   - Without novelty, 93% of the cells are firm PV calls, and SST is in only 7% of the conformal sets (target 90%).
   - Novelty on the raw embedding flags almost everything as Other (99%). That is the right direction, but it only
     shows that the new recordings look unlike the training data.
   - Mouse-centered novelty flags 22%; the rest stay PV.
5. **Bottom line:** InceptionTime is the better model on data prepared like the training mice (LOMO), but it is much
   less robust than the 6-feature model to how ROIs and the reference population are defined.
   - Before using it on new recordings, the cell and non-cell ROIs should be defined the same way as in training
     (suite2p detection + curation).
   - Re-detecting cells in 2306–2310 with suite2p, or computing `pop` without ROIs that overlap the curated cells,
     would test the explanation in point 3.

**Experiments 4 and 4a: SOM-Cre mice added to training** ([exp4_SOM_transfer/FINDINGS.md](../exp4_SOM_transfer/FINDINGS.md))

**Setup:** InceptionTime (256 frames, seed 0) trained on the 5 training mice plus
- **exp4:** 3 SOM-Cre mice, tested on the 4th (4 runs);
- **exp4a:** 1 SOM-Cre mouse, tested on the other 3 (4 runs).

Share called SST (window scoring); median logit in brackets; *italic* = in training.

| SOM-Cre mice in training ↓ / scored → | 2306 (35) | 2307 (27) | 2308 (15) | 2310 (44) | Held-out cells pooled |
|---|---|---|---|---|---|
| None (exp3 all-mice model) | 3% | 11% | 13% | 30% | 16% |
| Exp4: the other 3 | 100% (4.6) | 100% (7.5) | 100% (4.3) | 100% (4.1) | **100%** |
| Exp4a: 2306 only | *100%* (5.3) | 100% (6.2) | 100% (3.7) | 100% (3.3) | **100%** |
| Exp4a: 2307 only | 100% (3.3) | *100%* (5.6) | 100% (2.8) | 100% (2.9) | **100%** |
| Exp4a: 2308 only | 100% (3.5) | 100% (5.2) | *100%* (4.3) | 100% (3.2) | **100%** |
| Exp4a: 2310 only | 100% (2.2) | 100% (4.0) | 100% (2.4) | *100%* (3.9) | **100%** |

**Controls:** each run also held out one training mouse (2306–5882, 2307–5950, 2308–5952, 2310–5954). Pooled over
those 4 mice (50 PV, 67 SST cells), window scoring:

| Training data | AUROC | PV precision | PV recall | SST precision | SST recall |
|---|---|---|---|---|---|
| LOMO, no SOM-Cre (exp3, seed 0) | 0.929 | 0.89 | 0.82 | 0.87 | 0.93 |
| Exp4a control: + 1 SOM-Cre mouse | 0.920 | 0.89 | 0.84 | 0.89 | 0.93 |
| Exp4 control: + 3 SOM-Cre mice | 0.911 | 0.85 | 0.88 | 0.91 | 0.88 |

- **PV / SST on new training mice is preserved.** One SOM-Cre mouse changes nothing; three shift the threshold
  towards PV (PV recall up, PV precision and SST recall down). Per-mouse numbers are in exp4 FINDINGS section 3.
- **But the SOM-Cre result is probably a shortcut.**
  - SOM-Cre cells score far above real SST cells of new training mice (median logit 5.4 against 0.9 in the exp4
    control; 94% of SOM-Cre cells above the highest training SST cell).
  - A single SOM-Cre mouse in training takes each of the other three from 3–30% to 100% SST.
  - In the archived 5-mouse runs, 2311 in training (same 2021 setup, suite2p ROIs) transferred almost nothing (0–32%).
  - So the network most likely learns a property of the hand-drawn 2021 recordings, not SST cells. Scoring the 2021
    PV-Cre recordings on the same disk would tell (exp4 FINDINGS, section 4).

**Outputs**
- **Networks:** `results/som_cre_networks/inception_variants/tau_0.7/` — `summary.csv`, `open_set_summary.csv`,
  and `<scaling>/predictions.csv`, one row per cell with every variant and iteration 3 side by side. These files still
  contain 2311 (it was scored before the exclusion); the numbers above leave it out.
- **Script:** `utils/som_cre_inception_variants.py` (gpu_env); the all-mice models are in `models/`.
- **Iteration 3:** `results/openSetClassifier/cells_only_reduced6/som_cre_test/tau_0.7/<scaling>/` (also still with
  2311 rows).
- **Exp4 / 4a:** `exp4_SOM_transfer/results/`; 5-mouse runs in `results/with_2311/`.

## How the evaluation handles sessions, days and mice

**Training (both approaches)**
- **Mice:** all 5 training mice (5882, 5950, 5952, 5954, 6878), 179 labeled cells (70 PV, 109 SST).
- **Recordings:** the familiar-environment baseline runs only. That is 30 runs on each of 3 days, 90 per mouse,
  28–90 s each. Every run of every day is used.
- **Model training:** each model is trained once on all 5 mice for this test. Settings are those of the LOMO
  evaluation: iteration 3 unchanged; InceptionTime with 1500 steps, batches balanced by mouse × type, and seed 0.
- **Calibration:**
  - Both approaches calibrate on out-of-fold scores of the training mice: iteration 3 from an inner LOMO, InceptionTime
    from the 5 LOMO fold models.
  - This covers Platt calibration, the conformal thresholds and (for iteration 3) the novelty threshold.
  - The InceptionTime novelty threshold is the 95% quantile of the all-mice model's own training cells (in-sample).

**SOM-Cre test data**

*Sessions and days*
- The days before the first novel environment in each mouse's recording protocol are used: familiar track
  `Linear2Aak` only.
- That gives 2–6 days and 40–130 runs per mouse (section 2), 310 runs in total. Every run of those days is used.
- Runs are taken by date from the protocol, not by file name.

*Spikes*
- The recordings have no deconvolution, so spikes are recomputed with suite2p's own method (maximin baseline + OASIS,
  `tau` = 0.7 s).
- This uses only the baseline frames, concatenated in recording order across runs and days, as suite2p does.

*2311 (excluded; how it was handled before)*
- 2 planes at 7.74 Hz. F and Fneu were upsampled ×2 to 15.49 Hz before deconvolution, so a 256-frame window spans
  16.5 s as in training.
- The cells of both planes were pooled, and the population was computed over the ROIs of both planes.

**How runs and days become one prediction per cell**

*Iteration 3*
- The 6 features are computed per run, over that run's frames only.
  - Coupling uses the field of view's other ROIs in the same run.
- Features are scaled within the mouse: median and IQR over all its curated cells × runs, pooling all days.
- Each cell's run logits are averaged over all its runs and days into one score.
  - The interval and run agreement come from bootstrapping these runs.

*InceptionTime*
- Each run is normalized on its own frames:
  - noise units per ROI and run;
  - `pop` z-scored per run.
- One scale per channel and mouse: the median per-run SD over all curated cells and runs, all days pooled.
- Windows never cross a run boundary:
  - **window scoring:** non-overlapping windows from the start of each run, so the last `run length mod window`
    frames are not scored;
  - **whole-run scoring:** each run is one input.
- The cell score is the mean over all windows (or runs) of all baseline days, so longer runs count more under window
  scoring.
- Nothing in either approach models the order of runs or days. Days only add more runs to the average.

**Across mice**
- Each SOM-Cre mouse is processed separately: its own spikes, scales and population.
- No statistic is shared between SOM-Cre mice.
- **Pooled numbers** ("All 121") are shares over cells, so 2310 (44 cells) and 2306 (35) weigh most. Per-mouse
  columns are given for that reason.
- **Within-mouse scaling** uses only the SOM-Cre mouse's own cells, as on any new mouse. Because every cell is SST, the
  reference is the SST median, which biases the test against both models (section 4, issue 4).
  - InceptionTime's channel scale (a spread, not a center) is less affected than iteration 3's median/IQR centering.
- **Training-reference scaling** instead uses the average of the 5 training mice's scales. It removes that bias but
  keeps any offsets between the 2021 SOM-Cre and 2025 training setups.
- **Mouse-centered novelty** (InceptionTime) subtracts each mouse's own mean embedding, and so centers on SST in these
  mice.

---

**Source:** SOM-Cre long-term recordings, `SOM/SOM_longterm/First20dPeriod/` on an external disk. Nothing on the disk
is modified; all processing is done in memory or in this repo.

| Mouse | Path |
|---|---|
| 2306 | `/media/pravuri/HDD Classifier DG1/SOM/SOM_longterm/First20dPeriod/210206_to_210227_SOMCRE_2306_DG_data/` |
| 2307 | `/media/pravuri/HDD Classifier DG1/SOM/SOM_longterm/First20dPeriod/210310_to_210331_SOMCRE_2307_DG_data/` |
| 2308 | `/media/pravuri/HDD Classifier DG1/SOM/SOM_longterm/First20dPeriod/210309_to_210331_SOMCRE_2308_DG_data/` |
| 2310 | `/media/pravuri/HDD Classifier DG1/SOM/SOM_longterm/First20dPeriod/210206_to_210225_SOMCRE_2310_DG_data/` |
| 2311 | `/media/pravuri/HDD Classifier DG1/SOM/SOM_longterm/First20dPeriod/210202_to_210227_SOMCRE_2311_DG_data/` |

Recording protocols: `/media/pravuri/HDD Classifier DG1/SOM/SOM_longterm/SOMCRE_<id>_RecordingProtocoll.xlsx`.

**Mount point:**
- The evaluations so far read the data from `/media/pravuri/HDD Classifier DG/...`. That mount point now returns an
  I/O error. The same folders are under `HDD Classifier DG1`, most likely the same disk remounted under a new name.
- Checked on `DG1`: the same 5 folders, and identical suite2p ROI and `iscell` counts per plane (sections 1–2:
  127 / 63 / 133 / 145 / 402 ROIs, 35 / 27 / 15 / 44 / 57 curated cells; 121 in the 4 mice used, 178 with 2311).
- The defaults in `classifier/test_som_cre.py`, `utils/som_cre_windows.py` and `utils/plot_som_cre.py` now point to
  `DG1`.

---

## 1. Recordings

| Mouse | Folder | Recording dates | Days | Runs | Frames | Hours |
|---|---|---|---|---|---|---|
| 2306 | `210206_to_210227_SOMCRE_2306_DG_data` | 2021-02-06 – 02-27 | 19 | 720 | 618,875 | 11.1 |
| 2307 | `210310_to_210331_SOMCRE_2307_DG_data` | 2021-03-10 – 03-31 | 19 | 940 | 450,965 | 8.1 |
| 2308 | `210309_to_210331_SOMCRE_2308_DG_data` | 2021-03-09 – 03-31 | 20 | 959 | 717,417 | 12.9 |
| 2310 | `210206_to_210225_SOMCRE_2310_DG_data` | 2021-02-06 – 02-25 | 18 | 880 | 386,279 | 6.9 |
| 2311 | `210202_to_210227_SOMCRE_2311_DG_data` | 2021-02-02 – 02-27 | 23 | 1,030 | 309,473 | 11.1 |

Each folder holds the per-run `.mat` / `.sbx` files, a recording protocol (`SOMCRE_<id>_RecordingProtocoll.xlsx`) and one
suite2p output per plane (`suite2p/plane*/`: `F`, `Fneu`, `spks`, `iscell`, `stat`, `ops`, `Fall.mat`).
The task is a virtual linear track: a familiar environment (`Linear2Aak`) first, then novel ones (`Linear2Nak`, `Linear2Bak`).

Two more SOMCRE folders, `SOM_longterm/ReExposure/` for 2306 and 2308, are the same mice at later dates and are not used.

## 2. Cells and runs used

**Baseline runs:** the days before the first novel environment in the protocol (familiar `Linear2Aak` only). This matches
the training mice, which use baseline runs only.

| Mouse | Planes | ROIs | Curated cells (`iscell`) | Cell list curated by hand? | Baseline days | Baseline runs | Median run length | Baseline total |
|---|---|---|---|---|---|---|---|---|
| 2306 | 1 | 127 | 35 | yes | 2 (02-06, 02-07) | 40 | 893 frames (58 s) | 47.7 min |
| 2307 | 1 | 63 | 27 | yes | 2 (03-10, 03-11) | 40 | 901 frames (58 s) | 46.5 min |
| 2308 | 1 | 133 | 15 | yes | 3 (03-09 – 03-11) | 60 | 1,099 frames (71 s) | 78.6 min |
| 2310 | 1 | 145 | 44 | yes | 2 (02-06, 02-07) | 40 | 367 frames (24 s) | 18.3 min |
| 2311 | 2 | 402 (219 + 183) | 57 (25 + 32) | **no** (= suite2p probability > 0.5) | 6 (02-02 – 02-07) | 130 | 515 frames (67 s) | 147.7 min |
| **Total, 4 mice used** | | **468** | **121** | | | **180** | | |
| Total with 2311 (excluded) | | 870 | 178 | | | 310 | | |

**Labels:** every curated cell is labeled SST (from the Cre line); there are no PV cells. In the classifier's folder
layout this means `iscell_SST` = `iscell`, `iscell_PV` = all zeros, `iscell_all` = `iscell`.

## 3. Recording settings vs the training mice

| Setting | SOM-Cre mice | Training mice (5882, 5950, 5952, 5954, 6878) |
|---|---|---|
| Recorded | Feb – Mar 2021 | 2025 |
| suite2p version | 0.9.2 | 0.9.2 (5882, 5954), 0.14.4 (others) |
| Frame rate per plane | 15.49 Hz; **7.74 Hz for 2311** (2 planes) | 15.49 – 15.62 Hz |
| Field of view (Ly × Lx) | 512 × 796 | 512 × 796; 512 × 1440 for 6878 (2 planes side by side) |
| `neucoeff` | 0.7 | 0.7 |
| Baseline method | maximin, 60 s window, σ = 10 | same |
| **Spike deconvolution (`spikedetect`)** | **off: `spks.npy` is all zeros** | on |
| `tau` in `ops` | 2.0 s (never applied, since deconvolution was off) | 0.7 s |
| ROIs per field of view | 63 – 402 | 213 – 607 |
| Baseline runs per mouse | 40 – 130 over 2 – 6 days | 90 over 3 days |
| Median run length | 24 – 71 s | 28 – 90 s |
| Cell types in the field of view | SST only | PV, SST and unlabeled |

### suite2p parameters that differ from the defaults

**How this was compared**
- Read from `suite2p/plane*/ops.npy` of every SOM-Cre plane and `data/*/ops.npy` of every training mouse.
- Compared with `default_ops()` of the suite2p in this repo.
- Paths and file-format keys are left out.
- The SOM-Cre `ops` were written by suite2p 0.9.2. They have no Cellpose keys (`anatomical_only`, `pretrained_model`,
  `cellprob_threshold`, `flow_threshold`, `denoise`), because that version had no anatomical detection.
- 2311's two planes have identical settings.

| Parameter | suite2p default | SOM-Cre mice | Training mice | Affects the classifiers? How it is handled |
|---|---|---|---|---|
| **`fs`** (Hz, per plane) | 10.0 | 15.49; **2311: 7.74** | 15.49; 5954: 15.62 | **Yes.** 2311 records 2 planes, so each plane is sampled at half the rate (one frame every 129 ms instead of 65 ms). **Iteration 3** uses 2311 at its native 7.74 Hz: deconvolution and the baseline windows use the correct `fs`, and `event_rate_hz` is a rate in Hz, but `lag1_autocorr` (lag = 1 frame = 129 ms) and `skewness` depend on the frame rate; within-mouse scaling only removes an overall offset. **Networks**: F and Fneu are upsampled ×2 to 15.49 Hz before deconvolution, so a 256-frame window spans 16.5 s as in training (`utils/som_cre_windows.py`). |
| `nplanes` | 1 | 1; **2311: 2** (unidirectional scanning: 15.49 frames/s shared by 2 planes → 7.74 Hz per plane) | 1; 6878: 2 (side by side, 512 × 1440), but **bidirectional scanning** (≈ 31 frames/s shared by 2 planes → ≈ 15.5 Hz per plane, as in `ops`); checked in the Scanbox `.mat` / `.sbx` of runs 1–3 | Cells of both 2311 planes are pooled. The population (coupling feature, `pop` channel) is taken over the ROIs of both planes, as for 6878. |
| **`spikedetect`** | True | **False** (`spks.npy` all zeros) | True | Yes: spikes are recomputed with suite2p's deconvolution (issue 1). |
| **`tau`** (s) | 1.0 | **2.0** (never applied) | 0.7 | Yes: deconvolution is run at 0.7 (main result) and 2.0 (issue 2). |
| **Cell detection** | functional detection (`anatomical_only` 0) | functional detection: `threshold_scaling` 1.2, `spatial_scale` 2, `max_iterations` 30 (2310: 40), `diameter` 12; then **cells drawn by hand** in 2306, 2307, 2308 and 2310 | **anatomical (Cellpose):** `anatomical_only` 3, `pretrained_model` cyto3, `cellprob_threshold` −2, `flow_threshold` 1.0, `denoise` 1; `diameter` fitted 14–18 px; `threshold_scaling` −0.5, `spatial_scale` 3, `max_iterations` 33 | **Yes, indirectly.** It decides the ROI shapes and which ROIs count as non-cells. Non-cell ROIs make up the population for coupling and for `pop`. See issue 8 and the InceptionTime results at the top. |
| `max_overlap` | 0.75 | 0.6 | 0.7 | Slightly: ROIs that overlap more than this share with other ROIs are removed during detection. |
| `min_neuropil_pixels` | 350 | 350; 2307: 400 | 350 | Slightly: the neuropil mask of 2307 is a bit larger, so its Fneu is a bit smoother. |
| `bidi_corrected` | False | True | False | No: the bidirectional scan offset was corrected during registration (motion correction only). |
| Registration: `block_size`, `maxregshift`, `maxregshiftNR`, `smooth_sigma_time` | [128, 128], 0.1, 5, 0 | [110, 100], 0.10–0.12, 5–6 (6 in 2308, 2311); `smooth_sigma_time` 0.2 in 2307 | [128, 128], 0.1, 5, 0 | No, apart from the quality of motion correction. `smooth_sigma_time` only smooths the frames used to estimate motion; traces are extracted from the unsmoothed movie. |
| `batch_size`, `nimg_init`, `two_step_registration`, `keep_movie_raw`, `pre_smooth`, `spatial_taper`, `save_mat` | 500, 300, False, False, 0, 40, False | 1000, 500, True, True, 2, 50, True | the same as SOM-Cre | No: the same in both groups, and processing settings only. |

**Unchanged from the defaults in all 11 recordings** (6 SOM-Cre planes and 5 training mice):
- extraction and baseline: `neucoeff` 0.7, `baseline` maximin, `win_baseline` 60 s, `sig_baseline` 10, `prctile_baseline` 8,
  `inner_neuropil_radius` 2, `allow_overlap` False;
- detection: `high_pass` 100, `sparse_mode` True, `connected` True, `snr_thresh` 1.2, `spatial_hp_detect` 25,
  `nbinned` 5000, `preclassify` 0;
- registration: `nonrigid` True, `spatial_hp_reg` 42.

So F, Fneu, the baseline and neuropil subtraction are computed the same way in both groups. The differences that
matter are the frame rate of 2311, the missing deconvolution (and its `tau`), and how cells were detected.

**Note on the training mice's versions**
- The `suite2p_version` stored in the `ops` of 5882 and 5954 is 0.9.2, yet those `ops` contain the Cellpose keys of the
  newer versions (`anatomical_only` 3, `pretrained_model` cyto3).
- Their detection was therefore probably rerun, or the `ops` updated, with a newer suite2p. The stored version may only
  reflect the original registration.

## 4. Data issues and how they are handled

| # | Issue | Effect | Handling |
|---|---|---|---|
| 1 | **No spike deconvolution.** All recordings were run with `spikedetect = False`; `spks.npy` is all zeros. | 4 of the 6 features (`pop_coupling`, `skewness`, `event_rate_hz`, `lag1_autocorr`) come from `spks`, so they would all be 0 or undefined. | Spikes are recomputed in memory with suite2p's own deconvolution (`extraction/dcnv.py`: maximin baseline + OASIS) on the baseline frames of each plane. Checked on two training mice: it reproduces their saved `spks` (per-ROI correlation ≥ 0.999). |
| 2 | **`tau` = 2.0 s vs 0.7 s.** 2.0 is not suite2p's default (1.0), so it was set on purpose, which points to a slow indicator (suite2p suggests 1.25 – 1.5 s for GCaMP6s, 0.7 s for GCaMP6f). The indicator is not recorded in the files. | The choice of `tau` changes the spike features. At 2.0 the median event rate is 1.3 Hz and skewness 5.3, outside the training range (2.6 – 3.2 Hz, 3.6 – 4.0). | Both are run: 0.7 s (matches the training data, main result) and 2.0 s (matches the SOM recordings). |
| 3 | **ΔF/F much larger.** Median `dff_std` 0.46 vs about 0.21 in the training cells. | Consistent with a different indicator or expression level. Cells may fall outside the training distribution and be called Other. | Reported; per-mouse scaling removes the offset (section 5). |
| 4 | **Only SST cells in the field of view.** | The model scales every feature against the mouse's own cells (median / IQR). In an all-SST mouse about half the cells sit below the SST median and look PV-like, which biases the test against the model. | Reported two ways: scaled within the mouse (as designed) and scaled against the training mice. |
| 5 | **2311: per-plane cell list never curated.** `plane*/iscell.npy` equals suite2p probability > 0.5 for every ROI; the hand-curated list is `suite2p/combined/iscell.npy` (81 cells; 12 shared with the 57 per-plane cells). | The 57 cells used earlier were mostly ROIs the curator rejected. | **2311 excluded** from all validations (with issue 6). |
| 6 | **2311: half the frame rate** (7.74 Hz per plane, 2 planes; the other SOM-Cre mice and the training mice: 15.49 Hz). | `lag1_autocorr` and `skewness` depend on the frame rate; window lengths in frames correspond to twice the time. | **2311 excluded** from all validations. Before: iteration 3 at the native 7.74 Hz; networks with F and Fneu upsampled ×2. |
| 7 | **2311: mouse ID typo.** The 20 files of 2021-02-02 are named `210202_2011_*`. | None; the folder and protocol identify the mouse. | Baseline days are taken by date, not by the ID in the file name. |
| 8 | **Curated cells in 2306, 2307, 2308 and 2310 were most likely drawn by hand, and in 2306 and 2310 they include the dendrites.** Their suite2p probability is near 0 (median 0.00 – 0.03) and they are 2 – 4× larger than the other ROIs (median 199 – 505 vs 67 – 154 pixels). The overlays (section 5) show soma-plus-dendrite outlines. Median compactness (1 = a disc): 2306 2.23, 2310 1.94, 2307 1.43, 2308 1.24, 2311 1.04, vs 1.02 for the cells of every training mouse. | `suite2p_prob` says nothing about these cells. A ROI that includes dendrites averages over more neuropil and dendritic signal than a somatic ROI, which can shift `corr_with_Fneu`, `dff_std` and the coupling features. | `iscell` is used as the cell list; `suite2p_prob` is not used for selection. Results are reported per mouse, so 2306 / 2310 can be compared with the somatic 2308 / 2311. |
| 9 | **2310: short runs and little baseline** (median 24 s per run, 18 min in total). | Per-run features are noisier, especially for rare events. | Reported per mouse. |
| 10 | **Few ROIs per field of view** (63 – 402 vs 213 – 607). | `pop_coupling` is averaged over fewer ROIs; with 63 ROIs in 2307 it is noisier. | Reported per mouse. |

## 5. Prediction results

### How performance is measured

**Model:** the iteration-3 model, unchanged:
- 6 features, with population coupling over all ROIs of the field of view
- per-run logistic regression, C = 0.3
- Platt calibration, conformal sets (α = 0.1) and the novelty threshold, all fitted on the labeled cells of the 5
  training mice

It is refit from the same data and settings for each test. It reproduces the saved iteration-3 predictions exactly
(largest difference in P(SST) 1e-16). No SOM-Cre cell is used for training or calibration.

**Features:** computed exactly as for the training mice. Each is computed per baseline run over all ROIs of the field
of view (both planes for 2311), restricted to the curated cells, and summarized per cell as the median over runs.
Spikes are deconvolved with `tau` = 0.7 s (main result) and 2.0 s (sensitivity check); see section 4, issues 1–2.

**Scaling:** the model only accepts features rescaled per mouse. The SOM-Cre features are scaled in two ways. The
model's weights are the same in both; only the reference used for rescaling the SOM-Cre features differs.

| | Within-mouse scaling (**primary**, the model as designed) | Training-reference scaling (diagnostic) |
|---|---|---|
| Rule | For each feature: x′ = (x − median) / (IQR / 1.349), clipped at ±10 | Same formula |
| Median and IQR taken from | all curated cells × baseline runs of **the same SOM-Cre mouse** | the training mice: each training mouse's median and IQR over its curated cells × baseline runs, averaged over the 5 mice |
| Same as for the training mice? | yes: every mouse, training or test, is scaled against its own cells | no: the SOM-Cre mice are placed on the training mice's average scale |
| What it measures | how the model performs as it would be used on any new mouse | whether the features themselves look SST-like, without the bias below |
| Known bias | Assumes the mouse contains a mix of cell types. Every SOM-Cre cell is SST, so the reference is the SST median and about half the cells fall below it and look PV-like. This biases the result **against** the model. | Keeps setup offsets between the 2021 SOM-Cre and 2025 training recordings (e.g. ΔF/F spread 0.46 vs about 0.21). Shifted cells fall outside the training data and are called Other more often. |

**Metrics:** every cell is SST, so AUROC and precision can't be computed. Reported pooled over the 121 cells and per
mouse:
- **SST recall:** share of cells with P(SST) > 0.5, and median P(SST)
- **Decisions:** share called SST / PV / Unsure / Other, and the share of firm (PV or SST) calls that are SST
- **Conformal coverage for SST:** share of cells whose conformal set contains SST (the target is 90%)
- **Calibration:** Brier score and log loss against the true label (SST)
- **Novelty:** share of cells called Other

**Reference point:** the same metrics for the 109 SST cells of the training mice under leave-one-mouse-out: 90% have
P(SST) > 0.5 (98 / 109); decisions are 42 SST, 9 PV, 53 Unsure and 5 Other.

### Figures

For `tau` = 0.7, under `results/openSetClassifier/cells_only_reduced6/som_cre_test/tau_0.7/<scaling>/figures/`,
where `<scaling>` is `within_mouse` or `training_reference` (made by `utils/plot_som_cre.py`):

| File | What it shows |
|---|---|
| `overlay_SOM<id>_plane<k>.jpg` | Enhanced mean image with every curated cell outlined by the model's call: SST (correct, orange), PV (wrong, thick blue), Unsure (dashed green), Other (dotted amber). Non-cell ROIs are drawn thin grey. Each cell is numbered with its ROI index in `suite2p/plane<k>`, so it can be found in the suite2p GUI. 2311 has one image per plane. |
| `lda_SOM<id>.png`, `lda_all_som_mice.png` | The SOM-Cre cells on the iteration-3 LDA axes (LD1 vs its orthogonal axis), over the training mice's labeled PV / SST cells. The axes are fitted on the 179 labeled training cells only and match the iteration-3 LDA figures exactly. The line and band show the classifier's P(SST) = 0.5 crossing and Unsure band for that mouse. |
| `lda_coordinates.csv` | The plotted coordinates and calls |

### Results

See the top of this file: **Results: share of SOM-Cre cells called SST**.
