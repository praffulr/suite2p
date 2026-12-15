# Files to copy to NEMO 2

Generated 2026-11-26. Full lists, one path per line: `files_data.txt` (relative to `2p_classifier/`) and
`files_hdd.txt` (relative to `/media/pravuri/HDD Classifier DG1/`). Use them with `rsync --files-from` (see
`../readme_nemo.md`, section 4).

**Totals:** `data/` 430 files, 29.0 GB; HDD 5227 files, 26.5 GB.

**Per suite2p folder (`plane*`, `combined`):** `Fall.mat`, `F.npy`, `Fneu.npy`, `spks.npy`, `iscell.npy`, `stat.npy`, `ops.npy`.
**Per recording folder:** recording protocol (SOM-Cre `*_RecordingProtocoll.xlsx`; PV `read me.txt` where present), suite2p settings `suite2p_*.json` (SOM-Cre), per-run Scanbox headers `*_NNN.mat`.
**Not copied:** `.sbx`, `.ephys`, `data.bin`, images.

## Training mice: `2p_classifier/data/` (copied whole)

### `data/5882_ST_30/` (9 files, 2.20 GB)

- `F.npy` (206.0 MB)
- `Fall.mat` (887.8 MB)
- `Fneu.npy` (206.0 MB)
- `baseline_spike_dataset.pkl` (425.8 MB)
- `iscell.npy` (0.0 MB)
- `ops.npy` (267.5 MB)
- `processed.npy` (0.1 MB)
- `spks.npy` (206.0 MB)
- `stat.npy` (1.8 MB)

### `data/5882_ST_30/Average_Images/Export/` (5 files, 0.00 GB)

- `Day_1_Plane_0_All_Runs_Green.tif` (1.2 MB)
- `Day_2_Plane_0_All_Runs_Green.tif` (1.2 MB)
- `Day_3_Plane_0_All_Runs_Green.tif` (1.2 MB)
- `ROI_Day_1_Plane_0_All_Runs_Green.zip` (0.0 MB)
- `Thumbs.db` (0.0 MB)

### `data/5882_ST_30/Average_Images/Ops_Images/` (10 files, 0.01 GB)

- `Thumbs.db` (0.0 MB)
- `ops.ROIs.tif` (1.2 MB)
- `ops.ROIs_MaxProj.tif` (1.2 MB)
- `ops.ROIs_meanImg.tif` (1.2 MB)
- `ops.Vcorr.tif` (1.2 MB)
- `ops.max_proj.tif` (1.2 MB)
- `ops.meanImg.tif` (1.2 MB)
- `ops.meanImgE.tif` (1.2 MB)
- `ops.meanImg_ROI_1.tif` (1.2 MB)
- `ops.refImg.tif` (1.2 MB)

### `data/5882_ST_30/Average_Images/Ops_Images_1_05_0/` (9 files, 0.01 GB)

- `ops.ROIs.tif` (1.2 MB)
- `ops.ROIs_MaxProj.tif` (1.2 MB)
- `ops.ROIs_meanImg.tif` (1.2 MB)
- `ops.Vcorr.tif` (1.2 MB)
- `ops.max_proj.tif` (1.2 MB)
- `ops.meanImg.tif` (1.2 MB)
- `ops.meanImgE.tif` (1.2 MB)
- `ops.meanImg_ROI_1.tif` (1.2 MB)
- `ops.refImg.tif` (1.2 MB)

### `data/5882_ST_30/backup/iscell_PV/` (7 files, 1.77 GB)

- `F.npy` (206.0 MB)
- `Fall.mat` (887.8 MB)
- `Fneu.npy` (206.0 MB)
- `iscell.npy` (0.0 MB)
- `ops.npy` (267.5 MB)
- `spks.npy` (206.0 MB)
- `stat.npy` (1.8 MB)

### `data/5882_ST_30/backup/iscell_SST/` (7 files, 1.77 GB)

- `F.npy` (206.0 MB)
- `Fall.mat` (887.8 MB)
- `Fneu.npy` (206.0 MB)
- `iscell.npy` (0.0 MB)
- `ops.npy` (267.5 MB)
- `spks.npy` (206.0 MB)
- `stat.npy` (1.8 MB)

### `data/5882_ST_30/backup/iscell_all/` (7 files, 1.77 GB)

- `F.npy` (206.0 MB)
- `Fall.mat` (887.8 MB)
- `Fneu.npy` (206.0 MB)
- `iscell.npy` (0.0 MB)
- `ops.npy` (267.5 MB)
- `spks.npy` (206.0 MB)
- `stat.npy` (1.8 MB)

### `data/5882_ST_30/unprocessed_mat_files/` (180 files, 0.00 GB)

- 180 per-run Scanbox headers `*_NNN.mat` (0.2 MB): `250129_5882_001.mat` … `250131_5882_130.mat`

### `data/5950_STbeta_30/` (8 files, 1.15 GB)

- `F.npy` (127.6 MB)
- `Fall.mat` (575.1 MB)
- `Fneu.npy` (127.6 MB)
- `iscell.npy` (0.0 MB)
- `ops.npy` (189.6 MB)
- `processed.npy` (0.1 MB)
- `spks.npy` (127.6 MB)
- `stat.npy` (2.2 MB)

### `data/5950_STbeta_30/Average_Images/` (8 files, 0.01 GB)

- `Day_1_Plane_0_All_Runs_Green.tif` (1.2 MB)
- `Day_2_Plane_0_All_Runs_Green.tif` (1.2 MB)
- `Day_3_Plane_0_All_Runs_Green.tif` (1.2 MB)
- `Day_4_Plane_0_All_Runs_Green.tif` (1.2 MB)
- `Day_5_Plane_0_All_Runs_Green.tif` (1.2 MB)
- `Day_6_Plane_0_All_Runs_Green.tif` (1.2 MB)
- `ROI_Day_1_Plane_0_All_Runs_Green.roi.zip` (0.0 MB)
- `Thumbs.db` (0.0 MB)

### `data/5950_STbeta_30/Average_Images/Ops_Images_1_0_0/` (10 files, 0.01 GB)

- `Thumbs.db` (0.0 MB)
- `ops.ROIs.tif` (1.2 MB)
- `ops.ROIs_MaxProj.tif` (1.2 MB)
- `ops.ROIs_meanImg.tif` (1.2 MB)
- `ops.Vcorr.tif` (1.2 MB)
- `ops.max_proj.tif` (1.2 MB)
- `ops.meanImg.tif` (1.2 MB)
- `ops.meanImgE.tif` (1.2 MB)
- `ops.meanImg_ROI_1.tif` (1.2 MB)
- `ops.refImg.tif` (1.2 MB)

### `data/5950_STbeta_30/backup/iscell_PV/` (7 files, 1.15 GB)

- `F.npy` (127.6 MB)
- `Fall.mat` (575.1 MB)
- `Fneu.npy` (127.6 MB)
- `iscell.npy` (0.0 MB)
- `ops.npy` (189.6 MB)
- `spks.npy` (127.6 MB)
- `stat.npy` (2.2 MB)

### `data/5950_STbeta_30/backup/iscell_SST/` (7 files, 1.15 GB)

- `F.npy` (127.6 MB)
- `Fall.mat` (575.1 MB)
- `Fneu.npy` (127.6 MB)
- `iscell.npy` (0.0 MB)
- `ops.npy` (189.6 MB)
- `spks.npy` (127.6 MB)
- `stat.npy` (2.2 MB)

### `data/5950_STbeta_30/backup/iscell_all/` (7 files, 1.15 GB)

- `F.npy` (127.6 MB)
- `Fall.mat` (575.2 MB)
- `Fneu.npy` (127.6 MB)
- `iscell.npy` (0.0 MB)
- `ops.npy` (189.6 MB)
- `spks.npy` (127.6 MB)
- `stat.npy` (2.2 MB)

### `data/5952_STbeta_30/` (8 files, 1.45 GB)

- `F.npy` (178.2 MB)
- `Fall.mat` (726.8 MB)
- `Fneu.npy` (178.2 MB)
- `iscell.npy` (0.0 MB)
- `ops.npy` (188.5 MB)
- `processed.npy` (0.1 MB)
- `spks.npy` (178.2 MB)
- `stat.npy` (2.8 MB)

### `data/5952_STbeta_30/Average_Images/Export/` (7 files, 0.01 GB)

- `Day_1_Plane_0_All_Runs_Green.tif` (1.2 MB)
- `Day_2_Plane_0_All_Runs_Green.tif` (1.2 MB)
- `Day_3_Plane_0_All_Runs_Green.tif` (1.2 MB)
- `Day_4_Plane_0_All_Runs_Green.tif` (1.2 MB)
- `Day_5_Plane_0_All_Runs_Green.tif` (1.2 MB)
- `Day_6_Plane_0_All_Runs_Green.tif` (1.2 MB)
- `Roi_Day_1_Plane_0_All_Runs_Green.zip` (0.0 MB)

### `data/5952_STbeta_30/Average_Images/Ops_Images_1_05_0/` (9 files, 0.01 GB)

- `ops.ROIs.tif` (1.2 MB)
- `ops.ROIs_MaxProj.tif` (1.2 MB)
- `ops.ROIs_meanImg.tif` (1.2 MB)
- `ops.Vcorr.tif` (1.2 MB)
- `ops.max_proj.tif` (1.2 MB)
- `ops.meanImg.tif` (1.2 MB)
- `ops.meanImgE.tif` (1.2 MB)
- `ops.meanImg_ROI_1.tif` (1.2 MB)
- `ops.refImg.tif` (1.2 MB)

### `data/5952_STbeta_30/Average_Images/Ops_Images_1_0_0/` (10 files, 0.01 GB)

- `Thumbs.db` (0.0 MB)
- `ops.ROIs.tif` (1.2 MB)
- `ops.ROIs_MaxProj.tif` (1.2 MB)
- `ops.ROIs_meanImg.tif` (1.2 MB)
- `ops.Vcorr.tif` (1.2 MB)
- `ops.max_proj.tif` (1.2 MB)
- `ops.meanImg.tif` (1.2 MB)
- `ops.meanImgE.tif` (1.2 MB)
- `ops.meanImg_ROI_1.tif` (1.2 MB)
- `ops.refImg.tif` (1.2 MB)

### `data/5952_STbeta_30/backup/iscell_PV/` (7 files, 1.45 GB)

- `F.npy` (178.2 MB)
- `Fall.mat` (726.8 MB)
- `Fneu.npy` (178.2 MB)
- `iscell.npy` (0.0 MB)
- `ops.npy` (188.5 MB)
- `spks.npy` (178.2 MB)
- `stat.npy` (2.8 MB)

### `data/5952_STbeta_30/backup/iscell_SST/` (7 files, 1.45 GB)

- `F.npy` (178.2 MB)
- `Fall.mat` (726.8 MB)
- `Fneu.npy` (178.2 MB)
- `iscell.npy` (0.0 MB)
- `ops.npy` (188.5 MB)
- `spks.npy` (178.2 MB)
- `stat.npy` (2.8 MB)

### `data/5952_STbeta_30/backup/iscell_all/` (8 files, 1.45 GB)

- `F.npy` (178.2 MB)
- `Fall.mat` (726.8 MB)
- `Fneu.npy` (178.2 MB)
- `iscell.npy` (0.0 MB)
- `ops.npy` (188.5 MB)
- `redcell.npy` (0.0 MB)
- `spks.npy` (178.2 MB)
- `stat.npy` (2.8 MB)

### `data/5954_ST_30/` (8 files, 1.12 GB)

- `F.npy` (125.9 MB)
- `Fall.mat` (558.4 MB)
- `Fneu.npy` (125.9 MB)
- `iscell.npy` (0.0 MB)
- `ops.npy` (177.4 MB)
- `processed.npy` (0.1 MB)
- `spks.npy` (125.9 MB)
- `stat.npy` (2.5 MB)

### `data/5954_ST_30/Average-Images/Export/` (7 files, 0.01 GB)

- `Day_1_Plane_0_All_Runs_Green.tif` (1.2 MB)
- `Day_2_Plane_0_All_Runs_Green.tif` (1.2 MB)
- `Day_3_Plane_0_All_Runs_Green.tif` (1.2 MB)
- `Day_4_Plane_0_All_Runs_Green.tif` (1.2 MB)
- `Day_5_Plane_0_All_Runs_Green.tif` (1.2 MB)
- `Day_6_Plane_0_All_Runs_Green.tif` (1.2 MB)
- `ROI_Day_1_Plane_0_All_Runs_Green.roi` (0.0 MB)

### `data/5954_ST_30/Average-Images/Ops_Images_1_03_0/` (9 files, 0.01 GB)

- `ops.ROIs.tif` (1.2 MB)
- `ops.ROIs_MaxProj.tif` (1.2 MB)
- `ops.ROIs_meanImg.tif` (1.2 MB)
- `ops.Vcorr.tif` (1.2 MB)
- `ops.max_proj.tif` (1.2 MB)
- `ops.meanImg.tif` (1.2 MB)
- `ops.meanImgE.tif` (1.2 MB)
- `ops.meanImg_ROI_1.tif` (1.2 MB)
- `ops.refImg.tif` (1.2 MB)

### `data/5954_ST_30/Average-Images/Ops_Images_1_07_0/` (9 files, 0.01 GB)

- `ops.ROIs.tif` (1.2 MB)
- `ops.ROIs_MaxProj.tif` (1.2 MB)
- `ops.ROIs_meanImg.tif` (1.2 MB)
- `ops.Vcorr.tif` (1.2 MB)
- `ops.max_proj.tif` (1.2 MB)
- `ops.meanImg.tif` (1.2 MB)
- `ops.meanImgE.tif` (1.2 MB)
- `ops.meanImg_ROI_1.tif` (1.2 MB)
- `ops.refImg.tif` (1.2 MB)

### `data/5954_ST_30/backup/iscell_PV/` (7 files, 1.12 GB)

- `F.npy` (125.9 MB)
- `Fall.mat` (558.4 MB)
- `Fneu.npy` (125.9 MB)
- `iscell.npy` (0.0 MB)
- `ops.npy` (177.4 MB)
- `spks.npy` (125.9 MB)
- `stat.npy` (2.5 MB)

### `data/5954_ST_30/backup/iscell_SST/` (7 files, 1.12 GB)

- `F.npy` (125.9 MB)
- `Fall.mat` (558.4 MB)
- `Fneu.npy` (125.9 MB)
- `iscell.npy` (0.0 MB)
- `ops.npy` (177.4 MB)
- `spks.npy` (125.9 MB)
- `stat.npy` (2.5 MB)

### `data/5954_ST_30/backup/iscell_all/` (7 files, 1.12 GB)

- `F.npy` (125.9 MB)
- `Fall.mat` (558.4 MB)
- `Fneu.npy` (125.9 MB)
- `iscell.npy` (0.0 MB)
- `ops.npy` (177.4 MB)
- `spks.npy` (125.9 MB)
- `stat.npy` (2.5 MB)

### `data/6878_ST_30_combined/` (8 files, 1.62 GB)

- `F.npy` (214.9 MB)
- `Fall.mat` (810.3 MB)
- `Fneu.npy` (214.9 MB)
- `iscell.npy` (0.0 MB)
- `ops.npy` (158.2 MB)
- `processed.npy` (0.1 MB)
- `spks.npy` (214.9 MB)
- `stat.npy` (5.5 MB)

### `data/6878_ST_30_combined/Ops_Images_1_03_0/` (10 files, 0.02 GB)

- `Thumbs.db` (0.0 MB)
- `ops.ROIs.tif` (2.2 MB)
- `ops.ROIs_MaxProj.tif` (2.2 MB)
- `ops.ROIs_meanImg.tif` (2.2 MB)
- `ops.Vcorr.tif` (2.2 MB)
- `ops.max_proj.tif` (2.2 MB)
- `ops.meanImg.tif` (2.2 MB)
- `ops.meanImgE.tif` (2.2 MB)
- `ops.meanImg_ROI_1.tif` (2.2 MB)
- `ops.refImg.tif` (1.1 MB)

### `data/6878_ST_30_combined/backup/iscell_PV/` (7 files, 1.62 GB)

- `F.npy` (214.9 MB)
- `Fall.mat` (810.2 MB)
- `Fneu.npy` (214.9 MB)
- `iscell.npy` (0.0 MB)
- `ops.npy` (158.2 MB)
- `spks.npy` (214.9 MB)
- `stat.npy` (5.5 MB)

### `data/6878_ST_30_combined/backup/iscell_SST/` (7 files, 1.62 GB)

- `F.npy` (214.9 MB)
- `Fall.mat` (810.2 MB)
- `Fneu.npy` (214.9 MB)
- `iscell.npy` (0.0 MB)
- `ops.npy` (158.2 MB)
- `spks.npy` (214.9 MB)
- `stat.npy` (5.5 MB)

### `data/6878_ST_30_combined/backup/iscell_all/` (7 files, 1.62 GB)

- `F.npy` (214.9 MB)
- `Fall.mat` (810.3 MB)
- `Fneu.npy` (214.9 MB)
- `iscell.npy` (0.0 MB)
- `ops.npy` (158.2 MB)
- `spks.npy` (214.9 MB)
- `stat.npy` (5.5 MB)

## HDD: SOM-Cre and PV-Cre

### `PV/PV-291/210802-d1_fov2_FN/` (41 files, 0.00 GB)

- `Read me.txt` (0.0 MB)
- 40 per-run Scanbox headers `*_NNN.mat` (0.2 MB): `210802_291_001.mat` … `210802_291_040.mat`

### `PV/PV-291/210802-d1_fov2_FN/suite2p/plane0/` (7 files, 0.22 GB)

- `F.npy` (0.6 MB)
- `Fall.mat` (111.0 MB)
- `Fneu.npy` (0.6 MB)
- `iscell.npy` (0.0 MB)
- `ops.npy` (109.0 MB)
- `spks.npy` (0.6 MB)
- `stat.npy` (0.1 MB)

### `PV/PV-291/210811-d1_fov3_FN/` (45 files, 0.00 GB)

- 45 per-run Scanbox headers `*_NNN.mat` (0.2 MB): `210811_291_001.mat` … `210811_291_045.mat`

### `PV/PV-291/210811-d1_fov3_FN/suite2p/plane0/` (7 files, 0.23 GB)

- `F.npy` (1.2 MB)
- `Fall.mat` (112.6 MB)
- `Fneu.npy` (1.2 MB)
- `iscell.npy` (0.0 MB)
- `ops.npy` (108.7 MB)
- `spks.npy` (1.2 MB)
- `stat.npy` (0.2 MB)

### `PV/PV-293/210802-baseline_fov2_F/` (20 files, 0.00 GB)

- 20 per-run Scanbox headers `*_NNN.mat` (0.1 MB): `210802_293_001.mat` … `210802_293_020.mat`

### `PV/PV-293/210802-baseline_fov2_F/suite2p/plane0/` (7 files, 0.21 GB)

- `F.npy` (0.1 MB)
- `Fall.mat` (107.4 MB)
- `Fneu.npy` (0.1 MB)
- `iscell.npy` (0.0 MB)
- `ops.npy` (107.0 MB)
- `spks.npy` (0.1 MB)
- `stat.npy` (0.0 MB)

### `PV/PV-293/210806-baseline_fov3_F/` (15 files, 0.00 GB)

- 15 per-run Scanbox headers `*_NNN.mat` (0.1 MB): `210806_293_001.mat` … `210806_293_015.mat`

### `PV/PV-293/210806-baseline_fov3_F/suite2p/plane0/` (7 files, 0.22 GB)

- `F.npy` (0.7 MB)
- `Fall.mat` (107.9 MB)
- `Fneu.npy` (0.7 MB)
- `iscell.npy` (0.0 MB)
- `ops.npy` (105.8 MB)
- `spks.npy` (0.7 MB)
- `stat.npy` (0.1 MB)

### `PV/PV-293/210807-baseline2_fov3_F/` (20 files, 0.00 GB)

- 20 per-run Scanbox headers `*_NNN.mat` (0.1 MB): `210807_293_001.mat` … `210807_293_021.mat`

### `PV/PV-293/210807-baseline2_fov3_F/suite2p/plane0/` (7 files, 0.22 GB)

- `F.npy` (0.4 MB)
- `Fall.mat` (108.2 MB)
- `Fneu.npy` (0.4 MB)
- `iscell.npy` (0.0 MB)
- `ops.npy` (106.9 MB)
- `spks.npy` (0.4 MB)
- `stat.npy` (0.1 MB)

### `PV/PV-293/210808-baseline3_fov3_F/` (19 files, 0.00 GB)

- 19 per-run Scanbox headers `*_NNN.mat` (0.1 MB): `210808_293_001.mat` … `210808_293_020.mat`

### `PV/PV-293/210808-baseline3_fov3_F/suite2p/plane0/` (7 files, 0.22 GB)

- `F.npy` (0.7 MB)
- `Fall.mat` (110.5 MB)
- `Fneu.npy` (0.7 MB)
- `iscell.npy` (0.0 MB)
- `ops.npy` (108.4 MB)
- `spks.npy` (0.7 MB)
- `stat.npy` (0.1 MB)

### `PV/PV-293/210809-d1_fov3_FN/` (35 files, 0.00 GB)

- 35 per-run Scanbox headers `*_NNN.mat` (0.0 MB): `210809_293_001.mat` … `210809_293_036.mat`

### `PV/PV-293/210809-d1_fov3_FN/suite2p/plane0/` (7 files, 0.20 GB)

- `F.npy` (0.8 MB)
- `Fall.mat` (100.4 MB)
- `Fneu.npy` (0.8 MB)
- `iscell.npy` (0.0 MB)
- `ops.npy` (97.8 MB)
- `spks.npy` (0.8 MB)
- `stat.npy` (0.1 MB)

### `PV/PV-294/210802-baseline_F/` (27 files, 0.00 GB)

- `read me.txt` (0.0 MB)
- 26 per-run Scanbox headers `*_NNN.mat` (0.1 MB): `210802_294_001.mat` … `210802_294_026.mat`

### `PV/PV-294/210802-baseline_F/suite2p/plane0/` (7 files, 0.22 GB)

- `F.npy` (0.3 MB)
- `Fall.mat` (111.3 MB)
- `Fneu.npy` (0.3 MB)
- `iscell.npy` (0.0 MB)
- `ops.npy` (110.2 MB)
- `spks.npy` (0.3 MB)
- `stat.npy` (0.1 MB)

### `PV/PV-294/210807-baseline_F/` (21 files, 0.00 GB)

- `read me.txt` (0.0 MB)
- 20 per-run Scanbox headers `*_NNN.mat` (0.1 MB): `210807_294_001.mat` … `210807_294_020.mat`

### `PV/PV-294/210807-baseline_F/suite2p/plane0/` (7 files, 0.21 GB)

- `F.npy` (0.4 MB)
- `Fall.mat` (103.6 MB)
- `Fneu.npy` (0.4 MB)
- `iscell.npy` (0.0 MB)
- `ops.npy` (102.3 MB)
- `spks.npy` (0.4 MB)
- `stat.npy` (0.1 MB)

### `PV/PV-294/210808-baseline2_F/` (21 files, 0.00 GB)

- `read me.txt` (0.0 MB)
- 20 per-run Scanbox headers `*_NNN.mat` (0.1 MB): `210808_294_001.mat` … `210808_294_020.mat`

### `PV/PV-294/210808-baseline2_F/suite2p/plane0/` (7 files, 0.20 GB)

- `F.npy` (0.2 MB)
- `Fall.mat` (100.6 MB)
- `Fneu.npy` (0.2 MB)
- `iscell.npy` (0.0 MB)
- `ops.npy` (99.9 MB)
- `spks.npy` (0.2 MB)
- `stat.npy` (0.1 MB)

### `PV/PV-294/210810-d1_FN1/` (42 files, 0.00 GB)

- `read me.txt` (0.0 MB)
- 41 per-run Scanbox headers `*_NNN.mat` (0.2 MB): `210810_294_001.mat` … `210810_294_043.mat`

### `PV/PV-294/210810-d1_FN1/suite2p/plane0/` (7 files, 0.22 GB)

- `F.npy` (0.9 MB)
- `Fall.mat` (111.0 MB)
- `Fneu.npy` (0.9 MB)
- `iscell.npy` (0.0 MB)
- `ops.npy` (108.1 MB)
- `spks.npy` (0.9 MB)
- `stat.npy` (0.1 MB)

### `PV/PV-295/20210809_d1_FN/` (32 files, 0.00 GB)

- `read me.txt` (0.0 MB)
- 31 per-run Scanbox headers `*_NNN.mat` (0.2 MB): `210809_295_001.mat` … `210809_295_031.mat`

### `PV/PV-295/20210809_d1_FN/suite2p/plane0/` (7 files, 0.21 GB)

- `F.npy` (0.3 MB)
- `Fall.mat` (103.9 MB)
- `Fneu.npy` (0.3 MB)
- `iscell.npy` (0.0 MB)
- `ops.npy` (102.9 MB)
- `spks.npy` (0.3 MB)
- `stat.npy` (0.1 MB)

### `PV/PV-295/20210812_d4_FN/` (42 files, 0.00 GB)

- `read me.txt` (0.0 MB)
- 41 per-run Scanbox headers `*_NNN.mat` (0.2 MB): `210812_295_001.mat` … `210812_295_041.mat`

### `PV/PV-295/20210812_d4_FN/suite2p/plane0/` (7 files, 0.20 GB)

- `F.npy` (0.2 MB)
- `Fall.mat` (101.9 MB)
- `Fneu.npy` (0.2 MB)
- `iscell.npy` (0.0 MB)
- `ops.npy` (101.2 MB)
- `spks.npy` (0.2 MB)
- `stat.npy` (0.0 MB)

### `PV/PV-298/210802_baseline_F/` (20 files, 0.00 GB)

- 20 per-run Scanbox headers `*_NNN.mat` (0.1 MB): `210802_298_001.mat` … `210802_298_020.mat`

### `PV/PV-298/210802_baseline_F/suite2p/plane0/` (7 files, 0.24 GB)

- `F.npy` (1.2 MB)
- `Fall.mat` (120.7 MB)
- `Fneu.npy` (1.2 MB)
- `iscell.npy` (0.0 MB)
- `ops.npy` (116.9 MB)
- `spks.npy` (1.2 MB)
- `stat.npy` (0.1 MB)

### `PV/PV-954/250425-baseline_F/` (16 files, 0.00 GB)

- `read me.txt` (0.0 MB)
- 15 per-run Scanbox headers `*_NNN.mat` (0.1 MB): `250425_954_001.mat` … `250425_954_015.mat`

### `PV/PV-954/250425-baseline_F/suite2p/combined/` (7 files, 0.20 GB)

- `F.npy` (0.8 MB)
- `Fall.mat` (99.0 MB)
- `Fneu.npy` (0.8 MB)
- `iscell.npy` (0.0 MB)
- `ops.npy` (96.5 MB)
- `spks.npy` (0.8 MB)
- `stat.npy` (0.1 MB)

### `PV/PV-954/250425-baseline_F/suite2p/plane0/` (7 files, 0.16 GB)

- `F.npy` (0.7 MB)
- `Fall.mat` (80.1 MB)
- `Fneu.npy` (0.7 MB)
- `iscell.npy` (0.0 MB)
- `ops.npy` (77.9 MB)
- `spks.npy` (0.7 MB)
- `stat.npy` (0.1 MB)

### `PV/PV-954/250425-baseline_F/suite2p/plane1/` (7 files, 0.16 GB)

- `F.npy` (0.1 MB)
- `Fall.mat` (78.3 MB)
- `Fneu.npy` (0.1 MB)
- `iscell.npy` (0.0 MB)
- `ops.npy` (77.9 MB)
- `spks.npy` (0.1 MB)
- `stat.npy` (0.0 MB)

### `PV/PV-955/250428-d1_F-N1-N2/` (16 files, 0.00 GB)

- `read me.txt` (0.0 MB)
- 15 per-run Scanbox headers `*_NNN.mat` (0.1 MB): `250428_956_001.mat` … `250428_956_015.mat`

### `PV/PV-955/250428-d1_F-N1-N2/suite2p/combined/` (7 files, 0.19 GB)

- `F.npy` (0.2 MB)
- `Fall.mat` (93.1 MB)
- `Fneu.npy` (0.2 MB)
- `iscell.npy` (0.0 MB)
- `ops.npy` (92.5 MB)
- `spks.npy` (0.2 MB)
- `stat.npy` (0.1 MB)

### `PV/PV-955/250428-d1_F-N1-N2/suite2p/plane0/` (7 files, 0.15 GB)

- `F.npy` (0.1 MB)
- `Fall.mat` (75.4 MB)
- `Fneu.npy` (0.1 MB)
- `iscell.npy` (0.0 MB)
- `ops.npy` (75.2 MB)
- `spks.npy` (0.1 MB)
- `stat.npy` (0.0 MB)

### `PV/PV-955/250428-d1_F-N1-N2/suite2p/plane1/` (7 files, 0.15 GB)

- `F.npy` (0.1 MB)
- `Fall.mat` (74.3 MB)
- `Fneu.npy` (0.1 MB)
- `iscell.npy` (0.0 MB)
- `ops.npy` (73.9 MB)
- `spks.npy` (0.1 MB)
- `stat.npy` (0.1 MB)

### `PV/PV-956/250428-d1_F-N1-N2/` (46 files, 0.00 GB)

- `read me.txt` (0.0 MB)
- 45 per-run Scanbox headers `*_NNN.mat` (0.2 MB): `250428_956_001.mat` … `250428_956_215.mat`

### `PV/PV-956/250428-d1_F-N1-N2/suite2p/combined/` (7 files, 0.20 GB)

- `F.npy` (0.7 MB)
- `Fall.mat` (102.0 MB)
- `Fneu.npy` (0.7 MB)
- `iscell.npy` (0.0 MB)
- `ops.npy` (99.9 MB)
- `spks.npy` (0.7 MB)
- `stat.npy` (0.1 MB)

### `PV/PV-956/250428-d1_F-N1-N2/suite2p/plane0/` (7 files, 0.17 GB)

- `F.npy` (0.3 MB)
- `Fall.mat` (85.5 MB)
- `Fneu.npy` (0.3 MB)
- `iscell.npy` (0.0 MB)
- `ops.npy` (84.4 MB)
- `spks.npy` (0.3 MB)
- `stat.npy` (0.0 MB)

### `PV/PV-956/250428-d1_F-N1-N2/suite2p/plane1/` (7 files, 0.16 GB)

- `F.npy` (0.3 MB)
- `Fall.mat` (82.4 MB)
- `Fneu.npy` (0.3 MB)
- `iscell.npy` (0.0 MB)
- `ops.npy` (81.3 MB)
- `spks.npy` (0.3 MB)
- `stat.npy` (0.1 MB)

### `SOM/SOM_longterm/First20dPeriod/210202_to_210227_SOMCRE_2311_DG_data/` (1032 files, 0.00 GB)

- `SOMCRE_2311_RecordingProtocoll.xlsx` (0.0 MB)
- `suite2p_UniWF_SOMCRE_2311.json` (0.0 MB)
- 1030 per-run Scanbox headers `*_NNN.mat` (1.3 MB): `210202_2011_001.mat` … `210227_2311_060.mat`

### `SOM/SOM_longterm/First20dPeriod/210202_to_210227_SOMCRE_2311_DG_data/suite2p/combined/` (7 files, 4.08 GB)

- `F.npy` (497.6 MB)
- `Fall.mat` (1,940.3 MB)
- `Fneu.npy` (497.6 MB)
- `iscell.npy` (0.0 MB)
- `ops.npy` (646.4 MB)
- `spks.npy` (497.6 MB)
- `stat.npy` (2.0 MB)

### `SOM/SOM_longterm/First20dPeriod/210202_to_210227_SOMCRE_2311_DG_data/suite2p/plane0/` (7 files, 2.68 GB)

- `F.npy` (271.1 MB)
- `Fall.mat` (1,241.9 MB)
- `Fneu.npy` (271.1 MB)
- `iscell.npy` (0.0 MB)
- `ops.npy` (627.6 MB)
- `spks.npy` (271.1 MB)
- `stat.npy` (1.0 MB)

### `SOM/SOM_longterm/First20dPeriod/210202_to_210227_SOMCRE_2311_DG_data/suite2p/plane1/` (7 files, 2.41 GB)

- `F.npy` (226.5 MB)
- `Fall.mat` (1,108.5 MB)
- `Fneu.npy` (226.5 MB)
- `iscell.npy` (0.0 MB)
- `ops.npy` (625.1 MB)
- `spks.npy` (226.5 MB)
- `stat.npy` (1.0 MB)

### `SOM/SOM_longterm/First20dPeriod/210206_to_210225_SOMCRE_2310_DG_data/` (882 files, 0.00 GB)

- `SOMCRE_2310_RecordingProtocoll.xlsx` (0.0 MB)
- `suite2p_UniWF_SOMCRE_2310.json` (0.0 MB)
- 880 per-run Scanbox headers `*_NNN.mat` (1.1 MB): `210206_2310_001.mat` … `210225_2310_060.mat`

### `SOM/SOM_longterm/First20dPeriod/210206_to_210225_SOMCRE_2310_DG_data/suite2p/plane0/` (7 files, 2.59 GB)

- `F.npy` (224.0 MB)
- `Fall.mat` (1,179.5 MB)
- `Fneu.npy` (224.0 MB)
- `iscell.npy` (0.0 MB)
- `ops.npy` (738.6 MB)
- `spks.npy` (224.0 MB)
- `stat.npy` (0.6 MB)

### `SOM/SOM_longterm/First20dPeriod/210206_to_210227_SOMCRE_2306_DG_data/` (722 files, 0.00 GB)

- `SOMCRE_2306_RecordingProtocoll.xlsx` (0.0 MB)
- `suite2p_UniWF_SOMCRE_2306.json` (0.0 MB)
- 720 per-run Scanbox headers `*_NNN.mat` (0.9 MB): `210206_2306_001.mat` … `210227_2306_040.mat`

### `SOM/SOM_longterm/First20dPeriod/210206_to_210227_SOMCRE_2306_DG_data/suite2p/plane0/` (7 files, 3.71 GB)

- `F.npy` (314.4 MB)
- `Fall.mat` (1,688.0 MB)
- `Fneu.npy` (314.4 MB)
- `iscell.npy` (0.0 MB)
- `ops.npy` (1,082.1 MB)
- `spks.npy` (314.4 MB)
- `stat.npy` (0.6 MB)

### `SOM/SOM_longterm/First20dPeriod/210309_to_210331_SOMCRE_2308_DG_data/` (961 files, 0.00 GB)

- `SOMCRE_2308_RecordingProtocoll.xlsx` (0.0 MB)
- `suite2p_UniWF_SOMCRE_2308.json` (0.0 MB)
- 959 per-run Scanbox headers `*_NNN.mat` (1.2 MB): `210309_2308_001.mat` … `210331_2308_060.mat`

### `SOM/SOM_longterm/First20dPeriod/210309_to_210331_SOMCRE_2308_DG_data/suite2p/plane0/` (7 files, 4.38 GB)

- `F.npy` (381.7 MB)
- `Fall.mat` (1,990.2 MB)
- `Fneu.npy` (381.7 MB)
- `iscell.npy` (0.0 MB)
- `ops.npy` (1,241.2 MB)
- `spks.npy` (381.7 MB)
- `stat.npy` (0.4 MB)

### `SOM/SOM_longterm/First20dPeriod/210310_to_210331_SOMCRE_2307_DG_data/` (942 files, 0.00 GB)

- `SOMCRE_2307_RecordingProtocoll.xlsx` (0.0 MB)
- `suite2p_UniWF_SOMCRE_2307.json` (0.0 MB)
- 940 per-run Scanbox headers `*_NNN.mat` (1.2 MB): `210310_2307_001.mat` … `210331_2307_060.mat`

### `SOM/SOM_longterm/First20dPeriod/210310_to_210331_SOMCRE_2307_DG_data/suite2p/plane0/` (7 files, 2.09 GB)

- `F.npy` (113.6 MB)
- `Fall.mat` (913.7 MB)
- `Fneu.npy` (113.6 MB)
- `iscell.npy` (0.0 MB)
- `ops.npy` (832.6 MB)
- `spks.npy` (113.6 MB)
- `stat.npy` (0.2 MB)
