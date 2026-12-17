# NEMO 2 (bwForCluster, Freiburg): login, storage and jobs

Notes for running the 2p classifier on NEMO 2. Facts are taken from the bwHPC wiki (links in each section, checked
2026-11-26). Things the wiki doesn't state are marked **not in the wiki**.

## 1. Status

| Step | Status | Page |
|---|---|---|
| A. bwForCluster entitlement from the university | done | https://wiki.bwhpc.de/e/Registration/bwForCluster/Entitlement |
| B. Project (Rechenvorhaben, RV) on ZAS | done | https://wiki.bwhpc.de/e/Registration/bwForCluster/RV |
| C. Service registration for NEMO 2 (account on the cluster) | done | https://wiki.bwhpc.de/e/Registration/bwForCluster/Service, https://wiki.bwhpc.de/e/Registration/bwForCluster/NEMO2 |
| Service password for NEMO 2 | needed for login | https://wiki.bwhpc.de/e/Registration/Password |
| Second factor (OTP, Google Authenticator) | needed for login | https://wiki.bwhpc.de/e/Registration/2FA |

Overview of all three registration steps: https://wiki.bwhpc.de/e/Registration/bwForCluster

**Keep the project alive:** an RV is valid for **one year** and must then be extended on ZAS.
- My RVs: https://zas.bwhpc.de/shib/en/info_rv.php
- Join an RV: https://zas.bwhpc.de/shib/en/bwforcluster_collaboration.php
- New RV: https://zas.bwhpc.de/shib/en/bwforcluster_proposal.php

If the account loses access, data left on the cluster is deleted after 6 months
(https://wiki.bwhpc.de/e/NEMO2/Hardware).

## 2. Login

```bash
ssh fr_mr926@login.nemo.uni-freiburg.de
```

1. On the first connection, confirm the host's SSH fingerprint.
2. `Your OTP:` → the 6-digit code from Google Authenticator (entry "bwIDM").
3. `Password:` → the NEMO 2 **service password** (not the university password).

**Login nodes** (https://wiki.bwhpc.de/e/NEMO2/Login):

| Hostname | Node |
|---|---|
| `login.nemo.uni-freiburg.de` | login1 or login2 (round robin) |
| `login1.nemo.uni-freiburg.de` | login1 |
| `login2.nemo.uni-freiburg.de` | login2 |

- **Only from the BelWü network.** Off campus, connect the university VPN first (or use an SSH jump host at the
  university).
- The username is the university ID with the `fr_` prefix (prefix list:
  https://wiki.bwhpc.de/e/Registration/Login/Username).
- X forwarding: `ssh -Y -l fr_mr926 login.nemo.uni-freiburg.de`. For graphical work the wiki recommends VNC
  (`module load vis/turbovnc`).
- **Don't compute on the login nodes.** Jobs there are killed without notice. Short compiles and short pre- or
  post-processing are fine. For quick tests use the `login` partition (section 5).
- Troubleshooting: https://wiki.bwhpc.de/e/NEMO2/FAQ

**OTP tokens** (https://wiki.bwhpc.de/e/Registration/2FA, token management at https://login.bwidm.de/user/twofa.xhtml)
- Create a **backup TAN list** after the smartphone token, print it and keep it apart from the phone. Each TAN works
  once, for emergencies.
- New phone: create the new token on the token page *before* wiping the old phone (you must verify an existing token
  to change tokens).
- Lost all tokens: ticket at https://www.bwhpc.de/supportportal with user name and cluster name, asking for a 2FA reset.

**Fewer OTP prompts (optional).** Every new SSH connection (including each `rsync` / `scp`) asks for OTP and password.
Reusing one connection avoids this. This is standard OpenSSH, not from the wiki. In `~/.ssh/config` on the workstation:

```
Host nemo
    HostName login.nemo.uni-freiburg.de
    User fr_mr926
    ControlMaster auto
    ControlPath ~/.ssh/cm-%r@%h:%p
    ControlPersist 8h
```

Then `ssh nemo` once (OTP + password); later `ssh nemo`, `rsync … nemo:…` reuse that connection for 8 h. SSH keys for
the bwHPC clusters: https://wiki.bwhpc.de/e/Registration/SSH

## 3. Storage: do I need a workspace?

**Yes, use a workspace for the data and results.** (https://wiki.bwhpc.de/e/NEMO2/Hardware)

| | `$HOME` | Workspace | Node-local NVMe |
|---|---|---|---|
| Visible on | all nodes | all nodes | one node, one job |
| Quota | **100 GB** | **5 TB per workspace** (1 PB shared) | 1.92 / 3.84 TB per node |
| Lifetime | permanent | **max. 100 days**, can be extended | deleted when the job ends |
| Backup | snapshots (hourly / daily / weekly, `/home/.snapshots`) | **none** | none |
| Use for | code, scripts, small configs | data, signal caches, results, models | fast scratch inside a job |

Check usage with `nemoquota`. It also lists separate `conda` and `container` areas under `/work` (5 TB each).

**What this project needs** (measured 2026-11-26):

| Data | Size | Copy? |
|---|---|---|
| `2p_classifier/data/` (training mice) | 28 GB | yes |
| `2p_classifier/results/` (includes `signal_windows/` caches, 368 MB) | 7.1 GB | yes, or rebuild on the cluster |
| SOM-Cre suite2p outputs, 4 mice (`plane0/F, Fneu, iscell, stat, ops`.npy) | 5.6 GB | yes, if SOM-Cre tests run there |
| SOM-Cre raw folders (`.sbx`, `data.bin`) | about 1.7 TB | **no**, not used by the classifiers |
| Code (`2p_classifier/` without `data/`, `results/`) | under 1 GB | to `$HOME` (or `git clone`) |

About 40 GB in all. That would fit in `$HOME`, but conda environments (PyTorch alone is several GB) and growing
results would fill the 100 GB. A workspace also keeps data off the snapshotted home. **Workspaces have no backup**,
so keep the originals on the lab disks and copy finished results back.

### Workspace commands (https://wiki.bwhpc.de/e/Workspace)

```bash
ws_allocate pvsst 100          # create workspace "pvsst" for 100 days (the NEMO 2 maximum); prints its path
ws_list                        # all my workspaces and remaining days (ws_list -R: sort by remaining time)
ws_find pvsst                  # path of the workspace
cd $(ws_find pvsst)
ws_extend pvsst 100            # extend by 100 days from now (uses one extension)
ws_release pvsst               # release it when done (newer tools: --delete-data deletes at once)
ws_restore -l                  # list expired / released workspaces that can still be restored
ws_restore <full_expired_name> <new_workspace>
ws_share share pvsst <user>    # give another user read access (ws_share list pvsst, ws_share unshare ...)
ws_allocate -h                 # options and this system's limits
```

- Path shape (generic example from the wiki): `/work/workspace/scratch/<username>-<name>-0`. Always use
  `ws_find` in scripts instead of hard-coding it.
- **Not in the wiki for NEMO 2:** how many extensions are allowed (the generic example shows 3) and whether reminder
  emails are sent before expiry. `ws_allocate` prints the number of remaining extensions; set a calendar reminder.

## 4. Copying data

The wiki names scp, sftp, rsync, rclone and sshfs (https://wiki.bwhpc.de/e/Data_Transfer). **No separate data-mover
node is listed for NEMO 2**, so transfers go through the login node.

**Run the copy from the workstation (push), not from the cluster.** The data is on the workstation and its USB disk,
and the cluster can't connect back to the workstation. The copy goes through the login node; that's the normal route on
NEMO 2.

**What to copy** (sizes measured with rsync dry runs, 2026-11-26):

| Data | Source | What | Size |
|---|---|---|---|
| Training mice (5882, 5950, 5952, 5954, 6878) | `2p_classifier/data/` | the whole folder: suite2p outputs, PV / SST label backups (`backup/iscell_PV`, `iscell_SST`), `processed.npy`, average images | 28 GB (14 GB of it is `Fall.mat`, a duplicate of the `.npy` files) |
| SOM-Cre, 5 mice | `HDD Classifier DG1/SOM/SOM_longterm/First20dPeriod/*SOMCRE_23{06,07,08,10,11}_DG_data` | `suite2p/*/` `Fall.mat` + `{F,Fneu,spks,iscell,stat,ops}.npy` (all planes and `combined/`), the recording protocol `.xlsx`, the suite2p settings `.json`, the per-run Scanbox `.mat` headers | **22.0 GB** |
| PV-Cre (291, 293, 294, 295, 298 from 2021; 954, 955, 956 from 2025) | `HDD Classifier DG1/PV/` | the same suite2p files, `read me.txt` where present, the per-run `.mat` headers | **4.6 GB** |
| Signal caches (optional) | `2p_classifier/results/signal_windows/` | rebuilt from the above if missing | 368 MB |

Not copied: `.sbx` movies, `data.bin`, `.ephys` (the raw recordings, more than 2 TB).

2311 is copied for completeness, but the validations exclude it (it's skipped by the loaders). Its curated cell list is
in `suite2p/combined/iscell.npy`, which the filter includes.

**Steps**

**Workspace:** `mr926_workdir`, path `/work/classic/fr_mr926-mr926_workdir` (`ws_find mr926_workdir`).

**Exact file lists** are in [nemo_transfer/](nemo_transfer/): `files_data.txt` (430 files, 29.0 GB),
`files_hdd.txt` (5,227 files, 26.5 GB), and `manifest.md` (every folder with its files and sizes). Per suite2p folder
(`plane*`, `combined`) they contain `Fall.mat`, `F.npy`, `Fneu.npy`, `spks.npy`, `iscell.npy`, `stat.npy`, `ops.npy`.
Per recording folder: the protocol (SOM-Cre `*_RecordingProtocoll.xlsx`, PV `read me.txt`), the SOM-Cre suite2p
settings `suite2p_*.json`, and the per-run Scanbox headers `*_NNN.mat`.

1. On the workstation, log in once with `ssh nemo` (OTP + password) and keep that terminal open, so the copies
   reuse the connection (section 2).

2. In a second terminal on the workstation:

   ```bash
   WS=/work/classic/fr_mr926-mr926_workdir

   # Training mice: the whole 2p_classifier/data/ folder -> $WS/data/
   cd /home/pravuri/Desktop/Projects/suite2p/2p_classifier
   rsync -avP --files-from=nemo_transfer/files_data.txt . nemo:$WS/

   # SOM-Cre (5 mice) + PV-Cre -> $WS/SOM/SOM_longterm/First20dPeriod/... and $WS/PV/...
   cd "/media/pravuri/HDD Classifier DG1"
   rsync -avP --files-from=/home/pravuri/Desktop/Projects/suite2p/2p_classifier/nemo_transfer/files_hdd.txt . nemo:$WS/
   ```

   `--files-from` copies exactly the listed files and keeps their relative paths, so the workspace mirrors the
   layout on the workstation and the disk.

3. Check on the cluster: `du -sh /work/classic/fr_mr926-mr926_workdir/*` should show about 29 GB `data`, 22.0 GB
   `SOM` and 4.6 GB `PV`. Add `-n` to an rsync command for a dry run.

**PV folders without a `read me.txt`:** `PV-291/210811-d1_fov3_FN`, all five `PV-293` sessions and
`PV-298/210802_baseline_F`. They hold only screenshots (`.PNG`) or, for `PV-291/210811`, per-run `.h5` data files.
No protocol was found for them.

- `-P` shows progress and resumes interrupted files; re-run the same command after a dropped connection.
- Long copies: run them inside `tmux` on the workstation, so closing the terminal doesn't stop them.
- On the cluster, link the data into the code checkout, or pass the paths as arguments (the scripts default to
  `2p_classifier/data`, `results/` and the `DG1` SOM path, which won't exist there):
  `ln -s $(ws_find pvsst)/data ~/suite2p/2p_classifier/data`, and the same for `results`.
- More detail: https://wiki.bwhpc.de/e/Data_Transfer/Rsync, https://wiki.bwhpc.de/e/Data_Transfer/SCP,
  https://wiki.bwhpc.de/e/Data_Transfer/SFTP, https://wiki.bwhpc.de/e/Data_Transfer/Rclone,
  https://wiki.bwhpc.de/e/Data_Transfer/SSHFS

## 5. Running jobs (Slurm)

Source: https://wiki.bwhpc.de/e/NEMO2/Slurm and https://wiki.bwhpc.de/e/NEMO2/Hardware

**Defaults if not set:** 1 h, 1 node, 1 task, 1 CPU, 1 GB per CPU. Request memory per node with `--mem=` (about 5 GB
of each node is reserved for the OS).

| Partition | Hardware | GPUs | Max time | Per-user limit |
|---|---|---|---|---|
| `cpu` (default) | AMD Milan / Genoa, single node | — | 96 h | 12,000 cores |
| `genoa` | 2× EPYC 9654 (192 cores, 768 GiB), multi-node | — | 96 h | 8,000 cores |
| `milan` | 2× EPYC 7763 (128 cores, 512 GiB), multi-node | — | 96 h | 8,000 cores |
| `l40s` | 2× Xeon 8562Y+ | 4× NVIDIA L40S (15 cores each) | 48 h | 16 GPUs |
| `h200` | 2× EPYC 9654 | 8× NVIDIA H200, 141 GB (23 cores each) | 48 h | 8 GPUs |
| `rtx` | 2× EPYC 9655 | 4× RTX PRO 6000 Blackwell (47 cores each) | 48 h | 4 GPUs |
| `mi300a` | 4× AMD MI300A APU | 4 (AMD, ROCm, not CUDA) | 48 h | 8 GPUs |
| `login` | 1× EPYC 9354 | — | 15 min | quick tests, 4 tasks, 50 GB |

For InceptionTime, **one L40S** is plenty (the current runs take about 5 min per fold on the GTX 1050 Ti).
`mi300a` needs a ROCm build of PyTorch, so stay on the NVIDIA partitions.

**Batch job** (`run_exp4.sbatch`; an example, adapt the paths and environment):

```bash
#!/bin/bash
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32gb
#SBATCH --time=02:00:00
#SBATCH --job-name=exp4
#SBATCH --output=%x_%j.log

cd ~/suite2p/2p_classifier
export UV_CACHE_DIR=/work/classic/fr_mr926-mr926_workdir/.uv-cache   # see section 6
uv run --locked python exp4_SOM_transfer/run_exp4.py --exp4a
```

```bash
sbatch run_exp4.sbatch                  # submit
squeue -u $USER                         # my jobs
scontrol show job <jobid>               # details
seff <jobid>                            # CPU / memory efficiency after the job
sacct -j <jobid> --format=user,jobid,account,nnodes,ncpus,elapsed,AllocTRES%60
srun --jobid=<jobid> --overlap --pty /bin/bash   # shell inside a running job (e.g. nvidia-smi)
scancel <jobid>
```

**Interactive session** (never on the login node itself):

```bash
salloc --partition=l40s --gres=gpu:1 --cpus-per-task=8 --mem=32gb --time=2:00:00
salloc --partition=login --ntasks=4     # 15-minute quick test
```

## 6. Software

- Modules (https://wiki.bwhpc.de/e/Environment_Modules): `module avail`, `module spider <name>`,
  `module load <category/name/version>`, `module list`, `module purge`. Don't load modules in `.bashrc`.
- **Python environments are managed with uv (since Dec 2026)**, from files in git, so the local machine and NEMO
  get the same packages:

  | Project | Files | Python | Used by |
  |---|---|---|---|
  | main | `2p_classifier/pyproject.toml`, `uv.lock` | 3.11 | exp2-exp6, plots, preproc, utils (torch 2.7.1 cu128) |
  | NuCLR | `2p_classifier/exp7_NuCLR/pyproject.toml`, `uv.lock` | 3.10 | exp7_NuCLR (torch 2.10 cu128, numpy 1.23.5) |

  One-time setup on NEMO (uv downloads its own Python, so no module or conda is needed):

  ```bash
  WS=/work/classic/fr_mr926-mr926_workdir
  python3 -m pip install --user uv            # or: curl -LsSf https://astral.sh/uv/install.sh | sh
  # keep uv's cache and Python builds in the workspace, not $HOME (add to ~/.bashrc)
  export UV_CACHE_DIR=$WS/.uv-cache UV_PYTHON_INSTALL_DIR=$WS/.uv-python
  cd $WS/suite2p/2p_classifier && uv sync --locked                   # -> 2p_classifier/.venv
  bash exp7_NuCLR/setup_nuclr.sh && (cd exp7_NuCLR && uv sync --locked)   # -> exp7_NuCLR/.venv
  ```

  In a job: `uv run --locked python <script>` from the project directory, or call `.venv/bin/python` directly.
  After changing dependencies: `uv add <pkg>` (or edit `pyproject.toml`, then `uv lock`), and commit both files.
  `.venv/` is git-ignored and is never copied between machines; only `pyproject.toml` + `uv.lock` travel.
- The older conda envs (`gpu_env` locally, `$WS/envs/pvsst` on NEMO) produced the results up to exp6; the uv main
  project pins the same versions (except the CUDA build: cu128 instead of cu118 locally).
- Containers (Apptainer): https://wiki.bwhpc.de/e/Development/Containers. EasyBuild / Spack modules:
  https://wiki.bwhpc.de/e/NEMO2/Easybuild_Modules

## 7. Help

- Support tickets: https://www.bwhpc.de/supportportal
- NEMO 2 FAQ: https://wiki.bwhpc.de/e/NEMO2/FAQ
- NEMO 2 pages: https://wiki.bwhpc.de/e/NEMO2/Login, https://wiki.bwhpc.de/e/NEMO2/Slurm,
  https://wiki.bwhpc.de/e/NEMO2/Hardware
