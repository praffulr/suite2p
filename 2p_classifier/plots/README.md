# plots/: code and data behind every reported plot and table

Every plot or table shown in a write-up (md) or on the results page (claude.ai artifact **2PClassifier_BartosLab**)
has a script here, the data it was drawn from, and the figure it produces. The scripts only read saved results and nothing
is retrained; `window_logits.py` reruns the saved exp3 models to score every window.

```bash
# from 2p_classifier/
python plots/overview_tables.py           # any env with pandas, matplotlib, scikit-learn; seconds
python plots/exp5_figures.py              # seconds
python plots/window_logits.py             # gpu_env (torch); about 2 min on CPU; --replot reuses the cached csv
python plots/channel_correlations.py      # about 1 min
python plots/exp5_architecture_diagram.py --png   # torch on CPU; seconds
python plots/exp1_moment_arcface.py --png         # Exp1 diagram, figures, cluster table
python plots/proposal_diagram.py --png            # proposed pipeline
python plots/exp6_lstm.py --png                   # Exp6 diagram, comparison figure and tables (after run_lstm.py --summarize)
python plots/artifact/build_artifact.py   # assembles the results page from the outputs above
```

## Index

| Plot / table | Where it is reported | Script | Inputs | Outputs |
|---|---|---|---|---|
| Performance across experiments: input, architecture, pooling, LOMO AUROC (pooled, mean over mice, without 5882), balanced accuracy, Δ vs iteration 3 | page: "Performance across experiments" | `overview_tables.py` | `results/openSetClassifier/*/metrics_summary.csv`, `results/openSetClassifier/pop_coupling_variants/lomo_metrics.csv`, `exp2_Siamese/results/stage0/lomo_metrics.csv`, `results/model_comparison/metrics_all_models.csv`, `exp3_CNN/results/inception_no_pop/metrics.csv`, `exp5_session_embedding/results/phase1/metrics.csv` | `data/performance_overview.csv` (with a `source` column per row), `figures/overview_auroc.png` |
| What changing the input did | page: "What changing the input did" | `overview_tables.py` | as above + `exp3_CNN/results/inception_occlusion/occlusion_metrics.csv`, `exp3_CNN/results/inception_{occlusion,w128,w64}/scoring_metrics.csv` | `data/input_changes.csv` |
| Pooling methods (windows → cell, tokens → day, days → cell) | page: "Pooling" | `overview_tables.py` | `exp3_CNN/results/inception_occlusion/scoring_metrics.csv`, exp5 `metrics.csv` | `data/pooling_methods.csv` |
| AUROC per held-out mouse, main approaches | page: "Mouse by mouse" | `overview_tables.py` | `data/performance_overview.csv` | `figures/per_mouse_heatmap.png` |
| Other validations: leave one day out, exp4 controls, SOM-Cre external test, open-set commitment | page: "Other validations" | `overview_tables.py` | LODO `metrics.csv` / predictions, `exp4_SOM_transfer/results/{control,exp4a_control}/predictions.csv`, `exp3_CNN/results/inception/lomo_predictions.csv`, `exp3_CNN/results/inception_open_set/comparison_vs_iteration3.csv`; SOM-Cre shares copied from `reviews/som_cre_external_test.md` | `data/other_validations.csv` |
| Exp5 AUROC per variant (seeds + mean, per session / per cell) | page: Experiment 5; `exp5_session_embedding/README.md` | `exp5_figures.py` | `exp5_session_embedding/results/phase1/` | `figures/exp5_auroc.png`, `data/exp5_variant_summary.csv` |
| Exp5 overfitting (d 32 / 64 / 128) | page: Experiment 5 | `exp5_figures.py` | same | `figures/exp5_overfitting.png` |
| Exp5 AUROC per held-out mouse | page: Experiment 5 | `exp5_figures.py` | same | `figures/exp5_per_mouse.png` |
| Exp5 embedding explorer and neighbourhood statistics (5-NN type agreement, nearest = same cell) | page: "The learned representation" | `exp5_figures.py` | `embeddings_seed<k>.npz`, `predictions.csv` | `data/exp5_summary.json` (all points and stats), `data/exp5_neighbours.csv`, `figures/exp5_embeddings.png` |
| Exp5 compute (parameters, seconds, GPU memory, final loss) | page: "Compute" | `exp5_figures.py` | `<variant>/timing.csv` | `data/exp5_variant_summary.csv` |
| Window logits of the most / median / least confident cell, per day (figure, picks table and this script's code are on the page) | page: "Single windows are noisy"; chat (2026-12-15) | `window_logits.py` | `exp3_CNN/results/inception_occlusion/models/fold_<mouse>_seed0.pt`, `results/signal_windows/` cache | `data/window_logits_exp3_seed0.csv`, `data/window_logits_exp3_seed0_picks.csv`, `figures/window_logits_exp3_seed0.png` |
| Channel redundancy: pairwise correlation of spks, dff, pop, neu per cell (per frame and 1-s bins), by type, with AUROC of each correlation for SST vs PV | chat (2026-12-15), channel plan | `channel_correlations.py` | `results/signal_windows/` cache | `data/channel_correlations_per_cell.csv`, `data/channel_correlations_summary.csv`, `figures/channel_correlations.png` |
| SessionEncoder architecture diagram (CNN stem → downsampling → transformer → pooling → head, with insets; style of the exp3 diagram) | page: "Architecture" | `exp5_architecture_diagram.py` (`--d 32/64/128`, `--png`) | `exp5_session_embedding/session_models.py` (parameter counts from the model), `results/session_inputs/sessions.csv`, exp5 `metrics.csv` | `exp5_session_embedding/figures/session_encoder_architecture.svg`, `.png` |
| Exp1 architecture (MOMENT pipeline and 1D ResNet + ArcFace), the 3 original result figures at web size, MOMENT k-means clusters by mouse | page: "Experiment 1 in detail" | `exp1_moment_arcface.py` (`--png`); drawing helpers in `diagram_svg.py` | `OLD_DONTUSE/encoder/learn_embeddings.py` (parameter count), `OLD_DONTUSE/moment_encoder_results/*.png` (made by `OLD_DONTUSE/visualization/*.py`), `Data_2P_F_data/clustering_results/*_kmeans_clustered.pkl` | `figures/exp1_moment_arcface_architecture.svg/.png`, `figures/exp1_*.jpg`, `data/exp1_moment_kmeans_by_mouse.csv` |
| Exp6 BiLSTM session encoder: architecture diagram, AUROC per session / per cell against the exp5 models, AUROC per held-out mouse, embedding neighbourhood statistics | page: "Experiment 6 in detail", Exp6 rows of the overview tables; `exp6_lstm_session/README.md` | `exp6_lstm.py` (`--png`, `--diagram-only`); rows also in `overview_tables.py` | `exp6_lstm_session/lstm_models.py` (parameter counts), `exp6_lstm_session/results/lstm_d32/` (`metrics.csv`, `predictions.csv`, `embeddings_seed0.npz`), exp5 `metrics.csv`, `data/exp5_neighbours.csv` | `exp6_lstm_session/figures/lstm_session_architecture.svg/.png`, `figures/exp6_lstm_vs_exp5.png`, `data/exp6_comparison.csv`, `data/exp6_per_mouse.csv`, `data/exp6_neighbours.csv` |
| Proposed self-supervised session-embedding pipeline (pretraining, downstream checks, recurrent context inset) | page: "Proposed next" | `proposal_diagram.py` (`--png`); helpers in `diagram_svg.py` | – (plan) | `figures/proposal_session_contrastive.svg/.png` |
| exp3 InceptionTime architecture diagram | page: "Architecture" | `exp3_CNN/figures/inceptiontime_architecture.drawio` (edit in draw.io) | – | `exp3_CNN/figures/inceptiontime_architecture.png` |

## The results page

- `artifact/template.html`: the page text, styles, the SessionEncoder SVG and the script that draws the Experiment 5
  charts in the browser, with placeholders for the generated tables and data.
- `artifact/build_artifact.py`: fills the placeholders from `data/` and writes `artifact/2PClassifier_BartosLab.html`.
- The page charts are drawn from the same numbers as the PNGs in `figures/`; the PNGs are the static versions for
  md files and slides.

## Conventions

- AUROC: SST is the positive class. "Pooled" ranks all 179 held-out cells together; "mean over mice" averages the
  5 per-mouse AUROCs.
- "3-seed ensemble" averages the logits of 3 seeds; "mean of 3 seeds" averages 3 single-seed scores.
- SOM-Cre mouse 2311 is excluded everywhere.
