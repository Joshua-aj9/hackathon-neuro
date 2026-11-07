# 20/20 Hz: Team status (Sat 7 Nov, ~21:00)

> **For AI assistants:** read `20-20Hz_PROJECT_CONTEXT.md` first (rules, dataset, roles), then this file (what exists, what has been measured, open decisions). Never report a number that isn't in this file or produced by the shared harness. Label every result **PUBLIC DATASET** or **LIVE**. Use `task2_eval/splits.json` for every model, and never tune anything on test folds.

**Deadline:** Sunday 14:30. Feature freeze at about 12:00, then slides, demo rehearsal and the backup video.

---

## 1. Decision needed now: stay or pivot

| | **Stay: blur detection** | **Pivot: eyes-free yes/no BCI** |
|---|---|---|
| Claim | Detect simulated blur from 30 s of EEG in a new person | Answer yes/no by covertly attending to green (yes) or red (no), no eye movement |
| Best result so far | **0.84** blurred-vs-normal, **0.64** 3-class per 30 s recording (EEGNet + alignment, LOSO) | **0.837** yes/no per 10-flash trial (~7.5 s), simplest model (binned LR), LOSO, no calibration. EOG-cleaned EEG: **0.815**. EOG only: 0.654 (some eye drift; see §1b) |
| Weakness | Moderate vs heavy blur barely separable in EEG (0.55); binary blur detection has a weak moat (optical photoscreeners exist) | Covert-attention ERPs are small; cross-subject on 8 channels unknown |
| Reuse | Everything | ~90%: same data, harness, EEGNet, alignment, EOG control, Unicorn model, and the same red/green stimulus |
| Labels | `cond` 0/1/2 | `expected` = yes/no per trial (120 of 144 trials); `targetside` = attended side per flash |
| Use case | Vision screening for people who can't read a chart | Communication for locked-in / ALS patients; zero calibration for new users; robust to blurred vision (the dataset's own title) |

The blur work becomes the robustness analysis in the pivot ("does yes/no decoding survive NV/MDV/HDV?"), so nothing is wasted.

### 1b. Pivot feasibility (PUBLIC DATASET, binned LR, 18-fold LOSO, chance 0.5)
| Input | Per flash | Per trial (10 flashes, ~7.5 s) | Trial by blur NV / MDV / HDV |
|---|---|---|---|
| EEG 30 ch (raw) | 0.630 ± 0.046 | **0.837 ± 0.079** (range 0.67–0.95) | 0.831 / 0.864 / 0.817 |
| EEG 30 ch, EOG-cleaned | 0.626 ± 0.043 | **0.815 ± 0.083** (range 0.66–0.93) | 0.801 / 0.851 / 0.793 |
| EOG only (control) | 0.555 ± 0.038 | 0.654 ± 0.080 | 0.651 / 0.642 / 0.668 |

- Labels: per-flash attended side from `targetside` at each flash onset; trial answer from `expected` (1,080 yes / 1,080 no trials). Checked consistent for all 18 (yes + green-left layout → attended left, etc.).
- For a given flash layout the screen is identical for yes and no, so the decoder can only use attention (or eyes, hence the EOG control).
- Trial decision: sum per-flash log-probabilities under the "yes" vs "no" side pattern.
- Works equally under blurred vision. Not yet tried: EEGNet, alignment, Unicorn 8 channels, information transfer rate. Label extraction and test scripts aren't in the repo yet.

---

## 2. Repo map (github.com/Joshua-aj9/hackathon-neuro)

| Path | Owner | What |
|---|---|---|
| `20-20Hz_PROJECT_CONTEXT.md` | team | Brief, rules, roles |
| `preprocess_visual_eeg_NEW.py` | Sina, then Trey | **Root copy was changed by Trey**: 29 channels (LMAST dropped), 350 samples, per-trial LMAST-SD scaling (unitless), built-in EOG regression. **All results below used Sina's ORIGINAL version** (commit `f1cac2e`: 30 channels, µV, 351 samples), run with `--input-unit uV --left-mastoid LMAST`. |
| `eog_clean.py` | Josh | EOG regression per participant on the `.npz` files (labels unused) |
| `task2_eval/` | Josh | Shared splits, flash averaging, **harness**, baselines, alignment, recording-level eval, results |
| `task3_cnn/` | Kojo (+ Rashid) | EEGNet in PyTorch + sklearn-style wrapper (used by the harness via `--model eegnet`) |
| `trey/` | Trey | Separate EEGNet tuning script (`main.py`, braindecode, fixed 12/4/2 split; **not** the shared splits) |
| `hpc/` | Josh | Imperial CX3 (PBS) job script + how-to |

**Coordination problems to fix:**
1. **Two preprocessing versions.** Pick one. The results tables assume Sina's original (30 ch, µV). Trey's current root version is incompatible with them, and its LMAST scaling hasn't been shown to help (see §5).
2. **EOG cleaning was done twice** (Trey's script and `eog_clean.py`).
3. **Three EEGNet efforts** (Kojo, Trey, harness). Only harness numbers are comparable. Trey's 50.5% / 58% are on his 4 validation people (P13–P16), which are among the **easiest** in the dataset; on those same 4 people, harness EEGNet scores 0.55 (k=1) and 0.68 (k=5).

---

## 3. How to run things

```bash
# 1. Preprocess (raw .mat files in repo root, not in git; download from Zenodo 10.5281/zenodo.22642125)
git show f1cac2e:preprocess_visual_eeg_NEW.py > preprocess_orig.py
python preprocess_orig.py . --input-unit uV --left-mastoid LMAST --output-dir data/preprocessed
python eog_clean.py data/preprocessed data/preprocessed_eogclean        # optional cleaned copy

# 2. Evaluate any model under the shared protocol (18-fold leave-one-subject-out)
python task2_eval/run_eval.py --data data/preprocessed --model p1n1|binned|eegnet --k 1 3 5 10 \
    [--channels unicorn] [--input eog] [--align ea] [--eeg eog-clean] [--n-jobs 6 --threads 4]
python task2_eval/run_eval.py --table          # print results table

# 3. One decision per simulated demo recording (n consecutive flashes)
python task2_eval/recording_eval.py --data data/preprocessed --model eegnet --align ea --k 5 --n-jobs 6 --threads 4
```

**Plugging in a new model:** give it `fit(X, y)` and `predict(X)` (plus `predict_proba` for recording-level), with X = epochs × channels × time. Fit any scaler inside `fit()`. Add it to `MODELS` in `task2_eval/models.py`.

**Protocol (enforced by the harness):** fixed folds from `splits.json`; flash averaging happens **after** splitting, separately per side, within one person + run + class + flash layout; fresh model per fold; seeds fixed; balanced accuracy per fold, reported as mean ± SD over 18 folds; t-test of fold scores vs chance is the p-value to quote (the binomial p is optimistic).

---

## 4. Data facts (checked)

- 18 participants × 1,440 single-flash epochs (blur experiment, `bciexp{1}`), 480 per class, 120 per run, 10 flashes per trial, no drops or QC flags.
- Channels: no O1/O2. Occipital set = Oz, PO7, PO8, PO3, PO4, Iz. All 8 Unicorn channels exist.
- **Condition order is perfectly counterbalanced:** all 6 orders × 3 people; every condition is first, second and last 6 times. So between-person results can't be explained by time-in-session. Within a person, condition and time are still linked (run-wise within-subject scores are inflated).
- Grand-average Oz P1 (18 people): NV 3.45 µV, MDV 3.16 µV, HDV 2.96 µV. **Smaller** with blur; latency doesn't get later (106 → 102 ms).

---

## 5. Results (all PUBLIC DATASET, 18-fold LOSO, balanced accuracy, chance 0.333)

### Per flash-average (k = flashes averaged)
| Model | k=1 | k=3 | k=5 | k=10 |
|---|---|---|---|---|
| P1/N1 + logistic regression (classic baseline) | 0.370 ± 0.031 | 0.388 ± 0.052 | 0.401 ± 0.071 | 0.412 ± 0.081 |
| Binned LR, 30 ch | 0.418 ± 0.043 | 0.453 ± 0.071 | 0.468 ± 0.084 | 0.480 ± 0.099 |
| Binned LR, Unicorn 8 ch | 0.419 ± 0.038 | 0.448 ± 0.066 | 0.461 ± 0.079 | 0.473 ± 0.094 |
| EOG only (control) | 0.343 ± 0.014 | 0.354 ± 0.032 | 0.361 ± 0.033 | 0.363 ± 0.045 |
| **EEGNet, 30 ch** | 0.443 ± 0.091 | 0.519 ± 0.095 | 0.522 ± 0.114 | **0.537 ± 0.123** |
| **EEGNet, Unicorn 8 ch** | 0.457 ± 0.061 | 0.514 ± 0.087 | 0.534 ± 0.089 | **0.542 ± 0.110** |
| Binned LR + Euclidean alignment | 0.435 | – | – | 0.517 |

- EEGNet > P1/N1 at every k (paired Wilcoxon p ≤ 0.004); > binned from k=3 (p ≤ 0.022).
- 30 ch vs Unicorn 8 ch: no difference (p ≥ 0.27). Good for consumer hardware.
- EEG > EOG-only in 14–17/18 folds (p ≤ 0.0006). EOG alone is slightly above chance (0.36).
- **EOG-cleaned EEG gives the same accuracy** (binned k=10: 0.480 raw vs 0.486 cleaned), so the result isn't eye artefacts.
- Alignment: per-channel scaling does nothing; Euclidean alignment (EA) helps (k=1 p = 0.037).

### Per simulated recording (k=5, probabilities averaged over the recording)
| Recording | Binned 3-class | Binned blur-vs-normal | EEGNet 3-class | EEGNet blur-vs-normal | **EEGNet+EA 3-class** | **EEGNet+EA blur-vs-normal** |
|---|---|---|---|---|---|---|
| 10 flashes (~8 s) | 0.496 | 0.700 | 0.549 | 0.734 | 0.572 | 0.762 |
| 20 flashes (~15 s) | 0.519 | 0.736 | 0.583 | 0.767 | 0.613 | 0.799 |
| **40 flashes (~30 s, demo)** | 0.535 | 0.759 | 0.591 | 0.780 | **0.640 ± 0.162** | **0.841 ± 0.159** |
| 120 flashes (~90 s) | 0.569 | 0.788 | 0.630 | 0.826 | 0.634 | 0.833 |

EA vs no EA at 40 flashes: 12/18 up, 2 down, p = 0.011. Blur-vs-normal chance = 0.5.
**Caveat:** EA statistics were computed from each test person's whole session (label-free). The demo-faithful version (EA from a short normal-vision calibration recording) hasn't been tested yet.

### Ordinal diagnostic (binned, k=10)
Pairwise: NV/MDV 0.647, **MDV/HDV 0.552**, NV/HDV 0.700. An NV-vs-HDV model places MDV between the two for 13/18 people, but a median **88% of the way to HDV**. The response is ordered but saturates by moderate blur (likely because flash stimuli are luminance-driven, not edge-driven). Ordinal losses (CORAL etc.) are unlikely to add much.

---

## 6. What would raise accuracy (if staying)
1. **Baseline-relative calibration:** record 30 s at normal vision first, classify later recordings by change from the person's own baseline. Main path to high-80s/90s detection. Needs a false-alarm check (a later NV run vs the NV baseline must not be flagged, to rule out drift).
2. **EA computed from that calibration recording** (also fixes the caveat above).
3. Smaller: seed/model ensembles, early stopping on each fold's 2 validation people (`use_val=True`), 60 s recordings.
4. Future stimulus: **pattern / sweep stimuli** (checkerboards of varying size), which are sensitive to blur and give an acuity estimate rather than yes/no.

---

## 7. Infrastructure notes
- Laptop CPU: EEGNet LOSO at all four k values ≈ 1 h with `--n-jobs 6 --threads 4`; binned models take minutes.
- Imperial HPC (CX3, PBS): host `login.cx3.hpc.imperial.ac.uk`, needs college network or Zscaler (not WSL). See `hpc/README.md`. Submit **one** job at a time; GPU queue waits can be hours.
- Python 3.11 is the team convention (Josh's laptop runs 3.14; code parses as 3.11).

## 8. Credits
Dataset: Reichert, Morgan & Dürschmid (2026), Zenodo 10.5281/zenodo.22642125, CC BY 4.0. EEGNet: Lawhern et al. (2018). Euclidean alignment: He & Wu (2019). Libraries: NumPy, SciPy, scikit-learn, PyTorch, joblib, MNE, braindecode.
