# 20/20 Hz: Project Context for AI Assistants

> Paste this file into your AI assistant (e.g. save it as `CLAUDE.md` in the repo root) so it understands the project, the rules and your role.
> Oxford University Neurotech Hackathon, 7–8 Nov 2026. **Stream: AI / Neural decoding (sponsor: Tobii).** Team of 5.

---

## 1. Project in one sentence
Train a model that estimates **how blurred someone's vision is** from their brain's visually evoked EEG responses. It is an objective vision check that needs no letter chart.

- **Claim (keep it honest):** we detect and grade **simulated** blur from EEG. This is **not** a diagnosis.
- **Future direction (pitch only, not a claim):** supporting eye exams for people who can't read a letter chart (e.g. young children, non-verbal people).

---

## 2. Hackathon rules that constrain us
- **All project code must be written during the hackathon.** Open-source libraries, public datasets and pre-trained models are allowed **and must be credited**.
- Projects using public datasets or simulated data are fine. **Say so in the demo.**

**AI stream bounds (we must meet all of them):**
- AI must be central: we **train, fine-tune or meaningfully adapt a model**.
- Neural or physiological data must be a core input, live or from a public dataset.
- **Show the evaluation: a held-out split, a baseline, and at least one metric.**
- **No covert recording, and no inferring protected traits (including health conditions) from people at the event.**
  - So we **never measure anyone's real eyesight** at the event (e.g. no "take your glasses off" tests).
  - We **only use simulated blur** (reading glasses over normal or corrected vision, or blur on screen).

**Judging criteria:**
1. Scientific validity: sound reasoning, appropriate testing, evidence for claims
2. Feasibility and implementation: credible approach, progress shown, realistic next steps
3. Originality: a fresh idea or a meaningful improvement
4. Impact and marketability: clear user need, benefit, route to adoption
5. Presentation and demonstration: clear explanation, effective demo, **honest discussion of limitations**

---

## 3. Dataset (main source)
**Reichert, C., Morgan, J. & Dürschmid, S. (2026).** *EEG recordings to study visual spatial attention in simulated visual impairment.* Zenodo, DOI 10.5281/zenodo.22642125. **Licence: CC BY 4.0 (credit required).**
- Associated preprint: https://doi.org/10.64898/2026.09.01.748503
- Example MATLAB code: https://github.com/lin92531/VSAvisimp (uses the ERPCCA toolbox)

**Paradigm: flash ERPs, NOT SSVEP.**
- Each trial has 10 stimuli. Two square LED panels in opposite visual hemifields light up together (red one side, green the other).
- Stimulus onset asynchrony: **700 ms + 0–100 ms jitter**.
- Panels sit 8.93° visual angle left/right of fixation, are 2.86° in size, and are 2.86° below fixation.
- Participants keep their gaze on a fixation cross and covertly attend to red ("no") or green ("yes"). Number 0 means passive viewing.

**Recording:**
- 18 participants (P01–P18), each recorded in 2 sessions on different days.
- BrainAmp DC amplifier, **30 Ag/AgCl EEG channels**, including the left mastoid.
- Referenced to the right mastoid. **Re-reference to the average of both mastoids.**
- Horizontal and vertical **EOG**, recorded bipolar.
- **500 Hz** sampling, 0.1 Hz high-pass, **no notch filter**.

**Conditions (`cond`):**
| cond | meaning | Snellen |
|---|---|---|
| 0 | normal vision (NV) | — |
| 1 | moderately degraded vision (MDV) | 6/18 (≈ 20/60) |
| 2 | highly degraded vision (HDV) | 6/60 (≈ 20/200) |
| 3 | binocular vision (BV) | — |
| 4 | monocular right-eye vision (MREV) | — |
| 5 | monocular left-eye vision (MLEV) | — |

- Each condition has 4 runs. Run 1 is training (no feedback); runs 2–4 have BCI feedback.
- Condition order is counterbalanced across participants. **Conditions were recorded in blocks** (see confounds).

**File structure (`P01.mat` … `P18.mat`, ~120 MB each, 2.2 GB total):**
- `subject`: fields `ID`, `age`, `sex`, `visual_acuity` (Snellen for right, left, both), `dominant_eye`.
- `bciexp`: a 2-element cell array.
  - `{1}` = blur experiment (cond 0/1/2)
  - `{2}` = monocular experiment (cond 3/4/5)
- Fields in each cell:
  - `srate`
  - `data`: EEG, already segmented into trials
  - `heog`, `veog`
  - `stim`: 2 trigger channels with flash onsets
    - channel 1 = green left / red right
    - channel 2 = red left / green right
  - `targetside`: 1 = right, −1 = left, 0 = none
  - `feedback`, `feedbacksamp`, `expected`
  - `label`: channel names
  - `runID`, `sessID`, `cond`

**Loading (Python):**
```python
import scipy.io as sio
m = sio.loadmat("P01.mat", squeeze_me=True, struct_as_record=False)
exp = m["bciexp"][0]                 # blur experiment (cond 0/1/2)
print(exp.srate, exp.data.shape, exp.label, set(exp.cond))
# If NotImplementedError (MATLAB v7.3 file): pip install mat73; mat73.loadmat("P01.mat")
```
Check the array axes (samples, channels, trials) by printing shapes before writing any processing code.

---

## 4. Pipeline

### 4.1 Preprocessing (applied to ALL 30 channels)
1. Re-reference to the average of both mastoids.
2. Band-pass filter **0.5–30 Hz**. This also removes mains noise.
3. Epoch **one window per flash** from the `stim` onsets: **−100 to +600 ms**, baseline-corrected on −100 to 0 ms.
4. Keep the EOG epochs aligned with the EEG epochs. They are needed for the confound check.
5. Optional: produce an EOG-cleaned copy of the EEG (MNE regression or ICA).

### 4.2 Hand-off format: one `.npz` per participant
```
X        : epochs × channels × time   (float32, µV)
y        : blur class 0 / 1 / 2
subject  : participant ID
run      : run ID (for the block-effect check)
eog      : epochs × 2 × time  (HEOG, VEOG)
ch_names, sfreq
```
Test all code on **P01 first**, then run it on all 18. Do **not** generate synthetic EEG (no LLM-generated or normalising-flow data).

### 4.3 Models
- **Baseline (the classic approach to beat):** P1 and N1 peak amplitude and latency on occipital channels (O1, O2, Oz, PO7, PO8 if present) → logistic regression. Blur is expected to make early visual ERPs smaller and later.
- **Main model:** **EEGNet** via `braindecode`. It is a compact CNN suited to small EEG datasets. Do not design a large CNN from scratch.
- **Flash averaging:** average k flashes of the same class within a run, with k = 1, 3, 5, 10. Report accuracy vs k.
- **Augmentation (optional, light):** time shifts, added noise, channel dropout. Evaluate on real data only.

### 4.4 Two model versions
1. **Full model (all 30 channels).** Headline results and all scientific claims.
2. **Demo model (Unicorn channels only).** The g.tec Unicorn has **Fz, C3, Cz, C4, Pz, PO7, Oz, PO8** at **250 Hz**.
   - Use whichever of these exist in `exp.label`. If one is missing, use the nearest channel and **say so**.
   - **Resample to 250 Hz**, and use the identical filtering and epoch window.
   - Compare full vs Unicorn-channel accuracy. This "how much do we lose on consumer hardware" result goes in the pitch.

### 4.5 Evaluation (required by the AI stream)
- **Leave-one-subject-out** cross-validation: 18 folds, always testing on an unseen person. **All models use identical splits.**
- **Metrics:** balanced accuracy (chance = 33%), confusion matrix, accuracy vs number of averaged flashes.
- **Comparisons:** EEGNet vs baseline; full vs Unicorn channels; raw vs EOG-cleaned EEG.

### 4.6 Confound checks (judges will ask)
1. **Eye movements.** Blurred vision may change eye behaviour, so the model could learn EOG artefacts instead of brain responses.
   - Train an **EOG-only model**. If it scores close to the EEG model, that is a problem.
   - Also re-run the best model on **EOG-cleaned EEG**.
2. **Block and time drift.** Conditions were recorded in blocks, so the model could learn drift (fatigue, electrode changes) rather than blur.
   - Check whether a model can separate **two runs of the same condition**. Easy separation means drift is a risk.
   - Leave-one-subject-out testing and counterbalancing help. Mention this as a limitation either way.

---

## 5. Live demo (whole team)
- **Hardware:**
  - g.tec Unicorn Hybrid Black: 8 EEG channels at 250 Hz → Unicorn Suite → UnicornLSL → LSL.
  - **Tobii eye tracker** if available from the hardware desk.
- **Electrodes:** from earlier team experience, **saline-wetted** electrodes on PO7/Oz/PO8 gave far cleaner signal than dry ones. Dry electrodes were swamped by mains noise.
- **Mains filter:** with dry contact, the mains peak sat at 49.75 Hz, so a **47–53 Hz band-stop** worked better than a 50 Hz notch. The 0.5–30 Hz band-pass above already covers this.
- **Stimulus:** on-screen red and green squares left and right of a fixation cross, flashing every 0.7–0.8 s, matching the dataset layout as closely as possible. Send **LSL markers** for each flash.
- **Simulated blur:** **+1 / +2 / +3 dioptre reading glasses** worn over normal or corrected vision. Simulated only, never a real eyesight test.
- **Tobii:** keep only epochs where gaze stays on the fixation cross. Optionally use pupil size as a feature.
- **Flow:**
  1. A judge wears the glasses.
  2. About 30 s of flashes.
  3. The Unicorn-channel model shows the estimated blur level.
- **Backup:** screen-record a working run.
- **Labelling:** every number is labelled **PUBLIC DATASET** or **LIVE**. Accuracy claims come from the public dataset; the live demo is a proof of concept on different hardware.

---

## 6. Team allocation (demo and pitch done by everyone together)
| Area | People | Tasks |
|---|---|---|
| **Task 1: Data and preprocessing** | **Sina** | Download files; inspect P01 and post shapes and labels; write the `.mat` loader; later, the block-effect check (can a model tell apart two runs of the *same* condition?) |
| | **Trey** | Mastoid re-reference and 0.5–30 Hz band-pass; epoching (−100 to +600 ms per flash, baseline-corrected) and `.npz` export; average-ERP sanity plot per blur level; EOG-cleaned copy |
| **Task 2: Baseline and evaluation** | **Josh** | Leave-one-subject-out harness; flash-averaging function (k = 1, 3, 5, 10); P1/N1 → logistic regression baseline; EOG-only control model; results table |
| **Task 3: CNN** | **[Name]** | EEGNet in braindecode, plugged into Josh's harness; single vs averaged flashes; light augmentation and tuning; re-run on EOG-cleaned data |
| | **Kojo** | Agree and share the `.npz` format; Unicorn-channel demo model and `predict(epochs)`; final figures |

**Checkpoints:**
- **Sat +2 h:** P01 loaded and epoched; headset, Tobii and glasses sorted.
- **Sat evening:** baseline and first EEGNet results across all 18 participants; stimulus working.
- **Sun morning:** confound checks done; live recording works; figures drafted.
- **Sun midday:** **feature freeze**. After this, only slides, demo rehearsal and the backup video.

---

### 6.1 Extra notes per task (easy to miss)

**Task 1 (Sina, Trey)**
- `data` is **already segmented into trials** (10 flashes each). Cut flash epochs **inside each trial segment** using the `stim` channels. Check whether the first flash leaves 100 ms of pre-stimulus data. If not, shorten the baseline window or drop that epoch.
- A flash onset is a **rising edge** (0 → 1) on either `stim` channel. Don't count every sample where the channel equals 1.
- Process **both** cells: `bciexp{1}` (blur, cond 0/1/2) is the main task, `bciexp{2}` (monocular, cond 3/4/5) is a stretch goal. Save them separately.
- Keep `runID`, `sessID` and the trial index for every epoch. The block-effect check and flash averaging need them.
- Report **epoch counts per participant × condition** in the group chat. Classes should be roughly balanced; flag anything odd.
- Check a few participants beyond P01 early (e.g. P02, P10). File structures sometimes differ.
- **Do not use `subject.visual_acuity` as a feature or label.** It is the participants' real (corrected) acuity, not the simulated blur level.

**Task 2 (Josh)**
- Leave-one-subject-out needs at least 2 participants. On P01 alone, test the harness with a **run-wise split** (train on some runs, test on others), then switch to LOSO once more files are ready.
- **Save the folds once to a shared `splits.json`** so every model uses identical splits.
- **Prevent data leakage:**
  - Fit scalers, feature selection and hyperparameters on **training folds only**.
  - Average flashes **after** splitting, and only within the same run and the same class.
  - Never average across participants.
- Fix random seeds. Report the **mean ± SD** across the 18 folds, not just the mean.
- **Chance level is 33%** for 3 balanced classes. Add a significance check: a binomial test or a label-permutation test on the pooled predictions.
- Results table columns: model, channels (all / Unicorn), k (flashes averaged), EEG (raw / EOG-cleaned), balanced accuracy mean ± SD.

**Task 3 ([Name], Kojo)**
- Use the **same epochs, splits and harness** as Josh. EEGNet only gets a fair comparison against the baseline that way.
- Standardise per channel using **training-fold statistics only**.
- Time-box tuning (≈ 1 hour). With 18 participants, heavy tuning overfits.
- Demo model: pick the Unicorn-overlap channels, resample to 250 Hz, and keep identical filtering. Write `predict(epochs) -> class probabilities` so the live script can call it.

**Everyone**
- **Download the data while the Wi-Fi is good** (2.2 GB).
- Use one shared repo with one folder per task, and **push working code often**.
- Post every result in the group chat with its label (PUBLIC DATASET / LIVE) and the command that produced it.

## 7. Conventions for every assistant and teammate
- **Never report a number that was not measured.** Label every result **PUBLIC DATASET** or **LIVE**.
- Use the same participant splits for every model. Never test on a participant who was in training.
- Python 3.11. Use NumPy, SciPy, MNE, scikit-learn, braindecode/PyTorch and pylsl. **Credit every library and the dataset.**
- Arrays are `epochs × channels × time`. Units are µV. Keep `sfreq` with the data.
- Keep code small and shared: one loader, one evaluation harness, one results table.
- Do not generate synthetic EEG for training or results.

## 8. Limitations to state in the pitch
- **Simulated blur only.** No real eye conditions were tested.
- **Small sample:** 18 public participants plus team members.
- **EEG-based acuity estimates correlate with letter-chart acuity but are not the same.** This is not a diagnosis.
- **Possible block/time drift** in the dataset design.
- **The live demo uses different hardware and stimulus from the training data** (domain shift).

## 9. Credits
- Dataset: Reichert, Morgan & Dürschmid (2026), Zenodo 10.5281/zenodo.22642125, CC BY 4.0. Preprint: doi.org/10.64898/2026.09.01.748503.
- EEGNet: Lawhern et al. (2018), *Journal of Neural Engineering*.
- Libraries: MNE-Python, braindecode, PyTorch, scikit-learn, SciPy, NumPy, pylsl.
