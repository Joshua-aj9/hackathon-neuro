# Task 3: CNN (Rashid + Kojo)

EEGNet (Lawhern et al. 2018) in plain PyTorch with a scikit-learn style wrapper (`fit`, `predict`, `predict_proba`),
so it can drop into `task2_eval` once the harness is ready.

| file | what |
|---|---|
| `eegnet.py` | `EEGNet` model + `EEGNetClassifier` wrapper (per-channel scaling from training data only) |
| `prep.py` | load team `*_blur.npz`, pick channels (e.g. the 8 Unicorn ones), downsample to 250 Hz |
| `smoke_test.py` | one-participant check with a run-wise split (last run of each condition held out) |

```powershell
.venv\Scripts\python.exe task3_cnn\smoke_test.py preprocessed_visual_eeg\P01_blur.npz
.venv\Scripts\python.exe task3_cnn\smoke_test.py preprocessed_visual_eeg\P01_blur.npz --unicorn
```
Smoke-test numbers are a code check only. Reported results come from leave-one-subject-out in `task2_eval`.
