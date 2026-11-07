2 runs of 144 trials -> 5500 samples each, 30 channels
Sampling rate of 500 Hz -> so 11 seconds

Train-val-test split: (10 * 288 * (3/6) * 18 = 25920 samples !!!PYTEST/ASSERTION RUN TO DOUBLE CHECK BEFORE ANYTHING)
- First 12 = Train (17280)
- Next 4 = Val (5760)
- Last 2 = Test (No Touching the last 2 ppl until we want to demo/100% done with hyperparam tuning + training) (2880)

Cleaning up the data:
- Preprocessing stuff:
    - 0.5 and 30 Hz bandpass
    - Average-mastoid reference: subtract LMAST / 2, then drop LMAST (29 EEG channels)
    - Divide EEG and EOG by the participant-level std of filtered LMAST (one scale shared across that participant's trials), so saved signal features are unitless
    - Flash epochs use [-100 ms, +600 ms), giving 350 samples at 500 Hz; flash IDs are 0–9
    - EOG-regression-cleaned copies are saved separately for eye-movement control
    - `--causal` uses forward-only filtering and writes to a separate output folder
    - Process all 18 participants

- Train samples:
    - Put like 100ms before the stim and then include the stim and the 100 ms before + 600ms after the stim (works, no overlap)
    - Extract these windows out of the train set -> These will act as inputs into the neural net
    - Goal: Given 1 stim (regardless of type of stim), and behaviour of eeg signals locally around "stim" event, can we classify vision impairment

Neural net stuff:
- Architecture: We finetune EEGNet 
    - Baseline (no feature engineering): EEGNet(n_chans=30,
    n_times=350,
    n_outputs=3)
    - 3 Classes to predict 6 classes: 0 – normal vision, 1 – moderately degraded vision, 2 – highly degraded vision
    - Baseline: Cross entropy loss (no regularisation yet)

- Hyperparams:
    - Adam (learning rate, beta1, beta2)
    - Batch sizing = 8 (Will see if this changes anything after tuning the main hyperparams)

    
