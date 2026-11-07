# Running on Imperial HPC (from Ubuntu)

Imperial's cluster uses **PBS Pro** (`qsub`, `qstat`). Host names and GPU types change
over time, so check the Research Computing Service docs if anything below fails.

## 1. Log in
```bash
ssh <your_imperial_username>@login.cx3.hpc.imperial.ac.uk
```
Needs the college network or Unified Access (Zscaler). WSL does not go through Zscaler by default, so run ssh/scp from Windows PowerShell or enable WSL mirrored networking. Log-in nodes are for setup only: never train there.

## 2. One-time setup (on the HPC)
```bash
git clone https://github.com/Joshua-aj9/hackathon-neuro.git && cd hackathon-neuro
# Conda: install Miniforge in your home dir (or use the cluster's conda module: `module avail`)
wget https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
bash Miniforge3-Linux-x86_64.sh -b -p ~/miniforge3
eval "$(~/miniforge3/bin/conda shell.bash hook)"
conda create -y -n neuro python=3.11 numpy scipy scikit-learn joblib pandas
conda activate neuro && pip install torch   # pick the CUDA build per pytorch.org if needed
```

## 3. Copy the preprocessed data up (from your Ubuntu machine)
The `.npz` files aren't in git. From the repo root on your laptop:
```bash
rsync -avP data/preprocessed/ <user>@login.cx3.hpc.imperial.ac.uk:~/hackathon-neuro/data/preprocessed/
```

## 4. Submit and monitor
```bash
qsub hpc/eegnet_ea.pbs
qstat -u $USER
cat eegnet_ea.o<jobid>            # output when finished
```
Results go to `task2_eval/results_hpc.csv`. Copy it back with `rsync`/`scp` and merge it.

**Be a good neighbour:** submit one job at a time. One GPU job runs all 18 folds in a few
minutes to an hour; there's no need for parallel jobs.
