#!/usr/bin/env python3
"""Preprocess the 20/20 Hz public flash-ERP dataset (Python 3.11+).

Install: python -m pip install numpy scipy
Optional: mat73 (MATLAB 7.3), matplotlib (--plot).

Inspect P01 before processing:
  python preprocess_visual_eeg.py /path/to/P01.mat --inspect
  python preprocess_visual_eeg.py /path/to/P01.mat --input-unit uV --plot
Then process all participants:
  python preprocess_visual_eeg.py /path/to/data --input-unit uV --plot

Input units MUST be verified with the data provider; the description does not
specify them. Supply --left-mastoid NAME if its label is not recognized.
Ambiguous dense axes require --data-axes (e.g. sct = samples, channels, trials).
Output: *_blur.npz per participant (conditions 0, 1, 2 only), plus QC JSON.
The standard and --causal runs save separate folders; both also save an
EOG-regression-cleaned copy in a companion *_eog_cleaned folder. Epochs contain
29 EEG channels after average-mastoid re-reference and LMAST removal.
Only the first bciexp cell is processed; the monocular experiment is ignored.
No trial concatenation, cohort-fitted normalization, flash averaging or data splitting.
No automatic ICA/rejection. The optional EOG-regression copy is a basic
per-trial control and should be evaluated separately from the uncleaned data.

Dataset: Reichert, Morgan & Duerschmid (2026), doi:10.5281/zenodo.22642125,
CC BY 4.0. Numerical libraries: NumPy and SciPy; optional mat73/Matplotlib.
Source specification: 20-20Hz_PROJECT_CONTEXT.md and DataDescription.pdf.
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
import warnings

import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, sosfilt, sosfiltfilt


def load_file(path):
    try:
        return loadmat(path, simplify_cells=True)
    except NotImplementedError:
        try:
            import mat73
        except ImportError as exc:
            raise RuntimeError('MATLAB 7.3 file: install mat73 first.') from exc
        return mat73.loadmat(str(path))


def cells(value):
    if isinstance(value, dict):
        return [value]
    if isinstance(value, (list, tuple)):
        return list(value)
    return list(np.asarray(value, dtype=object).ravel())


def labels(value):
    return [str(x).strip() for x in np.asarray(value).reshape(-1)]


def integers(value, name):
    arr = np.asarray(value, dtype=float).reshape(-1)
    if not np.isfinite(arr).all() or not np.equal(arr, np.round(arr)).all():
        raise ValueError(f'{name} must contain finite integer IDs.')
    return arr.astype(np.int64)


def trial_arrays(value, ntrial, nchan, name, axes=None):
    """Return channel x sample arrays, accepting dense arrays or trial cells.

    Infer only uniquely determined axes; never guess from largest dimension.
    """
    try:
        arr = np.asarray(value)
    except ValueError:
        arr = np.asarray(value, dtype=object)
    if arr.dtype == object:
        entries = cells(value)
        if len(entries) != ntrial:
            raise ValueError(f'{name}: expected {ntrial} trial cells, got {len(entries)}')
        result = []
        for entry in entries:
            a = np.asarray(entry, dtype=float).squeeze()
            if a.ndim == 1 and nchan == 1:
                a = a[None, :]
            elif a.ndim == 2:
                choices = [i for i, size in enumerate(a.shape) if size == nchan]
                if len(choices) != 1:
                    raise ValueError(f'{name}: ambiguous cell shape {a.shape}')
                a = np.moveaxis(a, choices[0], 0)
            else:
                raise ValueError(f'{name}: unsupported cell shape {a.shape}')
            result.append(a)
        return result
    arr = np.asarray(arr, dtype=float)
    if axes:
        if arr.ndim != 3:
            raise ValueError(f'{name}: explicit axes require a 3-D array, got {arr.shape}')
        arr = np.transpose(arr, [axes.index(x) for x in 'tcs'])
        if arr.shape[:2] != (ntrial, nchan):
            raise ValueError(f'{name}: axes {axes} do not match trial/channel counts')
    elif arr.ndim == 3:
        choices = [p for p in itertools.permutations(range(3))
                   if arr.shape[p[0]] == ntrial and arr.shape[p[1]] == nchan]
        if len(choices) != 1:
            raise ValueError(f'{name}: ambiguous axes for {arr.shape}; use an axes option')
        arr = np.transpose(arr, choices[0])
    elif arr.ndim == 2 and nchan == 1:
        choices = [i for i, size in enumerate(arr.shape) if size == ntrial]
        if len(choices) != 1:
            raise ValueError(f'{name}: ambiguous trial axis {arr.shape}')
        arr = np.moveaxis(arr, choices[0], 0)[:, None, :]
    elif ntrial == 1 and arr.ndim == 2:
        choices = [i for i, size in enumerate(arr.shape) if size == nchan]
        if len(choices) != 1:
            raise ValueError(f'{name}: ambiguous channel axis {arr.shape}')
        arr = np.moveaxis(arr, choices[0], 0)[None, :, :]
    elif ntrial == nchan == 1 and arr.ndim == 1:
        arr = arr[None, None, :]
    else:
        raise ValueError(f'{name}: unsupported shape {arr.shape}')
    return list(arr)


def mastoid_index(ch_names, requested):
    names = [x.casefold() for x in ch_names]
    candidates = ([i for i, x in enumerate(names) if x == requested.casefold()]
                  if requested else
                  [i for i, x in enumerate(names) if x in {'a1', 'm1', 'tp9', 'lm', 'lmastoid', 'left mastoid'}])
    if len(candidates) != 1:
        raise ValueError(f'Identify the left mastoid with --left-mastoid. Labels: {ch_names}')
    return candidates[0]


def describe(exp):
    result = {}
    for key in ('data', 'heog', 'veog', 'stim', 'cond', 'runID', 'sessID'):
        try:
            result[key] = str(np.asarray(exp[key]).shape)
        except ValueError:
            result[key] = f'{len(exp[key])} variable-length cells'
    result['ch_names'] = labels(exp['label'])
    result['sfreq'] = float(np.asarray(exp['srate']).squeeze())
    result['conditions'] = np.unique(exp['cond']).tolist()
    return result


def process(exp, subject, kind, args):
    ch_names = labels(exp['label'])
    if len(ch_names) != len(set(ch_names)):
        raise ValueError('Duplicate channel labels')
    if len(ch_names) != 30:
        warnings.warn(f'{subject}: expected 30 channels, found {len(ch_names)}')
    fs = float(np.asarray(exp['srate']).squeeze())
    if not np.isfinite(fs) or fs <= 60:
        raise ValueError(f'Invalid sampling rate for 30 Hz low-pass: {fs}')
    cond = integers(exp['cond'], 'cond')
    run = integers(exp['runID'], 'runID')
    session = integers(exp['sessID'], 'sessID')
    nt = len(cond)
    if nt == 0 or len(run) != nt or len(session) != nt:
        raise ValueError('Empty or mismatched trial metadata')
    if kind != 'blur':
        raise ValueError('Only the blur experiment (conditions 0, 1, 2) is supported')
    allowed = {0, 1, 2}
    if not set(cond).issubset(allowed):
        raise ValueError(f'{kind}: unexpected conditions {np.unique(cond)}')
    eeg = trial_arrays(exp['data'], nt, len(ch_names), 'data', args.data_axes)
    stim = trial_arrays(exp['stim'], nt, 2, 'stim', args.stim_axes)
    heog = trial_arrays(exp['heog'], nt, 1, 'heog')
    veog = trial_arrays(exp['veog'], nt, 1, 'veog')
    lm = mastoid_index(ch_names, args.left_mastoid)
    factor = {'V': 1e6, 'mV': 1e3, 'uV': 1.0}[args.input_unit]
    sos = butter(4, [0.5, 30], btype='bandpass', fs=fs, output='sos')
    # Half-open interval [-100 ms, +600 ms): 350 samples at 500 Hz.
    offsets = np.arange(round(-0.1 * fs), round(0.6 * fs))
    filter_fn = sosfilt if args.causal else sosfiltfilt
    times = offsets / fs
    baseline = offsets < 0  # pre-onset samples only, [-100 ms, 0 ms)
    xs, xs_clean, es, rows = [], [], [], []
    qc = {'subject': subject, 'experiment': kind, 'source_shapes': describe(exp),
          'left_mastoid': ch_names[lm], 'input_unit': args.input_unit,
          'filter': ('4th order Butterworth bandpass 0.5-30 Hz, causal per trial'
                     if args.causal else
                     '4th order Butterworth bandpass 0.5-30 Hz, forward/backward per trial'),
          'reference': 'EEG minus 0.5 * left mastoid; original right mastoid is implicit zero',
          'dropped_channel': ch_names[lm],
          'scaling': 'After filtering, divide EEG and EOG by the participant-level population SD of filtered LMAST samples across all finite trials, before re-reference; output is unitless',
          'eog_cleaning': 'Per-trial linear regression on filtered HEOG/VEOG; EOG-predicted EEG component subtracted',
          'causal_filter': bool(args.causal),
          'baseline_seconds': [-0.1, 0.0], 'baseline_end_exclusive': True,
          'trials': nt, 'detected_flashes': 0, 'dropped_boundary': 0,
          'nonfinite_trials': [], 'unexpected_flash_count': []}
    # Fit one participant-level scale from every finite trial, then reuse it
    # for all EEG and EOG samples from this participant.
    lmat_samples = []
    for t in range(nt):
        x_trial = eeg[t]
        e_trial = np.concatenate([heog[t], veog[t]], axis=0)
        if not np.isfinite(x_trial).all() or not np.isfinite(e_trial).all():
            continue
        filtered_lmat = filter_fn(sos, x_trial[lm] * factor)
        lmat_samples.append(filtered_lmat)
    if not lmat_samples:
        raise ValueError(f'{subject}/{kind}: no finite LMAST samples for participant scaling')
    participant_lmat_std = float(np.std(np.concatenate(lmat_samples)))
    if not np.isfinite(participant_lmat_std) or participant_lmat_std <= np.finfo(np.float32).tiny:
        raise ValueError(f'{subject}/{kind}: invalid participant LMAST standard deviation {participant_lmat_std}')
    participant_scale = 1.0 / participant_lmat_std
    qc['participant_lmast_std'] = participant_lmat_std
    qc['participant_scale_factor'] = participant_scale
    for t in range(nt):
        x, s = eeg[t], stim[t]
        e = np.concatenate([heog[t], veog[t]], axis=0)
        if x.shape[1] != s.shape[1] or x.shape[1] != e.shape[1]:
            raise ValueError(f'Trial {t + 1}: EEG/EOG/trigger sample lengths differ')
        if not np.isfinite(s).all() or not np.isin(s, [0, 1]).all():
            raise ValueError(f'Trial {t + 1}: triggers must be finite binary values')
        # Detect edges independently, then merge coincident events into one flash.
        edges = np.diff((s != 0).astype(np.int8), axis=1, prepend=0) == 1
        onsets = np.flatnonzero(edges.any(axis=0))
        qc['detected_flashes'] += len(onsets)
        if len(onsets) != 10:
            qc['unexpected_flash_count'].append({'trial': t + 1, 'count': len(onsets)})
        if not np.isfinite(x).all() or not np.isfinite(e).all():
            qc['nonfinite_trials'].append(t + 1)
            continue
        x = x * factor
        # Filter the full trial, then apply the participant-wide scale.
        x = filter_fn(sos, x, axis=-1)
        e = filter_fn(sos, e * factor, axis=-1)
        # Recordings are relative to right mastoid. Subtracting half of LMAST
        # gives the average-mastoid reference; then drop LMAST.
        x = (x - 0.5 * x[lm:lm + 1]) * participant_scale
        x = np.delete(x, lm, axis=0)
        e = e * participant_scale
        design = np.column_stack((np.ones(e.shape[1]), e.T))
        coefficients = np.linalg.lstsq(design, x.T, rcond=None)[0]
        x_clean = x - (design[:, 1:] @ coefficients[1:]).T
        for flash, onset in enumerate(onsets):
            idx = onset + offsets
            if idx[0] < 0 or idx[-1] >= x.shape[1]:
                qc['dropped_boundary'] += 1
                continue
            xe, xc, ee = x[:, idx].copy(), x_clean[:, idx].copy(), e[:, idx].copy()
            xe -= xe[:, baseline].mean(axis=-1, keepdims=True)
            xc -= xc[:, baseline].mean(axis=-1, keepdims=True)
            ee -= ee[:, baseline].mean(axis=-1, keepdims=True)
            xs.append(xe.astype(np.float32))
            xs_clean.append(xc.astype(np.float32))
            es.append(ee.astype(np.float32))
            # 1/2 denotes trigger channel, 3 denotes simultaneous edges.
            trigger = int(edges[0, onset]) + 2 * int(edges[1, onset])
            rows.append((cond[t], run[t], session[t], t + 1, flash, onset, trigger))
    if not xs:
        raise ValueError(f'{subject}/{kind}: no complete finite flash epochs')
    metadata = np.asarray(rows, dtype=np.int64)
    result = dict(X=np.stack(xs), eog=np.stack(es), subject=np.asarray(subject),
                  ch_names=np.asarray([name for i, name in enumerate(ch_names) if i != lm]),
                  eog_ch_names=np.asarray(['HEOG', 'VEOG']),
                  sfreq=np.asarray(fs), times=times, units=np.asarray('unitless'),
                  experiment=np.asarray(kind), source=np.asarray('PUBLIC DATASET'))
    for col, key in enumerate(['y', 'run', 'sessID', 'trial', 'flash', 'onset_sample', 'stim_channel']):
        result[key] = metadata[:, col]
    qc['retained_epochs'] = len(xs)
    qc['counts_per_condition'] = {str(c): int(np.sum(metadata[:, 0] == c)) for c in sorted(allowed)}
    counts = list(qc['counts_per_condition'].values())
    qc['class_imbalance_flag'] = min(counts) == 0 or max(counts) > 1.2 * min(counts)
    result['preprocessing_json'] = np.asarray(json.dumps(qc))
    cleaned_result = dict(result)
    cleaned_result['X'] = np.stack(xs_clean)
    cleaned_result['preprocessing_json'] = np.asarray(json.dumps({
        **qc, 'signal': 'EOG-regression-cleaned EEG'}))
    return result, cleaned_result, qc


def plot_erp(result, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names = result['ch_names'].tolist()
    picks = [i for i, n in enumerate(names) if n.upper() in {'OZ', 'PO7', 'PO8'}]
    if not picks:
        warnings.warn('No named occipital channels: plotting mean of all channels')
        picks = list(range(len(names)))
    fig, axes = plt.subplots(len(picks), 1, figsize=(8, 3 * len(picks)), sharex=True)
    if len(picks) == 1:
        axes = [axes]
    for ax, channel in zip(axes, picks):
        for c in np.unique(result['y']):
            waveform = result['X'][result['y'] == c, channel].mean(axis=0)
            ax.plot(result['times'] * 1000, waveform, label=f'condition {c}')
        ax.axvline(0, color='black', lw=0.5)
        ax.axhline(0, color='black', lw=0.5)
        ax.set(ylabel='Amplitude (uV)', title=names[channel])
        ax.legend()
    axes[-1].set_xlabel('Time from flash (ms)')
    fig.suptitle(f"PUBLIC DATASET: {result['subject']}")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('input', type=Path, help='Participant .mat file or directory of P*.mat files')
    parser.add_argument('--output-dir', type=Path, default=Path(__file__).resolve().parent / 'preprocessed_visual_eeg')
    parser.add_argument('--input-unit', choices=['V', 'mV', 'uV'])
    parser.add_argument('--left-mastoid')
    orders = [''.join(p) for p in itertools.permutations('sct')]
    parser.add_argument('--data-axes', choices=orders)
    parser.add_argument('--stim-axes', choices=orders)
    parser.add_argument('--inspect', action='store_true')
    parser.add_argument('--plot', action='store_true')
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--causal', action='store_true',
                        help='Use forward-only sosfilt and save to a separate *_causal folder')
    args = parser.parse_args()
    if not args.inspect and args.input_unit is None:
        parser.error('--input-unit is required; verify source units before processing')
    files = sorted(args.input.glob('P*.mat')) if args.input.is_dir() else [args.input]
    if not files or any(not p.is_file() for p in files):
        parser.error('No input .mat files found')
    failures = []
    for path in files:
        try:
            content = load_file(path)
            experiments = cells(content['bciexp'])
            if len(experiments) != 2:
                raise ValueError('Expected exactly two bciexp cells')
            for exp, kind in [(experiments[0], 'blur')]:
                print(f'{path.name}/{kind}: {json.dumps(describe(exp))}', flush=True)
                if args.inspect:
                    continue
                output_dir = (args.output_dir.with_name(args.output_dir.name + '_causal')
                              if args.causal else args.output_dir)
                stem = output_dir / f'{path.stem}_{kind}'
                clean_stem = output_dir.with_name(output_dir.name + '_eog_cleaned') / f'{path.stem}_{kind}'
                plot_path = stem.with_suffix('.erp.png')
                outputs = [stem.with_suffix('.npz'), stem.with_suffix('.qc.json'),
                           clean_stem.with_suffix('.npz'), clean_stem.with_suffix('.qc.json')]
                if args.plot:
                    outputs.append(plot_path)
                if not args.overwrite and any(p.exists() for p in outputs):
                    raise FileExistsError(f'{stem}: output exists; use --overwrite to replace')
                result, cleaned_result, qc = process(exp, path.stem, kind, args)
                output_dir.mkdir(parents=True, exist_ok=True)
                clean_stem.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(outputs[0], **result)
                outputs[1].write_text(json.dumps(qc, indent=2) + '\n')
                np.savez_compressed(outputs[2], **cleaned_result)
                clean_qc = json.loads(str(cleaned_result['preprocessing_json']))
                outputs[3].write_text(json.dumps(clean_qc, indent=2) + '\n')
                if args.plot:
                    plot_erp(result, plot_path)
                print(f"Saved {outputs[0]} and {outputs[2]}: {qc['counts_per_condition']}", flush=True)
                if qc['class_imbalance_flag'] or qc['unexpected_flash_count'] or qc['nonfinite_trials']:
                    warnings.warn(f'{path.stem}/{kind}: review QC flags in {outputs[1]}')
        except Exception as exc:
            failures.append({'file': str(path), 'error': f'{type(exc).__name__}: {exc}'})
            print(f'FAILED {path.name}: {exc}', flush=True)
    if failures:
        if not args.inspect:
            args.output_dir.mkdir(parents=True, exist_ok=True)
            (args.output_dir / 'failures.json').write_text(json.dumps(failures, indent=2) + '\n')
        raise SystemExit(1)


if __name__ == '__main__':
    main()
