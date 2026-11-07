import torch
import numpy as np
import pandas as pd
import copy
import time
from pathlib import Path
from torch.utils.data import DataLoader, TensorDataset
from braindecode.models import EEGNet
from itertools import product

# Load data
data_dir = Path(__file__).resolve().parent / "preprocessed_eog_cleaned"
requested_train_p = list(range(1, 13))
TRAIN_P = [i for i in requested_train_p if (data_dir / f"P{i:02d}_blur.npz").is_file()]
missing_train_p = sorted(set(requested_train_p) - set(TRAIN_P))
VAL_P = [i for i in range(13, 17)]
TEST_P = [i for i in range(17, 19)]

# Fixed parameters for the EEGNet model
if not torch.cuda.is_available():
    raise RuntimeError("CUDA is required for training, but PyTorch cannot access a CUDA device.")
device = torch.device("cuda:0")
torch.cuda.set_device(device)
print(f"Training on CUDA device: {torch.cuda.get_device_name(device)}")
N_CHANS = 29
STIMS_PER_PREDICTION = 2
N_TIMES_PER_STIM = 350 # -100 ms through just before +600 ms at 500 Hz
N_TIMES = STIMS_PER_PREDICTION * N_TIMES_PER_STIM
N_OUTPUTS = 3

# Load the preprocessed flash epochs. The participant split keeps all epochs
# from any one person in only one partition. TEST_P is deliberately untouched.

if missing_train_p:
    print(f"Skipping training participants without preprocessed data: {missing_train_p}")


def pair_stimulus_epochs(x, y, run, session, trial, flash, path):
    """Concatenate non-overlapping adjacent flash epochs within each trial."""
    groups = {}
    for index, key in enumerate(zip(run, session, trial)):
        groups.setdefault(tuple(int(value) for value in key), []).append(index)

    paired_x, paired_y = [], []
    for key in sorted(groups):
        flash_indices = {}
        for index in groups[key]:
            flash_number = int(flash[index])
            if flash_number in flash_indices:
                raise ValueError(f"Duplicate flash {flash_number} in {path}, trial key {key}")
            flash_indices[flash_number] = index

        # The epochs cover [-100, +600) ms. Adjacent flashes are concatenated
        # in pairs (0+1, 2+3, ..., 8+9), giving 1400 ms / 700 samples.
        for first_flash in range(0, 10, STIMS_PER_PREDICTION):
            indices = [flash_indices.get(first_flash + offset)
                       for offset in range(STIMS_PER_PREDICTION)]
            if any(index is None for index in indices):
                continue
            labels = [int(y[index]) for index in indices]
            if len(set(labels)) != 1:
                raise ValueError(f"Paired flashes have different labels in {path}, trial key {key}")
            paired_x.append(np.concatenate([x[index] for index in indices], axis=-1))
            paired_y.append(labels[0])

    if not paired_x:
        raise ValueError(f"No complete two-flash windows found in {path}")
    return np.stack(paired_x), np.asarray(paired_y, dtype=np.int64)


def load_partition(participants):
    xs, ys = [], []
    for participant in participants:
        path = data_dir / f"P{participant:02d}_blur.npz"
        if not path.is_file():
            raise FileNotFoundError(f"Missing preprocessed data: {path}")
        with np.load(path) as data:
            x = data["X"]
            y = data["y"]
            run = data["run"]
            session = data["sessID"]
            trial = data["trial"]
            flash = data["flash"]
        single_flash_count = len(x)
        if x.ndim != 3 or x.shape[1:] != (N_CHANS, N_TIMES_PER_STIM):
            raise ValueError(f"Unexpected X shape in {path}: {x.shape}")
        if y.ndim != 1 or len(y) != len(x) or not np.isin(y, [0, 1, 2]).all():
            raise ValueError(f"Invalid class labels in {path}")
        if any(len(values) != len(x) for values in (run, session, trial, flash)):
            raise ValueError(f"Invalid trial/flash metadata in {path}")
        x, y = pair_stimulus_epochs(x, y, run, session, trial, flash, path)
        if len(x) * STIMS_PER_PREDICTION != single_flash_count:
            raise ValueError(
                f"Expected complete non-overlapping flash pairs in {path}: "
                f"{single_flash_count} epochs produced {len(x)} pairs"
            )
        print(f"P{participant:02d}: {len(x)} two-flash examples from {single_flash_count} single-flash epochs")
        if x.shape[1:] != (N_CHANS, N_TIMES):
            raise ValueError(f"Unexpected paired X shape in {path}: {x.shape}")
        xs.append(torch.from_numpy(x.astype(np.float32, copy=False)))
        ys.append(torch.from_numpy(y.astype(np.int64, copy=False)))
    return TensorDataset(torch.cat(xs), torch.cat(ys))

train_dataset = load_partition(TRAIN_P)
val_dataset = load_partition(VAL_P)

# Smoke-check the model's output dimensions.
model = EEGNet(n_chans=N_CHANS, n_times=N_TIMES, n_outputs=N_OUTPUTS).to(device)
X = torch.randn(16, N_CHANS, N_TIMES).to(device=device)
with torch.no_grad():
    output = model(X)
assert output.shape == (16, N_OUTPUTS)

# Finetuning loop

## Hyperparameters
epochs = 10 # Probably won't make significant difference
alpha = [1e-3, 1e-4]
beta1_values = [0.8, 0.9, 0.95]
beta2_values = [0.9, 0.99, 0.999]
batch_size = 8
criterion = torch.nn.CrossEntropyLoss()
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)


def dataset_metrics(model, loader):
    """Return mean cross-entropy and accuracy over a complete dataset."""
    model.eval()
    loss_sum = 0.0
    correct = 0
    count = 0
    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            logits = model(inputs)
            loss_sum += criterion(logits, labels).item() * labels.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            count += labels.size(0)
    return loss_sum / count, correct / count


def dataset_confusion_matrix(model, loader):
    """Return a true-class by predicted-class confusion matrix."""
    matrix = torch.zeros((N_OUTPUTS, N_OUTPUTS), dtype=torch.int64)
    model.eval()
    with torch.no_grad():
        for inputs, labels in loader:
            logits = model(inputs.to(device))
            predictions = logits.argmax(dim=1).cpu()
            labels = labels.cpu()
            bins = torch.bincount(labels * N_OUTPUTS + predictions,
                                   minlength=N_OUTPUTS * N_OUTPUTS)
            matrix += bins.reshape(N_OUTPUTS, N_OUTPUTS)
    return matrix.numpy()


# Record the unfinetuned model as the baseline configuration.
baseline_model = EEGNet(
    n_chans=N_CHANS, n_times=N_TIMES, n_outputs=N_OUTPUTS
).to(device)
baseline_train_loss, baseline_train_accuracy = dataset_metrics(baseline_model, train_loader)
baseline_val_loss, baseline_val_accuracy = dataset_metrics(baseline_model, val_loader)
results = [{
    "configuration": "baseline_unfinetuned",
    "learning_rate": np.nan,
    "beta1": np.nan,
    "beta2": np.nan,
    "epoch": 0,
    "split": "overall",
    "class_label": "all",
    "train_loss": baseline_train_loss,
    "train_accuracy": baseline_train_accuracy,
    "val_loss": baseline_val_loss,
    "val_accuracy": baseline_val_accuracy,
}]

grid = list(product(alpha, beta1_values, beta2_values))
best_val_loss = float("inf")
best_hyperparameters = None
best_model_state = None
total_epochs = len(grid) * epochs
completed_epochs = 0
run_started_at = time.monotonic()

for i, (a, b1, b2) in enumerate(grid):
    print(f"Running experiment {i+1}/{len(grid)} with alpha={a}, beta1={b1}, beta2={b2}")
    # Use a fresh model for each grid point rather than carrying weights over.
    model = EEGNet(n_chans=N_CHANS, n_times=N_TIMES, n_outputs=N_OUTPUTS).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=a, betas=(b1, b2))
    for epoch in range(epochs):
        model.train()
        train_loss_sum = 0.0
        train_correct = 0
        train_count = 0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            train_loss_sum += loss.item() * labels.size(0)
            train_correct += (logits.argmax(dim=1) == labels).sum().item()
            train_count += labels.size(0)

        model.eval()
        val_loss_sum = 0.0
        val_correct = 0
        val_count = 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                logits = model(inputs)
                loss = criterion(logits, labels)
                val_loss_sum += loss.item() * labels.size(0)
                val_correct += (logits.argmax(dim=1) == labels).sum().item()
                val_count += labels.size(0)

        train_loss = train_loss_sum / train_count
        train_accuracy = train_correct / train_count
        val_loss = val_loss_sum / val_count
        val_accuracy = val_correct / val_count
        completed_epochs += 1
        elapsed_seconds = time.monotonic() - run_started_at
        estimated_remaining = elapsed_seconds * (total_epochs - completed_epochs) / completed_epochs
        print(
            f"  Epoch {epoch + 1}/{epochs}: "
            f"train loss={train_loss:.4f}, acc={train_accuracy:.3%}; "
            f"val loss={val_loss:.4f}, acc={val_accuracy:.3%}; "
            f"ETA {estimated_remaining / 60:.1f} min"
        )
        results.append({
            "configuration": f"adam_{i + 1:02d}",
            "learning_rate": a,
            "beta1": b1,
            "beta2": b2,
            "epoch": epoch + 1,
            "split": "epoch",
            "class_label": "all",
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
        })
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_hyperparameters = {"lr": a, "beta1": b1, "beta2": b2,
                                    "epoch": epoch + 1, "val_loss": val_loss,
                                    "val_accuracy": val_accuracy}
            best_model_state = copy.deepcopy(model.state_dict())

print(f"Best validation result: {best_hyperparameters}")

# Add an overall record and one-vs-rest confusion statistics for the selected
# checkpoint. The test participants remain untouched.
best_model = EEGNet(n_chans=N_CHANS, n_times=N_TIMES, n_outputs=N_OUTPUTS).to(device)
best_model.load_state_dict(best_model_state)
best_train_loss, best_train_accuracy = dataset_metrics(best_model, train_loader)
best_val_loss, best_val_accuracy = dataset_metrics(best_model, val_loader)
best_parameters = best_hyperparameters
best_record = {
    "configuration": "best_model",
    "learning_rate": best_parameters["lr"],
    "beta1": best_parameters["beta1"],
    "beta2": best_parameters["beta2"],
    "epoch": best_parameters["epoch"],
    "split": "overall",
    "class_label": "all",
    "train_loss": best_train_loss,
    "train_accuracy": best_train_accuracy,
    "val_loss": best_val_loss,
    "val_accuracy": best_val_accuracy,
}
results.append(best_record)

class_names = ["normal_vision", "moderately_degraded", "highly_degraded"]
for split, loader in (("train", train_loader), ("val", val_loader)):
    confusion = dataset_confusion_matrix(best_model, loader)
    total = confusion.sum()
    for class_index, class_name in enumerate(class_names):
        tp = int(confusion[class_index, class_index])
        fn = int(confusion[class_index, :].sum() - tp)
        fp = int(confusion[:, class_index].sum() - tp)
        tn = int(total - tp - fn - fp)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        specificity = tn / (tn + fp) if tn + fp else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        results.append({
            "configuration": "best_model",
            "learning_rate": best_parameters["lr"],
            "beta1": best_parameters["beta1"],
            "beta2": best_parameters["beta2"],
            "epoch": best_parameters["epoch"],
            "split": split,
            "class_label": class_name,
            "tp": tp,
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "precision": precision,
            "recall": recall,
            "specificity": specificity,
            "f1": f1,
        })

model_path = Path(__file__).resolve().parent / "best_eegnet_two_stim.pt"
torch.save({
    "model_state_dict": best_model.state_dict(),
    "model_config": {
        "n_chans": N_CHANS,
        "n_times": N_TIMES,
        "n_outputs": N_OUTPUTS,
        "stims_per_prediction": STIMS_PER_PREDICTION,
    },
    "hyperparameters": best_parameters,
    "train_loss": best_train_loss,
    "train_accuracy": best_train_accuracy,
    "val_loss": best_val_loss,
    "val_accuracy": best_val_accuracy,
    "class_names": class_names,
}, model_path)
print(f"Saved best model checkpoint to {model_path}")

# One CSV stores the baseline and every epoch from every hyperparameter run.
# Its row index is hierarchical: configuration, optimizer settings, epoch,
# data split, and class label.
results_df = pd.DataFrame(results).set_index(
    ["configuration", "learning_rate", "beta1", "beta2", "epoch", "split", "class_label"]
)
results_path = Path(__file__).resolve().parent / "train_results_two_stim.csv"
results_df.to_csv(results_path)
print(f"Saved training history to {results_path}")
