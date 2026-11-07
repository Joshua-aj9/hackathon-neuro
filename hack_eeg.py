import numpy as np
from scipy.io import loadmat

mat = loadmat(r"C:\Users\joshu\Downloads\P01.mat", simplify_cells=True)
blocks = mat["bciexp"]

channels = [
    "Fz", "C3", "Cz", "C4",
    "Pz", "PO7", "Oz", "PO8"
]

X_parts = []
y_parts = []

for block in blocks:
    labels = list(block["label"])
    indices = [labels.index(ch) for ch in channels]

    eeg = block["data"][indices, :, :]

    # (channels, samples, trials)
    # -> (trials, channels, samples)
    eeg = np.transpose(eeg, (2, 0, 1))

    X_parts.append(eeg.astype(np.float32))
    y_parts.append(np.asarray(block["cond"], dtype=int))

X = np.concatenate(X_parts, axis=0)
y = np.concatenate(y_parts, axis=0)

print("X:", X.shape)
print("y:", y.shape)
print("Conditions:", np.unique(y, return_counts=True))