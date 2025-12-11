# utils.py
import pandas as pd
import numpy as np

def load_dataset(path, target_column="Exited"):
    df = pd.read_csv(path)
    y = df[target_column].values
    X = df.drop(columns=[target_column]).values
    return X, y

def set_seed(seed=42):
    np.random.seed(seed)

def sample_initial_indices(y, initial_size=20, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y)

    if initial_size >= n:
        return np.arange(n)

    for _ in range(500):
        idx = rng.choice(np.arange(n), size=initial_size, replace=False)
        if len(np.unique(y[idx])) >= 2:
            return idx

    return np.arange(initial_size)
