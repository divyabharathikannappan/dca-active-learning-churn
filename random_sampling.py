# random_sampling.py
import numpy as np

class RandomSampler:
    def __init__(self, random_state=42):
        self.rng = np.random.default_rng(random_state)

    def select(self, unlabeled_indices, batch_size=1):
        batch_size = min(batch_size, len(unlabeled_indices))
        return self.rng.choice(unlabeled_indices, size=batch_size, replace=False)
