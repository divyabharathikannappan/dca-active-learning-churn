# uncertainty_sampling.py
import numpy as np

class UncertaintySampler:
    def __init__(self, model):
        self.model = model

    def select(self, X_unlabeled, unlabeled_indices, batch_size=1):
        batch_size = min(batch_size, len(unlabeled_indices))
        uncertainties = self.model.uncertainty_scores(X_unlabeled)
        sorted_local_idx = np.argsort(-uncertainties)
        chosen_local = sorted_local_idx[:batch_size]
        return unlabeled_indices[chosen_local]
