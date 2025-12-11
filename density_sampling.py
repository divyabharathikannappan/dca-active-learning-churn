# density_sampling.py
import numpy as np
from sklearn.neighbors import NearestNeighbors

class DensityWeightedSampler:
    def __init__(self, model, beta=0.5):
        self.model = model
        self.beta = beta
        
    def select(self, X_unlabeled, unlabeled_indices, batch_size=1):
        batch_size = min(batch_size, len(unlabeled_indices))
        
        # Uncertainty
        uncertainties = self.model.uncertainty_scores(X_unlabeled)
        
        # Density estimation (inverse distance to k-nearest neighbors)
        # Use min(10, len(X_unlabeled)-1) to avoid issues with small sets
        k = min(10, len(X_unlabeled) - 1)
        if k > 1:
            nbrs = NearestNeighbors(n_neighbors=k).fit(X_unlabeled)
            distances, _ = nbrs.kneighbors(X_unlabeled)
            density = 1 / (np.mean(distances, axis=1) + 1e-8)
        else:
            density = np.ones(len(X_unlabeled))
        
        # Combine: score = uncertainty * density^beta
        scores = uncertainties * (density ** self.beta)
        
        chosen_local = np.argsort(-scores)[:batch_size]
        return unlabeled_indices[chosen_local]