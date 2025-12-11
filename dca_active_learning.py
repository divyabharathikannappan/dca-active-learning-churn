# dca_active_learning.py
import numpy as np
from partition_tree import PartitionTree

class DivideConquerAL:
    def __init__(self, X, model, max_depth=5, min_size=50):
        self.X = X
        self.model = model
        self.tree = PartitionTree(X, max_depth=max_depth, min_size=min_size)
        self.tree.build()  # Build partition tree once

    def select(self, unlabeled_indices, batch_size=1):
        batch_size = min(batch_size, len(unlabeled_indices))
        leaf_nodes = self.tree.get_leaf_nodes()
        region_scores = []

        for node in leaf_nodes:
            region_unlabeled = np.intersect1d(unlabeled_indices, node.indices)

            if len(region_unlabeled) == 0:
                continue

            X_region = self.X[region_unlabeled]
            uncertainties = self.model.uncertainty_scores(X_region)
            avg_uncertainty = float(np.mean(uncertainties))
            region_scores.append((avg_uncertainty, region_unlabeled))

        if not region_scores:
            return np.array([], dtype=int)

        region_scores.sort(reverse=True, key=lambda x: x[0])

        selected = []
        remaining = batch_size

        for _, region in region_scores:
            if remaining <= 0:
                break

            take = min(remaining, len(region))
            selected.extend(region[:take].tolist())
            remaining -= take

        return np.array(selected, dtype=int)
