# model.py
from sklearn.linear_model import LogisticRegression
import numpy as np


class LogisticModel:
    def __init__(self, max_iter=500, random_state=42):
        self.model = LogisticRegression(
            solver="lbfgs",
            max_iter=max_iter,
            random_state=random_state
        )

    def fit(self, X, y):
        self.model.fit(X, y)

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        return self.model.predict_proba(X)

    def uncertainty_scores(self, X):
        """
        Computes entropy = - Σ p log p
        Higher entropy = more uncertain prediction.
        """
        probs = self.predict_proba(X)
        eps = 1e-12
        return -np.sum(probs * np.log(probs + eps), axis=1)
