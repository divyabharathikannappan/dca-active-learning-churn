# evaluation.py
from sklearn.metrics import accuracy_score
import numpy as np
import matplotlib.pyplot as plt

def compute_accuracy(model, X_test, y_test):
    preds = model.predict(X_test)
    return accuracy_score(y_test, preds)

def plot_learning_curves(curves, title="Learning Curves", save_path=None):
    plt.figure(figsize=(8, 5))

    for method, accs in curves.items():
        steps = np.arange(1, len(accs) + 1)
        plt.plot(steps, accs, label=method)

    plt.xlabel("Active Learning Query Iteration")
    plt.ylabel("Test Accuracy")
    plt.title(title)
    plt.legend()
    plt.grid(True)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    plt.close()
