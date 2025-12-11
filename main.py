# main.py
import argparse
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA

from model import LogisticModel
from random_sampling import RandomSampler
from uncertainty_sampling import UncertaintySampler
from dca_active_learning import DivideConquerAL
from evaluation import compute_accuracy, plot_learning_curves
from utils import load_dataset, sample_initial_indices, set_seed


def run_active_learning(
    X, y, method="dca",
    initial_size=20, budget=150, batch_size=5,
    max_depth=5, min_size=50, test_size=0.2,
    seed=42
):
    set_seed(seed)

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )

    n = len(X_train)
    all_idx = np.arange(n)

    # Initial labeled subset
    labeled_idx = sample_initial_indices(y_train, initial_size, seed)
    unlabeled_idx = np.setdiff1d(all_idx, labeled_idx)

    model = LogisticModel(random_state=seed)

    # Choose AL sampler
    if method == "random":
        sampler = RandomSampler(seed)
    elif method == "uncertainty":
        sampler = UncertaintySampler(model)
    elif method == "dca":
        sampler = DivideConquerAL(X_train, model, max_depth, min_size)
    else:
        raise ValueError("Unknown method")

    accuracies = []
    query_uncertainties = []   # we will log entropy of queried samples

    for step in range(budget):
        if len(unlabeled_idx) == 0:
            break

        # Train model on labeled set
        model.fit(X_train[labeled_idx], y_train[labeled_idx])

        # Evaluate accuracy
        acc = compute_accuracy(model, X_test, y_test)
        accuracies.append(acc)

        # Determine effective batch
        effective_batch = min(batch_size, len(unlabeled_idx))

        # Select next points to query
        if method == "uncertainty":
            chosen = sampler.select(
                X_train[unlabeled_idx], unlabeled_idx, effective_batch
            )
        else:
            chosen = sampler.select(unlabeled_idx, effective_batch)

        # Log uncertainty of queried samples
        query_uncertainties.append(
            float(np.mean(model.uncertainty_scores(X_train[chosen])))
        )

        # Update labeled/unlabeled pools
        labeled_idx = np.concatenate([labeled_idx, chosen])
        unlabeled_idx = np.setdiff1d(unlabeled_idx, chosen)

    return accuracies, query_uncertainties


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_path", type=str, default="churn_preprocessed.csv")
    parser.add_argument("--methods", nargs="+", default=["random", "uncertainty", "dca"])
    parser.add_argument("--initial_size", type=int, default=20)
    parser.add_argument("--budget", type=int, default=150)
    parser.add_argument("--batch_size", type=int, default=5)
    parser.add_argument("--max_depth", type=int, default=5)
    parser.add_argument("--min_size", type=int, default=50)
    parser.add_argument("--plot_path", type=str, default="learning_curves.png")
    args = parser.parse_args()

    # Load dataset
    X, y = load_dataset(args.dataset_path)

    curves = {}
    uncert_logs = {}

    # Run all requested methods
    for method in args.methods:
        print(f"\nRunning method: {method}...")
        accs, q_unc = run_active_learning(
            X, y, method=method,
            initial_size=args.initial_size,
            budget=args.budget,
            batch_size=args.batch_size,
            max_depth=args.max_depth,
            min_size=args.min_size
        )
        curves[method] = accs
        uncert_logs[method] = q_unc

        print(f"Final accuracy ({method}): {accs[-1]:.4f}")

    # -----------------------------------------------------
    # 1. ORIGINAL LEARNING CURVE
    # -----------------------------------------------------
    print(f"\nSaving learning curves → {args.plot_path}")
    plot_learning_curves(curves, save_path=args.plot_path)

    # -----------------------------------------------------
    # 2. SMOOTHED LEARNING CURVES
    # -----------------------------------------------------
    def smooth(curve, window=5):
        return np.convolve(curve, np.ones(window)/window, mode="same")

    plt.figure(figsize=(10, 5))
    for method, accs in curves.items():
        plt.plot(smooth(accs), linewidth=2, label=f"{method} (smoothed)")
    plt.xlabel("Iteration")
    plt.ylabel("Accuracy")
    plt.title("Smoothed Learning Curves")
    plt.legend()
    plt.grid(True)
    plt.savefig("learning_curves_smoothed.png", dpi=300)
    plt.close()

    # -----------------------------------------------------
    # 3. ACCURACY IMPROVEMENT OVER RANDOM
    # -----------------------------------------------------
    if "random" in curves and "uncertainty" in curves and "dca" in curves:
        random = np.array(curves["random"])
        uncert = np.array(curves["uncertainty"])
        dca = np.array(curves["dca"])

        plt.figure(figsize=(10, 5))
        plt.plot(uncert - random, label="Uncertainty - Random", linewidth=2)
        plt.plot(dca - random, label="DCA - Random", linewidth=2)
        plt.axhline(0, color="black", linestyle="--")
        plt.xlabel("Iteration")
        plt.ylabel("Accuracy Gain")
        plt.title("Accuracy Improvement Over Random Sampling")
        plt.legend()
        plt.grid(True)
        plt.savefig("accuracy_gain.png", dpi=300)
        plt.close()

    # -----------------------------------------------------
    # 4. UNCERTAINTY TREND OF QUERIED SAMPLES
    # -----------------------------------------------------
    plt.figure(figsize=(10, 5))
    if "uncertainty" in uncert_logs:
        plt.plot(uncert_logs["uncertainty"], label="Uncertainty Sampling", linewidth=2)
    if "dca" in uncert_logs:
        plt.plot(uncert_logs["dca"], label="DCA", linewidth=2)

    plt.xlabel("Iteration")
    plt.ylabel("Entropy")
    plt.title("Average Uncertainty of Queried Samples")
    plt.legend()
    plt.grid(True)
    plt.savefig("uncertainty_trend.png", dpi=300)
    plt.close()

    # -----------------------------------------------------
    # 5. PCA VISUALIZATION OF DCA PARTITIONS
    # -----------------------------------------------------
    print("Generating DCA PCA partition visualization...")

    # Reload dataset (fresh) for PCA + partitions
    X_full, y_full = load_dataset(args.dataset_path)
    X_train, _, _, _ = train_test_split(X_full, y_full, test_size=0.2, random_state=42, stratify=y_full)

    # Build full DCA on training set
    dca_sampler = DivideConquerAL(X_train, LogisticModel(), max_depth=args.max_depth, min_size=args.min_size)
    leaf_nodes = dca_sampler.tree.get_leaf_nodes()

    # PCA projection to 2D
    pca = PCA(n_components=2)
    X2 = pca.fit_transform(X_train)

    colors = plt.cm.tab20(np.linspace(0, 1, len(leaf_nodes)))

    plt.figure(figsize=(8, 8))
    for i, leaf in enumerate(leaf_nodes):
        plt.scatter(X2[leaf.indices, 0], X2[leaf.indices, 1],
                    s=8, alpha=0.6, color=colors[i])
    plt.xlabel("PC 1")
    plt.ylabel("PC 2")
    plt.title("DCA Partition Regions (PCA Projection)")
    plt.savefig("dca_partitions.png", dpi=300)
    plt.close()

    print("\nAll visualizations saved successfully.")


if __name__ == "__main__":
    main()