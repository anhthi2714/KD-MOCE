"""
Aggregate statistics over the ENTIRE test set (not a single case study):
  (1) Frequency (%) with which KD-MOCE proposes changing each feature; directly answers
      the question: "which features are most often recommended for change?".
  (2) Average magnitude of change (normalized by range) when that feature is selected.

Runs the real KDMOCEGenerator on N rejected customers per dataset 

Usage:
    python -m src.cf.analysis.aggregate_feature_shift --dataset german_credit --n-customers 30
    python -m src.cf.analysis.aggregate_feature_shift --dataset gmsc --n-customers 30
    python -m src.cf.analysis.aggregate_feature_shift --dataset lending_club --n-customers 30
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_processing.preprocess import CreditPreprocessor
from src.data_processing.utils import load_data, split_data, get_target_col
from src.models.model_wrapper import EmbedMLPWrapper
from src.cf.mace_explainer import _load_embed_model  # loader verified to work correctly for all 3 datasets
from src.cf.kd_moce.generator import KDMOCEGenerator

FIG_DIR = PROJECT_ROOT / "outputs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def run_aggregate_analysis(
    dataset_name: str,
    n_customers: int = 30,
    pop_size: int = 60,
    n_gen: int = 40,
    k_neighbors: int = 50,
    num_cf: int = 1,
):
    target_col = get_target_col(dataset_name)
    df = load_data(dataset_name)
    X_train, X_valid, X_test, y_train, y_valid, y_test = split_data(df=df, target_col=target_col)
    df_train_raw = pd.concat([X_train, y_train], axis=1)

    preprocessor = CreditPreprocessor(dataset_name=dataset_name, model_type="embedding")
    preprocessor.fit(X_train=X_train)
    metadata = preprocessor.get_metadata()
    num_features = metadata["num_features"]
    cat_features = metadata["cat_features"]
    all_features = num_features + cat_features
    num_ranges = metadata["num_ranges_dict"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, best_cfg, decision_threshold = _load_embed_model(dataset_name, device)
    wrapper = EmbedMLPWrapper(model=model, preprocessor=preprocessor, device=device)

    print(f"[{dataset_name}] Initializing KDMOCEGenerator...")
    generator = KDMOCEGenerator(model_wrapper=wrapper, df_train_raw=df_train_raw, target_col=target_col)

    # Select N ACTUALLY rejected customers; no cherry-picking
    rejected_label = 0
    candidates = []
    for count, (idx, row) in enumerate(X_test.iterrows()):
        if int(y_test.iloc[count]) == rejected_label:
            prob = wrapper.predict_proba(row.to_frame().T)[0]
            if prob < decision_threshold:
                candidates.append(row)
        if len(candidates) == n_customers:
            break
    print(f"[{dataset_name}] Selected {len(candidates)} rejected customers for aggregate analysis.")

    changed_flags = {f: [] for f in all_features}
    norm_deltas = {f: [] for f in num_features}

    n_success = 0
    for i, x_req in enumerate(candidates):
        df_cf = generator.generate(
            x_rejected=x_req, num_cf=num_cf, pop_size=pop_size, n_gen=n_gen, k_neighbors=k_neighbors
        )
        if df_cf is None or df_cf.empty:
            print(f"  [{i+1}/{len(candidates)}] No valid CF found; skipping.")
            continue
        n_success += 1
        best_cf = df_cf.iloc[0]

        for f in num_features:
            orig_val = float(x_req[f])
            cf_val = float(best_cf[f])
            changed = not np.isclose(orig_val, cf_val, atol=1e-5)
            changed_flags[f].append(1 if changed else 0)
            if changed:
                rng = num_ranges.get(f, 1.0)
                norm_deltas[f].append(abs(cf_val - orig_val) / rng)

        for f in cat_features:
            changed = x_req[f] != best_cf[f]
            changed_flags[f].append(1 if changed else 0)

        print(f"  [{i+1}/{len(candidates)}] CF found - OK.")

    print(f"[{dataset_name}] Success: {n_success}/{len(candidates)}")

    freq_df = pd.DataFrame({
        "Feature": all_features,
        "Frequency (%)": [
            100 * np.mean(changed_flags[f]) if changed_flags[f] else 0.0 for f in all_features
        ],
    }).sort_values("Frequency (%)", ascending=False).reset_index(drop=True)

    mag_df = pd.DataFrame({
        "Feature": num_features,
        "Avg |Delta| normalized": [
            np.mean(norm_deltas[f]) if norm_deltas[f] else 0.0 for f in num_features
        ],
    }).sort_values("Avg |Delta| normalized", ascending=False).reset_index(drop=True)

    return freq_df, mag_df, n_success, len(candidates)


def plot_frequency(freq_df: pd.DataFrame, dataset_name: str, save_path: Path, n_total: int, n_success: int):
    plt.figure(figsize=(10, max(4, 0.4 * len(freq_df))))
    ax = sns.barplot(x="Frequency (%)", y="Feature", data=freq_df, color="#3498db", edgecolor="black")
    for p in ax.patches:
        width = p.get_width()
        if width < 1e-6:
            continue
        ax.text(width + 0.5, p.get_y() + p.get_height() / 2, f"{width:.1f}%", va="center")
    plt.title(
        f"Frequency of proposed change per feature - {dataset_name.upper()}\n"
        f"(entire test set, n={n_success}/{n_total} successful profiles)"
    )
    plt.xlabel("Frequency of appearance in Counterfactuals (%)")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")


def plot_magnitude(mag_df: pd.DataFrame, dataset_name: str, save_path: Path):
    plt.figure(figsize=(10, max(4, 0.4 * len(mag_df))))
    ax = sns.barplot(x="Avg |Delta| normalized", y="Feature", data=mag_df, color="#e67e22", edgecolor="black")
    for p in ax.patches:
        width = p.get_width()
        if width < 1e-6:
            continue
        ax.text(width + 0.005, p.get_y() + p.get_height() / 2, f"{width:.3f}", va="center")
    plt.title(f"Average magnitude of change (range-normalized) - {dataset_name.upper()}")
    plt.xlabel("Average |Delta| / feature value range (only counted when changed)")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["german_credit", "lending_club", "gmsc"])
    parser.add_argument("--n-customers", type=int, default=30)
    parser.add_argument("--pop-size", type=int, default=60)
    parser.add_argument("--n-gen", type=int, default=40)
    parser.add_argument("--k-neighbors", type=int, default=50)
    args = parser.parse_args()

    freq_df, mag_df, n_success, n_total = run_aggregate_analysis(
        dataset_name=args.dataset,
        n_customers=args.n_customers,
        pop_size=args.pop_size,
        n_gen=args.n_gen,
        k_neighbors=args.k_neighbors,
    )

    freq_csv = FIG_DIR / f"feature_change_frequency_{args.dataset}.csv"
    mag_csv = FIG_DIR / f"feature_change_magnitude_{args.dataset}.csv"
    freq_df.to_csv(freq_csv, index=False)
    mag_df.to_csv(mag_csv, index=False)
    print(f"Saved: {freq_csv}")
    print(f"Saved: {mag_csv}")

    plot_frequency(freq_df, args.dataset, FIG_DIR / f"feature_change_frequency_{args.dataset}.png", n_total, n_success)
    plot_magnitude(mag_df, args.dataset, FIG_DIR / f"feature_change_magnitude_{args.dataset}.png")

    print("\nTop 5 most frequently changed features:")
    print(freq_df.head(5).to_string(index=False))


if __name__ == "__main__":
    main()
