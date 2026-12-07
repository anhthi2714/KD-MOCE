"""
Prints the figures to paste into
notebook visualize_casestudy.ipynb (dict datasets_benchmarks).

Usage:
    python -m src.cf.analysis.regen_case_study --dataset gmsc
    python -m src.cf.analysis.regen_case_study --dataset lending_club
    python -m src.cf.analysis.regen_case_study --dataset german_credit
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_processing.preprocess import CreditPreprocessor
from src.data_processing.utils import load_data, split_data, get_target_col
from src.models.model_wrapper import EmbedMLPWrapper
from src.cf.mace_explainer import _load_embed_model
from src.cf.kd_moce.generator import KDMOCEGenerator


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["german_credit", "lending_club", "gmsc"])
    parser.add_argument("--pop-size", type=int, default=100)
    parser.add_argument("--n-gen", type=int, default=100)
    parser.add_argument("--k-neighbors", type=int, default=50)
    args = parser.parse_args()

    target_col = get_target_col(args.dataset)
    df = load_data(args.dataset)
    X_train, X_valid, X_test, y_train, y_valid, y_test = split_data(df=df, target_col=target_col)
    df_train_raw = pd.concat([X_train, y_train], axis=1)

    preprocessor = CreditPreprocessor(dataset_name=args.dataset, model_type="embedding")
    preprocessor.fit(X_train=X_train)
    metadata = preprocessor.get_metadata()
    num_features = metadata["num_features"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, best_cfg, decision_threshold = _load_embed_model(args.dataset, device)
    wrapper = EmbedMLPWrapper(model=model, preprocessor=preprocessor, device=device)

    print(f"[{args.dataset}] Initializing KDMOCEGenerator (latest causal_rules applied)...")
    generator = KDMOCEGenerator(model_wrapper=wrapper, df_train_raw=df_train_raw, target_col=target_col)

    # Take the FIRST rejected customer with a sane CF result (no variable changing
    # against the direction of causal_rules); avoids cases where the optimizer "takes shortcuts"
    # through unconstrained dimensions, which makes the case study hard to interpret.
    causal_rules = metadata.get("causal_rules", [])
    rule_map = {r["feature"]: r["type"] for r in causal_rules}

    def _is_sane(x_req_row, cf_row, tol=1e-4):
        for f in num_features:
            rule = rule_map.get(f)
            if rule is None:
                continue
            o, c = float(x_req_row[f]), float(cf_row[f])
            if rule == "<=" and c - o > tol:
                return False
            if rule == ">=" and o - c > tol:
                return False
        return True

    x_req, best_cf, df_cf = None, None, None
    checked = 0
    for count, (idx, row) in enumerate(X_test.iterrows()):
        if int(y_test.iloc[count]) != 0:
            continue
        prob = wrapper.predict_proba(row.to_frame().T)[0]
        if prob >= decision_threshold:
            continue
        checked += 1
        if checked > 15:  # cap the number of attempts to avoid running indefinitely on hard data
            break
        cand_df = generator.generate(
            x_rejected=row, num_cf=1, pop_size=args.pop_size, n_gen=args.n_gen, k_neighbors=args.k_neighbors
        )
        if cand_df.empty:
            continue
        cand_best = cand_df.iloc[0]
        if _is_sane(row, cand_best):
            x_req, best_cf, df_cf = row, cand_best, cand_df
            print(f"Selected customer #{checked} in the rejected list (sane, no causal_rules violation).")
            break
        else:
            print(f"  Customer #{checked}: CF violates the causal_rules direction; skipping, trying next.")

    if x_req is None:
        raise RuntimeError(
            "No customer with a sane CF found within the first 15 attempts; "
            "consider relaxing the _is_sane criterion or increasing the number of attempts."
        )
    x_orig_arr = x_req[num_features].to_numpy(dtype=float)
    x_cf_arr = best_cf[num_features].to_numpy(dtype=float)

    print("\n" + "=" * 60)
    print(f"PASTE THE FOLLOWING INTO the notebook, replacing the entry '{args.dataset}' in datasets_benchmarks:")
    print("=" * 60)
    print(f'"{args.dataset}": {{')
    print(f'    "x_original": np.array([{", ".join(f"{v:.4f}" for v in x_orig_arr)}]),')
    print(f'    "x_counterfactual": np.array([{", ".join(f"{v:.4f}" for v in x_cf_arr)}]),')
    print(f'    "acme_weights": {{ ... kept unchanged ... }}')
    print("},")
    print("=" * 60)

    print("\nPer-feature change details (to sanity-check before pasting):")
    for f, o, c in zip(num_features, x_orig_arr, x_cf_arr):
        delta = c - o
        if abs(delta) > 1e-4:
            print(f"  {f}: {o:.4f} -> {c:.4f}  (delta={delta:+.4f})")


if __name__ == "__main__":
    main()