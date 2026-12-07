# usage: 
#   python -m src.cf.kd_moce_explainer --dataset german_credit --n-tests 10
#   python -m src.cf.kd_moce_explainer --dataset lending_club --n-tests 10
#   python -m src.cf.kd_moce_explainer --dataset gmsc --n-tests 10

import argparse
from pathlib import Path
import sys
import torch
from typing import Any
import json
import pandas as pd
import numpy as np

# Ensure PROJECT_ROOT is in sys.path to avoid ModuleNotFoundError
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.embed_mlp import EmbedMLP
from src.models.model_wrapper import EmbedMLPWrapper
from src.data_processing.preprocess import CreditPreprocessor
from src.cf.metric_evaluator import CFEvaluator
from src.cf.kd_moce.generator import KDMOCEGenerator
from src.data_processing.utils import load_data, split_data, get_target_col

OUTPUTS_DIR = PROJECT_ROOT / "outputs"

def _load_embed_model(dataset: str, device: torch.device) -> tuple[EmbedMLP, dict[str, Any], float]:
    cfg_path = OUTPUTS_DIR / dataset / "models" / "best_configs.json"
    model_path = OUTPUTS_DIR / dataset / "models" / "embed_mlp_best.pkl"
    eval_path = OUTPUTS_DIR / dataset / "models" / "eval_results.json"

    if not cfg_path.exists():
        raise FileNotFoundError(f"Best config not found at: {cfg_path}")
    if not model_path.exists():
        raise FileNotFoundError(f"embed_mlp model not found at: {model_path}")

    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg_json = json.load(f)

    best_cfg = cfg_json.get("embed_mlp", {})
    if not best_cfg:
        raise ValueError(f"best_configs.json has no configuration for embed_mlp of dataset {dataset}.")

    decision_threshold = 0.5
    if eval_path.exists():
        with open(eval_path, "r", encoding="utf-8") as f:
            eval_json = json.load(f)
        decision_threshold = float(eval_json.get("embed_mlp", {}).get("best_threshold", 0.5) or 0.5)

    model = EmbedMLP(
        input_num_dim=int(best_cfg["input_num_dim"]),
        cat_dims=list(best_cfg["cat_dims"]),
        emb_dims=best_cfg.get("emb_dims", None),
        hidden_dims=(int(best_cfg["hidden_h1"]), int(best_cfg["hidden_h2"])),
        dropout=float(best_cfg.get("dropout", 0.3)),
    )

    try:
        state = torch.load(model_path, map_location=device, weights_only=True)
    except TypeError:
        state = torch.load(model_path, map_location=device)
        
    if isinstance(state, dict):
        model.load_state_dict(state)
    else:
        raise ValueError("embed_mlp_best.pkl is not a state_dict as expected.")

    model.to(device)
    model.eval()
    return model, best_cfg, decision_threshold

def main():
    parser = argparse.ArgumentParser(description="Batch Evaluation for KD-MOCE Explainer.")
    parser.add_argument(
        "--dataset", 
        type=str, 
        default="german_credit", 
        choices=["german_credit", "lending_club", "gmsc"], 
        help="Dataset name to evaluate."
    )
    parser.add_argument(
        "--n-tests", 
        type=int, 
        default=10, 
        help="Number of rejected profiles to test."
    )
    args = parser.parse_args()

    dataset_name = args.dataset
    target_col = get_target_col(dataset_name)

    print("=" * 70)
    print(f"Testing KD-MOCE Counterfactual Generation on: {dataset_name.upper()}")
    print("=" * 70)

    print(f"\n[STEP 1] Loading {dataset_name} data...")
    df = load_data(dataset_name)
    print(f"Loaded {len(df)} records, {len(df.columns)} features")

    print("\n[STEP 2] Splitting data...")
    X_train, X_valid, X_test, y_train, y_valid, y_test = split_data(
        df=df, 
        target_col=target_col
    )
    
    # Recombine for the KDTree that initializes the counterfactual population
    df_train_raw = pd.concat([X_train, y_train], axis=1)
    print(f"Train features: {X_train.shape}, Test features: {X_test.shape}")

    print("\n[STEP 3] Preprocessing with CreditPreprocessor...")
    preprocessor = CreditPreprocessor(dataset_name=dataset_name, model_type='embedding')
    preprocessor.fit(X_train=X_train)
    metadata = preprocessor.get_metadata()
    print(f"Num features: {len(metadata['num_features'])}")
    print(f"Cat features: {len(metadata['cat_features'])}")

    print("\n[STEP 4] Load trained EmbedMLP model...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, best_cfg, decision_threshold = _load_embed_model(dataset_name, device)
    wrapper = EmbedMLPWrapper(model=model, preprocessor=preprocessor, device=device)
    print(f"Loaded EmbedMLP with config: {best_cfg}")
    print(f"Decision threshold: {decision_threshold:.6f}")

    print("\n[STEP 5] Initialize KD-MOCE Generator...")
    generator = KDMOCEGenerator(
        model_wrapper=wrapper,
        df_train_raw=df_train_raw,
        target_col=target_col
    )
    print("KD-MOCE Generator initialized.")

    print("\n[STEP 6] & [STEP 7] BATCH EVALUATION...")
    evaluator = CFEvaluator(
        preprocessor=preprocessor,
        plausibility_module=generator.plausibility_module,
        df_train_raw=df_train_raw
    )

    # All datasets are aligned: 0 means Rejected
    # Probability prob < 0.5 means the model predicts Rejected
    rejected_label = 0

    valid_rejected_instances = []
    # Use .iloc[count] for exact row-wise access after reset_index
    for count, (idx, row) in enumerate(X_test.iterrows()):
        actual_label = y_test.iloc[count]
        if int(actual_label) == rejected_label: 
            prob = wrapper.predict_proba(row.to_frame().T)[0]
            if prob < decision_threshold:
                valid_rejected_instances.append((row, prob))
        
        if len(valid_rejected_instances) == args.n_tests:
            break

    print(f"Found {len(valid_rejected_instances)} customers actually REJECTED to test.")

    all_metrics = []
    success_count = 0

    for i, (x_req, original_prob) in enumerate(valid_rejected_instances):
        print(f"\n--- Processing Profile #{i+1}/{len(valid_rejected_instances)} (Original prob: {original_prob:.4f}) ---")
        
        # Generate counterfactual scenarios (num_cf=3)
        cf_results = generator.generate(x_req, pop_size=100, n_gen=50, num_cf=3)
        
        if cf_results is None or cf_results.empty:
            print(" [!] Failed: No valid CF found.")
            continue
            
        print(f" [*] Success: Found {len(cf_results)} CFs.")
        
        # Get the actual data cluster of profile #1 for plotting
        if i == 0:
            print("\n" + "="*60)
            print(">>> Actual data for plotting - Case study #1 <<<")
            print("="*60)
            
            # Get the array of continuous values of the original profile
            orig_vals = x_req[metadata['num_features']].values
            print("x_original = np.array([", ", ".join([f"{v:.4f}" for v in orig_vals]), "])")
            
            # Get the array of continuous values of the best counterfactual (first row)
            best_cf_vals = cf_results.iloc[0][metadata['num_features']].values
            print("x_counterfactual = np.array([", ", ".join([f"{v:.4f}" for v in best_cf_vals]), "])")
            print("="*60 + "\n")

        success_count += 1
        
        # Evaluate counterfactual quality metrics
        metrics = evaluator.evaluate(x_original=x_req, cf_df=cf_results)
        all_metrics.append(metrics)

    print("\n" + "="*50)
    print(f" Overall benchmark results ({dataset_name.upper()}) ")
    print("="*50)
    print(f"Total profiles tested: {len(valid_rejected_instances)}")
    print(f"Profiles with successfully flipped label (Success Rate): {success_count}/{len(valid_rejected_instances)} ({(success_count/len(valid_rejected_instances))*100:.2f}%)")

    if all_metrics:
        avg_metrics = {}
        for key in all_metrics[0].keys():
            avg_metrics[key] = sum(m[key] for m in all_metrics) / len(all_metrics)
            
        for key, value in avg_metrics.items():
            if key == "Total CFs Found":
                print(f" * {key} (Average per person): {value:.1f}")
            else:
                print(f" * {key}: {value:.4f}")
    else:
        print("No results to evaluate.")

if __name__ == "__main__":
    main()