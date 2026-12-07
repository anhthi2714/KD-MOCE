# usage: python -m src.cf.run_experiments --dataset german_credit --n-tests 10 --n-runs 5 --fw single_cf

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any
from dice_ml import Data, Dice, Model
import torch

import numpy as np
import pandas as pd
from src.models.model_wrapper import EmbedMLPWrapper
from src.cf.kd_moce.lof import PlausibilityLOF
from src.models.loader import load_embed_model, _load_best_config, _load_decision_threshold
from src.data_processing.preprocess import CreditPreprocessor
from src.cf.metric_evaluator import CFEvaluator
from src.data_processing.utils import load_data, split_data, get_target_col
from src.data_processing.domain_preprocess import GermanCreditDomainPreprocessor
from src.cf.dice_explainer import DiCEAdapter
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)

# Set up system paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

EXPERIMENT_SEEDS = [42, 456, 789, 1012, 1314]  # List of seeds for running multiple experiment runs

def random_sample(df: pd.DataFrame, target_col: str, n_test: int, seed: int = 123) -> pd.DataFrame:
    """
    Random sample n_test rows from df with a given seed.
    """
    if n_test is not None and n_test < len(df):
        df_subset = df.sample(n=n_test, random_state=seed)
    else:
        df_subset = df.copy()

    if "y_pred" in df_subset.columns:
        df_subset = df_subset.drop(columns=["y_pred"])
    return df_subset


# ==============================================================================
# 1. BENCHMARK SINGLE-CF (WACHTER BASELINE)
# ==============================================================================
def run_single_cf_benchmark(
    df_train_raw: pd.DataFrame,
    df_subset: pd.DataFrame,
    preprocessor,
    wrapper,
    decision_threshold: float,
    target_col: str,
    num_cf: int = 3,
    n_tests: int = 10
):
    print("\n" + "="*50)
    print(" STARTING BENCHMARK: SINGLE-CF ")
    print("="*50)

    try:
        from src.cf.single_cf_explainer import SingleCFGenerator
        print("[INFO] Single-CF Generator module initialized successfully...")
        generator = SingleCFGenerator(model_wrapper=wrapper, df_train_raw=df_train_raw, target_col=target_col)
    except Exception as e:
        print(f"[!] Cannot import SingleCFGenerator from single_cf_explainer: {e}")
        return []

    X_train_raw = df_train_raw.drop(columns=[target_col], errors='ignore')
    X_train_scaled = preprocessor.transform(X_train_raw)
    
    plausibility_module = PlausibilityLOF(n_neighbors=20, n_jobs=1)
    plausibility_module.fit(X_train_scaled)

    evaluator = CFEvaluator(
        preprocessor=preprocessor,
        plausibility_module=plausibility_module,
        df_train_raw=X_train_raw,
        decision_threshold=decision_threshold,
    )

    all_metrics = []
    success_count = 0

    for idx, row in df_subset.iterrows():
        x_req = row.to_frame().T
        x_req = x_req.drop(columns=[target_col], errors='ignore').drop(columns=["y_prob"], errors='ignore')
        
        if not isinstance(x_req, pd.Series):
            x_req = x_req.squeeze()

        print(f"--- Single-CF Profile #{len(all_metrics)+1} (Index {idx}) ---")
        try:
            cf_results = generator.generate(x_req, pop_size=100, n_gen=50, num_cf=num_cf)

            if cf_results is None or cf_results.empty:
                print(f"[!] Single-CF found no solution at index {idx}.")
                continue
                
            metrics = evaluator.evaluate(x_original=x_req, cf_df=cf_results)
            all_metrics.append(metrics)
            success_count += 1
            print(f"[+] Index {idx}: Label flipped successfully.")

        except Exception as e:
            print(f"[-] System error at index {idx} of Single-CF: {str(e)}")
            import traceback
            traceback.print_exc()
            continue

    print("\n" + "=" * 60)
    print(f" SINGLE-CF BENCHMARK RESULTS (BASELINE FOR {target_col.upper()}) ")
    print("=" * 60)
    print(f"Total target profiles: {n_tests}")
    print(f"Profiles with successfully flipped label (Success Rate): {success_count}/{len(all_metrics) if all_metrics else n_tests}")
    
    if all_metrics:
        avg_metrics = {}
        for key in all_metrics[0].keys():
            avg_metrics[key] = sum(m[key] for m in all_metrics) / len(all_metrics)
        for key, value in avg_metrics.items():
            print(f" * {key}: {value:.4f}")
            
    return all_metrics


# ==============================================================================
# 2. BENCHMARK DiCE
# ==============================================================================
def run_dice_benchmark(
    df_train: pd.DataFrame,
    df_test: pd.DataFrame,
    wrapper,
    preprocessor,
    target_col="target",
    decision_threshold: float = 0.5,
    num_cf=3,
    n_tests=10,
):
    metadata = preprocessor.get_metadata()
    num_features = metadata["num_features"]
    actionable_features = metadata["actionable"]

    print("[1] Initializing DiCE Data...")
    d = Data(dataframe=df_train, continuous_features=num_features, outcome_name=target_col)

    print("[2] Initializing DiCE Model (Black-box Wrapper)...")
    cat_modes = {col: df_train[col].mode()[0] for col in metadata["cat_features"] if col in df_train.columns}
    m = Model(model=DiCEAdapter(wrapper, d.feature_names, cat_modes), backend="sklearn")

    print("[3] Initializing DiCE Explainer (Random Search Algorithm)...")
    exp = Dice(d, m, method="random")

    print("[4] Initializing CF Evaluator...")
    X_train_raw = df_train.drop(columns=[target_col])
    X_train_scaled = preprocessor.transform(X_train_raw)

    plausibility_module = PlausibilityLOF(n_neighbors=20, n_jobs=1)
    plausibility_module.fit(X_train_scaled)

    evaluator = CFEvaluator(
        preprocessor=preprocessor,
        plausibility_module=plausibility_module,
        df_train_raw=X_train_raw,
        decision_threshold=decision_threshold,
    )

    print("\n[5] Generating CFs with DiCE and evaluating...")
    test_sample_results = []
    success_count = 0

    for idx, row in df_test.iterrows():
        x_req_with_target = row.to_frame().T
        x_req = x_req_with_target.drop(columns=[target_col]).drop(columns=["y_prob"])
        
        print(f"--- Profile #{len(test_sample_results)+1} ---")
        try:
            dice_exp = exp.generate_counterfactuals(                                                    
                x_req, 
                total_CFs=num_cf, 
                desired_class=1,
                features_to_vary=actionable_features
            )

            dice_raw_df = dice_exp.cf_examples_list[0].final_cfs_df
            if dice_raw_df is not None and not dice_raw_df.empty:
                success_count += 1
                cf_df_clean = dice_raw_df.drop(columns=[target_col])
                cf_df_clean["predicted_prob"] = wrapper.predict_proba(cf_df_clean)

                metrics = evaluator.evaluate(x_original=row.drop(target_col), cf_df=cf_df_clean)
                test_sample_results.append(metrics)
            else:
                print(" [!] DiCE did not find a CF.")
        except Exception as e:
            print(f" [!] Error while generating with DiCE: {e}")

    print("\n" + "=" * 60)
    print(f" DiCE BENCHMARK RESULTS (BASELINE FOR {target_col.upper()}) ")
    print("=" * 60)
    print(f"Total target profiles: {n_tests}")
    print(f"Profiles with successfully flipped label (Success Rate): {success_count}/{len(test_sample_results) if test_sample_results else n_tests}")

    if test_sample_results:
        avg_metrics = {}
        for key in test_sample_results[0].keys():
            avg_metrics[key] = sum(m[key] for m in test_sample_results) / len(test_sample_results)
        for key, value in avg_metrics.items():
            print(f" * {key}: {value:.4f}")
            
    return test_sample_results


# ==============================================================================
# 3. BENCHMARK KD-MOCE (PROPOSED MODEL)
# ==============================================================================
def run_kd_moce_benchmark(df_train_raw, df_subset, preprocessor, wrapper, decision_threshold, target_col, n_tests=100):
    print("\n" + "="*50)
    print(" STARTING BENCHMARK: KD-MOCE ")
    print("="*50)

    from src.cf.kd_moce.generator import KDMOCEGenerator
    generator = KDMOCEGenerator(
        model_wrapper=wrapper,
        df_train_raw=df_train_raw,
        target_col=target_col
    )

    evaluator = CFEvaluator(
        preprocessor=preprocessor,
        plausibility_module=generator.plausibility_module,
        df_train_raw=df_train_raw
    )

    all_metrics = []
    success_count = 0

    for idx, row in df_subset.iterrows():
        x_req = row.to_frame().T
        x_req = x_req.drop(columns=[target_col]).drop(columns=["y_prob"])
        if not isinstance(x_req, pd.Series):
            x_req = x_req.squeeze()
        try:
            cf_results = generator.generate(x_req, pop_size=100, n_gen=50, num_cf=3)

            if cf_results is None or cf_results.empty:
                print(f"[!] KD-MOCE failed at index {idx} (no CF found).")
                continue
                
            metrics = evaluator.evaluate(x_original=x_req, cf_df=cf_results)
            all_metrics.append(metrics)
            success_count += 1
            print(f"[+] Index {idx}: Label flipped successfully.")

        except Exception as e:
            print(f"[-] Unexpected error at index {idx}: {str(e)}")
            continue

    print("\n" + "=" * 60)
    print(f" KD-MOCE BENCHMARK RESULTS (PROPOSED MODEL) ")
    print("=" * 60)
    print(f"Total target profiles: {n_tests}")
    print(f"Profiles with successfully flipped label (Success Rate): {success_count}/{len(all_metrics) if all_metrics else n_tests}")

    if all_metrics:
        avg_metrics = {}
        for key in all_metrics[0].keys():
            avg_metrics[key] = sum(m[key] for m in all_metrics) / len(all_metrics)
        for key, value in avg_metrics.items():
            print(f" * {key}: {value:.4f}")
            
    return all_metrics


def aggregate_and_report(fw_name: str, all_runs_data: list):
    """Compute Mean and Std over the result arrays of multiple runs and print them to the console."""
    print("\n" + "="*60)
    print(f" AGGREGATED EXPERIMENT RESULTS (5-RUNS): {fw_name.upper()} ")
    print("="*60)
    
    if not all_runs_data or not all_runs_data[0]:
        print(" [!] No valid results.")
        return

    metrics_keys = all_runs_data[0][0].keys()
    
    run_averages = []
    for run_list in all_runs_data:
        if not run_list: continue
        avg_dict = {key: np.mean([m[key] for m in run_list if key in m]) for key in metrics_keys}
        run_averages.append(avg_dict)
        
    for key in metrics_keys:
        values = [r[key] for r in run_averages if key in r]
        if values:
            mean_val, std_val = np.mean(values), np.std(values)
            print(f" > {key:<25}: {mean_val:.4f} ± {std_val:.4f}")


def main():
    parser = argparse.ArgumentParser(description="Random sample test data for counterfactual experiments.")
    parser.add_argument("--dataset", type=str, required=True, help="Dataset name.")
    parser.add_argument("--n-tests", type=int, default=10, help="Number of test samples to draw at random.")
    parser.add_argument("--fw", type=str, choices=["single_cf", "dice", "kd_moce", "all"], required=True)
    parser.add_argument("--n-runs", type=int, default=1, help="Number of experiment runs")
    
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = args.dataset
    n_test = args.n_tests

    print(f"[INFO] Loading data for dataset {dataset}...")
    df = load_data(dataset)
    target_col = get_target_col(dataset)

    print(f"[INFO] Splitting data into train/test...")
    X_train, _, X_test, y_train, _, y_test = split_data(df, target_col)

    print(f"[INFO] Preprocessing data (Domain Preprocess)...")
    if dataset == "german_credit":
        domain_prep = GermanCreditDomainPreprocessor()
        X_train = domain_prep.transform(X_train)
        X_test  = domain_prep.transform(X_test)

    df_train_raw = pd.concat([X_train, y_train], axis=1)

    preprocessor = CreditPreprocessor(dataset)
    preprocessor.fit(X_train)
    X_test_processed = preprocessor.transform(X_test)
    y_test_processed = y_test.to_numpy().astype(int)
    metadata = preprocessor.get_metadata()

    X_train_dice = X_train.copy()
    for col in metadata["cat_features"]:
        if col in X_train_dice.columns:
            X_train_dice[col] = X_train_dice[col].fillna("MISSING").astype(str)
    df_train_dice = pd.concat([X_train_dice, y_train], axis=1)

    print(f"[INFO] Loading EmbedMLP model...")
    model = load_embed_model(dataset, device)
    threshold = _load_decision_threshold(dataset)
    wrapper = EmbedMLPWrapper(model=model, preprocessor=preprocessor, device=device)

    cat_idxs = metadata.get("cat_idxs", [])
    from src.models.trainer import predict
    from src.models.loader import create_embedding_dataloaders
    test_loader = create_embedding_dataloaders(X=X_test_processed, y=y_test_processed, cat_idxs=cat_idxs, shuffle=False)
    y_prob, y_pred = predict(model=model, test_loader=test_loader, device=device, threshold=threshold)

    df_test_clean = pd.concat([X_test, y_test], axis=1)
    df_test_clean["y_pred"] = y_pred.detach().cpu().numpy().reshape(-1)
    df_test_clean["y_prob"] = y_prob.detach().cpu().numpy().reshape(-1)

    print(f"[INFO] Filtering rejected profiles (y_pred=0)...")
    df_rejected = df_test_clean[df_test_clean["y_pred"] == 0].copy()

    results_store = {fw: [] for fw in ["single_cf", "dice", "kd_moce"]}
    target_fws = ["single_cf", "dice", "kd_moce"] if args.fw == "all" else [args.fw]
    runs = min(args.n_runs, len(EXPERIMENT_SEEDS))

    for run_idx in range(runs):
        print(f"\n[INFO] Run {run_idx+1} with seed = {EXPERIMENT_SEEDS[run_idx]}...")
        df_sampled_i = random_sample(df_rejected, target_col, n_test, EXPERIMENT_SEEDS[run_idx])
        current_seed = EXPERIMENT_SEEDS[run_idx]
        np.random.seed(current_seed)

        if "dice" in target_fws:
            print("\n[INFO] Running DiCE...")
            df_sampled_dice = df_sampled_i.copy()
            for col in metadata["cat_features"]:
                if col in df_sampled_dice.columns:
                    df_sampled_dice[col] = df_sampled_dice[col].fillna("MISSING").astype(str)

            result_sample_dice = run_dice_benchmark(
                df_train=df_train_dice, 
                df_test=df_sampled_dice, 
                preprocessor=preprocessor,
                wrapper=wrapper,
                target_col=target_col,
                num_cf=3,
                decision_threshold=threshold,
                n_tests=n_test
            )
            results_store["dice"].append(result_sample_dice)

        if "kd_moce" in target_fws:
            print("\n[INFO] Running KD-MOCE...")
            res_kd_moce = run_kd_moce_benchmark(
                df_train_raw=df_train_raw, 
                df_subset=df_sampled_i, 
                preprocessor=preprocessor,
                wrapper=wrapper,
                decision_threshold=threshold,
                target_col=target_col,
                n_tests=n_test
            )
            results_store["kd_moce"].append(res_kd_moce)

        if "single_cf" in target_fws:
            print("\n[INFO] Running Single-CF...")
            res_single_cf = run_single_cf_benchmark(
                df_train_raw=df_train_raw,
                df_subset=df_sampled_i,
                preprocessor=preprocessor,
                wrapper=wrapper,
                decision_threshold=threshold,
                target_col=target_col,
                num_cf=3,
                n_tests=n_test
            )
            results_store["single_cf"].append(res_single_cf)

    print(f"\n[DEBUG] Loop finished. Aggregating results...")
    for fw in target_fws:
        aggregate_and_report(fw, results_store[fw])

if __name__ == "__main__":
    main()