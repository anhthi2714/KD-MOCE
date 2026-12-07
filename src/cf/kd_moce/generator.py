# usage: python -m src.cf.kd_moce.generator

from typing import Any
import pandas as pd
import numpy as np
from src.models.model_wrapper import EmbedMLPWrapper
from src.cf.kd_moce.acme_weight import AcMEEngine
from src.cf.kd_moce.kdtree_population import KDTreeInitializer, KDTreeMixedSampling
from src.cf.kd_moce.lof import PlausibilityLOF
from src.cf.kd_moce.problem import KDMOCEProblem
from pymoo.algorithms.moo.nsga2 import NSGA2
# from pymoo.operators.crossover.sbx import SBX
# from pymoo.operators.mutation.pm import PM
from pymoo.core.mixed import MixedVariableMating, MixedVariableDuplicateElimination
from pymoo.optimize import minimize

class KDMOCEGenerator:
    """
    Main orchestrator of the KD-MOCE framework.
    Connects the BlackBox model, AcME, KDTree, PlausibilityLOF and NSGA-II.
    """
    def __init__(self, model_wrapper: Any, df_train_raw: pd.DataFrame, target_col: str = 'Class'):
        self.wrapper = model_wrapper
        self.df_train_raw = df_train_raw.copy()
        self.target_col = target_col
        
        # Take the preprocessor from the wrapper to ensure consistency
        self.preprocessor = self.wrapper.preprocessor 
        self.metadata = self.preprocessor.get_metadata()
        
        print("[Generator] Initializing the offline setup...")
        
        # =================================================================
        # 1. Initialize the KDTree (search for prototypes - approved records)
        # =================================================================
        print(" -> Building the KDTree from the inlier set (approved loans)...")
        self.kdtree = KDTreeInitializer(
            df_train=self.df_train_raw, 
            preprocessor=self.preprocessor, 
            target_col=self.target_col, 
            good_label=1
        )
        
        # Raw training data (without the target column) for AcME and the Problem
        self.X_train_raw = self.df_train_raw.drop(columns=[self.target_col])
        
        # =================================================================
        # 2. Train Plausibility (LOF)
        # =================================================================
        print(" -> Training the Local Outlier Factor (LOF) model...")
        # Scale the training data before feeding it to LOF
        X_train_scaled = self.preprocessor.transform(self.X_train_raw)
        self.plausibility_module = PlausibilityLOF(n_neighbors=20, n_jobs=1)

        print(f"DEBUG: X_train_scaled shape: {X_train_scaled.shape}")
        if np.isnan(X_train_scaled).any() or np.isinf(X_train_scaled).any():
            print("WARNING: Data contains NaN or Inf, cleaning up...")
            X_train_scaled = np.nan_to_num(X_train_scaled)
            
        self.plausibility_module.fit(X_train_scaled)
        
        # =================================================================
        # 3. Compute the Feature Weights (AcME)
        # =================================================================
        print(" -> Running the AcME Engine to extract Feature Weights...")
        self.acme = AcMEEngine.from_dataframe_baseline(
            predict_proba=self.wrapper.predict_proba,
            df=self.X_train_raw,
            num_features=self.metadata["num_features"],
            cat_features=self.metadata["cat_features"],
            target_class=1
        )
        explanation = self.acme.explain(self.X_train_raw)
        self.feature_weights = explanation["weights"] # Key fixed
        
        print("[Generator] Initialization succeeded. Ready to generate counterfactuals!")

    def generate(
        self, 
        x_rejected: pd.Series, 
        num_cf: int = 5,
        pop_size: int = 100, 
        n_gen: int = 100, 
        k_neighbors: int = 50
    ) -> pd.DataFrame:
        """
        Generate Counterfactual samples for a rejected customer.
        """
        # =========================================================
        # PHASE 1: Initialize the seed population with the KDTree
        # =========================================================
        # Convert x_rejected into a single-row DataFrame
        x_req_df = x_rejected.to_frame().T
        
        # Get the nearest approved records (prototypes)
        kdtree_pop_df = self.kdtree.get_initial_population(x_req_df, k=k_neighbors)
        
        # If kdtree_pop_df is a DataFrame, take a list of dicts.
        # If it is already a list of dicts, use it directly (depends on the KDTreeMixedSampling implementation)
        pop_records = kdtree_pop_df.to_dict('records') if isinstance(kdtree_pop_df, pd.DataFrame) else kdtree_pop_df
        custom_sampling = KDTreeMixedSampling(pop_records)

        # =========================================================
        # PHASE 2: Set up the Multi-objective Problem (KDMOCEProblem)
        # =========================================================
        problem = KDMOCEProblem(
            model_wrapper=self.wrapper,
            original_instance=x_rejected,
            feature_weights=self.feature_weights,
            metadata=self.metadata,
            df_train=self.X_train_raw,               # Pass the raw df to compute ranges
            plausibility_module=self.plausibility_module, # Pass the new LOF class directly
            target_prob=0.51
        )

        # =========================================================
        # PHASE 3: Configure the NSGA-II Algorithm
        # =========================================================
        algorithm = NSGA2(
            pop_size=pop_size,
            sampling=custom_sampling,
            mating=MixedVariableMating(eliminate_duplicates=MixedVariableDuplicateElimination()),
            eliminate_duplicates=MixedVariableDuplicateElimination()
        )

        # =========================================================
        # PHASE 4: Evolution (Optimization Loop)
        # =========================================================
        res = minimize(
            problem,
            algorithm,
            termination=('n_gen', n_gen),
            seed=42,
            verbose=False
        )

        # =========================================================
        # PHASE 5: Extract and Filter the Results (Pareto Front)
        # =========================================================
        if res.X is None:
            return pd.DataFrame()

        # res.X of MixedVariable is usually an np.array of dictionaries
        solutions = [sol for sol in res.X] if isinstance(res.X, np.ndarray) else [res.X]
        df_cf = pd.DataFrame(solutions)
        
        # Check validity with Batch Prediction (faster)
        preds = self.wrapper.predict_proba(df_cf)
        
        # Handle the case where preds is a 1D or 2D array
        if preds.ndim == 1:
            df_cf['predicted_prob'] = preds
        else:
            df_cf['predicted_prob'] = preds[:, 1] # Take the probability of class 1
            
        # Keep the records that exceed the threshold
        df_valid_cf = df_cf[df_cf['predicted_prob'] >= 0.50].reset_index(drop=True)
        
        x_orig_dict = x_rejected.to_dict()
        num_features = self.metadata["num_features"] # Get the list of continuous features
        all_features = num_features + self.metadata["cat_features"]

 
        # IMPROVEMENT: POST-HOC SPARSITY HANDLING (ENFORCING SPARSITY)
        # Iterate over each counterfactual found
        for index, row in df_valid_cf.iterrows():
            for col in num_features:
                # Compute the absolute deviation
                diff = abs(row[col] - x_orig_dict[col])
                
                # Define the threshold
                # Typically 1e-4
                threshold = 1e-4 
                
                # If the change is too small, reset it to the original value to increase Sparsity
                if diff < threshold:
                    df_valid_cf.at[index, col] = x_orig_dict[col]

        def count_changes(row):
            changes = 0
            for col in all_features:
                # Use np.isclose for floats to avoid floating-point errors
                if isinstance(row[col], (int, float)) and isinstance(x_orig_dict[col], (int, float)):
                    if not np.isclose(row[col], x_orig_dict[col], atol=1e-5):
                        changes += 1
                elif row[col] != x_orig_dict[col]:
                    changes += 1
            return changes

        # Add a column counting the number of changes
        df_valid_cf['n_changes'] = df_valid_cf.apply(count_changes, axis=1)
        
        # 3. Sort: prefer the FEWEST changes (Sparsity),
        # and if the number of changes is equal, prefer the sample with the higher probability.
        df_valid_cf = df_valid_cf.sort_values(
            by=['n_changes', 'predicted_prob'], 
            ascending=[True, False]
        )
        
        # 4. Keep the top num_cf rows as requested and drop the helper column
        df_final = df_valid_cf.head(num_cf).drop(columns=['n_changes']).reset_index(drop=True)
        
        return df_final


# ==========================================
# TEST SCRIPT: KDMOCEGenerator on German Credit
# ==========================================
if __name__ == "__main__":
    from sklearn.ensemble import RandomForestClassifier
    from src.data_processing.preprocess import CreditPreprocessor
    from src.data_processing.utils import load_data, split_data
    from src.cf.kd_moce.lof import PlausibilityLOF
    
    print("=" * 70)
    print("[KDMOCEGenerator TEST] German Credit Dataset")
    print("=" * 70)
    
    # ============ STEP 1: Load & Preprocess ============
    print("\n[STEP 1] Loading German Credit data...")
    df = load_data('german_credit')
    print(f"✅ Loaded {len(df)} records, {len(df.columns)} features")
    
    print("\n[STEP 2] Splitting data (60/20/20 train/valid/test)...")
    X_tr, _, X_te, y_tr, _, y_te = split_data(df, 'Class', random_state=42)
    df_train = pd.concat([X_tr, y_tr], axis=1)
    df_test = pd.concat([X_te, y_te], axis=1)
    print(f"✅ Train: {len(df_train)}, Test: {len(df_test)}")
    
    print("\n[STEP 3] Preprocessing with CreditPreprocessor...")
    preprocessor = CreditPreprocessor(dataset_name='german_credit', model_type='embedding')
    preprocessor.fit(df_train.drop('Class', axis=1))
    metadata = preprocessor.get_metadata()
    print(f"✅ Num features: {len(metadata['num_features'])}")
    print(f"✅ Cat features: {len(metadata['cat_features'])}")
    
    # ============ STEP 4: Train Model ============
    print("\n[STEP 4] Training RandomForest model...")
    X_train = preprocessor.transform(df_train.drop('Class', axis=1))
    y_train = df_train['Class'].values.astype(int)
    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    print(f"✅ Model trained. Train accuracy: {model.score(X_train, y_train):.4f}")
    
    # ============ STEP 5: Create Model Wrapper ============
    print("\n[STEP 5] Creating ModelWrapper...")
    
    class ModelWrapper:
        def __init__(self, model, preprocessor):
            self.model = model
            self.preprocessor = preprocessor
        
        def predict_proba(self, x_df):
            x_transformed = self.preprocessor.transform(x_df)
            probs = self.model.predict_proba(x_transformed)
            return probs
    
    model_wrapper = ModelWrapper(model, preprocessor)
    print("✅ ModelWrapper ready")
    
    # ============ STEP 6: Initialize KDMOCEGenerator ============
    print("\n[STEP 6] Initializing KDMOCEGenerator...")
    generator = KDMOCEGenerator(
        model_wrapper=model_wrapper,
        df_train_raw=df_train,
        target_col='Class'
    )
    print("✅ KDMOCEGenerator initialized")
    
    # ============ STEP 7: Select 1 Test Samples ============
    print("\n[STEP 7] Selecting 1 test sample (class 0 predicted)...")
    X_test_raw = df_test.drop('Class', axis=1).copy()
    y_test = df_test['Class'].values
    test_probs = model_wrapper.predict_proba(X_test_raw)
    prob_class1_all = test_probs[:, 1] if test_probs.ndim == 2 else test_probs
    idx_candidates = np.where(prob_class1_all < 0.51)[0]
    
    test_indices = np.random.choice(idx_candidates, size=1, replace=False) if len(idx_candidates) >= 1 else idx_candidates
    
    print(f"✅ Selected indices: {test_indices}")
    
    # ============ STEP 8: Generate CFs ============
    print("\n" + "=" * 70)
    print("GENERATING COUNTERFACTUALS FOR 1 TEST SAMPLES")
    print("=" * 70)
    
    all_cf_results = []
    
    for sample_idx, idx in enumerate(test_indices, 1):
        print(f"\n{'─' * 70}")
        print(f"[SAMPLE {sample_idx}/1] Index: {idx}")
        print(f"{'─' * 70}")
        
        x_rejected = X_test_raw.iloc[idx]
        actual_class = int(y_test[idx])
        pred_prob = float(prob_class1_all[idx])
        pred_class = 1 if pred_prob >= 0.51 else 0
        
        print(f"Original state:")
        print(f"  Actual class:        {actual_class}")
        print(f"  Predicted prob:      {pred_prob:.4f}")
        print(f"  Predicted class:     {pred_class}")
        
        # Check whether the sample is really class 0
        if pred_class != 0:
            print(f"⚠️  SKIP: Original sample is NOT class 0 (pred={pred_prob:.4f} >= 0.51)")
            all_cf_results.append({
                'sample_idx': idx,
                'actual_class': actual_class,
                'original_prob': pred_prob,
                'original_class': pred_class,
                'n_generated': 0,
                'n_flipped': 0,
                'flip_rate': 0.0,
                'cf_mean_prob': None,
                'status': 'SKIPPED'
            })
            continue
        
        print(f"\nGenerating CFs (pop_size=40, n_gen=30)...")
        try:
            df_cf = generator.generate(
                x_rejected=x_rejected,
                pop_size=40,
                n_gen=30,
                k_neighbors=50,
                num_cf=3
            )
            
            n_generated = len(df_cf)
            print(f"✅ Generated {n_generated} valid CFs (prob_class1 ≥ 0.50)")
            
            if n_generated > 0:
                # Check how many CFs actually flip the label from 0 -> 1
                probs_cf = df_cf['predicted_prob'].values
                n_flipped = np.sum(probs_cf >= 0.51)
                flip_rate = n_flipped / n_generated
                
                print(f"\nFlip Analysis (CRITICAL):")
                print(f"  ❌ Original:      class 0 (prob={pred_prob:.4f})")
                print(f"  ✅ Target:       class 1 (prob ≥ 0.51)")
                print(f"  📊 CFs flipped:  {n_flipped}/{n_generated} ({flip_rate:.1%})")
                
                if n_flipped == 0:
                    print(f"  ⚠️  CRITICAL: NO CFs flipped the label!")
                
                print(f"\nCF Statistics (prob_class1):")
                print(f"  Min:    {probs_cf.min():.4f}")
                print(f"  Max:    {probs_cf.max():.4f}")
                print(f"  Mean:   {probs_cf.mean():.4f}")
                print(f"  Median: {np.median(probs_cf):.4f}")
                
                # Top 3 best CFs (highest prob)
                if n_flipped > 0:
                    feature_cols = metadata["num_features"] + metadata["cat_features"]

                    # Compute LOF for all CFs (standard LOF = -score_samples)
                    X_cf_scaled = generator.preprocessor.transform(df_cf[feature_cols])
                    cf_scores = generator.plausibility_module.score_samples(X_cf_scaled)
                    cf_lof_values = -cf_scores

                    top_indices = np.argsort(probs_cf)[-3:][::-1]
                    print(f"\nTop 3 CFs (by prob_class1):")

                    for rank, cf_idx in enumerate(top_indices, 1):
                        prob_val = float(probs_cf[cf_idx])
                        pred_label = 1 if prob_val >= 0.51 else 0
                        lof_val = float(cf_lof_values[cf_idx])
                        status = "✅" if pred_label == 1 else "❌"

                        print(f"  [{rank}] prob={prob_val:.4f} | pred_label={pred_label} {status} | LOF={lof_val:.4f}")

                        cf_row = df_cf.iloc[cf_idx]
                        changes = {}

                        for col in feature_cols:
                            orig_val = x_rejected[col]   # x_rejected is a Series
                            cf_val = cf_row[col]

                            if isinstance(orig_val, (int, float, np.integer, np.floating)) and \
                               isinstance(cf_val, (int, float, np.integer, np.floating)):
                                if not np.isclose(orig_val, cf_val, atol=1e-5):
                                    changes[col] = (orig_val, cf_val)
                            else:
                                if orig_val != cf_val:
                                    changes[col] = (orig_val, cf_val)

                        if changes:
                            print("       Changed columns:")
                            for k, (v0, v1) in changes.items():
                                print(f"         - {k}: {v0} -> {v1}")
                        else:
                            print("       Changed columns: (none)")

                
                status = 'SUCCESS' if n_flipped > 0 else 'FAIL'
                all_cf_results.append({
                    'sample_idx': idx,
                    'actual_class': actual_class,
                    'original_prob': pred_prob,
                    'original_class': pred_class,
                    'n_generated': n_generated,
                    'n_flipped': n_flipped,
                    'flip_rate': flip_rate,
                    'cf_mean_prob': probs_cf.mean(),
                    'status': status
                })
            else:
                print("❌ FAIL: No valid CFs generated (prob_class1 < 0.50)")
                all_cf_results.append({
                    'sample_idx': idx,
                    'actual_class': actual_class,
                    'original_prob': pred_prob,
                    'original_class': pred_class,
                    'n_generated': 0,
                    'n_flipped': 0,
                    'flip_rate': 0.0,
                    'cf_mean_prob': None,
                    'status': 'FAIL'
                })
        
        except Exception as e:
            print(f"❌ Error generating CFs: {str(e)}")
            all_cf_results.append({
                'sample_idx': idx,
                'actual_class': actual_class,
                'original_prob': pred_prob,
                'original_class': pred_class,
                'n_generated': -1,
                'n_flipped': -1,
                'flip_rate': -1.0,
                'cf_mean_prob': None,
                'status': 'ERROR'
            })
    
    # ============ SUMMARY ============
    print("\n" + "=" * 70)
    print("FINAL SUMMARY")
    print("=" * 70)
    
    summary_df = pd.DataFrame(all_cf_results)
    print("\n" + summary_df.to_string(index=False))
    
    successful = (summary_df['status'] == 'SUCCESS').sum()
    total_flipped = summary_df['n_flipped'].sum()
    total_generated = summary_df[summary_df['n_generated'] > 0]['n_generated'].sum()
    
    print(f"\n{'─' * 70}")
    print(f"Samples with successful label flip: {successful}/{len(summary_df)}")
    print(f"Total CFs generated: {total_generated}")
    print(f"Total CFs with label flip: {total_flipped}")
    if total_generated > 0:
        overall_flip_rate = total_flipped / total_generated
        print(f"Overall flip rate: {overall_flip_rate:.1%}")
    print(f"{'─' * 70}")
    
    if successful == len(summary_df):
        print("\n✅ [SUCCESS] All 3 samples achieved label flip!")
    elif successful > 0:
        print(f"\n⚠️  [PARTIAL] Only {successful}/3 samples achieved label flip")
    else:
        print("\n❌ [FAILURE] No samples achieved label flip")
    
    print("=" * 70)