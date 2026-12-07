# usage: python -m src.cf.kd_moce.problem

from typing import Dict, Any
import pandas as pd
from pymoo.core.problem import ElementwiseProblem
from pymoo.core.variable import Real, Choice
import numpy as np
from src.cf.kd_moce.objectives import validity, proximity, rim, plausibility

def create_pymoo_space(df_train: pd.DataFrame, metadata: dict, x_original: pd.Series) -> dict:
    space = {}
    num_features = metadata.get("num_features", [])
    cat_features = metadata.get("cat_features", [])
    
    # 1. Extract the rules from the config (passed via the metadata variable)
    causal_rules = metadata.get("causal_rules", [])
    
    # 2. Group the features by direction of change (type)
    increasing_features = [rule["feature"] for rule in causal_rules if rule["type"] == ">="]
    decreasing_features = [rule["feature"] for rule in causal_rules if rule["type"] == "<="]
    
    # 3. Merge the immutable features (from the "immutable" key and from "causal_rules" with type "==")
    immutable_list = metadata.get("immutable", [])
    immutable_from_rules = [rule["feature"] for rule in causal_rules if rule["type"] == "=="]
    # Use set() to remove duplicates
    immutable_features = set(immutable_list + immutable_from_rules)

    # 4. Build the continuous (numerical) variable space
    for col in num_features:
        val = float(x_original[col])
        min_train, max_train = float(df_train[col].min()), float(df_train[col].max())
        
        if col in immutable_features:
            # Operator == (immutable): lower and upper bounds both equal the original value
            space[col] = Real(bounds=(val, val))
            
        elif col in increasing_features:
            # Operator >= (increase only): start from the original value, up to the max of the training set
            space[col] = Real(bounds=(val, max_train))
            
        elif col in decreasing_features:
            # Operator <= (decrease only): from the min of the training set up to the original value
            space[col] = Real(bounds=(min_train, val))
            
        else:
            # Free: range from the min to the max of the training set
            space[col] = Real(bounds=(min_train, max_train))
            
    # 5. Build the categorical variable space
    for col in cat_features:
        if col in immutable_features:
            # Immutable: the only option is the current value
            space[col] = Choice(options=[x_original[col]])
        else:
            # Free: may change to any value that appears in the training set
            unique_vals = df_train[col].dropna().unique().tolist()
            space[col] = Choice(options=unique_vals)
            
    return space

class KDMOCEProblem(ElementwiseProblem):
    """
    Pymoo multi-objective optimization problem for Counterfactual Explanation.
    """
    def __init__(
        self,
        model_wrapper: Any,
        original_instance: pd.Series,
        feature_weights: pd.Series,
        metadata: Dict[str, Any],
        df_train: pd.DataFrame,          
        plausibility_module: Any,        # Receives the PlausibilityLOF instance directly
        target_prob: float = 0.51,
        **kwargs
    ):
        self.model_wrapper = model_wrapper
        self.original_series = original_instance
        self.original_dict = original_instance.to_dict()
        
        # Metadata
        self.num_features = metadata["num_features"]
        self.cat_features = metadata["cat_features"]
        self.all_features = self.num_features + self.cat_features
        self.cat_mask = np.array([col in self.cat_features for col in self.all_features])
        self.target_prob = target_prob
        
        num_ranges_dict = metadata.get("num_ranges_dict", {})
        self.num_ranges = np.array([num_ranges_dict.get(col, 1.0) for col in self.num_features])
        
        # Order the AcME weights to match all_features
        self.w_arr = np.array([feature_weights.get(col, 1.0) for col in self.all_features])
        
        # LOF components
        self.plausibility_module = plausibility_module
        self.lof_stats = plausibility_module.get_train_stats()

        # Initialize G (ieq_constr) based on causal_rules
        self.causal_rules = metadata.get("causal_rules", [])
        
        # Initialize the search space
        self.space = create_pymoo_space(df_train, metadata, original_instance)
        
        # In pymoo mixed variables, the vars argument must be provided
        super().__init__(
            vars=self.space,
            n_obj=4, 
            n_ieq_constr=len(self.causal_rules), 
            **kwargs
        )

    def _dict_to_array(self, x_dict: Dict[str, Any]) -> np.ndarray:
        """Convert an individual's dict into an array ordered by all_features"""
        return np.array([x_dict[col] for col in self.all_features])

    def _evaluate(self, x: Dict[str, Any], out: Dict[str, Any], *args, **kwargs):
        # 1. Convert the data format
        x_arr = self._dict_to_array(x)
        orig_arr = self._dict_to_array(self.original_dict)
        
        # Create a single-row DataFrame for the prediction models
        x_df = pd.DataFrame([x])

        # --- VALIDITY ---
        # model_wrapper takes the raw DataFrame, preprocesses it, and predicts automatically
        pred_probs = self.model_wrapper.predict_proba(x_df)
        
        # Handle the case where predict_proba returns a 1D or 2D array
        if pred_probs.ndim == 1:
            prob = pred_probs[0] if pred_probs.shape[0] == 1 else pred_probs[1]
        else:
            prob = pred_probs[0, 1] # Assume the target is class 1
            
        f1_validity = validity(prob, self.target_prob)

        # --- PROXIMITY ---
        f2_proximity = proximity(
            orig_arr, x_arr, self.w_arr, self.num_ranges, cat_mask=self.cat_mask
        )

        # --- RIM ---
        f3_rim = rim(
            orig_arr, x_arr, self.w_arr, self.num_ranges, cat_mask=self.cat_mask
        )

        # --- PLAUSIBILITY ---
        # Assume model_wrapper has a preprocessor that can be shared
        x_scaled = self.model_wrapper.preprocessor.transform(x_df)
        current_lof_score = self.plausibility_module.score_samples(x_scaled)[0]
        
        f4_plausibility = plausibility(
            current_lof_score, 
            self.lof_stats['min'], 
            self.lof_stats['max']
        )

        # --- G: CAUSAL CONSTRAINTS ---
        # Constraint G <= 0
        G = []
        for rule in self.causal_rules:
            col = rule['feature']
            if rule['type'] == '>=':    # New age >= old age -> old age - new age <= 0
                G.append(self.original_dict[col] - x[col])
            elif rule['type'] == '<=':  # New <= old -> new - old <= 0
                G.append(x[col] - self.original_dict[col])
            elif rule['type'] == '==':  # New == old
                G.append(1.0 if x[col] != self.original_dict[col] else -1.0)

        # --- OUTPUT ---
        out["F"] = [f1_validity, f2_proximity, f3_rim, f4_plausibility]
        if G: 
            out["G"] = G


# # Model wrapper connecting CreditPreprocessor and the model
# class ModelWrapper:
#     """Wrapper for a trained model together with its CreditPreprocessor"""
#     def __init__(self, model: Any, preprocessor: Any) -> None:
#         self.model = model
#         self.preprocessor = preprocessor
    
#     def predict_proba(self, x_df: pd.DataFrame) -> Any:
#         """Preprocess + predict probabilities"""
#         x_transformed = self.preprocessor.transform(x_df)
#         probs = self.model.predict_proba(x_transformed)
#         return probs


# # ==========================================
# # PIPELINE: GERMAN CREDIT DATASET
# # ==========================================
# if __name__ == "__main__":
#     from sklearn.ensemble import RandomForestClassifier
#     from src.data_processing.preprocess import CreditPreprocessor
#     from src.data_processing.utils import load_data, split_data
#     from src.cf.kd_moce.lof import PlausibilityLOF
#     from src.cf.kd_moce.acme_weight import AcMEEngine
    
#     print("=" * 70)
#     print("[1/6] Loading German Credit data...")
#     print("=" * 70)
#     df = load_data('german')
#     print(f"✅ Loaded {len(df)} records, {len(df.columns)} features")
    
#     print("\n" + "=" * 70)
#     print("[2/6] Splitting data (80/20 train/test)...")
#     print("=" * 70)
#     split_result = split_data(df, 'german', 'Class', random_state=42)
#     df_train, df_test = split_result[0], split_result[1]
#     print(f"✅ Train: {len(df_train)}, Test: {len(df_test)}")
    
#     print("\n" + "=" * 70)
#     print("[3/6] Preprocessing with CreditPreprocessor...")
#     print("=" * 70)
#     preprocessor = CreditPreprocessor(dataset_name='german', model_type='embedding')
#     preprocessor.fit(df_train.drop('Class', axis=1))
    
#     # Get the metadata to identify the features
#     metadata = preprocessor.get_metadata()
#     print(f"✅ Num features: {len(metadata['num_features'])}")
#     print(f"✅ Cat features: {len(metadata['cat_features'])}")
    
#     # Transform the train data
#     X_train = preprocessor.transform(df_train.drop('Class', axis=1))
#     y_train = df_train['Class'].values.astype(int)
    
#     print("\n" + "=" * 70)
#     print("[4/6] Training RandomForest model...")
#     print("=" * 70)
#     model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
#     model.fit(X_train, y_train)
#     print(f"✅ Model trained. Train accuracy: {model.score(X_train, y_train):.4f}")
    
#     # Create the model wrapper
#     model_wrapper = ModelWrapper(model, preprocessor)
    
#     print("\n" + "=" * 70)
#     print("[5/6] Computing AcME feature weights...")
#     print("=" * 70)
#     X_train_raw = df_train.drop('Class', axis=1)
#     num_features = [c for c in metadata['num_features'] if c in X_train_raw.columns]
#     cat_features = [c for c in metadata['cat_features'] if c in X_train_raw.columns]
    
#     acme = AcMEEngine.from_dataframe_baseline(
#         predict_proba=model_wrapper.predict_proba,
#         df=X_train_raw,
#         num_features=num_features,
#         cat_features=cat_features,
#         target_class=1
#     )
    
#     explanation = acme.explain(X_train_raw, quantiles=(0.25, 0.50, 0.75))
#     weights = explanation['weights']
    
#     print(f"✅ Weights computed. Top 5:")
#     print(weights.nlargest(5))
    
#     print("\n" + "=" * 70)
#     print("[6/6] Fitting PlausibilityLOF...")
#     print("=" * 70)
#     X_train_transformed = preprocessor.transform(df_train.drop('Class', axis=1))
#     plausibility_lof = PlausibilityLOF(contamination=0.1)
#     plausibility_lof.fit(X_train_transformed)
#     lof_stats = plausibility_lof.get_train_stats()
#     print(f"✅ LOF fitted. Min score: {lof_stats['min']:.4f}, Max: {lof_stats['max']:.4f}")
    
#     print("\n" + "=" * 70)
#     print("[7/7] Creating KDMOCEProblem and running tests...")
#     print("=" * 70)
    
#     # Pick a test sample whose class-1 probability is below the threshold to test the 0 -> 1 label flip
#     X_test_raw = df_test.drop('Class', axis=1).copy()
#     y_test = df_test['Class'].values
#     test_probs = model_wrapper.predict_proba(X_test_raw)
#     prob_class1_all = test_probs[:, 1] if test_probs.ndim == 2 else test_probs
#     idx_candidates = np.where(prob_class1_all < 0.51)[0]

#     if len(idx_candidates) > 0:
#         idx_test = int(idx_candidates[0])
#     else:
#         idx_test = 0

#     x_test = X_test_raw.iloc[idx_test]
#     actual_class = int(y_test[idx_test])
#     original_prob_class1 = float(prob_class1_all[idx_test])
#     original_pred_class = int(original_prob_class1 >= 0.51)
    
#     print(
#         f"\nSelected test instance (index {idx_test}, actual class={actual_class}, "
#         f"pred class={original_pred_class}, prob_class1={original_prob_class1:.4f}):"
#     )
#     print(x_test)
    
#     # Create the KDMOCEProblem
#     metadata_with_rules = metadata.copy()
#     metadata_with_rules['causal_rules'] = [
#         # Age normally does not decrease (age non-decreasing)
#         {'feature': 'Age', 'type': '>=', 'ref': 'original'},
#     ]
    
#     problem = KDMOCEProblem(
#         model_wrapper=model_wrapper,
#         original_instance=x_test,
#         feature_weights=weights,
#         metadata=metadata_with_rules,
#         df_train=df_train.drop('Class', axis=1),
#         plausibility_module=plausibility_lof,
#         target_prob=0.51
#     )
    
#     print("\n" + "=" * 70)
#     print("KDMOCEProblem TEST SCENARIOS")
#     print("=" * 70)
    
#     def run_test(name: str, candidate_dict: Dict[str, Any]) -> None:
#         """Run a test with one counterfactual candidate"""
#         out: Dict[str, Any] = {}
#         problem._evaluate(candidate_dict, out)
        
#         print(f"\n>>> TEST CASE: {name}")
#         print(f"Candidate changes from original:")
#         for k, v in candidate_dict.items():
#             if k in x_test.index and candidate_dict[k] != x_test[k]:
#                 print(f"  {k}: {x_test[k]} → {v}")
        
#         f1, f2, f3, f4 = out['F']
        
#         # Prediction for the candidate
#         x_cand_df = pd.DataFrame([candidate_dict])
#         pred_proba = model_wrapper.predict_proba(x_cand_df)
#         pred_proba_class1 = pred_proba[0, 1] if pred_proba.ndim == 2 else pred_proba[1]
        
#         print(f"\nObjective Scores:")
#         print(f"  F1 Validity    = {f1:.6f} (prob_class1={pred_proba_class1:.4f}, threshold=0.51)")
#         print(f"  F2 Proximity   = {f2:.6f} (weighted distance)")
#         print(f"  F3 RIM         = {f3:.6f} (relative impact measure)")
#         print(f"  F4 Plausibility= {f4:.6f} (LOF-based outlier score)")
#         print(
#             f"  Flip status    = {'✅ flipped to class 1' if pred_proba_class1 >= 0.51 else '❌ still class 0'}"
#         )
        
#         if f1 == 0:
#             print("✅ Validity: ACHIEVED (crossed decision boundary)")
#         else:
#             print(f"❌ Validity: Not achieved yet (loss={f1:.6f})")
        
#         G = out.get('G', [])
#         if G:
#             print(f"\nConstraints (must be ≤ 0 to satisfy):")
#             for i, g_val in enumerate(G):
#                 status = "✅" if g_val <= 0 else "❌"
#                 print(f"  G[{i}] = {g_val:.6f} {status}")
    
#     # Test 1: Original instance (baseline)
#     run_test("Baseline (Original)", x_test.to_dict())
    
#     # Test 2: Perturb numeric features to improve creditworthiness
#     candidate_2 = x_test.to_dict()
#     if 'Age' in candidate_2:
#         candidate_2['Age'] = min(float(x_test['Age']) + 1.0, float(df_train['Age'].max()))
#     if 'Status' in candidate_2: # pick a different status if available
#         candidate_2['Status'] = '>= 200 DM / salary assignment >= 1 year'
#     run_test("Improve Creditworthiness (Modify numeric)", candidate_2)
    
#     # Test 3: Candidate that violates causal rule
#     candidate_3 = x_test.to_dict()
#     if 'Age' in candidate_3:
#         candidate_3['Age'] = max(float(x_test['Age']) - 1.0, float(df_train['Age'].min()))
#     run_test("Causal Rule Violation (Reduce age)", candidate_3)
    
#     print("\n" + "=" * 70)
#     print("[SUCCESS] KDMOCEProblem test script completed with German Credit data!")
#     print("=" * 70)