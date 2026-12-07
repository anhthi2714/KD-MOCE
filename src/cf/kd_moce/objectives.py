# usage: python -m src.cf.kd_moce.objectives
import numpy as np

# Loss functions optimized during the counterfactual (CF) search

# Validity: Hinge Loss (ensures the CF flips the label)
def validity(f_x_star: float, threshold: float = 0.5) -> float:
    """
    F1: Compute the Hinge Loss for Validity.
    Goal: Push the predicted probability of the target class above the threshold.
    Output: In the range [0, 1]. If the threshold is already exceeded, returns 0.0 (no penalty).
    """
    score = float(f_x_star)
    return float(max(0.0, threshold - score))

def proximity(
    x: np.ndarray, 
    x_star: np.ndarray, 
    weights: np.ndarray, 
    num_ranges: np.ndarray,
    cat_mask: np.ndarray = None, 
    eps: float = 1e-9
) -> float:
    """
    F2: Compute the weighted distance (Weighted Proximity).
    Encourages keeping the original values, especially for features with high weights.
    
    Args:
        x: Original sample vector (raw data).
        x_star: Counterfactual sample vector (raw data).
        weights: Feature weights (e.g., from AcME).
        num_ranges: Array of (Max - Min) values of the continuous features on the training set.
        cat_mask: Boolean array, True at the positions of categorical features.
    """
    if cat_mask is None:
        cat_mask = np.zeros(len(x), dtype=bool)
        
    num_mask = ~cat_mask
    dist_sq = 0.0

    # 1. Continuous features
    if np.any(num_mask):
        x_num = x[num_mask].astype(float)
        x_star_num = x_star[num_mask].astype(float)
        
        # IMPROVEMENT: Use the inverse of the AcME weights (as in Eq. 4 of the paper)
        # Important feature (high weight) -> small w_inv -> the distance is penalized less
        w_num = 1.0 / (np.abs(weights[num_mask].astype(float)) + eps)
        
        ranges = num_ranges.astype(float) + eps
        delta_norm = np.abs(x_num - x_star_num) / ranges
        dist_sq += np.sum((delta_norm ** 2) * w_num)

    # 2. Categorical features
    if np.any(cat_mask):
        x_cat = x[cat_mask]
        x_star_cat = x_star[cat_mask]
        
        # Same treatment for categorical features
        w_cat = 1.0 / (np.abs(weights[cat_mask].astype(float)) + eps)
        
        diff = (x_cat != x_star_cat).astype(float)
        dist_sq += np.sum(diff * w_cat)

    # Overall normalization (total_weight is now the sum of the inverse weights)
    total_w_num = np.sum(1.0 / (np.abs(weights[num_mask]) + eps)) if np.any(num_mask) else 0
    total_w_cat = np.sum(1.0 / (np.abs(weights[cat_mask]) + eps)) if np.any(cat_mask) else 0
    total_weight = total_w_num + total_w_cat + eps
    
    normalized_dist = np.sqrt(dist_sq) / np.sqrt(total_weight)
    
    return float(np.clip(normalized_dist, 0.0, 1.0))

def rim(
    x: np.ndarray, 
    x_star: np.ndarray, 
    weights: np.ndarray, 
    num_ranges: np.ndarray,
    cat_mask: np.ndarray = None, 
    eps: float = 1e-9
) -> float:
    """
    F3: Relative Impact Measure (RIM).
    Measures the impact caused by feature changes, assessing the relative
    impact on the model instead of merely counting the changed features (L0 sparsity).
    """
    if cat_mask is None:
        cat_mask = np.zeros(len(x), dtype=bool)
        
    num_mask = ~cat_mask
    total_impact = 0.0

    # 1. Impact of continuous features (using the normalized L1 norm)
    if np.any(num_mask):
        x_num = x[num_mask].astype(float)
        x_star_num = x_star[num_mask].astype(float)
        w_num = np.abs(weights[num_mask].astype(float))
        ranges = num_ranges.astype(float) + eps
        
        # Normalized L1 distance
        delta_norm = np.abs(x_num - x_star_num) / ranges
        total_impact += np.sum(delta_norm * w_num)

    # 2. Impact of categorical features
    if np.any(cat_mask):
        x_cat = x[cat_mask]
        x_star_cat = x_star[cat_mask]
        w_cat = np.abs(weights[cat_mask].astype(float))
        
        diff = (x_cat != x_star_cat).astype(float)
        total_impact += np.sum(diff * w_cat)

    # Divide by the total weight to obtain the impact ratio in [0, 1]
    total_weight = np.sum(np.abs(weights)) + eps
    rim_score = total_impact / total_weight
    
    return float(np.clip(rim_score, 0.0, 1.0))

def plausibility(
    lof_score: float, 
    min_train_lof: float, 
    max_train_lof: float
) -> float:
    """
    F4: Plausibility via the Local Outlier Factor.
    sklearn's score_samples returns negative values (the more negative, the more of an outlier).
    The optimization goal is to minimize, so the score must be mapped to the range [0, 1].
    A value close to 1.0 means the sample is highly anomalous (a strong outlier).
    """
    # Flip the sign to obtain a minimization problem (higher score = worse)
    inverted_score = -lof_score
    inverted_min = -max_train_lof # Best inlier score (least negative -> smallest after inversion)
    inverted_max = -min_train_lof # Worst outlier score (most negative -> largest after inversion)
    
    # Min-Max Scaling
    range_lof = (inverted_max - inverted_min)
    if range_lof <= 0:
        return 0.0
        
    normalized_lof = (inverted_score - inverted_min) / range_lof
    return float(np.clip(normalized_lof, 0.0, 1.0))

# if __name__ == "__main__":
#     from pathlib import Path
#     import sys

#     import pandas as pd
#     from sklearn.ensemble import RandomForestClassifier
#     from sklearn.model_selection import train_test_split

#     PROJECT_ROOT = Path(__file__).resolve().parents[3]
#     if str(PROJECT_ROOT) not in sys.path:
#         sys.path.insert(0, str(PROJECT_ROOT))

#     from src.data_processing.preprocess import CreditPreprocessor
#     from src.cf.kd_moce.acme_weight import AcMEEngine
#     from src.cf.kd_moce.lof import PlausibilityLOF

#     print("=" * 72)
#     print("[OBJECTIVES TEST] German Credit - validity/proximity/rim/plausibility")
#     print("=" * 72)

#     data_path = PROJECT_ROOT / "data" / "german_credit.csv"
#     if not data_path.exists():
#         raise FileNotFoundError(f"Data file not found: {data_path}")

#     df = pd.read_csv(data_path)
#     if "Class" not in df.columns:
#         raise ValueError("German Credit must have the label column 'Class'.")

#     X = df.drop(columns=["Class"]).copy()
#     y = df["Class"].astype(int).copy()

#     X_train, X_test, y_train, _ = train_test_split(
#         X,
#         y,
#         test_size=0.2,
#         random_state=42,
#         stratify=y,
#     )

#     # 1) Preprocess + train a probability-predicting model
#     preprocessor = CreditPreprocessor(dataset_name="german", model_type="embedding")
#     X_train_proc = preprocessor.fit_transform(X_train)
#     X_test_proc = preprocessor.transform(X_test)

#     model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
#     model.fit(X_train_proc, y_train)

#     # 2) AcME to obtain the feature weights
#     def predict_proba_wrapper(df_or_arr):
#         if isinstance(df_or_arr, pd.DataFrame):
#             arr = preprocessor.transform(df_or_arr)
#             return model.predict_proba(arr)
#         return model.predict_proba(df_or_arr)

#     metadata = preprocessor.get_metadata()
#     num_features = list(metadata["num_features"])
#     cat_features = list(metadata["cat_features"])
#     all_features = num_features + cat_features

#     acme = AcMEEngine.from_dataframe_baseline(
#         predict_proba=predict_proba_wrapper,
#         df=X_train,
#         num_features=num_features,
#         cat_features=cat_features,
#         target_class=1,
#     )
#     explanation = acme.explain(X_train)
#     weight_series = explanation["weights"]
#     w_arr = np.array([float(weight_series.get(col, 0.0)) for col in all_features], dtype=float)

#     # 3) LOF to test plausibility
#     lof = PlausibilityLOF(n_neighbors=20)
#     lof.fit(X_train_proc)
#     lof_stats = lof.get_train_stats()

#     # 4) Build a simple (x, x*) pair from the test set
#     x_orig_series = X_test.iloc[0].copy()
#     x_cf_series = x_orig_series.copy()

#     # change one numerical feature (if any)
#     if len(num_features) > 0:
#         col_num = num_features[0]
#         span = float(X_train[col_num].max() - X_train[col_num].min())
#         step = 0.1 * span if span > 0 else 1.0
#         x_cf_series[col_num] = float(pd.to_numeric(x_cf_series[col_num], errors="coerce")) + step

#     # change one categorical feature (if any)
#     if len(cat_features) > 0:
#         col_cat = cat_features[0]
#         uniq_vals = X_train[col_cat].dropna().astype(str).unique().tolist()
#         current_val = str(x_cf_series[col_cat])
#         candidates = [v for v in uniq_vals if v != current_val]
#         if len(candidates) > 0:
#             x_cf_series[col_cat] = candidates[0]

#     x_orig = x_orig_series[all_features].to_numpy(dtype=object)
#     x_cf = x_cf_series[all_features].to_numpy(dtype=object)

#     cat_mask = np.array([col in cat_features for col in all_features], dtype=bool)
#     num_ranges = np.array(metadata.get("num_ranges", [1.0] * len(num_features)), dtype=float)

#     # 5) Compute the 4 objectives
#     prob_cf = float(model.predict_proba(preprocessor.transform(x_cf_series.to_frame().T))[0, 1])
#     f1 = validity(prob_cf, threshold=0.51)
#     f2 = proximity(x_orig, x_cf, w_arr, num_ranges, cat_mask=cat_mask)
#     f3 = rim(x_orig, x_cf, w_arr, num_ranges, cat_mask=cat_mask)

#     lof_score_cf = float(lof.score_samples(preprocessor.transform(x_cf_series.to_frame().T))[0])
#     f4 = plausibility(lof_score_cf, lof_stats["min"], lof_stats["max"])

#     print(f"prob_cf = {prob_cf:.6f}")
#     print(f"F1 validity      = {f1:.6f}")
#     print(f"F2 proximity     = {f2:.6f}")
#     print(f"F3 rim           = {f3:.6f}")
#     print(f"F4 plausibility  = {f4:.6f}")

#     for score, name in zip([f1, f2, f3, f4], ["F1", "F2", "F3", "F4"]):
#         assert 0.0 <= score <= 1.0, f"{name}={score} is outside [0,1]"

#     print("\n[SUCCESS] The 4 objectives run correctly on German Credit.")