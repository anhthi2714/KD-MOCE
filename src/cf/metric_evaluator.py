import numpy as np
import pandas as pd
from typing import Any

class CFEvaluator:
    """
    Automated evaluation module. Measures 6 benchmark metrics:
    Validity, Cont-Proximity, Cont-Sparsity, Cat-Sparsity, LOF-NR.
    """
    def __init__(
        self, 
        preprocessor: Any, 
        plausibility_module: Any, 
        df_train_raw: pd.DataFrame,
        decision_threshold: float = 0.5,
    ):
        """
        Initialize the Evaluator with previously trained components.
        """
        self.preprocessor = preprocessor
        self.metadata = preprocessor.get_metadata()
        self.num_features = self.metadata["num_features"]
        self.cat_features = self.metadata["cat_features"]
        
        # Use the LOF module trained in the Generator/Offline Setup
        self.plausibility_module = plausibility_module
        self.decision_threshold = float(decision_threshold)
        
        # Compute ranges (Max - Min) to normalize Cont-Proximity
        ranges = []
        for col in self.num_features:
            col_range = float(df_train_raw[col].max() - df_train_raw[col].min())
            ranges.append(col_range if col_range > 0 else 1e-9)
        self.num_ranges = np.array(ranges)

    def evaluate(self, x_original: pd.Series, cf_df: pd.DataFrame) -> dict:
        """
        Evaluate a set of CF samples against the original sample.
        cf_df MUST contain raw-format data (same as x_original).
        """
        if cf_df is None or cf_df.empty:
            return self._empty_result()

        cf_features = cf_df.drop(columns=["predicted_prob"], errors="ignore")
        num_cfs = len(cf_df)
        
        # 0. VALIDITY
        if "predicted_prob" in cf_df.columns:
            validity = float(np.mean(cf_df["predicted_prob"] >= self.decision_threshold))
        else:
            validity = 1.0 # Assume all input samples are already valid

        # --- DATA PREPARATION ---
        x_orig_num = pd.to_numeric(x_original[self.num_features]).values
        cf_num = cf_features[self.num_features].apply(pd.to_numeric).values
        
        x_orig_cat = x_original[self.cat_features].values
        cf_cat = cf_features[self.cat_features].values
        
        # 1. CONTINUOUS METRICS (Sparsity & Proximity)
        if len(self.num_features) > 0:
            # Sparsity: PROPORTION of features that are NOT changed
            # = number of unchanged features / total number of continuous features
            diff_mask = ~np.isclose(cf_num, x_orig_num, atol=1e-5)
            unchanged_mask = ~diff_mask
            cont_spars = np.mean(np.sum(unchanged_mask, axis=1) / len(self.num_features))
            
            # Proximity: NORMALIZED L1 distance (divided by ranges)
            # This makes Proximity independent of the measurement unit
            normalized_diff = np.abs(cf_num - x_orig_num) / self.num_ranges
            cont_prox = np.mean(np.sum(normalized_diff, axis=1))
        else:
            cont_prox, cont_spars = 0.0, 0.0

        # 2. CATEGORICAL METRICS (Sparsity & Proximity)
        if len(self.cat_features) > 0:
            cat_diff = (cf_cat != x_orig_cat).astype(int)
            # Sparsity: PROPORTION of categorical features that are NOT changed
            # = number of unchanged features / total number of categorical features
            cat_unchanged = 1 - cat_diff
            cat_spars = np.mean(np.sum(cat_unchanged, axis=1) / len(self.cat_features))
        else:
            cat_spars = 0.0, 0.0

        # 3. LOF-NR (Novelty Rejection - Plausibility)
        # Use the system preprocessor
        cf_scaled = self.preprocessor.transform(cf_features)
        
        # # Get scores from the model (sklearn returns negative values)
        # negative_lof_scores = self.plausibility_module.score_samples(cf_scaled)
        
        # # Flip the sign to recover the original positive LOF score (LOF >= 0)
        # # In theory: LOF ~ 1 is an inlier, LOF >> 1 is an outlier
        # lof_scores = -negative_lof_scores
        
        # # Inlier threshold
        # inlier_threshold = 1.15 
        
        # # Proportion of samples satisfying the inequality: LOF <= threshold
        # lof_nr = float(np.mean(lof_scores <= inlier_threshold))

        # use predict_inliers() of plausibility_module for direct evaluation
        cf_labels = self.plausibility_module.predict_inliers(cf_scaled)

        # Proportion of samples that are inliers (cf_labels == 1)
        lof_nr = float(np.mean(cf_labels == 1))

        return {
            "Validity": round(validity, 4),
            "Cont-Proximity": round(float(cont_prox), 4),
            "Cont-Sparsity": round(float(cont_spars), 4),
            "Cat-Sparsity": round(float(cat_spars), 4),
            "Plausibility (LOF-NR)": round(lof_nr, 4),
            "Total CFs Found": num_cfs
        }

    def _empty_result(self) -> dict:
        return {
            "Validity": 0.0,
            "Cont-Proximity": 0.0,
            "Cont-Sparsity": 0.0,
            "Cat-Sparsity": 0.0,
            "Plausibility (LOF-NR)": 0.0,
            "Total CFs Found": 0
        }