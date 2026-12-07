# usage: python -m src.cf.kd_moce.lof
import numpy as np
from sklearn.neighbors import LocalOutlierFactor
import warnings

class PlausibilityLOF:
    """
    Module managing plausibility for the Counterfactual Framework.
    Uses the Local Outlier Factor (LOF) algorithm to assess whether a
    counterfactual sample lies within the real data distribution.
    """
    
    def __init__(self, n_neighbors: int = 20, **kwargs):
        """
        Initialize the LOF model.
        
        Args:
            n_neighbors (int): Number of nearest neighbors used to estimate the density.
                               Typically 20 (the sklearn default).
            **kwargs: Additional parameters passed to LocalOutlierFactor.
        """
        # novelty=True is REQUIRED to use score_samples() and predict() on new data
        self.lof_model = LocalOutlierFactor(
            n_neighbors=n_neighbors, 
            novelty=True, 
            **kwargs
        )
        
        self.min_train_lof = None
        self.max_train_lof = None
        self.is_fitted = False

    def fit(self, X_train_scaled: np.ndarray):
        if not isinstance(X_train_scaled, np.ndarray):
            X_train_scaled = np.array(X_train_scaled)

        # Train the model
        self.lof_model.fit(X_train_scaled)
        self.is_fitted = True

        # [FIXED]: Take the scores directly from the model attribute, do NOT call score_samples again
        train_scores = self.lof_model.negative_outlier_factor_
        
        self.min_train_lof = float(np.min(train_scores))
        self.max_train_lof = float(np.max(train_scores))
        
        print(f"[PlausibilityLOF] Training finished. Min LOF: {self.min_train_lof:.4f}, Max LOF: {self.max_train_lof:.4f}")

    def get_train_stats(self) -> dict:
        """
        Return a dict with the statistics of the training set.
        Used to pass into `KDMOCEProblem` for the `plausibility_objective` function (F4).
        """
        if not self.is_fitted:
            raise ValueError("The LOF model has not been fitted. Please call fit() first.")
            
        return {
            'min': self.min_train_lof,
            'max': self.max_train_lof
        }

    def score_samples(self, X_new_scaled: np.ndarray) -> np.ndarray:
        """
        Compute the LOF scores for new counterfactual samples.
        Used inside the _evaluate loop of NSGA-II.
        
        Args:
            X_new_scaled (np.ndarray): Counterfactual samples that have ALREADY BEEN PREPROCESSED.
            
        Returns:
            np.ndarray: Array of LOF scores (negative values).
        """
        if not self.is_fitted:
            raise ValueError("The LOF model has not been fitted. Please call fit() first.")
            
        if not isinstance(X_new_scaled, np.ndarray):
            X_new_scaled = np.array(X_new_scaled)
            
        # If a single 1-D sample (n_features,) is passed, reshape it to 2-D (1, n_features)
        if X_new_scaled.ndim == 1:
            X_new_scaled = X_new_scaled.reshape(1, -1)
            
        return self.lof_model.score_samples(X_new_scaled)

    def predict_inliers(self, X_new_scaled: np.ndarray) -> np.ndarray:
        """
        Predict the Inlier/Outlier label for new samples.
        Used in the final evaluation step (computing the LOF-NR metric in metrics.py).
        
        Args:
            X_new_scaled (np.ndarray): Counterfactual data that has ALREADY BEEN PREPROCESSED.
            
        Returns:
            np.ndarray: Predicted labels (1 for a valid inlier, -1 for an outlier).
        """
        if not self.is_fitted:
            raise ValueError("The LOF model has not been fitted. Please call fit() first.")
            
        if not isinstance(X_new_scaled, np.ndarray):
            X_new_scaled = np.array(X_new_scaled)
            
        if X_new_scaled.ndim == 1:
            X_new_scaled = X_new_scaled.reshape(1, -1)
            
        return self.lof_model.predict(X_new_scaled)


# if __name__ == "__main__":
#     from pathlib import Path
#     import sys
#     import pandas as pd
#     from sklearn.model_selection import train_test_split
    
#     from src.data_processing.preprocess import CreditPreprocessor

#     PROJECT_ROOT = Path(__file__).resolve().parents[3]
#     if str(PROJECT_ROOT) not in sys.path:
#         sys.path.insert(0, str(PROJECT_ROOT))
    
#     data_name = "lending_club"  # Dataset used for this test

#     target_data_dict = {
#         "lending_club": {
#             "data_file": "lendingclub.csv",
#             "target_col": "target",
#         },
#         "german_credit": {
#             "data_file": "german_credit.csv",
#             "target_col": "Class",
#         },
#         "gmsc": {
#             "data_file": "gmsc.csv",
#             "target_col": "target",
#         },

#     }

#     data_path = PROJECT_ROOT / "data" / target_data_dict[data_name]["data_file"]

#     print("=" * 70)
#     print("[LOF TEST] " + data_name.replace("_", " ").title() + " - PlausibilityLOF sanity script")
#     print("=" * 70)

#     if not data_path.exists():
#         raise FileNotFoundError(f"Data file not found: {data_path}")

#     df = pd.read_csv(data_path)
#     if target_data_dict[data_name]["target_col"] not in df.columns:
#         raise ValueError(f"{data_name.replace('_', ' ').title()} requires the label column '{target_data_dict[data_name]['target_col']}'.")

#     X = df.drop(columns=[target_data_dict[data_name]["target_col"]]).copy()
#     y = df[target_data_dict[data_name]["target_col"]].copy()

#     X_train, X_test, _, _ = train_test_split(
#         X,
#         y,
#         test_size=0.2,
#         random_state=42,
#         stratify=y,
#     )

#     preprocessor = CreditPreprocessor(dataset_name=data_name, model_type="embedding")
#     X_train_processed = preprocessor.fit_transform(X_train)
#     X_test_processed = preprocessor.transform(X_test)

#     lof = PlausibilityLOF(n_neighbors=100)
#     lof.fit(X_train_processed)

#     stats = lof.get_train_stats()
#     # sklearn's score_samples returns negative scores (the more negative, the more abnormal).
#     # Convert to the "standard" LOF with: lof_value = -score_samples,
#     # so that normal samples are typically close to 1 and outliers typically > 1.
#     print(f"[OK] Train stats: min={stats['min']:.6f}, max={stats['max']:.6f}")

#     train_scores = lof.score_samples(X_train_processed)
#     train_lof_values = -train_scores
#     train_pct_leq_1 = (train_lof_values <= 1.0).mean() * 100
#     print(f"[CHECK][TRAIN] % of samples with LOF <= 1: {train_pct_leq_1:.2f}%")
#     print(f"               % of samples with LOF <= 1.2 : {(train_lof_values <= 1.2).mean() * 100:.2f}%")
#     print(f"               % of samples with LOF > 1 : {100 - train_pct_leq_1:.2f}%")

#     test_scores = lof.score_samples(X_test_processed)
#     test_lof_values = -test_scores
#     test_pct_leq_1 = (test_lof_values <= 1.0).mean() * 100
#     print(f"[OK] score_samples shape: {test_scores.shape}")
#     print(f"     sample scores (5): {np.round(test_scores[:5], 6)}")
#     print(f"     sample LOF (5): {np.round(test_lof_values[:5], 6)}")
#     print(f"[CHECK][TEST ] % of samples with LOF <= 1: {test_pct_leq_1:.2f}%")
#     print(f"               % of samples with LOF > 1 : {100 - test_pct_leq_1:.2f}%")

#     pred_labels = lof.predict_inliers(X_test_processed)
#     unique_labels = np.unique(pred_labels)
#     print(f"[OK] predict labels unique: {unique_labels.tolist()}")
#     print(f"     inlier ratio: {(pred_labels == 1).mean():.4f}")
#     print(f"     outlier ratio: {(pred_labels == -1).mean():.4f}")

#     assert np.isfinite(stats["min"]) and np.isfinite(stats["max"])
#     assert test_scores.ndim == 1 and len(test_scores) == len(X_test_processed)
#     assert set(unique_labels).issubset({-1, 1})

#     one_score = lof.score_samples(X_test_processed[0])
#     one_pred = lof.predict_inliers(X_test_processed[0])
#     assert one_score.shape == (1,)
#     assert one_pred.shape == (1,)
#     assert np.isfinite(train_lof_values).all() and np.isfinite(test_lof_values).all()

#     print("\n[SUCCESS] LOF test script ran successfully on German Credit.")
