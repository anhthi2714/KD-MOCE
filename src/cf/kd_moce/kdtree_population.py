# usage: python -m src.cf.kd_moce.kdtree_population

import numpy as np
import pandas as pd
from sklearn.neighbors import KDTree
from pymoo.core.sampling import Sampling
from typing import List, Dict, Any

class KDTreeInitializer:
    """
    Finds the nearest neighbors among approved loan applicants to use as seeds for the algorithm.
    """
    def __init__(self, df_train: pd.DataFrame, preprocessor: Any, target_col: str, good_label: int = 1):
        # 1. Keep only customers whose loans were APPROVED
        self.df_good = df_train[df_train[target_col] == good_label].copy()
        
        # 2. Drop the target column so the label is not used in the distance computation
        self.df_good_features = self.df_good.drop(columns=[target_col])
        self.preprocessor = preprocessor
        
        # 3. Use the Preprocessor to transform the data into a numeric matrix
        X_encoded = self.preprocessor.transform(self.df_good_features)
        
        # 4. Fit the KDTree in the encoded space
        self.kdtree = KDTree(X_encoded, metric='euclidean')

    def get_initial_population(self, x_original: pd.DataFrame, k: int = 50) -> List[Dict[str, Any]]:
        """
        Find the K good records most similar to x_original.
        """
        # Encode the record of the rejected customer
        x_enc = self.preprocessor.transform(x_original)
        
        # Query the KDTree for the K nearest neighbors
        k_actual = min(k, len(self.df_good_features))
        distances, indices = self.kdtree.query(x_enc, k=k_actual)
        
        # Extract the original rows (raw text/numeric values, not encoded)
        nearest_records = self.df_good_features.iloc[indices[0]]
        
        # Convert to a list of dictionaries for use by pymoo
        return nearest_records.to_dict(orient='records')


class KDTreeMixedSampling(Sampling):
    """
    Wrapper that feeds the KDTree results into pymoo following the Mixed Variable API.
    Resolves the error "TypeError: 'list' object is not callable".
    """
    def __init__(self, kdtree_results: List[Dict[str, Any]]):
        super().__init__()
        self.kdtree_results = kdtree_results

    def _do(self, problem, n_samples, **kwargs):
        # pymoo requires a 1-D numpy array with dtype object
        X = np.empty(n_samples, dtype=object)
        
        for i in range(n_samples):
            # If the NSGA-II pop_size is larger than the number of KDTree results (K),
            # repeat these samples to fill the population
            idx = i % len(self.kdtree_results)
            X[i] = self.kdtree_results[idx]
            
        return X

# if __name__ == "__main__":
#     print("--- START TEST STEP 4: KDTREE INITIALIZER ---")
    
#     # 1. Create a dummy dataset (with an additional label column 'target')
#     data = {
#         "duration": [6, 48, 12, 42, 24, 36, 18],
#         "credit_amount": [1169, 5951, 2096, 7882, 4870, 3000, 1500],
#         "age": [67, 22, 49, 45, 53, 30, 40],
#         "purpose": ["radio/tv", "education", "furniture", "car", "radio/tv", "car", "education"],
#         "target": [1, 0, 1, 0, 1, 1, 0] # 1 = Approved, 0 = Rejected
#     }
#     X_train = pd.DataFrame(data)
    
#     # 2. Initialize and fit the Preprocessor (feature columns only, without the target column)
#     X_features = X_train.drop(columns=["target"])
#     preprocessor = CreditPreprocessor(dataset_name="german", model_type="embedding")
#     preprocessor.fit(X_features)
    
#     # 3. Test KDTreeInitializer
#     print("\nBuilding the KDTree with approved loan records (label = 1)...")
#     kdtree_engine = KDTreeInitializer(
#         df_train=X_train, 
#         preprocessor=preprocessor, 
#         target_col="target", 
#         good_label=1
#     )
    
#     # Rejected customer (take the row at index 1, target = 0)
#     x_rejected = X_features.iloc[[1]].copy()
#     print("\n[Rejected record (original)]:")
#     print(x_rejected.to_dict(orient='records')[0])
    
#     # Retrieve the 2 best neighbors
#     print("\nSearching for the 2 nearest approved neighbors...")
#     kdtree_pop = kdtree_engine.get_initial_population(x_rejected, k=2)
    
#     for i, record in enumerate(kdtree_pop):
#         print(f"Neighbor {i+1}: {record}")
        
#     # 4. Test KDTreeMixedSampling (simulating the pymoo call)
#     print("\nChecking the KDTreeMixedSampling wrapper for pymoo...")
#     sampling = KDTreeMixedSampling(kdtree_pop)
    
#     # Suppose pymoo wants to initialize a population of 5 individuals (pop_size = 5)
#     # Since the KDTree only found 2 neighbors, the Sampling must repeat the data to fill all 5
#     mock_population = sampling._do(problem=None, n_samples=5)
    
#     print(f"Generated population shape: {mock_population.shape}")
#     print(f"Array dtype: {mock_population.dtype} (must be 'object')")
#     print("First element of the population:", mock_population[0])
#     print("Third element (must repeat from the start):", mock_population[2])
    
#     # Assertions
#     assert isinstance(kdtree_pop, list), "Error: the KDTree output is not a list."
#     assert mock_population.dtype == object, "Error: the Sampling array is not dtype=object."
#     assert mock_population.shape[0] == 5, "Error: Sampling did not generate the required number of individuals."
    
#     print("\n=> SUCCESS! The KDTree and Sampling modules work as expected.")