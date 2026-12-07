import pandas as pd
import numpy as np

class GermanCreditDomainPreprocessor:
    """
    Domain-specific processing for the German Credit dataset.
    Only applies mathematical transformations that change the distribution, plus business logic.
    """
    def __init__(self):
        pass

    def transform(self, X_raw: pd.DataFrame) -> pd.DataFrame:
        X = X_raw.copy()

        # 1. Handle skewed distributions (log transform)
        # Add 1 (log1p) to avoid log(0) errors, if any
        if 'Amount' in X.columns:
            X['Amount'] = np.log1p(X['Amount'])
        if 'Age' in X.columns:
            X['Age'] = np.log1p(X['Age'])

        # # 2. Cast imbalanced discrete variables to Categorical
        # # ExistingCredits: merge values >= 3 into the '3+' group
        # if 'ExistingCredits' in X.columns:
        #     X['ExistingCredits'] = X['ExistingCredits'].apply(
        #         lambda x: '3+' if pd.notna(x) and int(x) >= 3 else str(int(x))
        #     )

        # # 3. Cast Ordinal variables to strings so the Generic Preprocessor treats them as Categorical
        # ordinal_cols = ['InstallmentRate', 'ResidenceSince']
        # for col in ordinal_cols:
        #     if col in X.columns:
        #         X[col] = X[col].astype(str)

        # # 5. Handle the binary variable Liable (map 1, 2 to 0, 1)
        # if 'Liable' in X.columns:
        #     X['Liable'] = X['Liable'].map({1: 0, 2: 1})

        return X

    def inverse_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Reverse the mathematical transformations for displaying Counterfactual Explanations.
        """
        X = df.copy()

        # 1. Reverse the log transform using the exponential (expm1)
        if 'Amount' in X.columns:
            X['Amount'] = np.expm1(X['Amount'])
            X['Amount'] = np.round(X['Amount'], 2) # Round currency values

        if 'Age' in X.columns:
            X['Age'] = np.expm1(X['Age'])
            X['Age'] = np.round(X['Age']).astype(int) # Age must be an integer

        # # 2. Reverse the binary variable (if the original representation needs to be displayed)
        # if 'Liable' in X.columns:
        #     X['Liable'] = X['Liable'].map({0: 1, 1: 2})
            
        # Note: The Categorical columns (ExistingCredits, InstallmentRate) 
        # remain as strings ('1', '2', '3+') to be displayed directly to the user.

        return X