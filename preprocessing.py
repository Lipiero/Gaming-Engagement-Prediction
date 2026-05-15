"""
preprocessing.py
----------------
Handles all data loading, cleaning, encoding, scaling, and train-test split
for the Online Gaming Engagement Level prediction project.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import warnings

warnings.filterwarnings("ignore")

# ── Constants ──────────────────────────────────────────────────────────────────
DATASET_PATH = "online_gaming_behavior_dataset.csv"
TARGET_COLUMN = "EngagementLevel"
DROP_COLUMNS = ["PlayerID", "EngagementLevel"]
CATEGORICAL_FEATURES = ["Gender", "Location", "GameGenre", "GameDifficulty"]
NUMERICAL_COLS = [
    "Age",
    "PlayTimeHours",
    "SessionsPerWeek",
    "AvgSessionDurationMinutes",
    "PlayerLevel",
    "AchievementsUnlocked",
]
MEDIUM_TARGET_COUNT = 12000
RANDOM_STATE = 42


# ── Load ───────────────────────────────────────────────────────────────────────
def load_data(path: str = DATASET_PATH) -> pd.DataFrame:
    """Load the raw CSV dataset."""
    df = pd.read_csv(path)
    return df


# ── EDA helpers ────────────────────────────────────────────────────────────────
def get_basic_info(df: pd.DataFrame) -> dict:
    """Return a dict of basic dataset statistics for display in the app."""
    return {
        "n_rows": df.shape[0],
        "n_cols": df.shape[1],
        "missing": df.isnull().sum().to_dict(),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "engagement_dist": df[TARGET_COLUMN].value_counts().to_dict(),
    }


# ── Undersampling ──────────────────────────────────────────────────────────────
def undersample_medium(df: pd.DataFrame, target_count: int = MEDIUM_TARGET_COUNT) -> pd.DataFrame:
    """Balance the dataset by downsampling the dominant 'Medium' class."""
    df_medium = df[df[TARGET_COLUMN] == "Medium"]
    df_other = df[df[TARGET_COLUMN] != "Medium"]

    if len(df_medium) > target_count:
        df_medium = df_medium.sample(n=target_count, random_state=RANDOM_STATE)

    df_balanced = pd.concat([df_medium, df_other], ignore_index=True)
    df_balanced = df_balanced.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)
    return df_balanced


# ── Cleaning ───────────────────────────────────────────────────────────────────
def handle_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Impute missing values: median for numerical, mode for categorical."""
    df = df.copy()
    for col in df.columns:
        if df[col].isnull().sum() > 0:
            if df[col].dtype in ["int64", "float64"]:
                df[col].fillna(df[col].median(), inplace=True)
            else:
                df[col].fillna(df[col].mode()[0], inplace=True)
    return df


def handle_outliers_iqr(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Cap outliers using the IQR method (Winsorization)."""
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    df[column] = df[column].clip(lower=lower, upper=upper)
    return df


# ── Encoding ───────────────────────────────────────────────────────────────────
def encode_target(df: pd.DataFrame) -> tuple[pd.DataFrame, OrdinalEncoder]:
    """Encode EngagementLevel → 0/1/2 (Low/Medium/High)."""
    encoder = OrdinalEncoder(categories=[["Low", "Medium", "High"]])
    df = df.copy()
    df["EngagementLevel_Encoded"] = encoder.fit_transform(
        np.array(df[TARGET_COLUMN].astype(str).tolist()).reshape(-1, 1)
    ).astype(int)
    return df, encoder


# ── Full pipeline ──────────────────────────────────────────────────────────────
def run_pipeline(path: str = DATASET_PATH):
    """
    Execute the complete preprocessing pipeline.

    Returns
    -------
    X_train, X_test, y_train, y_test : split arrays
    scaler                            : fitted StandardScaler
    ordinal_encoder                   : fitted OrdinalEncoder (for decoding predictions)
    feature_columns                   : list of feature column names after OHE
    numerical_cols                    : list of numeric column names that were scaled
    df_raw                            : raw dataframe (for EDA pages)
    df_balanced                       : balanced dataframe (after undersampling)
    """
    # 1. Load
    df_raw = load_data(path)

    # 2. Encode target on raw df (needed for correlation heatmap in EDA)
    df_raw, ordinal_encoder = encode_target(df_raw)

    # 3. Undersample
    df_balanced = undersample_medium(df_raw)

    # 4. Work on a copy for preprocessing
    df = df_balanced.copy()
    cols_to_drop = [c for c in DROP_COLUMNS if c in df.columns]
    df.drop(columns=cols_to_drop, inplace=True)

    # 5. Missing values
    df = handle_missing(df)

    # 6. Outliers
    existing_num = [c for c in NUMERICAL_COLS if c in df.columns]
    for col in existing_num:
        df = handle_outliers_iqr(df, col)

    # 7. One-Hot Encoding
    cat_cols = [c for c in CATEGORICAL_FEATURES if c in df.columns]
    df = pd.get_dummies(df, columns=cat_cols, drop_first=True)

    # 8. Features / target split
    X = df.drop("EngagementLevel_Encoded", axis=1)
    y = df["EngagementLevel_Encoded"]
    feature_columns = list(X.columns)

    # 9. Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    # 10. Feature scaling
    scaler = StandardScaler()
    cols_to_scale = [c for c in existing_num if c in X_train.columns]
    X_train = X_train.copy()
    X_test = X_test.copy()
    X_train[cols_to_scale] = scaler.fit_transform(X_train[cols_to_scale])
    X_test[cols_to_scale] = scaler.transform(X_test[cols_to_scale])

    return (
        X_train, X_test,
        y_train, y_test,
        scaler,
        ordinal_encoder,
        feature_columns,
        cols_to_scale,
        df_raw,
        df_balanced,
    )


# ── Preprocessing single new sample ────────────────────────────────────────────
def preprocess_input(
    raw_input: dict,
    scaler: StandardScaler,
    feature_columns: list,
    cols_to_scale: list,
) -> pd.DataFrame:
    """
    Transform a single player's raw input dict into a model-ready DataFrame.

    Parameters
    ----------
    raw_input      : dict with keys matching the original feature names
    scaler         : fitted StandardScaler
    feature_columns: list of column names after OHE (must match training)
    cols_to_scale  : list of numerical column names to scale
    """
    input_df = pd.DataFrame([raw_input])

    # One-Hot Encode categorical features
    cat_cols = [c for c in CATEGORICAL_FEATURES if c in input_df.columns]
    input_df = pd.get_dummies(input_df, columns=cat_cols, drop_first=True)

    # Align columns with training data
    for col in feature_columns:
        if col not in input_df.columns:
            input_df[col] = 0
    input_df = input_df[feature_columns]

    # Scale numerical features
    scale_cols = [c for c in cols_to_scale if c in input_df.columns]
    input_df[scale_cols] = scaler.transform(input_df[scale_cols])

    return input_df
