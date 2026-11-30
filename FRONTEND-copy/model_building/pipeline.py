import json
import os
import sys
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils.risk import compute_risk_score


RAW_DATASET_PATH = os.path.join(PROJECT_ROOT, "dataset", "health_dataset_10k_with_risk_sample_with_ECG.xlsx")
CLEAN_DATASET_PATH = os.path.join(PROJECT_ROOT, "dataset", "health_dataset_cleaned.csv")
AUGMENTED_DATASET_PATH = os.path.join(PROJECT_ROOT, "dataset", "health_dataset_augmented.csv")
HOLDOUT_DATASET_PATH = os.path.join(PROJECT_ROOT, "dataset", "health_dataset_holdout.csv")

TARGET_COL = "EarlyCVD_Risk"

CATEGORICAL_COLS = [
    "Gender",
    "Smoker",
    "ActivityLevel",
    "Diet",
    "Alcohol",
    "FamilyHistory",
    "HighBP",
    "Diabetes",
    "HeartDisease",
]

NUMERIC_COLS = [
    "Age",
    "SleepHours",
    "Weight",
    "Height",
    "BMI",
    "BloodSugar",
    "HeartRate",
    "StressLevel",
    "OxygenLevel",
    "ECG_RA",
    "ECG_LA",
    "ECG_RL",
    "ECGSpread",
    "ECGMagnitude",
    "SleepDeviation",
    "ComorbidityCount",
    "LifestyleLoad",
    "CardioMetabolicLoad",
    "HeuristicScore",
]

UI_CATEGORY_MAP = {
    "Gender": {
        "Man": "Male",
        "Woman": "Female",
        "Male": "Male",
        "Female": "Female",
        "Other": "Other",
    },
    "Smoker": {
        "Yes": "Yes",
        "No": "No",
        "Occasionally": "Occasionally",
    },
    "ActivityLevel": {
        "Low": "Sedentary",
        "Medium": "Moderate",
        "High": "Active",
        "Sedentary": "Sedentary",
        "Light": "Light",
        "Moderate": "Moderate",
        "Active": "Active",
    },
    "Diet": {
        "Oily": "Unhealthy",
        "Balanced": "Healthy",
        "Vegetarian": "Healthy",
        "Unhealthy": "Unhealthy",
        "Average": "Average",
        "Healthy": "Healthy",
    },
    "Alcohol": {
        "Yes": "Regularly",
        "No": "Never",
        "Never": "Never",
        "Occasionally": "Occasionally",
        "Regularly": "Regularly",
        "Daily": "Daily",
    },
    "FamilyHistory": {
        "Yes": "Yes",
        "No": "No",
        "Don't know": "Don't know",
    },
    "HighBP": {"Yes": "Yes", "No": "No"},
    "Diabetes": {"Yes": "Yes", "No": "No"},
    "HeartDisease": {"Yes": "Yes", "No": "No"},
}

UI_CATEGORY_SPACE = {
    "Gender": ["Male", "Female", "Other"],
    "Smoker": ["No", "Occasionally", "Yes"],
    "ActivityLevel": ["Sedentary", "Light", "Moderate", "Active"],
    "Diet": ["Unhealthy", "Average", "Healthy"],
    "Alcohol": ["Never", "Occasionally", "Regularly", "Daily"],
    "FamilyHistory": ["No", "Don't know", "Yes"],
    "HighBP": ["No", "Yes"],
    "Diabetes": ["No", "Yes"],
    "HeartDisease": ["No", "Yes"],
}

RISK_THRESHOLDS = {
    "medium_min": 45.0,
    "high_min": 70.0,
}

PHYSIOLOGICAL_LIMITS = {
    "Age": (18, 95),
    "SleepHours": (3.0, 12.0),
    "Weight": (35.0, 220.0),
    "Height": (135.0, 210.0),
    "BMI": (14.0, 55.0),
    "BloodSugar": (65.0, 320.0),
    "HeartRate": (40.0, 190.0),
    "StressLevel": (1.0, 10.0),
    "ECG_RA": (-3.5, 3.5),
    "ECG_LA": (-3.5, 3.5),
    "ECG_RL": (-3.5, 3.5),
}


@dataclass
class PreparedInputs:
    numeric_seq: np.ndarray
    categorical_arrays: list
    tabular_matrix: np.ndarray
    target: np.ndarray | None


def risk_label_from_score(score: float) -> str:
    if score >= RISK_THRESHOLDS["high_min"]:
        return "High"
    if score >= RISK_THRESHOLDS["medium_min"]:
        return "Medium"
    return "Low"


def probability_distribution_from_score(score: float) -> list[float]:
    low_anchor = max(0.0, 1.0 - (score / RISK_THRESHOLDS["medium_min"]))
    high_anchor = max(0.0, (score - RISK_THRESHOLDS["high_min"]) / (100.0 - RISK_THRESHOLDS["high_min"]))
    medium_center = 1.0 - min(1.0, abs(score - 57.5) / 25.0)
    probs = np.array([low_anchor, medium_center, high_anchor], dtype=np.float32)
    if probs.sum() <= 0:
        return [0.33, 0.34, 0.33]
    probs = probs / probs.sum()
    return probs.tolist()


def _coerce_numeric(series: pd.Series, lower: float, upper: float) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    median = values.median() if not values.dropna().empty else (lower + upper) / 2
    return values.fillna(median).clip(lower, upper)


def _normalize_categories(df: pd.DataFrame) -> pd.DataFrame:
    normalized = df.copy()
    for column in CATEGORICAL_COLS:
        mapping = UI_CATEGORY_MAP[column]
        fallback = UI_CATEGORY_SPACE[column][0]
        normalized[column] = normalized[column].map(mapping).fillna(fallback)
    return normalized


def _derive_oxygen_level(df: pd.DataFrame, rng: np.random.Generator) -> pd.Series:
    smoker_penalty = df["Smoker"].map({"No": 0.0, "Occasionally": 0.7, "Yes": 1.8}).fillna(0.0)
    activity_bonus = df["ActivityLevel"].map({"Sedentary": -0.6, "Light": 0.0, "Moderate": 0.4, "Active": 0.8}).fillna(0.0)
    cardio_penalty = (
        df["HighBP"].eq("Yes").astype(float) * 0.8
        + df["Diabetes"].eq("Yes").astype(float) * 0.8
        + df["HeartDisease"].eq("Yes").astype(float) * 1.8
    )
    bmi_penalty = np.maximum(df["BMI"] - 27.0, 0.0) * 0.15
    hr_penalty = np.maximum(df["HeartRate"] - 95.0, 0.0) * 0.03
    sleep_penalty = np.abs(df["SleepHours"] - 7.5) * 0.25
    noise = rng.normal(0.0, 0.6, size=len(df))
    oxygen = 98.2 - smoker_penalty + activity_bonus - cardio_penalty - bmi_penalty - hr_penalty - sleep_penalty + noise
    return pd.Series(np.clip(oxygen, 84.0, 100.0), index=df.index)


def _compute_lifestyle_load(df: pd.DataFrame) -> pd.Series:
    smoker = df["Smoker"].map({"No": 0.0, "Occasionally": 0.5, "Yes": 1.0}).fillna(0.0)
    activity = df["ActivityLevel"].map({"Active": 0.0, "Moderate": 0.3, "Light": 0.7, "Sedentary": 1.0}).fillna(0.5)
    diet = df["Diet"].map({"Healthy": 0.0, "Average": 0.5, "Unhealthy": 1.0}).fillna(0.5)
    alcohol = df["Alcohol"].map({"Never": 0.0, "Occasionally": 0.2, "Regularly": 0.6, "Daily": 1.0}).fillna(0.0)
    stress = np.clip(df["StressLevel"] / 10.0, 0.0, 1.0)
    return ((smoker * 0.28) + (activity * 0.24) + (diet * 0.18) + (alcohol * 0.12) + (stress * 0.18)) * 100.0


def _compute_comorbidity_count(df: pd.DataFrame) -> pd.Series:
    family = df["FamilyHistory"].isin(["Yes", "Don't know"]).astype(int)
    return (
        family
        + df["HighBP"].eq("Yes").astype(int)
        + df["Diabetes"].eq("Yes").astype(int)
        + df["HeartDisease"].eq("Yes").astype(int)
    )


def engineer_features(df: pd.DataFrame, rng_seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(rng_seed)
    engineered = _normalize_categories(df)

    for column, (lower, upper) in PHYSIOLOGICAL_LIMITS.items():
        engineered[column] = _coerce_numeric(engineered[column], lower, upper)

    height_m = engineered["Height"] / 100.0
    bmi = engineered["Weight"] / np.square(height_m)
    engineered["BMI"] = np.clip(np.where(np.isfinite(bmi), bmi, engineered["BMI"]), PHYSIOLOGICAL_LIMITS["BMI"][0], PHYSIOLOGICAL_LIMITS["BMI"][1])

    if "OxygenLevel" not in engineered.columns:
        engineered["OxygenLevel"] = _derive_oxygen_level(engineered, rng)
    else:
        engineered["OxygenLevel"] = _coerce_numeric(engineered["OxygenLevel"], 84.0, 100.0)

    engineered["ECGSpread"] = engineered[["ECG_RA", "ECG_LA", "ECG_RL"]].max(axis=1) - engineered[["ECG_RA", "ECG_LA", "ECG_RL"]].min(axis=1)
    engineered["ECGMagnitude"] = engineered[["ECG_RA", "ECG_LA", "ECG_RL"]].abs().mean(axis=1)
    engineered["SleepDeviation"] = (engineered["SleepHours"] - 7.5).abs()
    engineered["ComorbidityCount"] = _compute_comorbidity_count(engineered)
    engineered["LifestyleLoad"] = _compute_lifestyle_load(engineered)
    engineered["CardioMetabolicLoad"] = np.clip(
        (engineered["BMI"] * 0.55)
        + (engineered["BloodSugar"] * 0.18)
        + (engineered["HeartRate"] * 0.12)
        + ((100.0 - engineered["OxygenLevel"]) * 3.5)
        + (engineered["ComorbidityCount"] * 6.0),
        0.0,
        100.0,
    )

    heuristic_rows = []
    for _, row in engineered.iterrows():
        heuristic_rows.append(compute_risk_score(row.to_dict()))
    engineered["HeuristicScore"] = np.asarray(heuristic_rows, dtype=np.float32)
    if TARGET_COL in engineered.columns:
        engineered[TARGET_COL] = pd.to_numeric(engineered[TARGET_COL], errors="coerce").fillna(engineered[TARGET_COL].median()).clip(0.0, 100.0)

    return engineered


def load_clean_dataset(raw_path: str = RAW_DATASET_PATH, save_cleaned: bool = True) -> pd.DataFrame:
    if raw_path.lower().endswith(".csv"):
        raw_df = pd.read_csv(raw_path)
    else:
        raw_df = pd.read_excel(raw_path)
    cleaned = engineer_features(raw_df)
    if save_cleaned:
        cleaned.to_csv(CLEAN_DATASET_PATH, index=False)
    return cleaned


def make_target_bins(target: pd.Series) -> pd.Series:
    bins = pd.qcut(target, q=6, labels=False, duplicates="drop")
    return bins.astype(int)


def augment_training_data(df: pd.DataFrame, random_state: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)
    augmented = [df]

    tail_bands = {
        "lower_tail": df[df[TARGET_COL] <= 48.0],
        "upper_tail": df[df[TARGET_COL] >= 88.0],
    }

    for _, band_df in tail_bands.items():
        if band_df.empty:
            continue
        target_count = max(len(band_df), 1200)
        sample = band_df.sample(n=target_count, replace=True, random_state=random_state).copy()
        sample["Age"] = np.clip(sample["Age"] + rng.integers(-2, 3, size=len(sample)), *PHYSIOLOGICAL_LIMITS["Age"])
        sample["SleepHours"] = np.clip(sample["SleepHours"] + rng.normal(0.0, 0.35, size=len(sample)), *PHYSIOLOGICAL_LIMITS["SleepHours"])
        sample["Weight"] = np.clip(sample["Weight"] + rng.normal(0.0, 1.8, size=len(sample)), *PHYSIOLOGICAL_LIMITS["Weight"])
        sample["Height"] = np.clip(sample["Height"] + rng.normal(0.0, 0.9, size=len(sample)), *PHYSIOLOGICAL_LIMITS["Height"])
        sample["BloodSugar"] = np.clip(sample["BloodSugar"] + rng.normal(0.0, 3.5, size=len(sample)), *PHYSIOLOGICAL_LIMITS["BloodSugar"])
        sample["HeartRate"] = np.clip(sample["HeartRate"] + rng.normal(0.0, 2.0, size=len(sample)), *PHYSIOLOGICAL_LIMITS["HeartRate"])
        sample["StressLevel"] = np.clip(sample["StressLevel"] + rng.normal(0.0, 0.45, size=len(sample)), *PHYSIOLOGICAL_LIMITS["StressLevel"])
        sample["ECG_RA"] = np.clip(sample["ECG_RA"] + rng.normal(0.0, 0.04, size=len(sample)), *PHYSIOLOGICAL_LIMITS["ECG_RA"])
        sample["ECG_LA"] = np.clip(sample["ECG_LA"] + rng.normal(0.0, 0.04, size=len(sample)), *PHYSIOLOGICAL_LIMITS["ECG_LA"])
        sample["ECG_RL"] = np.clip(sample["ECG_RL"] + rng.normal(0.0, 0.04, size=len(sample)), *PHYSIOLOGICAL_LIMITS["ECG_RL"])
        sample[TARGET_COL] = np.clip(sample[TARGET_COL] + rng.normal(0.0, 1.0, size=len(sample)), 0.0, 100.0)
        sample = engineer_features(sample, rng_seed=random_state + 7)
        augmented.append(sample)

    balanced_synthetic = _generate_balanced_synthetic_population(max(3600, int(len(df) * 0.3)), random_state + 13)
    augmented.append(balanced_synthetic)

    combined = pd.concat(augmented, ignore_index=True)
    combined.to_csv(AUGMENTED_DATASET_PATH, index=False)
    return combined


def _generate_synthetic_population(count: int, rng_seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(rng_seed)
    raw = pd.DataFrame(
        {
            "Age": rng.integers(18, 88, size=count),
            "Gender": rng.choice(["Male", "Female", "Other"], size=count, p=[0.49, 0.49, 0.02]),
            "Smoker": rng.choice(["No", "Occasionally", "Yes"], size=count, p=[0.58, 0.14, 0.28]),
            "ActivityLevel": rng.choice(["Sedentary", "Light", "Moderate", "Active"], size=count, p=[0.2, 0.2, 0.4, 0.2]),
            "Diet": rng.choice(["Unhealthy", "Average", "Healthy"], size=count, p=[0.24, 0.36, 0.4]),
            "Alcohol": rng.choice(["Never", "Occasionally", "Regularly", "Daily"], size=count, p=[0.4, 0.32, 0.22, 0.06]),
            "SleepHours": rng.normal(7.0, 1.25, size=count),
            "FamilyHistory": rng.choice(["No", "Don't know", "Yes"], size=count, p=[0.54, 0.12, 0.34]),
            "HighBP": rng.choice(["No", "Yes"], size=count, p=[0.62, 0.38]),
            "Diabetes": rng.choice(["No", "Yes"], size=count, p=[0.76, 0.24]),
            "HeartDisease": rng.choice(["No", "Yes"], size=count, p=[0.86, 0.14]),
            "StressLevel": rng.normal(5.1, 2.0, size=count),
            "Weight": rng.normal(72.0, 14.0, size=count),
            "Height": rng.normal(167.0, 9.0, size=count),
            "BMI": rng.normal(26.3, 5.0, size=count),
            "BloodSugar": rng.normal(112.0, 28.0, size=count),
            "HeartRate": rng.normal(79.0, 14.0, size=count),
            "ECG_RA": rng.normal(0.12, 0.6, size=count),
            "ECG_LA": rng.normal(-0.05, 0.6, size=count),
            "ECG_RL": rng.normal(0.03, 0.6, size=count),
        }
    )
    engineered = engineer_features(raw, rng_seed=rng_seed + 1)
    heuristic_base = engineered["HeuristicScore"].to_numpy()
    cardio_adjustment = (
        (engineered["LifestyleLoad"].to_numpy() * 0.11)
        + (engineered["CardioMetabolicLoad"].to_numpy() * 0.17)
        + rng.normal(0.0, 4.5, size=count)
    )
    engineered[TARGET_COL] = np.clip((0.64 * heuristic_base) + cardio_adjustment, 15.0, 98.0)
    return engineered


def _generate_balanced_synthetic_population(count: int, rng_seed: int) -> pd.DataFrame:
    base = _generate_synthetic_population(max(count * 2, 4000), rng_seed)
    low = base[base[TARGET_COL] < 45.0].sample(n=count // 3, replace=len(base[base[TARGET_COL] < 45.0]) < count // 3, random_state=rng_seed)
    medium = base[(base[TARGET_COL] >= 45.0) & (base[TARGET_COL] < 70.0)].sample(
        n=count // 3,
        replace=len(base[(base[TARGET_COL] >= 45.0) & (base[TARGET_COL] < 70.0)]) < count // 3,
        random_state=rng_seed + 1,
    )
    high_count = count - len(low) - len(medium)
    high = base[base[TARGET_COL] >= 70.0].sample(
        n=high_count,
        replace=len(base[base[TARGET_COL] >= 70.0]) < high_count,
        random_state=rng_seed + 2,
    )
    return pd.concat([low, medium, high], ignore_index=True)


def create_holdout_dataset(df: pd.DataFrame, random_state: int = 42, size: int = 900) -> pd.DataFrame:
    holdout = _generate_synthetic_population(max(size, 750), random_state + 21)
    holdout.to_csv(HOLDOUT_DATASET_PATH, index=False)
    return holdout


def make_category_maps() -> dict:
    return {
        column: {value: idx for idx, value in enumerate(UI_CATEGORY_SPACE[column])}
        for column in CATEGORICAL_COLS
    }


def _encode_categoricals(df: pd.DataFrame, category_to_index: dict) -> list[np.ndarray]:
    arrays = []
    for column in CATEGORICAL_COLS:
        encoded = df[column].map(category_to_index[column]).fillna(0).astype(np.int32).values.reshape(-1, 1)
        arrays.append(encoded)
    return arrays


def _build_tabular_matrix(df: pd.DataFrame, category_to_index: dict) -> np.ndarray:
    numeric_matrix = df[NUMERIC_COLS].astype(np.float32).values
    categorical_matrix = np.column_stack(
        [df[column].map(category_to_index[column]).fillna(0).astype(np.float32).values for column in CATEGORICAL_COLS]
    )
    return np.concatenate([numeric_matrix, categorical_matrix], axis=1).astype(np.float32)


def prepare_inputs(
    df: pd.DataFrame,
    scaler: StandardScaler | None = None,
    category_to_index: dict | None = None,
    fit: bool = False,
) -> tuple[PreparedInputs, StandardScaler, dict]:
    if category_to_index is None:
        category_to_index = make_category_maps()

    numeric_values = df[NUMERIC_COLS].astype(np.float32).values
    if fit:
        scaler = StandardScaler()
        numeric_scaled = scaler.fit_transform(numeric_values)
    else:
        numeric_scaled = scaler.transform(numeric_values)

    prepared = PreparedInputs(
        numeric_seq=numeric_scaled.reshape(len(df), len(NUMERIC_COLS), 1).astype(np.float32),
        categorical_arrays=_encode_categoricals(df, category_to_index),
        tabular_matrix=_build_tabular_matrix(df, category_to_index),
        target=df[TARGET_COL].astype(np.float32).values if TARGET_COL in df.columns else None,
    )
    return prepared, scaler, category_to_index


def build_sample_weights(target: np.ndarray) -> np.ndarray:
    bins = np.digitize(target, bins=[45.0, 60.0, 75.0, 90.0], right=False)
    counts = pd.Series(bins).value_counts().to_dict()
    weights = np.array([1.0 / counts[b] for b in bins], dtype=np.float32)
    weights = weights / weights.mean()
    edge_boost = np.where((target <= 48.0) | (target >= 88.0), 1.25, 1.0)
    return (weights * edge_boost).astype(np.float32)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    errors = y_true - y_pred
    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(np.square(errors))))
    denom = np.sum(np.square(y_true - y_true.mean()))
    r2 = 1.0 - (float(np.sum(np.square(errors))) / float(denom if denom else 1.0))
    return {
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
    }


def save_artifacts(
    *,
    scaler: StandardScaler,
    category_to_index: dict,
    metadata: dict,
    artifacts_dir: str,
) -> None:
    os.makedirs(artifacts_dir, exist_ok=True)
    joblib.dump(scaler, os.path.join(artifacts_dir, "scaler.pkl"))
    joblib.dump(category_to_index, os.path.join(artifacts_dir, "label_encoders.pkl"))
    with open(os.path.join(artifacts_dir, "model_metadata.json"), "w", encoding="utf-8") as metadata_file:
        json.dump(metadata, metadata_file, indent=2)
