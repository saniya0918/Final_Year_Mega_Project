import json
import os
import re
import sys

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf


CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from model_building.pipeline import (
    CATEGORICAL_COLS,
    NUMERIC_COLS,
    probability_distribution_from_score,
    prepare_inputs,
    risk_label_from_score,
    engineer_features,
)
from utils.risk import compute_risk_level, compute_risk_score


SEQUENCE_MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "risk_sequence_model.keras")
TREE_MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "risk_tree_ensemble.pkl")
SCALER_PATH = os.path.join(PROJECT_ROOT, "artifacts", "scaler.pkl")
ENCODERS_PATH = os.path.join(PROJECT_ROOT, "artifacts", "label_encoders.pkl")
METADATA_PATH = os.path.join(PROJECT_ROOT, "artifacts", "model_metadata.json")


sequence_model = None
tree_models = {}
scaler = None
category_to_index = None
metadata = {}
ensemble_weights = {}
NEW_PIPELINE_READY = False


def _load_new_pipeline_if_available():
    global sequence_model, tree_models, scaler, category_to_index, metadata, ensemble_weights, NEW_PIPELINE_READY

    required_paths = [SEQUENCE_MODEL_PATH, TREE_MODEL_PATH, SCALER_PATH, ENCODERS_PATH, METADATA_PATH]
    if not all(os.path.exists(path) for path in required_paths):
        NEW_PIPELINE_READY = False
        return False

    if sequence_model is None:
        sequence_model = tf.keras.models.load_model(SEQUENCE_MODEL_PATH, compile=False, safe_mode=False)
        tree_models = joblib.load(TREE_MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        category_to_index = joblib.load(ENCODERS_PATH)
        with open(METADATA_PATH, "r", encoding="utf-8") as metadata_file:
            metadata = json.load(metadata_file)
        ensemble_weights = metadata.get("training", {}).get("ensemble_weights", {})

    NEW_PIPELINE_READY = True
    return True


def _normalize_inference_sample(sample):
    frame = pd.DataFrame([sample])
    engineered = engineer_features(frame, rng_seed=7)
    return engineered.iloc[0].to_dict()


def preprocess_single(sample):
    if not _load_new_pipeline_if_available():
        raise RuntimeError("New prediction pipeline artifacts are not available yet.")
    normalized = _normalize_inference_sample(sample)
    prepared_df = pd.DataFrame([normalized])
    prepared, _, _ = prepare_inputs(prepared_df, scaler=scaler, category_to_index=category_to_index, fit=False)
    return normalized, prepared


def _predict_sequence(prepared):
    pred = sequence_model.predict([prepared.numeric_seq] + prepared.categorical_arrays, verbose=0).reshape(-1)[0]
    return float(np.clip(pred * 100.0, 0.0, 100.0))


def _predict_trees(prepared):
    per_model = {}
    for name, model in tree_models.items():
        per_model[name] = float(np.clip(model.predict(prepared.tabular_matrix)[0], 0.0, 100.0))
    return per_model


def predict(sample):
    heuristic_score = float(compute_risk_score(sample))
    if not _load_new_pipeline_if_available():
        final_score = float(np.clip(heuristic_score, 0.0, 100.0))
        return risk_label_from_score(final_score), 0.55, probability_distribution_from_score(final_score), final_score

    normalized, prepared = preprocess_single(sample)
    sequence_score = _predict_sequence(prepared)
    tree_scores = _predict_trees(prepared)
    heuristic_score = float(compute_risk_score(normalized))

    final_score = ensemble_weights.get("sequence_model", 0.0) * sequence_score
    for name, score in tree_scores.items():
        final_score += ensemble_weights.get(name, 0.0) * score

    if final_score <= 0:
        final_score = sequence_score

    final_score = (0.9 * final_score) + (0.1 * heuristic_score)
    final_score = float(np.clip(final_score, 0.0, 100.0))
    risk_label = risk_label_from_score(final_score)
    probabilities = probability_distribution_from_score(final_score)

    component_values = [sequence_score, heuristic_score] + list(tree_scores.values())
    spread = max(component_values) - min(component_values) if component_values else 0.0
    confidence = float(np.clip(1.0 - (spread / 45.0), 0.45, 0.98))
    return risk_label, confidence, probabilities, final_score


def ask_choice(question, options):
    print(f"\n{question}")
    for index, option in enumerate(options, start=1):
        print(f"  {index}. {option}")
    while True:
        raw = input("Choose an option number: ").strip()
        if raw.isdigit():
            choice = int(raw)
            if 1 <= choice <= len(options):
                return options[choice - 1]
        print("Invalid choice. Please enter one of the listed option numbers.")


def ask_float(question, minimum=None, maximum=None):
    while True:
        raw = input(f"\n{question}: ").strip()
        try:
            value = float(raw)
        except ValueError:
            print("Please enter a valid number.")
            continue
        if minimum is not None and value < minimum:
            print(f"Value cannot be less than {minimum}.")
            continue
        if maximum is not None and value > maximum:
            print(f"Value cannot be more than {maximum}.")
            continue
        return value


def ask_int(question, minimum=None, maximum=None):
    while True:
        raw = input(f"\n{question}: ").strip()
        if not raw.isdigit():
            print("Please enter a whole number.")
            continue
        value = int(raw)
        if minimum is not None and value < minimum:
            print(f"Value cannot be less than {minimum}.")
            continue
        if maximum is not None and value > maximum:
            print(f"Value cannot be more than {maximum}.")
            continue
        return value


def collect_ui_style_sample():
    stress_map = {"Low": 3, "Moderate": 6, "High": 9}

    sample = {
        "Age": ask_int("Enter patient's age", minimum=18, maximum=95),
        "Gender": ask_choice("Select gender", ["Male", "Female", "Other"]),
        "Smoker": ask_choice("Do you smoke?", ["No", "Occasionally", "Yes"]),
        "ActivityLevel": ask_choice("What is your activity level?", ["Sedentary", "Light", "Moderate", "Active"]),
        "Diet": ask_choice("Tell us about your diet?", ["Unhealthy", "Average", "Healthy"]),
        "Alcohol": ask_choice("Do you consume alcohol?", ["Never", "Occasionally", "Regularly", "Daily"]),
        "SleepHours": ask_float("How much hours do you sleep", minimum=3, maximum=12),
        "FamilyHistory": ask_choice("Is your family have heart related problem?", ["No", "Don't know", "Yes"]),
        "HighBP": ask_choice("Do you have high BP problem?", ["No", "Yes"]),
        "Diabetes": ask_choice("Do you have diabetes?", ["No", "Yes"]),
        "HeartDisease": ask_choice("Do you have any other heart related problem?", ["No", "Yes"]),
        "Weight": ask_float("What's your weight in kg", minimum=35, maximum=250),
        "Height": ask_float("What's your height in cm", minimum=135, maximum=250),
        "BloodSugar": ask_float("What is your blood sugar level", minimum=65, maximum=320),
        "HeartRate": ask_int("What is your heart rate", minimum=40, maximum=190),
        "OxygenLevel": ask_float("What is your oxygen level", minimum=84, maximum=100),
    }

    stress_label = ask_choice("What is your stress level?", ["Low", "Moderate", "High"])
    sample["StressLevel"] = stress_map[stress_label]

    height_m = sample["Height"] / 100.0
    sample["BMI"] = round(sample["Weight"] / (height_m * height_m), 2) if height_m > 0 else 0.0
    print(f"\nBMI (calculated from your height and weight): {sample['BMI']}")

    ecg_text = input("\nEnter your ECG reading or report summary: ").strip().lower()
    numbers = re.findall(r"\d+\.?\d*", ecg_text) if ecg_text else []
    sample["ECG_RA"] = float(numbers[0]) if len(numbers) >= 1 else 0.0
    sample["ECG_LA"] = float(numbers[1]) if len(numbers) >= 2 else 0.0
    sample["ECG_RL"] = float(numbers[2]) if len(numbers) >= 3 else 0.0
    return sample


if __name__ == "__main__":
    print("=== CardioClue Standalone Prediction ===")
    print("Answer the same questions used in the app UI.\n")
    sample = collect_ui_style_sample()

    heuristic_score = compute_risk_score(sample)
    heuristic_category = compute_risk_level(sample)
    pred_label, confidence, probs, pred_score = predict(sample)

    print("\n=== Prediction Result ===")
    print(f"Predicted Risk Score: {pred_score:.1f}%")
    print(f"Predicted Risk Category: {pred_label}")
    print(f"Confidence: {confidence:.1%}")

    print("\nReference Heuristic:")
    print(f"Computed Risk Score: {heuristic_score:.1f}/100")
    print(f"Risk Category: {heuristic_category}")

    print("\nProbability Distribution:")
    for category, prob in zip(["Low", "Medium", "High"], probs):
        print(f"  {category} Risk: {prob:.1%}")
