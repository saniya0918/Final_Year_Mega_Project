import os
import sys

import joblib
import numpy as np
import tensorflow as tf
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.model_selection import StratifiedKFold, train_test_split


CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


from model_building.pipeline import (
    AUGMENTED_DATASET_PATH,
    CATEGORICAL_COLS,
    CLEAN_DATASET_PATH,
    HOLDOUT_DATASET_PATH,
    NUMERIC_COLS,
    RAW_DATASET_PATH,
    TARGET_COL,
    UI_CATEGORY_MAP,
    UI_CATEGORY_SPACE,
    build_sample_weights,
    compute_metrics,
    create_holdout_dataset,
    load_clean_dataset,
    make_target_bins,
    prepare_inputs,
    save_artifacts,
    augment_training_data,
)


SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)


def build_sequence_model(category_to_index):
    numeric_input = tf.keras.Input(shape=(len(NUMERIC_COLS), 1), name="numeric_input")
    token_dim = 24

    numeric_tokens = tf.keras.layers.TimeDistributed(
        tf.keras.layers.Dense(token_dim, activation="swish")
    )(numeric_input)

    categorical_inputs = []
    categorical_tokens = []
    for column in CATEGORICAL_COLS:
        inp = tf.keras.Input(shape=(1,), name=f"{column}_input")
        vocab_size = len(category_to_index[column])
        emb = tf.keras.layers.Embedding(
            input_dim=vocab_size,
            output_dim=token_dim,
            name=f"{column}_embedding",
        )(inp)
        categorical_inputs.append(inp)
        categorical_tokens.append(emb)

    sequence_tokens = tf.keras.layers.Concatenate(axis=1)([numeric_tokens] + categorical_tokens)
    x = tf.keras.layers.LayerNormalization()(sequence_tokens)
    x = tf.keras.layers.Bidirectional(
        tf.keras.layers.LSTM(40, return_sequences=True, dropout=0.15, recurrent_dropout=0.0)
    )(x)
    x = tf.keras.layers.Bidirectional(
        tf.keras.layers.GRU(28, return_sequences=True, dropout=0.12, recurrent_dropout=0.0)
    )(x)

    attention_scores = tf.keras.layers.Dense(1, activation="tanh")(x)
    attention_scores = tf.keras.layers.Softmax(axis=1)(attention_scores)
    attention_pooled = tf.keras.layers.Multiply()([x, attention_scores])
    attention_pooled = tf.keras.layers.GlobalAveragePooling1D()(attention_pooled)

    avg_pool = tf.keras.layers.GlobalAveragePooling1D()(x)
    max_pool = tf.keras.layers.GlobalMaxPooling1D()(x)
    x = tf.keras.layers.Concatenate()([attention_pooled, avg_pool, max_pool])
    x = tf.keras.layers.Dense(96, activation="swish")(x)
    x = tf.keras.layers.Dropout(0.18)(x)
    x = tf.keras.layers.Dense(48, activation="swish")(x)
    x = tf.keras.layers.Dropout(0.1)(x)
    output = tf.keras.layers.Dense(1, activation="sigmoid", name="risk_score")(x)

    model = tf.keras.Model(inputs=[numeric_input] + categorical_inputs, outputs=output)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0012),
        loss=tf.keras.losses.Huber(delta=0.08),
        metrics=[
            tf.keras.metrics.MeanAbsoluteError(name="mae"),
            tf.keras.metrics.RootMeanSquaredError(name="rmse"),
        ],
    )
    return model


def run_cv_baselines(train_df):
    full_prepared, _, category_to_index = prepare_inputs(train_df, fit=True)
    X = full_prepared.tabular_matrix
    y = full_prepared.target
    y_bins = make_target_bins(train_df[TARGET_COL])

    candidate_factories = {
        "extra_trees": lambda: ExtraTreesRegressor(
            n_estimators=240,
            min_samples_leaf=2,
            max_features="sqrt",
            random_state=SEED,
            n_jobs=-1,
        ),
        "hist_gradient_boosting": lambda: HistGradientBoostingRegressor(
            learning_rate=0.045,
            max_depth=8,
            max_iter=220,
            min_samples_leaf=20,
            l2_regularization=0.02,
            random_state=SEED,
        ),
    }

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    cv_results = {}
    for name, factory in candidate_factories.items():
        fold_metrics = []
        for train_idx, val_idx in cv.split(X, y_bins):
            model = factory()
            model.fit(X[train_idx], y[train_idx])
            pred = np.clip(model.predict(X[val_idx]), 0.0, 100.0)
            fold_metrics.append(compute_metrics(y[val_idx], pred))

        cv_results[name] = {
            metric_name: float(np.mean([fold[metric_name] for fold in fold_metrics]))
            for metric_name in ["mae", "rmse", "r2"]
        }

    return cv_results, candidate_factories


def main():
    cleaned_df = load_clean_dataset(RAW_DATASET_PATH, save_cleaned=True)
    holdout_df = create_holdout_dataset(cleaned_df, random_state=SEED, size=900)
    stratify_bins = make_target_bins(cleaned_df[TARGET_COL])

    train_val_df, test_df = train_test_split(
        cleaned_df,
        test_size=0.15,
        random_state=SEED,
        stratify=stratify_bins,
    )
    train_bins = make_target_bins(train_val_df[TARGET_COL])
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=0.18,
        random_state=SEED,
        stratify=train_bins,
    )

    augmented_train_df = augment_training_data(train_df, random_state=SEED)

    train_prepared, scaler, category_to_index = prepare_inputs(augmented_train_df, fit=True)
    val_prepared, _, _ = prepare_inputs(val_df, scaler=scaler, category_to_index=category_to_index)
    test_prepared, _, _ = prepare_inputs(test_df, scaler=scaler, category_to_index=category_to_index)
    holdout_prepared, _, _ = prepare_inputs(holdout_df, scaler=scaler, category_to_index=category_to_index)

    sample_weights = build_sample_weights(train_prepared.target)
    sequence_model = build_sequence_model(category_to_index)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5),
    ]

    history = sequence_model.fit(
        [train_prepared.numeric_seq] + train_prepared.categorical_arrays,
        train_prepared.target / 100.0,
        validation_data=([val_prepared.numeric_seq] + val_prepared.categorical_arrays, val_prepared.target / 100.0),
        epochs=24,
        batch_size=96,
        verbose=2,
        callbacks=callbacks,
        sample_weight=sample_weights,
    )

    seq_val_pred = np.clip(
        sequence_model.predict([val_prepared.numeric_seq] + val_prepared.categorical_arrays, verbose=0).reshape(-1) * 100.0,
        0.0,
        100.0,
    )
    seq_test_pred = np.clip(
        sequence_model.predict([test_prepared.numeric_seq] + test_prepared.categorical_arrays, verbose=0).reshape(-1) * 100.0,
        0.0,
        100.0,
    )
    seq_holdout_pred = np.clip(
        sequence_model.predict([holdout_prepared.numeric_seq] + holdout_prepared.categorical_arrays, verbose=0).reshape(-1) * 100.0,
        0.0,
        100.0,
    )
    sequence_metrics = {
        "validation": compute_metrics(val_prepared.target, seq_val_pred),
        "test": compute_metrics(test_prepared.target, seq_test_pred),
        "holdout": compute_metrics(holdout_prepared.target, seq_holdout_pred),
    }

    cv_results, candidate_factories = run_cv_baselines(train_df)

    fitted_tree_models = {}
    val_predictions = {}
    test_predictions = {}
    holdout_predictions = {}
    for name, factory in candidate_factories.items():
        model = factory()
        model.fit(train_prepared.tabular_matrix, train_prepared.target)
        fitted_tree_models[name] = model
        val_predictions[name] = np.clip(model.predict(val_prepared.tabular_matrix), 0.0, 100.0)
        test_predictions[name] = np.clip(model.predict(test_prepared.tabular_matrix), 0.0, 100.0)
        holdout_predictions[name] = np.clip(model.predict(holdout_prepared.tabular_matrix), 0.0, 100.0)

    val_rmse = {"sequence_model": sequence_metrics["validation"]["rmse"]}
    val_rmse.update({name: compute_metrics(val_prepared.target, preds)["rmse"] for name, preds in val_predictions.items()})

    inverse_rmse = {name: 1.0 / value for name, value in val_rmse.items()}
    total_inverse = sum(inverse_rmse.values())
    ensemble_weights = {name: float(weight / total_inverse) for name, weight in inverse_rmse.items()}

    ensemble_val_pred = ensemble_weights["sequence_model"] * seq_val_pred
    ensemble_test_pred = ensemble_weights["sequence_model"] * seq_test_pred
    ensemble_holdout_pred = ensemble_weights["sequence_model"] * seq_holdout_pred
    for name in fitted_tree_models:
        ensemble_val_pred += ensemble_weights[name] * val_predictions[name]
        ensemble_test_pred += ensemble_weights[name] * test_predictions[name]
        ensemble_holdout_pred += ensemble_weights[name] * holdout_predictions[name]

    ensemble_metrics = {
        "validation": compute_metrics(val_prepared.target, ensemble_val_pred),
        "test": compute_metrics(test_prepared.target, ensemble_test_pred),
        "holdout": compute_metrics(holdout_prepared.target, ensemble_holdout_pred),
    }

    models_dir = os.path.join("models")
    artifacts_dir = os.path.join("artifacts")
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(artifacts_dir, exist_ok=True)

    sequence_model.save(os.path.join(models_dir, "risk_sequence_model.keras"))
    joblib.dump(fitted_tree_models, os.path.join(models_dir, "risk_tree_ensemble.pkl"))

    metadata = {
        "raw_dataset_path": RAW_DATASET_PATH,
        "clean_dataset_path": CLEAN_DATASET_PATH,
        "augmented_dataset_path": AUGMENTED_DATASET_PATH,
        "holdout_dataset_path": HOLDOUT_DATASET_PATH,
        "numeric_cols": NUMERIC_COLS,
        "categorical_cols": CATEGORICAL_COLS,
        "ui_category_map": UI_CATEGORY_MAP,
        "ui_category_space": UI_CATEGORY_SPACE,
        "risk_thresholds": {
            "medium_min": 45.0,
            "high_min": 70.0,
        },
        "training": {
            "sequence_epochs_ran": len(history.history.get("loss", [])),
            "sequence_metrics": sequence_metrics,
            "baseline_cv": cv_results,
            "ensemble_weights": ensemble_weights,
            "ensemble_metrics": ensemble_metrics,
        },
        "features": {
            "cleaning": "category normalization, physiological clipping, bmi recompute",
            "engineered_numeric": [
                "OxygenLevel",
                "ECGSpread",
                "ECGMagnitude",
                "SleepDeviation",
                "ComorbidityCount",
                "LifestyleLoad",
                "CardioMetabolicLoad",
                "HeuristicScore",
            ],
        },
    }
    save_artifacts(
        scaler=scaler,
        category_to_index=category_to_index,
        metadata=metadata,
        artifacts_dir=artifacts_dir,
    )

    print("\n[INFO] Clean dataset saved to:", CLEAN_DATASET_PATH)
    print("[INFO] Augmented dataset saved to:", AUGMENTED_DATASET_PATH)
    print("\n[INFO] Baseline cross-validation:")
    for name, metrics in cv_results.items():
        print(f"  - {name}: MAE={metrics['mae']:.3f}, RMSE={metrics['rmse']:.3f}, R2={metrics['r2']:.4f}")

    print("\n[INFO] Sequence model:")
    print(
        f"  Validation MAE={sequence_metrics['validation']['mae']:.3f}, "
        f"RMSE={sequence_metrics['validation']['rmse']:.3f}, "
        f"R2={sequence_metrics['validation']['r2']:.4f}"
    )
    print(
        f"  Test MAE={sequence_metrics['test']['mae']:.3f}, "
        f"RMSE={sequence_metrics['test']['rmse']:.3f}, "
        f"R2={sequence_metrics['test']['r2']:.4f}"
    )
    print(
        f"  Holdout MAE={sequence_metrics['holdout']['mae']:.3f}, "
        f"RMSE={sequence_metrics['holdout']['rmse']:.3f}, "
        f"R2={sequence_metrics['holdout']['r2']:.4f}"
    )

    print("\n[INFO] Final ensemble:")
    print("  Weights:", ensemble_weights)
    print(
        f"  Validation MAE={ensemble_metrics['validation']['mae']:.3f}, "
        f"RMSE={ensemble_metrics['validation']['rmse']:.3f}, "
        f"R2={ensemble_metrics['validation']['r2']:.4f}"
    )
    print(
        f"  Test MAE={ensemble_metrics['test']['mae']:.3f}, "
        f"RMSE={ensemble_metrics['test']['rmse']:.3f}, "
        f"R2={ensemble_metrics['test']['r2']:.4f}"
    )
    print(
        f"  Holdout MAE={ensemble_metrics['holdout']['mae']:.3f}, "
        f"RMSE={ensemble_metrics['holdout']['rmse']:.3f}, "
        f"R2={ensemble_metrics['holdout']['r2']:.4f}"
    )
    print("[INFO] Saved sequence model to models/risk_sequence_model.keras")
    print("[INFO] Saved tree ensemble to models/risk_tree_ensemble.pkl")


if __name__ == "__main__":
    main()
