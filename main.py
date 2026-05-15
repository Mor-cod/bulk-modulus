"""
Machine learning workflow for predicting bulk modulus (K_GPa)
for XYZ Heusler compounds.

Run from the project folder with:
    python main.py
"""

from __future__ import annotations

import json
import os
import random
import warnings
from pathlib import Path
from typing import Any

import joblib

MPLCONFIGDIR = Path.cwd() / ".matplotlib"
MPLCONFIGDIR.mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIGDIR))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, cross_val_score, train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

try:
    from xgboost import XGBRegressor
except ImportError:  # pragma: no cover - depends on local environment
    XGBRegressor = None

try:
    from lightgbm import LGBMRegressor
except ImportError:  # pragma: no cover - depends on local environment
    LGBMRegressor = None


RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
N_ITER_SEARCH = 20
CORRELATION_THRESHOLD = 0.95

TARGET_COLUMN = "K_GPa"
FEATURE_COLUMNS = [
    "Z_1",
    "Z_2",
    "Z_3",
    "m_1",
    "m_2",
    "m_3",
    "X_1",
    "X_2",
    "X_3",
    "AR_1",
    "AR_2",
    "AR_3",
    "CR_1",
    "CR_2",
    "CR_3",
    "IE_1",
    "IE_2",
    "IE_3",
    "EA_1",
    "EA_2",
    "EA_3",
    "P_1",
    "P_2",
    "P_3",
    "G_1",
    "G_2",
    "G_3",
    "a0_ang",
]


def find_dataset(project_dir: Path) -> Path:
    """Find the CSV file containing all required feature and target columns."""
    generated_outputs = {"cleaned_dataset.csv", "model_performance_results.csv"}
    csv_files = sorted(
        file for file in project_dir.glob("*.csv") if file.name not in generated_outputs
    )
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {project_dir}")

    best_match: tuple[int, Path] | None = None
    for csv_file in csv_files:
        try:
            header = pd.read_csv(csv_file, nrows=0).columns
        except Exception as exc:  # pragma: no cover - defensive
            warnings.warn(f"Could not read {csv_file.name}: {exc}")
            continue
        header_set = set(header)
        if TARGET_COLUMN not in header_set:
            continue

        feature_overlap = len(set(FEATURE_COLUMNS).intersection(header_set))
        if feature_overlap == len(FEATURE_COLUMNS):
            return csv_file
        if feature_overlap > 0 and (
            best_match is None or feature_overlap > best_match[0]
        ):
            best_match = (feature_overlap, csv_file)

    if best_match is not None:
        warnings.warn(
            f"Using {best_match[1].name} with {best_match[0]} of "
            f"{len(FEATURE_COLUMNS)} expected feature columns."
        )
        return best_match[1]

    available = ", ".join(file.name for file in csv_files)
    raise ValueError(
        "No CSV file contains the required feature and target columns. "
        f"CSV files checked: {available}"
    )


def load_data(csv_path: Path) -> pd.DataFrame:
    """Load the dataset from CSV."""
    return pd.read_csv(csv_path)


def inspect_dataset(df: pd.DataFrame, output_path: Path) -> None:
    """Print and save a concise dataset inspection report."""
    report: dict[str, Any] = {
        "shape": df.shape,
        "columns": list(df.columns),
        "missing_values": df.isna().sum().to_dict(),
        "duplicated_rows": int(df.duplicated().sum()),
        "data_types": {column: str(dtype) for column, dtype in df.dtypes.items()},
        "basic_statistics": json.loads(df.describe(include="all").to_json()),
    }

    print("\nDataset inspection")
    print("------------------")
    print(f"Shape: {report['shape']}")
    print(f"Columns: {report['columns']}")
    print(f"Duplicated rows: {report['duplicated_rows']}")
    print("\nMissing values:")
    print(df.isna().sum())
    print("\nData types:")
    print(df.dtypes)
    print("\nBasic statistics:")
    print(df.describe(include="all"))

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)


def get_available_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return expected feature columns present in the loaded dataset."""
    available_features = [column for column in FEATURE_COLUMNS if column in df.columns]
    missing_features = [column for column in FEATURE_COLUMNS if column not in df.columns]

    if missing_features:
        warnings.warn(
            "The following expected feature columns are missing and will be skipped: "
            f"{missing_features}"
        )
    if not available_features:
        raise ValueError("No expected feature columns are available in the dataset.")
    if TARGET_COLUMN in available_features:
        raise RuntimeError(f"Target leakage detected: {TARGET_COLUMN} is in features.")

    return available_features


def save_correlation_heatmap(df: pd.DataFrame, figures_dir: Path) -> None:
    """Save a publication-quality Pearson correlation heatmap for numeric data."""
    numeric_df = df.copy()
    for column in numeric_df.columns:
        numeric_df[column] = pd.to_numeric(numeric_df[column], errors="coerce")
    numeric_df = numeric_df.dropna(axis=1, how="all")

    correlation_matrix = numeric_df.corr(method="pearson", numeric_only=True)
    if correlation_matrix.empty:
        warnings.warn("No numeric columns available for correlation heatmap.")
        return

    mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))
    plt.figure(figsize=(18, 15), dpi=300)
    heatmap = sns.heatmap(
        correlation_matrix,
        mask=mask,
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.35,
        linecolor="white",
        cbar_kws={"shrink": 0.82, "label": "Pearson correlation coefficient"},
    )
    heatmap.set_title("Pearson Correlation Heatmap", fontsize=20, pad=18)
    heatmap.set_xticklabels(heatmap.get_xticklabels(), rotation=45, ha="right", fontsize=9)
    heatmap.set_yticklabels(heatmap.get_yticklabels(), rotation=0, fontsize=9)
    heatmap.figure.axes[-1].yaxis.label.set_size(12)
    plt.tight_layout()
    plt.savefig(figures_dir / "correlation_heatmap.png", bbox_inches="tight")
    plt.close()


def clean_data(df: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    """Remove duplicates and coerce required feature and target columns to numeric."""
    missing_required = sorted(set(feature_columns + [TARGET_COLUMN]) - set(df.columns))
    if missing_required:
        raise ValueError(f"Missing required columns: {missing_required}")

    cleaned = df.drop_duplicates().copy()
    numeric_columns = feature_columns + [TARGET_COLUMN]
    for column in numeric_columns:
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")

    target_missing = cleaned[TARGET_COLUMN].isna().sum()
    if target_missing:
        warnings.warn(f"Removing {target_missing} rows with missing target values.")
        cleaned = cleaned.dropna(subset=[TARGET_COLUMN])

    return cleaned


def remove_highly_correlated_features(
    cleaned_df: pd.DataFrame,
    feature_columns: list[str],
    output_path: Path,
    threshold: float = CORRELATION_THRESHOLD,
) -> tuple[list[str], list[str]]:
    """Remove one feature from each pair with absolute correlation above threshold."""
    feature_corr = cleaned_df[feature_columns].corr(method="pearson").abs()
    upper_triangle = feature_corr.where(
        np.triu(np.ones(feature_corr.shape), k=1).astype(bool)
    )
    removed_features = [
        column for column in upper_triangle.columns if any(upper_triangle[column] > threshold)
    ]
    final_features = [column for column in feature_columns if column not in removed_features]

    with output_path.open("w", encoding="utf-8") as file:
        if removed_features:
            file.write("\n".join(removed_features))
            file.write("\n")
        else:
            file.write("No features removed.\n")

    print(
        f"\nRemoved {len(removed_features)} highly correlated features "
        f"using abs(Pearson r) > {threshold}:"
    )
    if removed_features:
        for feature in removed_features:
            print(f"  - {feature}")
    else:
        print("  None")

    return final_features, removed_features


def save_final_feature_list(feature_columns: list[str], output_path: Path) -> None:
    """Save the final model-input feature list."""
    with output_path.open("w", encoding="utf-8") as file:
        file.write("\n".join(feature_columns))
        file.write("\n")


def make_preprocessor(scale_features: bool, feature_columns: list[str]) -> ColumnTransformer:
    """Build preprocessing transformer with median imputation and optional scaling."""
    steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_features:
        steps.append(("scaler", StandardScaler()))

    return ColumnTransformer(
        transformers=[("numeric", Pipeline(steps), feature_columns)],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_model_spaces(feature_columns: list[str]) -> dict[str, tuple[Pipeline, dict[str, list[Any]]]]:
    """Define models and hyperparameter search spaces."""
    model_spaces: dict[str, tuple[Pipeline, dict[str, list[Any]]]] = {}

    def add_model(
        name: str,
        estimator: Any,
        scale_features: bool,
        param_grid: dict[str, list[Any]],
    ) -> None:
        model_spaces[name] = (
            Pipeline(
                steps=[
                    ("preprocess", make_preprocessor(scale_features, feature_columns)),
                    ("model", estimator),
                ]
            ),
            param_grid,
        )

    add_model(
        "GBDT",
        GradientBoostingRegressor(random_state=RANDOM_STATE),
        False,
        {
            "model__n_estimators": [100, 200, 400],
            "model__learning_rate": [0.01, 0.05, 0.1],
            "model__max_depth": [2, 3, 4],
            "model__subsample": [0.8, 1.0],
            "model__min_samples_leaf": [1, 3, 5],
        },
    )

    if XGBRegressor is not None:
        add_model(
            "XGBoost",
            XGBRegressor(
                objective="reg:squarederror",
                random_state=RANDOM_STATE,
                n_jobs=1,
                verbosity=0,
            ),
            False,
            {
                "model__n_estimators": [100, 200, 400],
                "model__learning_rate": [0.01, 0.05, 0.1],
                "model__max_depth": [2, 3, 5],
                "model__subsample": [0.8, 1.0],
                "model__colsample_bytree": [0.8, 1.0],
                "model__reg_lambda": [0.1, 1.0, 10.0],
            },
        )
    else:
        warnings.warn("xgboost is not installed. Skipping XGBoost.")

    add_model(
        "Random Forest",
        RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=1),
        False,
        {
            "model__n_estimators": [200, 500, 800],
            "model__max_depth": [None, 5, 10, 20],
            "model__min_samples_split": [2, 5, 10],
            "model__min_samples_leaf": [1, 2, 4],
            "model__max_features": ["sqrt", 0.6, 1.0],
        },
    )

    if LGBMRegressor is not None:
        add_model(
            "LightGBM",
            LGBMRegressor(random_state=RANDOM_STATE, n_jobs=1, verbose=-1),
            False,
            {
                "model__n_estimators": [100, 200, 400],
                "model__learning_rate": [0.01, 0.05, 0.1],
                "model__num_leaves": [15, 31, 63],
                "model__max_depth": [-1, 3, 5, 10],
                "model__subsample": [0.8, 1.0],
                "model__colsample_bytree": [0.8, 1.0],
            },
        )
    else:
        warnings.warn("lightgbm is not installed. Skipping LightGBM.")

    add_model(
        "SVR RBF",
        SVR(kernel="rbf"),
        True,
        {
            "model__C": [1, 10, 100, 500],
            "model__gamma": ["scale", "auto", 0.01, 0.1],
            "model__epsilon": [0.01, 0.1, 1.0],
        },
    )

    add_model(
        "SVR Linear",
        SVR(kernel="linear"),
        True,
        {
            "model__C": [0.1, 1, 10, 100],
            "model__epsilon": [0.01, 0.1, 1.0],
        },
    )

    add_model(
        "SVR Polynomial",
        SVR(kernel="poly"),
        True,
        {
            "model__C": [0.1, 1, 10, 100],
            "model__degree": [2, 3, 4],
            "model__gamma": ["scale", "auto"],
            "model__epsilon": [0.01, 0.1, 1.0],
        },
    )

    add_model(
        "Lasso",
        Lasso(random_state=RANDOM_STATE, max_iter=20000),
        True,
        {"model__alpha": [0.0001, 0.001, 0.01, 0.1, 1.0, 10.0]},
    )

    add_model(
        "Ridge",
        Ridge(random_state=RANDOM_STATE),
        True,
        {"model__alpha": [0.01, 0.1, 1.0, 10.0, 100.0, 500.0]},
    )

    add_model(
        "Neural Network",
        MLPRegressor(random_state=RANDOM_STATE, max_iter=2000, early_stopping=True),
        True,
        {
            "model__hidden_layer_sizes": [(64,), (128,), (64, 32), (128, 64)],
            "model__activation": ["relu", "tanh"],
            "model__alpha": [0.0001, 0.001, 0.01],
            "model__learning_rate_init": [0.0005, 0.001, 0.005],
        },
    )

    return model_spaces


def rmse_score(y_true: pd.Series, y_pred: np.ndarray) -> float:
    """Return root mean squared error in a version-compatible way."""
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def train_and_evaluate_models(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    feature_columns: list[str],
) -> tuple[pd.DataFrame, dict[str, Pipeline], dict[str, np.ndarray]]:
    """Tune models, evaluate test performance, and collect predictions."""
    results: list[dict[str, Any]] = []
    trained_models: dict[str, Pipeline] = {}
    predictions: dict[str, np.ndarray] = {}

    for model_name, (pipeline, param_grid) in build_model_spaces(feature_columns).items():
        print(f"\nTraining and tuning {model_name}...")

        search = RandomizedSearchCV(
            estimator=pipeline,
            param_distributions=param_grid,
            n_iter=min(N_ITER_SEARCH, max(1, np.prod([len(v) for v in param_grid.values()]))),
            scoring="r2",
            cv=CV_FOLDS,
            random_state=RANDOM_STATE,
            n_jobs=1,
            refit=True,
            verbose=1,
        )
        search.fit(X_train, y_train)

        best_model = search.best_estimator_
        y_pred = best_model.predict(X_test)

        cv_scores = cross_val_score(
            clone(best_model),
            X_train,
            y_train,
            scoring="r2",
            cv=CV_FOLDS,
            n_jobs=1,
        )

        result = {
            "model": model_name,
            "test_R2": r2_score(y_test, y_pred),
            "test_RMSE": rmse_score(y_test, y_pred),
            "test_MAE": mean_absolute_error(y_test, y_pred),
            "cv_R2_mean": float(np.mean(cv_scores)),
            "cv_R2_std": float(np.std(cv_scores)),
            "best_params": json.dumps(search.best_params_),
        }

        results.append(result)
        trained_models[model_name] = best_model
        predictions[model_name] = y_pred

        print(
            f"{model_name}: R2={result['test_R2']:.4f}, "
            f"RMSE={result['test_RMSE']:.4f}, MAE={result['test_MAE']:.4f}, "
            f"CV R2={result['cv_R2_mean']:.4f} +/- {result['cv_R2_std']:.4f}"
        )

    results_df = pd.DataFrame(results).sort_values(by="test_R2", ascending=False)
    return results_df, trained_models, predictions


def save_prediction_plots(
    y_test: pd.Series,
    predictions: dict[str, np.ndarray],
    figures_dir: Path,
) -> None:
    """Save predicted-vs-actual and residual plots for each model."""
    for model_name, y_pred in predictions.items():
        safe_name = model_name.lower().replace(" ", "_")
        residuals = y_test - y_pred

        plt.figure(figsize=(6.5, 5.5), dpi=300)
        sns.scatterplot(x=y_test, y=y_pred, s=45, edgecolor="black", alpha=0.8)
        min_value = min(float(np.min(y_test)), float(np.min(y_pred)))
        max_value = max(float(np.max(y_test)), float(np.max(y_pred)))
        plt.plot([min_value, max_value], [min_value, max_value], "r--", linewidth=1.5)
        plt.xlabel("Actual K_GPa")
        plt.ylabel("Predicted K_GPa")
        plt.title(f"{model_name}: Predicted vs Actual")
        plt.tight_layout()
        plt.savefig(figures_dir / f"{safe_name}_predicted_vs_actual.png")
        plt.close()

        plt.figure(figsize=(6.5, 5.5), dpi=300)
        sns.scatterplot(x=y_pred, y=residuals, s=45, edgecolor="black", alpha=0.8)
        plt.axhline(0, color="red", linestyle="--", linewidth=1.5)
        plt.xlabel("Predicted K_GPa")
        plt.ylabel("Residuals")
        plt.title(f"{model_name}: Residual Plot")
        plt.tight_layout()
        plt.savefig(figures_dir / f"{safe_name}_residuals.png")
        plt.close()


def save_metric_comparison_plots(results_df: pd.DataFrame, figures_dir: Path) -> None:
    """Save bar charts comparing R2, RMSE, and MAE for all models."""
    metric_labels = {
        "test_R2": "R2",
        "test_RMSE": "RMSE",
        "test_MAE": "MAE",
    }

    for metric, label in metric_labels.items():
        plt.figure(figsize=(9.5, 5.5), dpi=300)
        plot_df = results_df.sort_values(metric, ascending=(metric != "test_R2"))
        sns.barplot(data=plot_df, x="model", y=metric, palette="viridis", hue="model", legend=False)
        plt.xlabel("Model")
        plt.ylabel(label)
        plt.title(f"Model Comparison: {label}")
        plt.xticks(rotation=35, ha="right")
        plt.tight_layout()
        plt.savefig(figures_dir / f"model_comparison_{label.lower()}.png")
        plt.close()

    melted = results_df.melt(
        id_vars="model",
        value_vars=["test_R2", "test_RMSE", "test_MAE"],
        var_name="metric",
        value_name="value",
    )
    melted["metric"] = melted["metric"].map(metric_labels)
    grid = sns.catplot(
        data=melted,
        x="model",
        y="value",
        col="metric",
        kind="bar",
        sharey=False,
        height=4.2,
        aspect=1.05,
        palette="viridis",
        hue="model",
        legend=False,
    )
    grid.set_axis_labels("Model", "Value")
    grid.set_titles("{col_name}")
    for axis in grid.axes.flat:
        axis.tick_params(axis="x", rotation=45)
        for label in axis.get_xticklabels():
            label.set_horizontalalignment("right")
    plt.tight_layout()
    grid.savefig(figures_dir / "model_comparison_all_metrics.png", dpi=300)
    plt.close("all")


def save_feature_importance_plots(
    trained_models: dict[str, Pipeline],
    figures_dir: Path,
    feature_columns: list[str],
    top_n: int = 20,
) -> None:
    """Save feature importance plots for tree-based models that expose importances."""
    for model_name, pipeline in trained_models.items():
        estimator = pipeline.named_steps["model"]
        if not hasattr(estimator, "feature_importances_"):
            continue

        importances = estimator.feature_importances_
        importance_df = (
            pd.DataFrame({"feature": feature_columns, "importance": importances})
            .sort_values("importance", ascending=False)
            .head(top_n)
        )

        safe_name = model_name.lower().replace(" ", "_")
        plt.figure(figsize=(7.5, 6.5), dpi=300)
        sns.barplot(
            data=importance_df,
            x="importance",
            y="feature",
            palette="mako",
            hue="feature",
            legend=False,
        )
        plt.xlabel("Feature Importance")
        plt.ylabel("Feature")
        plt.title(f"{model_name}: Top {top_n} Feature Importances")
        plt.tight_layout()
        plt.savefig(figures_dir / f"{safe_name}_feature_importance.png")
        plt.close()


def main() -> None:
    """Run the complete ML workflow."""
    random.seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)

    project_dir = Path.cwd()
    figures_dir = project_dir / "figures"
    figures_dir.mkdir(exist_ok=True)

    csv_path = find_dataset(project_dir)
    print(f"Using dataset: {csv_path.name}")

    raw_df = load_data(csv_path)
    inspect_dataset(raw_df, project_dir / "dataset_inspection.json")
    save_correlation_heatmap(raw_df, figures_dir)
    print(f"Saved correlation heatmap to {figures_dir / 'correlation_heatmap.png'}")

    available_feature_columns = get_available_feature_columns(raw_df)
    cleaned_df = clean_data(raw_df, available_feature_columns)
    final_feature_columns, _ = remove_highly_correlated_features(
        cleaned_df,
        available_feature_columns,
        project_dir / "removed_correlated_features.txt",
    )
    save_final_feature_list(final_feature_columns, project_dir / "final_feature_list.txt")
    if TARGET_COLUMN in final_feature_columns:
        raise RuntimeError(f"Target leakage detected: {TARGET_COLUMN} is in feature columns.")

    cleaned_output = cleaned_df[final_feature_columns + [TARGET_COLUMN]].copy()
    cleaned_output.to_csv(project_dir / "cleaned_dataset.csv", index=False)
    print(f"Saved cleaned reduced dataset to {project_dir / 'cleaned_dataset.csv'}")
    print(f"Using {len(final_feature_columns)} final features for model training.")

    X = cleaned_df[final_feature_columns]
    y = cleaned_df[TARGET_COLUMN]
    if TARGET_COLUMN in X.columns:
        raise RuntimeError(f"Target leakage detected: {TARGET_COLUMN} is in X.")
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )

    results_df, trained_models, predictions = train_and_evaluate_models(
        X_train,
        X_test,
        y_train,
        y_test,
        final_feature_columns,
    )

    results_path = project_dir / "model_performance_results.csv"
    results_df.to_csv(results_path, index=False)
    print(f"\nSaved model performance results to {results_path}")

    save_prediction_plots(y_test, predictions, figures_dir)
    save_metric_comparison_plots(results_df, figures_dir)
    save_feature_importance_plots(trained_models, figures_dir, final_feature_columns)
    print(f"Saved figures to {figures_dir}")

    best_model_name = results_df.iloc[0]["model"]
    best_model = trained_models[best_model_name]
    best_model_path = project_dir / "best_model.pkl"
    joblib.dump(best_model, best_model_path)
    print(f"Saved best model ({best_model_name}) to {best_model_path}")


if __name__ == "__main__":
    warnings.filterwarnings("default")
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    warnings.filterwarnings("ignore", message="X does not have valid feature names.*")
    main()
