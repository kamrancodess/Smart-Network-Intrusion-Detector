from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlretrieve

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

try:
    import seaborn as sns
except ModuleNotFoundError:  # The project still runs before requirements are installed.
    sns = None


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_ROOT / "dataset"
MODEL_DIR = PROJECT_ROOT / "models"
VISUAL_DIR = PROJECT_ROOT / "visuals"
TRAIN_PATH = DATASET_DIR / "KDDTrain_20Percent.txt"
TEST_PATH = DATASET_DIR / "KDDTest.txt"
PROCESSED_PATH = DATASET_DIR / "processed_nsl_kdd.csv"
TRAIN_URL = "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain%2B_20Percent.txt"
TEST_URL = "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTest%2B.txt"
TARGET = "is_intrusion"


NSL_KDD_COLUMNS = [
    "duration",
    "protocol_type",
    "service",
    "flag",
    "src_bytes",
    "dst_bytes",
    "land",
    "wrong_fragment",
    "urgent",
    "hot",
    "num_failed_logins",
    "logged_in",
    "num_compromised",
    "root_shell",
    "su_attempted",
    "num_root",
    "num_file_creations",
    "num_shells",
    "num_access_files",
    "num_outbound_cmds",
    "is_host_login",
    "is_guest_login",
    "count",
    "srv_count",
    "serror_rate",
    "srv_serror_rate",
    "rerror_rate",
    "srv_rerror_rate",
    "same_srv_rate",
    "diff_srv_rate",
    "srv_diff_host_rate",
    "dst_host_count",
    "dst_host_srv_count",
    "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate",
    "dst_host_srv_serror_rate",
    "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate",
    "attack_type",
    "difficulty",
]


DOS_ATTACKS = {
    "back",
    "land",
    "neptune",
    "pod",
    "smurf",
    "teardrop",
    "mailbomb",
    "apache2",
    "processtable",
    "udpstorm",
}
PROBE_ATTACKS = {"ipsweep", "nmap", "portsweep", "satan", "mscan", "saint"}
R2L_ATTACKS = {
    "ftp_write",
    "guess_passwd",
    "imap",
    "multihop",
    "phf",
    "spy",
    "warezclient",
    "warezmaster",
    "sendmail",
    "named",
    "snmpgetattack",
    "snmpguess",
    "xlock",
    "xsnoop",
    "worm",
}
U2R_ATTACKS = {
    "buffer_overflow",
    "loadmodule",
    "perl",
    "rootkit",
    "httptunnel",
    "ps",
    "sqlattack",
    "xterm",
}


@dataclass(frozen=True)
class FeatureSpec:
    numeric_features: list[str]
    categorical_features: list[str]
    target: str = TARGET


def attack_category(attack_type: str) -> str:
    attack_type = str(attack_type).strip()
    if attack_type == "normal":
        return "normal"
    if attack_type in DOS_ATTACKS:
        return "dos"
    if attack_type in PROBE_ATTACKS:
        return "probe"
    if attack_type in R2L_ATTACKS:
        return "r2l"
    if attack_type in U2R_ATTACKS:
        return "u2r"
    return "other_attack"


def download_dataset() -> None:
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    if not TRAIN_PATH.exists():
        print("Downloading NSL-KDD 20% training set...")
        urlretrieve(TRAIN_URL, TRAIN_PATH)
    if not TEST_PATH.exists():
        print("Downloading NSL-KDD test set...")
        urlretrieve(TEST_URL, TEST_PATH)


def generate_fallback_sample(path: Path, rows: int = 1200) -> Path:
    rng = np.random.default_rng(42)
    protocols = np.array(["tcp", "udp", "icmp"])
    services = np.array(["http", "private", "ftp_data", "smtp", "domain_u", "eco_i"])
    flags = np.array(["SF", "REJ", "S0", "RSTR"])

    protocol = rng.choice(protocols, rows, p=[0.65, 0.25, 0.10])
    service = rng.choice(services, rows)
    flag = rng.choice(flags, rows, p=[0.62, 0.15, 0.18, 0.05])
    attack = ((flag != "SF") | (service == "private") | (protocol == "icmp")).astype(int)
    attack = np.where(rng.random(rows) < 0.12, 1 - attack, attack)

    data = pd.DataFrame(
        {
            "duration": rng.exponential(2.0, rows).round().astype(int),
            "protocol_type": protocol,
            "service": service,
            "flag": flag,
            "src_bytes": np.where(attack, rng.integers(0, 600, rows), rng.integers(80, 2500, rows)),
            "dst_bytes": np.where(attack, rng.integers(0, 400, rows), rng.integers(80, 4000, rows)),
            "land": 0,
            "wrong_fragment": np.where(attack, rng.binomial(1, 0.08, rows), 0),
            "urgent": 0,
            "hot": np.where(attack, rng.integers(0, 5, rows), rng.integers(0, 2, rows)),
            "num_failed_logins": np.where(attack, rng.integers(0, 5, rows), rng.binomial(1, 0.02, rows)),
            "logged_in": np.where(attack, rng.binomial(1, 0.15, rows), rng.binomial(1, 0.65, rows)),
            "num_compromised": np.where(attack, rng.integers(0, 3, rows), 0),
            "root_shell": np.where(attack, rng.binomial(1, 0.03, rows), 0),
            "su_attempted": 0,
            "num_root": np.where(attack, rng.integers(0, 2, rows), 0),
            "num_file_creations": np.where(attack, rng.integers(0, 3, rows), 0),
            "num_shells": 0,
            "num_access_files": 0,
            "num_outbound_cmds": 0,
            "is_host_login": 0,
            "is_guest_login": np.where(attack, rng.binomial(1, 0.08, rows), 0),
            "count": np.where(attack, rng.integers(80, 260, rows), rng.integers(1, 80, rows)),
            "srv_count": np.where(attack, rng.integers(1, 40, rows), rng.integers(1, 80, rows)),
            "serror_rate": np.where(attack, rng.uniform(0.35, 1.0, rows), rng.uniform(0, 0.15, rows)),
            "srv_serror_rate": np.where(attack, rng.uniform(0.35, 1.0, rows), rng.uniform(0, 0.15, rows)),
            "rerror_rate": np.where(attack, rng.uniform(0.10, 0.8, rows), rng.uniform(0, 0.08, rows)),
            "srv_rerror_rate": np.where(attack, rng.uniform(0.10, 0.8, rows), rng.uniform(0, 0.08, rows)),
            "same_srv_rate": np.where(attack, rng.uniform(0, 0.45, rows), rng.uniform(0.55, 1.0, rows)),
            "diff_srv_rate": np.where(attack, rng.uniform(0.15, 0.85, rows), rng.uniform(0, 0.20, rows)),
            "srv_diff_host_rate": rng.uniform(0, 0.4, rows),
            "dst_host_count": rng.integers(1, 255, rows),
            "dst_host_srv_count": np.where(attack, rng.integers(1, 80, rows), rng.integers(80, 255, rows)),
            "dst_host_same_srv_rate": np.where(attack, rng.uniform(0, 0.35, rows), rng.uniform(0.55, 1.0, rows)),
            "dst_host_diff_srv_rate": np.where(attack, rng.uniform(0.25, 0.95, rows), rng.uniform(0, 0.25, rows)),
            "dst_host_same_src_port_rate": rng.uniform(0, 1, rows),
            "dst_host_srv_diff_host_rate": rng.uniform(0, 0.5, rows),
            "dst_host_serror_rate": np.where(attack, rng.uniform(0.25, 1, rows), rng.uniform(0, 0.1, rows)),
            "dst_host_srv_serror_rate": np.where(attack, rng.uniform(0.25, 1, rows), rng.uniform(0, 0.1, rows)),
            "dst_host_rerror_rate": np.where(attack, rng.uniform(0.10, 0.8, rows), rng.uniform(0, 0.08, rows)),
            "dst_host_srv_rerror_rate": np.where(attack, rng.uniform(0.10, 0.8, rows), rng.uniform(0, 0.08, rows)),
            "attack_type": np.where(attack, rng.choice(["neptune", "satan", "guess_passwd"], rows), "normal"),
            "difficulty": rng.integers(1, 22, rows),
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(path, header=False, index=False)
    return path


def load_nsl_kdd(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, names=NSL_KDD_COLUMNS)


def load_raw_data(auto_download: bool = True) -> pd.DataFrame:
    if auto_download and (not TRAIN_PATH.exists() or not TEST_PATH.exists()):
        try:
            download_dataset()
        except Exception as exc:
            print(f"Dataset download failed: {exc}")
            print("Using a generated fallback sample so the project remains runnable.")
            generate_fallback_sample(DATASET_DIR / "sample_nsl_kdd.csv")

    data_path = TRAIN_PATH if TRAIN_PATH.exists() else DATASET_DIR / "sample_nsl_kdd.csv"
    if not data_path.exists():
        generate_fallback_sample(data_path)
    return load_nsl_kdd(data_path)


def clean_and_engineer_features(raw_df: pd.DataFrame) -> pd.DataFrame:
    df = raw_df.copy()
    df = df.replace(["?", "NA", "N/A", "", "null"], np.nan).drop_duplicates()

    for column in df.columns:
        if column not in {"protocol_type", "service", "flag", "attack_type"}:
            df[column] = pd.to_numeric(df[column], errors="coerce")

    numeric_columns = df.select_dtypes(include=[np.number]).columns
    df[numeric_columns] = df[numeric_columns].fillna(df[numeric_columns].median())
    for column in ["protocol_type", "service", "flag", "attack_type"]:
        df[column] = df[column].fillna(df[column].mode()[0]).astype(str)

    df["attack_category"] = df["attack_type"].map(attack_category)
    df[TARGET] = (df["attack_type"] != "normal").astype(int)
    df["traffic_status"] = np.where(df[TARGET] == 1, "Potential Intrusion", "Normal Traffic")
    df["bytes_total"] = df["src_bytes"] + df["dst_bytes"]
    df["bytes_ratio"] = df["src_bytes"] / (df["dst_bytes"] + 1)
    df["login_risk"] = df["num_failed_logins"] + df["is_guest_login"] + (1 - df["logged_in"])
    df["error_rate_total"] = df["serror_rate"] + df["rerror_rate"]
    return df.reset_index(drop=True)


def get_feature_spec(df: pd.DataFrame) -> FeatureSpec:
    categorical_features = ["protocol_type", "service", "flag"]
    excluded = {"attack_type", "attack_category", "traffic_status", "difficulty", TARGET}
    numeric_features = [
        column for column in df.select_dtypes(include=[np.number]).columns if column not in excluded
    ]
    return FeatureSpec(numeric_features=numeric_features, categorical_features=categorical_features)


def build_preprocessor(spec: FeatureSpec) -> ColumnTransformer:
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, spec.numeric_features),
            ("cat", categorical_pipeline, spec.categorical_features),
        ]
    )


def build_classifiers(spec: FeatureSpec) -> dict[str, Pipeline]:
    return {
        "Logistic Regression": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(spec)),
                ("model", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
            ]
        ),
        "Decision Tree": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(spec)),
                ("model", DecisionTreeClassifier(max_depth=16, class_weight="balanced", random_state=42)),
            ]
        ),
        "Random Forest": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(spec)),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=120,
                        max_depth=18,
                        min_samples_leaf=2,
                        class_weight="balanced",
                        random_state=42,
                        n_jobs=1,
                    ),
                ),
            ]
        ),
        "K-Nearest Neighbors": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(spec)),
                ("model", KNeighborsClassifier(n_neighbors=5)),
            ]
        ),
    }


def evaluate_classifier(name: str, model: Pipeline, x_test: pd.DataFrame, y_test: pd.Series) -> dict[str, float | str]:
    predictions = model.predict(x_test)
    return {
        "model": name,
        "Accuracy": round(accuracy_score(y_test, predictions), 4),
        "Precision": round(precision_score(y_test, predictions), 4),
        "Recall": round(recall_score(y_test, predictions), 4),
        "F1-score": round(f1_score(y_test, predictions), 4),
    }


def train_models(df: pd.DataFrame) -> tuple[dict[str, Pipeline], pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, FeatureSpec]:
    spec = get_feature_spec(df)
    x = df[spec.numeric_features + spec.categorical_features]
    y = df[TARGET]
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42,
    )

    models = build_classifiers(spec)
    metrics = []
    for name, model in models.items():
        model.fit(x_train, y_train)
        metrics.append(evaluate_classifier(name, model, x_test, y_test))

    return models, pd.DataFrame(metrics), x_test, y_test, spec


def train_anomaly_detector(df: pd.DataFrame, spec: FeatureSpec) -> Pipeline:
    normal_df = df[df[TARGET] == 0]
    x_normal = normal_df[spec.numeric_features + spec.categorical_features]
    anomaly_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(spec)),
            ("model", IsolationForest(contamination=0.08, random_state=42)),
        ]
    )
    anomaly_pipeline.fit(x_normal)
    return anomaly_pipeline


def get_feature_names(model: Pipeline, spec: FeatureSpec) -> list[str]:
    preprocessor = model.named_steps["preprocessor"]
    categorical_names = (
        preprocessor.named_transformers_["cat"]
        .named_steps["onehot"]
        .get_feature_names_out(spec.categorical_features)
        .tolist()
    )
    return spec.numeric_features + categorical_names


def plot_attack_distribution(df: pd.DataFrame) -> None:
    counts = df["attack_category"].value_counts()
    fig, ax = plt.subplots(figsize=(8, 5))
    if sns:
        sns.barplot(x=counts.index, y=counts.values, ax=ax, palette="viridis", hue=counts.index, legend=False)
    else:
        ax.bar(counts.index, counts.values, color=["#2563eb", "#dc2626", "#f59e0b", "#7c3aed", "#059669"])
    ax.set_title("Attack Category Distribution")
    ax.set_xlabel("Traffic category")
    ax.set_ylabel("Connection count")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(VISUAL_DIR / "attack_distribution.png", dpi=160)
    plt.close(fig)


def plot_normal_vs_malicious(df: pd.DataFrame) -> None:
    counts = df["traffic_status"].value_counts()
    fig, ax = plt.subplots(figsize=(6, 5))
    colors = ["#059669" if label == "Normal Traffic" else "#dc2626" for label in counts.index]
    ax.pie(counts.values, labels=counts.index, autopct="%1.1f%%", colors=colors, startangle=90)
    ax.set_title("Normal vs Potential Intrusion Traffic")
    fig.tight_layout()
    fig.savefig(VISUAL_DIR / "normal_vs_malicious.png", dpi=160)
    plt.close(fig)


def plot_feature_importance(model: Pipeline, spec: FeatureSpec) -> None:
    estimator = model.named_steps["model"]
    if not hasattr(estimator, "feature_importances_"):
        return
    names = get_feature_names(model, spec)
    importances = pd.Series(estimator.feature_importances_, index=names).sort_values(ascending=False).head(15)
    fig, ax = plt.subplots(figsize=(9, 6))
    if sns:
        sns.barplot(x=importances.values, y=importances.index, ax=ax, color="#2563eb")
    else:
        ax.barh(importances.index[::-1], importances.values[::-1], color="#2563eb")
    ax.set_title("Top Intrusion Detection Feature Importance")
    ax.set_xlabel("Importance")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(VISUAL_DIR / "feature_importance.png", dpi=160)
    plt.close(fig)


def plot_prediction_comparison(metrics: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    plot_df = metrics.set_index("model")[["Accuracy", "Precision", "Recall", "F1-score"]]
    plot_df.plot(kind="bar", ax=ax, width=0.78)
    ax.set_title("Model Performance Comparison")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.tick_params(axis="x", rotation=25)
    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(VISUAL_DIR / "prediction_comparison.png", dpi=160)
    plt.close(fig)


def plot_confusion_matrix(model: Pipeline, x_test: pd.DataFrame, y_test: pd.Series) -> None:
    predictions = model.predict(x_test)
    matrix = confusion_matrix(y_test, predictions)
    fig, ax = plt.subplots(figsize=(6, 5))
    if sns:
        sns.heatmap(
            matrix,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["Normal", "Intrusion"],
            yticklabels=["Normal", "Intrusion"],
            ax=ax,
        )
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("Actual label")
    else:
        ConfusionMatrixDisplay(
            confusion_matrix=matrix,
            display_labels=["Normal", "Intrusion"],
        ).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Confusion Matrix Heatmap")
    fig.tight_layout()
    fig.savefig(VISUAL_DIR / "confusion_matrix.png", dpi=160)
    plt.close(fig)


def create_visualizations(
    df: pd.DataFrame,
    metrics: pd.DataFrame,
    best_model: Pipeline,
    importance_model: Pipeline,
    x_test: pd.DataFrame,
    y_test: pd.Series,
    spec: FeatureSpec,
) -> None:
    VISUAL_DIR.mkdir(parents=True, exist_ok=True)
    plot_attack_distribution(df)
    plot_normal_vs_malicious(df)
    plot_feature_importance(importance_model, spec)
    plot_prediction_comparison(metrics)
    plot_confusion_matrix(best_model, x_test, y_test)


def save_artifacts(
    best_name: str,
    best_model: Pipeline,
    anomaly_model: Pipeline,
    metrics: pd.DataFrame,
    spec: FeatureSpec,
) -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODEL_DIR / "best_intrusion_model.joblib")
    joblib.dump(anomaly_model, MODEL_DIR / "anomaly_detector.joblib")
    metrics.to_csv(MODEL_DIR / "model_metrics.csv", index=False)
    with (MODEL_DIR / "model_metadata.json").open("w", encoding="utf-8") as file:
        json.dump(
            {
                "best_model": best_name,
                "dataset": "NSL-KDD 20% training split",
                "target": TARGET,
                "numeric_features": spec.numeric_features,
                "categorical_features": spec.categorical_features,
                "class_mapping": {"0": "Normal Traffic", "1": "Potential Intrusion"},
            },
            file,
            indent=2,
        )


def train_pipeline(auto_download: bool = True) -> pd.DataFrame:
    raw_df = load_raw_data(auto_download=auto_download)
    processed = clean_and_engineer_features(raw_df)
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    processed.to_csv(PROCESSED_PATH, index=False)

    models, metrics, x_test, y_test, spec = train_models(processed)
    best_row = metrics.sort_values(["F1-score", "Recall", "Accuracy"], ascending=False).iloc[0]
    best_name = str(best_row["model"])
    best_model = models[best_name]
    importance_model = models.get("Random Forest", best_model)
    anomaly_model = train_anomaly_detector(processed, spec)

    save_artifacts(best_name, best_model, anomaly_model, metrics, spec)
    create_visualizations(processed, metrics, best_model, importance_model, x_test, y_test, spec)
    return metrics


def load_trained_model() -> tuple[Pipeline, Pipeline, dict]:
    model_path = MODEL_DIR / "best_intrusion_model.joblib"
    anomaly_path = MODEL_DIR / "anomaly_detector.joblib"
    metadata_path = MODEL_DIR / "model_metadata.json"
    if not model_path.exists() or not anomaly_path.exists() or not metadata_path.exists():
        raise FileNotFoundError("Train the model first with: python train_model.py")
    model = joblib.load(model_path)
    anomaly_model = joblib.load(anomaly_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return model, anomaly_model, metadata


def build_prediction_frame(
    duration: int = 0,
    protocol_type: str = "tcp",
    service: str = "http",
    flag: str = "SF",
    src_bytes: int = 300,
    dst_bytes: int = 900,
    num_failed_logins: int = 0,
    logged_in: int = 1,
    count: int = 12,
    srv_count: int = 10,
    same_srv_rate: float = 1.0,
    diff_srv_rate: float = 0.0,
    dst_host_srv_count: int = 120,
) -> pd.DataFrame:
    row = {column: 0 for column in NSL_KDD_COLUMNS if column not in {"attack_type", "difficulty"}}
    row.update(
        {
            "duration": duration,
            "protocol_type": protocol_type,
            "service": service,
            "flag": flag,
            "src_bytes": src_bytes,
            "dst_bytes": dst_bytes,
            "num_failed_logins": num_failed_logins,
            "logged_in": logged_in,
            "count": count,
            "srv_count": srv_count,
            "same_srv_rate": same_srv_rate,
            "diff_srv_rate": diff_srv_rate,
            "dst_host_count": 255,
            "dst_host_srv_count": dst_host_srv_count,
            "dst_host_same_srv_rate": min(max(same_srv_rate, 0.0), 1.0),
            "dst_host_diff_srv_rate": min(max(diff_srv_rate, 0.0), 1.0),
            "bytes_total": src_bytes + dst_bytes,
            "bytes_ratio": src_bytes / (dst_bytes + 1),
            "login_risk": num_failed_logins + (1 - logged_in),
            "error_rate_total": 0.0,
        }
    )
    return pd.DataFrame([row])


def predict_custom_traffic(**kwargs: int | float | str) -> dict[str, float | int | str]:
    model, anomaly_model, metadata = load_trained_model()
    frame = build_prediction_frame(**kwargs)
    expected_features = metadata["numeric_features"] + metadata["categorical_features"]
    prediction = int(model.predict(frame[expected_features])[0])
    probability = float(model.predict_proba(frame[expected_features])[0][prediction])
    anomaly_score = float(anomaly_model.decision_function(frame[expected_features])[0])
    anomaly_prediction = int(anomaly_model.predict(frame[expected_features])[0])
    return {
        "prediction": prediction,
        "label": metadata["class_mapping"][str(prediction)],
        "confidence": round(probability, 4),
        "anomaly_score": round(anomaly_score, 4),
        "anomaly_flag": "Anomalous pattern" if anomaly_prediction == -1 else "Similar to normal traffic baseline",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train smart network intrusion detection models.")
    parser.add_argument("--no-download", action="store_true", help="Use local/fallback data without downloading.")
    args = parser.parse_args()
    metrics = train_pipeline(auto_download=not args.no_download)
    print("\nModel comparison:")
    print(metrics.to_string(index=False))
    print(f"\nSaved model artifacts to: {MODEL_DIR}")
    print(f"Saved visualizations to: {VISUAL_DIR}")


if __name__ == "__main__":
    main()
