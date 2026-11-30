"""영어 글 판별 실험을 실행하고 결과를 저장한다."""

import argparse
from pathlib import Path

import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

from src.features import extract_features_df
from src.plots import draw_plots
from src.prepare_data import prepare_data

BASELINE = "RAID + 단어"
OLD_STYLE = "RAID + 문체"
OLD_COMBINED = "RAID + 단어·문체"
UPDATED = "RAID·2026 + 단어·문체"
STYLE_WEIGHT = 0.15
THRESHOLD = 0.50


def fit_detector(data, features, train, test, kind, weights=None):
    train_parts = []
    test_parts = []
    if kind in {"word", "both"}:
        # 평가 글을 TF-IDF 사전과 가중치를 만들 때 쓰지 않는다.
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=12000)
        train_parts.append(vectorizer.fit_transform(data.loc[train, "text"]))
        test_parts.append(vectorizer.transform(data.loc[test, "text"]))
    if kind in {"style", "both"}:
        scaler = StandardScaler()
        style_train = scaler.fit_transform(features.loc[train])
        style_test = scaler.transform(features.loc[test])
        weight = STYLE_WEIGHT if kind == "both" else 1
        train_parts.append(csr_matrix(style_train * weight))
        test_parts.append(csr_matrix(style_test * weight))

    model = LogisticRegression(max_iter=1000, solver="liblinear", random_state=42)
    model.fit(hstack(train_parts).tocsr(), data.loc[train, "label"], sample_weight=weights)
    scores = model.predict_proba(hstack(test_parts).tocsr())[:, 1]
    # 마지막 열들은 문체 변수다. 표준편차 1만큼의 변화에 해당하는 계수를 구한다.
    coefficients = {}
    if kind in {"style", "both"}:
        coefficients = dict(zip(features.columns, model.coef_[0][-len(features.columns):] * weight))
    return scores, coefficients


def calculate_metrics(rows):
    actual = rows["label"]
    predicted = rows["prediction"]
    tn, fp, fn, tp = confusion_matrix(actual, predicted, labels=[0, 1]).ravel()
    return {
        "n": len(rows), "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "accuracy": accuracy_score(actual, predicted),
        "balanced_accuracy": balanced_accuracy_score(actual, predicted),
        "precision": precision_score(actual, predicted, zero_division=0),
        "recall": recall_score(actual, predicted, zero_division=0),
        "f1": f1_score(actual, predicted, zero_division=0),
        "auc": roc_auc_score(actual, rows["score"]),
        "false_positive_rate": fp / (tn + fp),
        "false_negative_rate": fn / (tp + fn),
    }


def mixed_weights(data, train):
    # 두 출처에서 각각 사람 글과 AI 글의 총 가중치를 같게 준다.
    rows = data.loc[train]
    counts = rows.groupby(["dataset", "label"])["label"].transform("size")
    return len(rows) / (4 * counts)


def run(work_dir, data=None):
    if data is None:
        data = prepare_data(work_dir)
    features = extract_features_df(data["text"])
    test = data["split"].eq("test")
    old_train = data["split"].eq("train") & data["dataset"].eq("RAID")
    mixed_train = data["split"].eq("train")
    weights = mixed_weights(data, mixed_train)
    print("학습 및 평가 중", flush=True)

    results = []
    style_coefficients = {}
    experiments = [
        (BASELINE, "word", old_train, None),
        (OLD_STYLE, "style", old_train, None),
        (OLD_COMBINED, "both", old_train, None),
        (UPDATED, "both", mixed_train, weights),
    ]
    for name, kind, train, sample_weight in experiments:
        scores, coefficients = fit_detector(data, features, train, test, kind, sample_weight)
        rows = data.loc[test].drop(columns="text").copy()
        rows["detector"] = name
        rows["score"] = scores
        rows["prediction"] = (scores >= THRESHOLD).astype(int)
        results.append(rows)
        if name == UPDATED:
            style_coefficients = coefficients

    predictions = pd.concat(results, ignore_index=True)
    metrics = []
    for (detector, dataset), rows in predictions.groupby(["detector", "dataset"], sort=False):
        metrics.append({"detector": detector, "dataset": dataset, **calculate_metrics(rows)})
    metrics = pd.DataFrame(metrics)

    # 이 생성 모델의 글을 전부 빼고 학습한 뒤, 처음 보는 작가의 글로 확인한다.
    holdouts = []
    models = data.loc[data["dataset"].eq("Epoch 2026") & data["label"].eq(1), "generator"].unique()
    for generator in sorted(models):
        train = mixed_train & data["generator"].ne(generator)
        model_test = test & data["dataset"].eq("Epoch 2026")
        model_test &= data["label"].eq(0) | data["generator"].eq(generator)
        scores, _ = fit_detector(data, features, train, model_test, "both", mixed_weights(data, train))
        rows = data.loc[model_test].copy()
        rows["score"] = scores
        rows["prediction"] = (scores >= THRESHOLD).astype(int)
        holdouts.append({"generator": generator, **calculate_metrics(rows)})
    holdouts = pd.DataFrame(holdouts)

    # 외부 평가에서는 모델별로 잡아낸 AI 글의 수를 따로 센다.
    september_ai = predictions[
        predictions["dataset"].eq("September 2026") & predictions["label"].eq(1)
    ]
    september_models = september_ai.groupby(["generator", "detector"], sort=False)["prediction"].agg(
        detected="sum", n="size"
    ).reset_index()
    september_models["recall"] = september_models["detected"] / september_models["n"]
    september_models.to_csv(work_dir / "september_models.csv", index=False, encoding="utf-8-sig")


    # 글의 출처마다 문단을 나누는 방식이 달라서 문단 수를 뺀 결과도 확인한다.
    without_paragraphs = features.drop(columns="paragraph_count")
    scores, _ = fit_detector(data, without_paragraphs, mixed_train, test, "both", weights)
    rows = data.loc[test].copy()
    rows["score"] = scores
    rows["prediction"] = (scores >= THRESHOLD).astype(int)
    paragraph_check = []
    for dataset, group in rows.groupby("dataset"):
        paragraph_check.append({"dataset": dataset, **calculate_metrics(group)})
    pd.DataFrame(paragraph_check).to_csv(
        work_dir / "without_paragraphs.csv", index=False, encoding="utf-8-sig"
    )


    predictions.to_csv(work_dir / "predictions.csv", index=False, encoding="utf-8-sig")
    metrics.to_csv(work_dir / "metrics.csv", index=False, encoding="utf-8-sig")
    holdouts.to_csv(work_dir / "unseen_models.csv", index=False, encoding="utf-8-sig")
    data.groupby(["dataset", "split", "genre", "condition", "generator", "label"]).size().rename(
        "n"
    ).to_csv(work_dir / "data_counts.csv", encoding="utf-8-sig")
    train_features = features.loc[mixed_train].assign(label=data.loc[mixed_train, "label"])
    train_features.groupby("label").describe().to_csv(work_dir / "style_summary.csv", encoding="utf-8-sig")
    train_features.drop(columns="label").corr().to_csv(work_dir / "style_correlation.csv")

    figures = Path(__file__).resolve().parent / "figures"
    draw_plots(data, features, predictions, metrics, holdouts, september_models, style_coefficients, figures)
    print(metrics[["detector", "dataset", "n", "balanced_accuracy", "auc", "fp", "fn"]].round(3))
    print(holdouts[["generator", "n", "balanced_accuracy", "auc", "fp", "fn"]].round(3))
    print(f"표와 데이터베이스: {work_dir}")
    print(f"그래프: {figures}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="사람 글과 AI 글의 분류 결과를 비교한다.")
    parser.add_argument("--work-dir", type=Path, required=True, help="데이터와 결과 표를 저장할 폴더")
    args = parser.parse_args()
    run(args.work_dir.resolve())
