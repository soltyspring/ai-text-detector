"""Ko-Detect v1 학습 글을 추가해 처음 보는 v2 주제의 판별 성능을 비교한다."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import font_manager
from matplotlib.ticker import PercentFormatter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion

from run_korean import (
    char_vectorizer, measure, read_katfish, read_ko_detect, read_neon_samples, train_detector,
)
from src.prepare_data import SEED

BASELINE = "KatFish만"
ADAPTED = "한국어 학습 글 추가"
HYBRID = "학습 글 추가 + 어절 TF-IDF"


def compare_plot(results, selected, path):
    fonts = {font.name for font in font_manager.fontManager.ttflist}
    for font in ["Malgun Gothic", "AppleGothic", "Noto Sans CJK KR", "NanumGothic"]:
        if font in fonts:
            plt.rcParams["font.family"] = font
            break
    table = results.set_index("training").loc[[BASELINE, selected]]
    table = table[["accuracy", "recall", "false_positive_rate"]].T
    table.index = ["정확도", "AI 글 검출률", "사람 글 오탐률"]
    ax = table.plot.bar(figsize=(9.4, 4.8), color=["#46758a", "#bd5d36"], rot=0)
    for bars in ax.containers:
        ax.bar_label(bars, labels=[f"{bar.get_height():.1%}" for bar in bars], padding=4)
    ax.set(title="처음 보는 한국어 글쓰기 주제에서의 개선 전후",
           xlabel="", ylabel="평가 글 내 비율", ylim=(0, 1.15))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.legend(title="학습 조건", loc="upper center", ncol=2, frameon=False)
    ax.figure.text(0.5, 0.015, f"Ko-Detect v2 평가 글 {int(results['n'].iloc[0])}편 · 판별 기준 0.50",
                   ha="center")
    ax.figure.tight_layout(rect=(0, 0.05, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    ax.figure.savefig(path, bbox_inches="tight", dpi=160)
    plt.close(ax.figure)


def score(model, vectorizer, data):
    return measure(data["label"], model.predict(vectorizer.transform(data["text"])))


def prepare_improvement_data(work_dir):
    raw, katfish_train, katfish_test = read_katfish(work_dir)
    katfish_texts = raw["text"].dropna()
    external, _ = read_ko_detect(work_dir, katfish_texts)

    # 주제를 기준으로 학습·검증·평가용 그룹을 먼저 나눈다.
    remaining, final_topics = train_test_split(
        sorted(external["subject"].unique()), test_size=0.40, random_state=SEED
    )
    training_topics, validation_topics = train_test_split(
        remaining, test_size=0.33, random_state=SEED
    )
    test = external[external["subject"].isin(final_topics)]
    excluded = pd.concat([katfish_texts, external["full_text"]])
    v1_train, _ = read_ko_detect(work_dir, excluded, split="train")
    v1_valid, _ = read_ko_detect(work_dir, excluded, split="valid")
    train = v1_train[v1_train["subject"].isin(training_topics)]
    valid = v1_valid[v1_valid["subject"].isin(validation_topics)]
    valid = valid[~valid["prefix"].isin(train["prefix"])]

    assert set(train["subject"]).isdisjoint(test["subject"])
    assert set(valid["subject"]).isdisjoint(test["subject"])
    assert set(train["subject"]).isdisjoint(valid["subject"])
    assert set(train["prefix"]).isdisjoint(test["prefix"])
    assert set(train["prefix"]).isdisjoint(valid["prefix"])
    assert set(valid["prefix"]).isdisjoint(test["prefix"])
    return katfish_train, katfish_test, train, valid, test, v1_train, v1_valid


def source_weights(data):
    group_sizes = data.groupby(["source", "label"])["label"].transform("size")
    groups = data[["source", "label"]].drop_duplicates()
    return len(data) / (len(groups) * group_sizes)


def run(work_dir, output_dir, samples_dir=None, *, sample_results_filename="neon_metrics.csv", figure_path=None):
    output_dir.mkdir(parents=True, exist_ok=True)
    katfish_train, katfish_test, train, valid, test, _, _ = prepare_improvement_data(work_dir)
    dataset_sizes = pd.DataFrame([
        {"split": split, "n": len(rows), "human": rows["label"].eq(0).sum(),
         "ai": rows["label"].eq(1).sum(), "subjects": rows["subject"].nunique()}
        for split, rows in [("train_v1", train), ("validation_v1", valid), ("test_v2", test)]
    ])
    dataset_sizes.to_csv(output_dir / "split_counts.csv", index=False)
    print(dataset_sizes.to_string(index=False), flush=True)

    # 각 출처와 작성자 정답에 같은 학습 비중을 준다.
    both = pd.concat([katfish_train.assign(source="KatFish"), train.assign(source="Ko-Detect")],
                     ignore_index=True)
    weights = source_weights(both)
    word_vectorizer = TfidfVectorizer(
        ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b", min_df=2, max_features=12000
    )
    options = [
        (BASELINE, katfish_train, char_vectorizer(), None),
        (ADAPTED, both, char_vectorizer(), weights),
        (HYBRID, both, FeatureUnion([("characters", char_vectorizer()), ("words", word_vectorizer)]), weights),
    ]
    fitted = {}
    scores = []
    for name, training_data, vectorizer, sample_weight in options:
        detector = train_detector(training_data, vectorizer, sample_weight)
        fitted[name] = (detector, vectorizer)
        scores.append({"training": name, **score(detector, vectorizer, valid)})
    validation = pd.DataFrame(scores)
    validation.to_csv(output_dir / "validation_metrics.csv", index=False, encoding="utf-8-sig")
    # 검증 균형 정확도가 높은 조건을 선택한다. 동률이면 글자 TF-IDF만 사용한다.
    improved_validation = validation[validation["training"].ne(BASELINE)]
    selected = improved_validation.loc[improved_validation["balanced_accuracy"].idxmax(), "training"]
    print("검증에서 선택:", selected, flush=True)
    print(validation[["training", "n", "balanced_accuracy", "recall", "false_positive_rate"]].to_string(index=False))

    results = []
    neon_results = []
    for name in [BASELINE, selected]:
        detector, vectorizer = fitted[name]
        for dataset, evaluation in [("Ko-Detect v2", test), ("KatFish", katfish_test)]:
            results.append({"training": name, "dataset": dataset, **score(detector, vectorizer, evaluation)})
        if samples_dir is not None:
            samples = read_neon_samples(samples_dir)
            values = detector.predict_proba(vectorizer.transform(samples.pop("text")))[:, 1]
            samples["training"] = name
            samples["ai_score"] = values
            samples["detected"] = values >= 0.50
            neon_results.append(samples)

    metrics = pd.DataFrame(results)
    metrics.to_csv(output_dir / "test_metrics.csv", index=False, encoding="utf-8-sig")
    print(metrics.to_string(index=False))
    if neon_results:
        neon = pd.concat(neon_results, ignore_index=True)
        neon.to_csv(output_dir / sample_results_filename, index=False, encoding="utf-8-sig")
        print(neon.to_string(index=False))
    if figure_path is None:
        figure_path = Path(__file__).resolve().parent / "figures" / "09_korean_improvement.png"
    compare_plot(metrics[metrics["dataset"].eq("Ko-Detect v2")], selected, figure_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="한국어 판별 모델 개선 실험을 실행한다.")
    parser.add_argument("--work-dir", type=Path, required=True, help="한국어 원자료를 저장할 폴더")
    parser.add_argument("--output-dir", type=Path, required=True, help="비교 결과를 저장할 폴더")
    parser.add_argument("--samples-dir", type=Path, help="추가로 검사할 한국어 Neon 응답 폴더")
    args = parser.parse_args()
    run(args.work_dir.resolve(), args.output_dir.resolve(), args.samples_dir)
