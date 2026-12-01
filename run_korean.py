"""KatFish의 한국어 논설문으로 기준 모델을 학습한다."""

import argparse
import re
from pathlib import Path

import pandas as pd
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split

from src.features import normalize_text
from src.plots import draw_korean_results
from src.prepare_data import SEED

KATFISH_URL = (
    "https://raw.githubusercontent.com/Shinwoo-Park/katfishnet/"
    "5e3dc89cc31a029be38fb2d871476b0aff7b793c/katfish_dataset/essay.jsonl"
)
KO_DETECT_BASE = (
    "https://raw.githubusercontent.com/gygUnig/Detect_AI_Generated_Korean_Text/"
    "b822d8e807298797d45003cc4171f554811cb01c/"
)
WORD_LIMIT = 100


def clean_essay(text):
    text = normalize_text(text)
    words = list(re.finditer(r"\S+", text))
    if len(words) < WORD_LIMIT:
        return ""
    return text[:words[WORD_LIMIT - 1].end()]


def measure(labels, predictions):
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    return {
        "n": len(labels), "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "accuracy": (tn + tp) / len(labels),
        "balanced_accuracy": balanced_accuracy_score(labels, predictions),
        "false_positive_rate": fp / (tn + fp),
        "recall": tp / (tp + fn),
    }


def read_ko_detect(work_dir, excluded_texts, split="test"):
    filenames = {
        "test": ("ko-detect-v2.csv", "df_final_test_v2.csv"),
        "train": ("ko-train-v1.csv", "df_final_train_v1.csv"),
        "valid": ("ko-valid-v1.csv", "df_final_valid_v1.csv"),
    }
    local, remote = filenames[split]
    source = work_dir / local
    if not source.exists():
        response = requests.get(KO_DETECT_BASE + remote, timeout=45)
        response.raise_for_status()
        source.write_bytes(response.content)

    columns = ["text", "label", "essay_main_subject"]
    if split == "test":
        columns.append("model")
    data = pd.read_csv(source, usecols=columns)
    data["subject"] = data["essay_main_subject"].str.split().str.join(" ")
    raw_count = len(data)
    data = data.dropna(subset=["text", "label", "subject"]).copy()
    missing_count = raw_count - len(data)

    # 공백 차이 때문에 같은 글이 남지 않도록 원문과 앞 100어절을 모두 비교한다.
    known_full = excluded_texts.map(normalize_text).str.split().str.join(" ")
    known_prefix = excluded_texts.map(clean_essay).str.split().str.join(" ")
    data["full_text"] = data["text"].map(normalize_text).str.split().str.join(" ")
    data["text"] = data["text"].map(clean_essay)
    data["prefix"] = data["text"].str.split().str.join(" ")
    overlap = data["full_text"].isin(known_full) | (
        data["prefix"].ne("") & data["prefix"].isin(known_prefix)
    )
    data = data.loc[~overlap].copy()
    short = data["prefix"].eq("")
    data = data[~short].copy()

    # 모델에 들어가는 본문이 같으면 한 편만 센다. 정답이 충돌하면 해당 글을 뺀다.
    before_dedup = len(data)
    labels_per_text = data.groupby("prefix")["label"].transform("nunique")
    data = data[labels_per_text.eq(1)].drop_duplicates("prefix").copy()
    removals = {
        "raw_n": raw_count,
        "missing_removed": missing_count,
        "katfish_overlap_removed": int(overlap.sum()),
        "short_removed": int(short.sum()),
        "repeated_input_removed": before_dedup - len(data),
    }
    return data, removals


def check_ko_detect(work_dir, katfish_texts, vectorizer, model):
    data, removals = read_ko_detect(work_dir, katfish_texts)
    data["prediction"] = model.predict(vectorizer.transform(data["text"]))
    metrics = pd.DataFrame([{**removals, **measure(data["label"], data["prediction"])}])
    metrics.to_csv(work_dir / "ko_detect_metrics.csv", index=False)
    data[["model", "label", "prediction"]].to_csv(work_dir / "ko_detect_predictions.csv", index=False)
    print("Ko-Detect v2 외부 평가")
    print(metrics.to_string(index=False))
    return metrics


def read_katfish(work_dir):
    work_dir.mkdir(parents=True, exist_ok=True)
    source = work_dir / "essay.jsonl"
    if not source.exists():
        response = requests.get(KATFISH_URL, timeout=30)
        response.raise_for_status()
        source.write_bytes(response.content)

    raw = pd.read_json(source, lines=True)
    data = raw.dropna(subset=["topic", "text", "label"]).copy()
    data["text"] = data["text"].map(clean_essay)
    data = data[data["text"].ne("")].drop_duplicates("text", keep=False)
    # 평가 주제는 글을 보기 전에 정한다. 같은 주제는 한쪽에만 넣는다.
    train_topics, test_topics = train_test_split(
        sorted(data["topic"].unique()), test_size=0.30, random_state=SEED
    )
    return raw, data[data["topic"].isin(train_topics)], data[data["topic"].isin(test_topics)]


def char_vectorizer():
    return TfidfVectorizer(analyzer="char", ngram_range=(2, 4), min_df=2, max_features=20000)


def train_detector(train, vectorizer, weights=None):
    train_words = vectorizer.fit_transform(train["text"])
    model = LogisticRegression(class_weight="balanced", solver="liblinear", random_state=SEED)
    model.fit(train_words, train["label"], sample_weight=weights)
    return model


def read_neon_samples(samples_dir):
    names = []
    texts = []
    for path in sorted(samples_dir.glob("*.txt")):
        text = clean_essay(path.read_text(encoding="utf-8-sig"))
        if not text:
            raise ValueError(f"100어절보다 짧은 응답: {path.name}")
        names.append(path.name)
        texts.append(text)
    if not texts:
        raise ValueError("Neon 응답을 담은 .txt 파일이 없습니다.")
    return pd.DataFrame({"file": names, "text": texts})


def run(work_dir, samples_dir=None, ko_detect=False):
    raw, train, test = read_katfish(work_dir)
    # 한국어 글자 2~4개씩 끊어 TF-IDF를 계산한다.
    vectorizer = char_vectorizer()
    model = train_detector(train, vectorizer)

    prediction = model.predict(vectorizer.transform(test["text"]))
    result = pd.DataFrame([measure(test["label"], prediction)])
    result.to_csv(work_dir / "katfish_metrics.csv", index=False)
    pd.concat([train.assign(split="train"), test.assign(split="test")]).groupby(
        ["split", "topic", "written_by", "label"]
    ).size().rename("n").to_csv(work_dir / "katfish_counts.csv", encoding="utf-8-sig")
    print(f"학습 {len(train)}편, 평가 {len(test)}편")
    print("평가 주제:", ", ".join(sorted(test["topic"].unique())))
    print(result.to_string(index=False))

    if ko_detect:
        external_result = check_ko_detect(work_dir, raw["text"].dropna(), vectorizer, model)

    if samples_dir is not None:
        samples = read_neon_samples(samples_dir)
        scores = model.predict_proba(vectorizer.transform(samples.pop("text")))[:, 1]
        samples["ai_score"] = scores
        samples["detected"] = scores >= 0.50
        samples.to_csv(work_dir / "neon_results.csv", index=False, encoding="utf-8-sig")
        print(samples.to_string(index=False))

        expected_files = {f"neon_ko_{i:02}.txt" for i in range(1, 5)}
        if ko_detect and set(samples["file"]) == expected_files:
            figure = Path(__file__).resolve().parent / "figures" / "08_korean_evaluation.png"
            draw_korean_results(result, external_result, samples, figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="한국어 KatFish 기준 실험을 실행한다.")
    parser.add_argument("--work-dir", type=Path, required=True, help="한국어 실험 자료를 저장할 폴더")
    parser.add_argument("--samples-dir", type=Path, help="추가로 검사할 한국어 Neon 응답 폴더")
    parser.add_argument("--ko-detect", action="store_true", help="Ko-Detect v2 외부 평가를 함께 실행한다")
    args = parser.parse_args()
    run(args.work_dir.resolve(), args.samples_dir, args.ko_detect)
