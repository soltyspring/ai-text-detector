"""공통 주제로 수집한 생성 글과 사람 글을 추가해 한국어 판별기를 다시 학습한다."""

import argparse
import re
from pathlib import Path

import pandas as pd
from matplotlib.ticker import PercentFormatter
from sklearn.model_selection import train_test_split

from run_korean import char_vectorizer, clean_essay, train_detector
from run_korean_batch_evaluation import read_responses, read_topics
from run_korean_improvement import ADAPTED, BASELINE, prepare_improvement_data, source_weights
from src.prepare_data import SEED

ROOT = Path(__file__).resolve().parent
RETRAINED = "직접 수집 글 + 사람 글 추가"
INPUTS = {
    "GPT Astra 6.2": "gpt_Astra6.2_medium_korean_short_texts.json",
    "Claude Opus 5.5": "claude_opus5.5_medium_korean_texts.jsonl",
    "Gemini Neon": "gemini_NEON_medium_korean_short_texts.jsonl",
}


def topic_key(topic):
    return re.sub(r"[\W_]+", "", topic.casefold())


def read_generated(data_dir):
    genres = read_topics()
    prompts = {}
    for line in (ROOT / "prompts" / "korean-100.txt").read_text(encoding="utf-8").splitlines():
        if line[:4] in genres:
            topic_id, _, prompt = line.split(" | ", 2)
            prompts[topic_id] = prompt
    training_ids, test_ids = train_test_split(
        sorted(genres), test_size=0.20, random_state=SEED,
        stratify=[genres[topic_id] for topic_id in sorted(genres)],
    )
    rows = []
    for model, filename in INPUTS.items():
        responses, issues = read_responses(data_dir / filename, model, genres)
        if issues:
            raise ValueError(f"{filename}에 누락, 중복 또는 형식 오류가 있습니다.")
        for topic_id, text in responses.items():
            text = clean_essay(text)
            if not text:
                raise ValueError(f"{filename}의 {topic_id} 글은 100어절 미만입니다.")
            rows.append({
                "sample": f"{model}/{topic_id}", "topic_id": topic_id, "subject": prompts[topic_id],
                "genre": genres[topic_id], "group": model, "text": text, "label": 1,
            })
    data = pd.DataFrame(rows)
    return data[data["topic_id"].isin(training_ids)], data[data["topic_id"].isin(test_ids)]


def select_human(work_dir, katfish, train, valid, test, all_train, all_valid):
    # 기존 판별기의 학습 주제도 사람 글 평가에서 제외한다.
    old_training_topics = set(katfish["topic"].map(topic_key)) | set(train["subject"].map(topic_key))
    test_human = test[test["label"].eq(0) & ~test["subject"].map(topic_key).isin(old_training_topics)].copy()
    held_topics = set(test["subject"].map(topic_key))

    # 기존 학습이나 검증에 쓰지 않은 v1 사람 글 중에서 장르마다 최대 48편을 뽑는다.
    used = set(train["prefix"]) | set(valid["prefix"])
    candidates = pd.concat([all_train, all_valid], ignore_index=True).drop_duplicates("prefix")
    candidates = candidates[candidates["label"].eq(0) & ~candidates["prefix"].isin(used)
                            & ~candidates["subject"].map(topic_key).isin(held_topics)]
    genres = pd.read_csv(work_dir / "ko-train-v1.csv", usecols=["essay_main_subject", "essay_type"])
    genres["subject"] = genres["essay_main_subject"].str.split().str.join(" ")
    genres = genres[["subject", "essay_type"]].drop_duplicates().rename(columns={"essay_type": "genre"})
    candidates = candidates.merge(genres, on="subject", validate="many_to_one")
    extra_human = pd.concat([
        group.sample(n=min(48, len(group)), random_state=SEED)
        for _, group in candidates.groupby("genre")
    ], ignore_index=True)
    test_human = test_human.merge(genres, on="subject", how="left", validate="many_to_one")
    for split, data in [("v1", extra_human), ("v2", test_human)]:
        data["sample"] = [f"Ko-Detect {split}/{i:03}" for i in range(1, len(data) + 1)]
        data["group"] = "사람 글"
    return extra_human, test_human


def draw_comparison(summary, path):
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    fonts = {font.name for font in font_manager.fontManager.ttflist}
    for font in ["Malgun Gothic", "AppleGothic", "Noto Sans CJK KR", "NanumGothic"]:
        if font in fonts:
            plt.rcParams["font.family"] = font
            break
    table = summary.pivot(index="group", columns="detector", values="rate")
    table = table[[BASELINE, ADAPTED, RETRAINED]]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), gridspec_kw={"width_ratios": [3, 1.2]})
    for ax, groups, title in [
        (axes[0], list(INPUTS), "AI 글 검출률"),
        (axes[1], ["사람 글"], "사람 글 오탐률"),
    ]:
        table.loc[groups].plot.bar(ax=ax, rot=0, color=["#46758a", "#bd5d36", "#2b7766"], legend=False)
        for bars in ax.containers:
            ax.bar_label(bars, labels=[f"{bar.get_height():.1%}" for bar in bars], padding=3, fontsize=9)
        ax.set(title=title, xlabel="", ylim=(0, 1.15))
        ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def run(work_dir, data_dir, output_dir):
    output_dir.mkdir(parents=True)
    katfish, _, train, valid, test, all_train, all_valid = prepare_improvement_data(work_dir)
    gen_train, gen_test = read_generated(data_dir)
    extra_human, test_human = select_human(work_dir, katfish, train, valid, test, all_train, all_valid)

    old_training = pd.concat([katfish.assign(source="KatFish"), train.assign(source="Ko-Detect")],
                             ignore_index=True)
    added = pd.concat([gen_train, extra_human], ignore_index=True).assign(source="추가 자료")
    retraining = pd.concat([old_training, added], ignore_index=True)
    evaluation = pd.concat([gen_test, test_human], ignore_index=True)
    training_topics = pd.concat([katfish["topic"], train["subject"], added["subject"]]).map(topic_key)
    assert set(training_topics).isdisjoint(evaluation["subject"].map(topic_key))
    assert set(gen_train["topic_id"]).isdisjoint(gen_test["topic_id"])
    training_text = retraining["text"].str.split().str.join(" ")
    evaluation_text = evaluation["text"].str.split().str.join(" ")
    assert set(training_text).isdisjoint(evaluation_text)
    assert not added["text"].str.split().str.join(" ").duplicated().any()
    assert not evaluation_text.duplicated().any()

    columns = ["sample", "group", "topic_id", "subject", "genre", "label"]
    splits = pd.concat([added[columns].assign(split="train"), evaluation[columns].assign(split="test")])
    splits.to_csv(output_dir / "split_manifest.csv", index=False, encoding="utf-8-sig")

    rows = []
    for name, training, weights in [
        (BASELINE, katfish, None),
        (ADAPTED, old_training, source_weights(old_training)),
        (RETRAINED, retraining, source_weights(retraining)),
    ]:
        vectorizer = char_vectorizer()
        model = train_detector(training, vectorizer, weights)
        scores = model.predict_proba(vectorizer.transform(evaluation["text"]))[:, 1]
        rows.append(evaluation[columns].assign(detector=name, ai_score=scores, predicted_ai=scores >= 0.50))
    predictions = pd.concat(rows, ignore_index=True)
    predictions.to_csv(output_dir / "predictions.csv", index=False, encoding="utf-8-sig")
    summary = predictions.groupby(["detector", "group"])["predicted_ai"].agg(flagged="sum", n="size").reset_index()
    summary["rate"] = summary["flagged"] / summary["n"]
    summary.to_csv(output_dir / "comparison.csv", index=False, encoding="utf-8-sig")
    draw_comparison(summary, output_dir / "comparison.png")
    print(splits.groupby(["split", "group"]).size().to_string())
    print(summary.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", required=True, type=Path, help="KatFish·Ko-Detect 원자료 폴더")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "ai100")
    parser.add_argument("--output-dir", required=True, type=Path, help="아직 만들지 않은 결과 폴더")
    args = parser.parse_args()
    run(args.work_dir.resolve(), args.data_dir.resolve(), args.output_dir.resolve())
