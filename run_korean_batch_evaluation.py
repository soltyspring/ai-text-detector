"""세 서비스의 한국어 응답을 같은 주제끼리 맞춰 평가한다."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import PercentFormatter

from run_korean import WORD_LIMIT, clean_essay
from run_korean_improvement import BASELINE, run

ROOT = Path(__file__).resolve().parent
SCORES_FILE = "generation_scores.csv"


def read_topics():
    prompts = (ROOT / "prompts" / "korean-100.txt").read_text(encoding="utf-8")
    topics = {}
    for line in prompts.splitlines():
        if re.match(r"^K\d{3} \| ", line):
            topic_id, genre, _ = line.split(" | ", 2)
            topics[topic_id] = genre
    return topics


def read_responses(path, provider, topics):
    rows = {}
    issues = []
    content = path.read_text(encoding="utf-8-sig")
    if content.lstrip().startswith("["):
        records = enumerate(json.loads(content), 1)
    else:
        records = (
            (number, line.strip())
            for number, line in enumerate(content.splitlines(), 1)
            if line.strip() not in {"", "```", "```json", "```jsonl"}
        )
    for number, record in records:
        try:
            if isinstance(record, str):
                record = json.loads(record)
            topic_id, text = record["id"], record["text"]
            if not isinstance(topic_id, str) or not isinstance(text, str) or not text.strip() or topic_id not in topics:
                raise ValueError
        except (ValueError, TypeError, KeyError):
            issues.append((provider, "", number, "형식 또는 주제 번호 오류"))
            continue
        if topic_id in rows:
            issues.append((provider, topic_id, number, "같은 번호의 첫 응답을 보존"))
            continue
        rows[topic_id] = text
    for topic_id in sorted(topics.keys() - rows.keys()):
        issues.append((provider, topic_id, None, "응답 없음"))
    return rows, issues


def prepare_samples(inputs, output_dir):
    topics = read_topics()
    rows = []
    issues = []
    for provider, model, path in inputs:
        responses, notices = read_responses(path, provider, topics)
        issues.extend(notices)
        for topic_id, text in responses.items():
            prefix = " ".join(clean_essay(text).split())
            rows.append({
                "provider": provider, "generator": model, "topic_id": topic_id,
                "genre": topics[topic_id], "words": len(text.split()),
                "text": text, "prefix": prefix,
            })

    prefix_counts = Counter(row["prefix"] for row in rows if row["prefix"])
    accepted = []
    for row in rows:
        if not row["prefix"]:
            reason = f"{WORD_LIMIT}어절 미만"
        elif prefix_counts[row["prefix"]] > 1:
            reason = f"앞 {WORD_LIMIT}어절이 다른 응답과 동일"
        else:
            accepted.append(row)
            if not 160 <= row["words"] <= 200:
                issues.append((row["provider"], row["topic_id"], None, "목표 길이 밖이지만 평가에 사용 가능"))
            continue
        issues.append((row["provider"], row["topic_id"], None, reason))

    by_topic = Counter(row["topic_id"] for row in accepted)
    issue_table = pd.DataFrame(issues, columns=["provider", "topic_id", "line", "reason"])
    issue_table.to_csv(output_dir / "collection_issues.csv", index=False, encoding="utf-8-sig")
    matched = [row for row in accepted if by_topic[row["topic_id"]] == len(inputs)]
    if not matched:
        raise ValueError("세 서비스 모두에서 유효한 응답이 있는 주제가 없습니다.")

    # 매 실행마다 새 폴더를 만들어 지난번 평가의 파일이 섞이지 않게 한다.
    samples_dir = output_dir / "samples"
    samples_dir.mkdir()
    for row in matched:
        name = f"{row['provider']}-{row['topic_id']}.txt"
        (samples_dir / name).write_text(row["text"], encoding="utf-8")
        row["file"] = name
    index = pd.DataFrame(matched).drop(columns=["text", "prefix"])
    index.to_csv(output_dir / "sample_index.csv", index=False, encoding="utf-8-sig")
    print(f"세 서비스에서 모두 수집한 주제 {index['topic_id'].nunique()}개, 글 {len(index)}편")
    return samples_dir, index


def draw_detection(summary, path):
    table = summary.pivot(index=["provider", "generator"], columns="training", values="recall")
    table = table[[BASELINE, *table.columns.drop(BASELINE)]]
    table.index = [model for _, model in table.index]
    ax = table.plot.bar(figsize=(9, 4.8), color=["#46758a", "#bd5d36"], rot=0)
    for bars in ax.containers:
        ax.bar_label(bars, labels=[f"{bar.get_height():.1%}" for bar in bars], padding=4)
    ax.set(title="생성 모델별 한국어 AI 글 검출률", xlabel="", ylabel="검출률", ylim=(0, 1.16))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.30), ncol=2, frameon=False)
    ax.figure.text(0.5, 0.01, f"모델마다 같은 주제 {int(summary['n'].iloc[0])}개 · 판별 기준 0.50", ha="center")
    ax.figure.tight_layout(rect=(0, 0.05, 1, 1))
    ax.figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(ax.figure)


def draw_scores(results, path):
    fig, ax = plt.subplots(figsize=(9, 4.6))
    models = []
    trainings = results["training"].drop_duplicates().tolist()
    for i, (_, group) in enumerate(results.groupby("provider")):
        models.append(group["generator"].iloc[0])
        for offset, name, color in zip((-0.17, 0.17), trainings, ("#46758a", "#bd5d36")):
            values = group.loc[group["training"].eq(name), "ai_score"]
            box = ax.boxplot(values, positions=[i + offset], widths=0.26, patch_artist=True,
                             boxprops={"facecolor": color, "edgecolor": color},
                             medianprops={"color": "white"},
                             flierprops={"marker": ".", "markeredgecolor": color})
            if i == 0:
                box["boxes"][0].set_label(name)
    ax.axhline(0.50, color="#454545", linestyle="--", label="판별 기준 0.50")
    ax.set(title="같은 한국어 주제에서 생성 모델별 AI 판별 점수", ylabel="AI 판별 점수",
           ylim=(0, 1), xlim=(-0.5, len(models) - 0.5))
    ax.set_xticks(range(len(models)), models)
    ax.legend(loc="upper center", ncol=3, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="한국어 생성 글을 주제별로 맞춰 검출률을 비교한다.")
    for provider in ("gpt", "claude", "gemini"):
        parser.add_argument(f"--{provider}", type=Path, required=True, help="해당 서비스 응답 JSONL 또는 JSON 배열")
        parser.add_argument(f"--{provider}-model", default=provider, help="화면에 표시된 정확한 생성 모델 이름")
    parser.add_argument("--work-dir", type=Path, required=True, help="한국어 학습 자료 폴더")
    parser.add_argument("--output-dir", type=Path, required=True, help="아직 만들지 않은 평가 결과 폴더")
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True)
    inputs = [
        (provider, getattr(args, f"{provider}_model"), getattr(args, provider))
        for provider in ("gpt", "claude", "gemini")
    ]
    samples_dir, index = prepare_samples(inputs, output_dir)
    run(
        args.work_dir.resolve(), output_dir, samples_dir,
        sample_results_filename=SCORES_FILE, figure_path=output_dir / "reference_comparison.png",
    )

    results = pd.read_csv(output_dir / SCORES_FILE).merge(index, on="file", validate="many_to_one")
    results.to_csv(output_dir / SCORES_FILE, index=False, encoding="utf-8-sig")
    common_length = index[index["words"].between(160, 200)].groupby("topic_id").size()
    common_length = common_length[common_length.eq(len(inputs))].index
    model_columns = ["training", "provider", "generator"]
    for name, data, columns in [
        ("generation_detection_by_model.csv", results, model_columns),
        ("generation_detection_by_genre.csv", results, model_columns + ["genre"]),
        ("generation_detection_length_check.csv", results[results["topic_id"].isin(common_length)], model_columns),
    ]:
        summary = data.groupby(columns)["detected"].agg(detected="sum", n="size").reset_index()
        summary["recall"] = summary["detected"] / summary["n"]
        summary.to_csv(output_dir / name, index=False, encoding="utf-8-sig")
        if name == "generation_detection_by_model.csv":
            draw_detection(summary, output_dir / "generation_detection_by_model.png")
            print(summary.to_string(index=False))
    draw_scores(results, output_dir / "generation_scores_by_model.png")


if __name__ == "__main__":
    main()
