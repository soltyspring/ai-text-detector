"""같은 평가용 단편에서 11월 공개 자료를 추가하기 전과 후를 비교한다."""

import argparse
import re
import sqlite3
from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
import pandas as pd
import requests
from bs4 import BeautifulSoup
from matplotlib import font_manager
from matplotlib.ticker import PercentFormatter
from sklearn.model_selection import train_test_split

from run_analysis import THRESHOLD, calculate_metrics, fit_detector, mixed_weights
from src.features import extract_features_df
from src.prepare_data import COLUMNS, SEED, clean, download, prepare_data

WRITING_URL = (
    "https://codeload.github.com/lechmazur/writing/zip/"
    "37b5f00f72c3fd33b0bfdab2deed90291a74ba0c"
)
HUMAN_URL = (
    "https://huggingface.co/datasets/jonathanli/human-essays-reddit/resolve/"
    "6939f6f9e34edba302a79a20a583b42d5f75ec88/data/train-00000-of-00001.parquet"
)
GENERATORS = {
    "gpt-6.2-astra-high": "GPT-6.2 Astra",
    "claude-fable-5-2-high": "Claude Fable 5.2",
    "gemini-4-carbon-high": "Gemini 4 Carbon",
}
NOVEMBER = "November fiction"
MODEL_NAMES = ["RAID만", "RAID + Epoch", "RAID + Epoch + 11월 글"]


PILOT = "Orivel pilot"
PILOT_NAMES = ["Claude Fable 5.2", "GPT-6.2 Astra", "Gemini 4 Neon"]
# 공개 페이지에서 같은 과제에 답한 세 모델의 응답 번호를 기록했다.
PILOT_TASKS = {
    "creative_writing": (1299, 1300, 1304),
    "business_writing": (1350, 1351, 1355),
    "roleplay": (1343, 1344, 1348),
    "persuasion": (1378, 1379, 1383),
    "explanation": (1320, 1321, 1325),
    "humor": (1385, 1386, 1390),
    "empathy": (1392, 1393, 1397),
    "summarization": (1327, 1330, 1334),
}


def read_pilot(raw):
    rows = []
    for task, answer_ids in PILOT_TASKS.items():
        path = raw / f"orivel-{task}-utf8.html"
        if not path.exists():
            response = requests.get(f"https://orivel.net/en/genres/{task}", timeout=30)
            response.raise_for_status()
            path.write_text(response.content.decode("utf-8"), encoding="utf-8")
        page = BeautifulSoup(path.read_text(encoding="utf-8"), "html.parser")
        for name, answer_id in zip(PILOT_NAMES, answer_ids):
            article = page.select_one(f"article#edition-answer-{answer_id}")
            if article is None or name not in article.find("h3").get_text(" ", strip=True):
                raise ValueError(f"공개 응답을 확인할 수 없음: {task}, {name}, {answer_id}")
            answer = article.select_one("details div.md-content")
            if answer is None:
                answer = article.select_one("div.md-content")
            text = clean(answer.get_text("\n", strip=True))
            if not text:
                raise ValueError(f"150단어보다 짧은 응답: {task}, {name}")
            rows.append([PILOT, f"orivel:{task}", task, "original", name, 1, text, "test"])
    return pd.DataFrame(rows, columns=COLUMNS + ["split"])



def read_model_stories(path):
    rows = []
    with ZipFile(path) as archive:
        for name in sorted(archive.namelist()):
            parts = name.split("/")
            if len(parts) != 4 or parts[1] != "stories_wc" or parts[2] not in GENERATORS:
                continue
            match = re.fullmatch(r"story_wc_(\d+)\.txt", parts[3])
            if match is None:
                continue
            text = archive.read(name).decode("utf-8-sig")
            if not 600 <= len(text.split()) <= 800:
                continue
            rows.append([NOVEMBER, "nov-ai:" + match[1], "fiction", "original",
                         GENERATORS[parts[2]], 1, clean(text)])

    stories = pd.DataFrame(rows, columns=COLUMNS).drop_duplicates("text", keep=False)
    # 세 모델이 모두 쓴 주제만 남긴다. 같은 주제는 항상 같은 쪽에 배정한다.
    counts = stories.groupby("group_id")["generator"].transform("nunique")
    stories = stories[counts.eq(len(GENERATORS))].copy()
    _, test_groups = train_test_split(
        sorted(stories["group_id"].unique()), test_size=0.30, random_state=SEED
    )
    stories["split"] = "train"
    stories.loc[stories["group_id"].isin(test_groups), "split"] = "test"
    return stories


def read_human_stories(path, train_size, test_size, excluded_texts):
    human = pd.read_parquet(path, columns=["title", "top_comment", "created_utc"]).dropna()
    words = human["top_comment"].str.split().str.len()
    human = human[words.between(600, 800)].copy()
    human["text"] = human["top_comment"].map(clean)
    human = human[~human["text"].isin(excluded_texts)]
    human = human.drop_duplicates("text").drop_duplicates("title").sort_values("created_utc")
    # 사람 글도 같은 주제의 글을 뽑지 않고, AI 글과 학습·평가 편수를 맞춘다.
    human = human.sample(n=train_size + test_size, random_state=SEED).copy()
    human["split"] = "train"
    human.iloc[train_size:, human.columns.get_loc("split")] = "test"
    human["group_id"] = "nov-human:" + human.index.astype(str)
    human["dataset"] = NOVEMBER
    human["genre"] = "fiction"
    human["condition"] = "original"
    human["generator"] = "human"
    human["label"] = 0
    return human[COLUMNS + ["split"]]


def compare(data, features, train_masks, test_mask, paragraph_check=False):
    results = []
    guesses = []
    for name, train, weights in train_masks:
        scores, _ = fit_detector(data, features, train, test_mask, "both", weights)
        rows = data.loc[test_mask].drop(columns="text").copy()
        rows["detector"] = name
        rows["score"] = scores
        rows["prediction"] = (scores >= THRESHOLD).astype(int)
        guesses.append(rows)
        for dataset, group in rows.groupby("dataset", sort=False):
            if group["label"].nunique() < 2:
                continue
            results.append({
                "detector": name, "dataset": dataset, "paragraph_check": paragraph_check,
                **calculate_metrics(group),
            })
    return pd.DataFrame(results), pd.concat(guesses, ignore_index=True)


def save_chart(by_model, metrics, path):
    available = {font.name for font in font_manager.fontManager.ttflist}
    for font in ["Malgun Gothic", "AppleGothic", "Noto Sans CJK KR", "NanumGothic"]:
        if font in available:
            plt.rcParams["font.family"] = font
            break

    plot_data = by_model.pivot(index="generator", columns="detector", values="rate")
    plot_data = plot_data.loc[list(GENERATORS.values()) + ["사람 글 오탐"], MODEL_NAMES]
    ax = plot_data.plot.bar(figsize=(11, 5.1), color=["#61768a", "#378979", "#bd5d36"], width=0.68)
    ax.set_title("11월 공개 단편에서 AI 글을 얼마나 잡았을까?")
    ax.set(xlabel="", ylabel="각 그룹 내 비율", ylim=(0, 1.19))
    ax.set_xticklabels(plot_data.index, rotation=0)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.legend(loc="upper center", ncol=3, frameon=False)
    for columns in ax.containers:
        ax.bar_label(columns, labels=[f"{bar.get_height():.0%}" for bar in columns], padding=3)
    summary = metrics.set_index("detector")["balanced_accuracy"].reindex(MODEL_NAMES)
    note = "균형 정확도  " + " → ".join(f"{value:.1%}" for value in summary)
    ax.figure.text(0.5, 0.01, note, ha="center")
    ax.figure.tight_layout(rect=(0, 0.04, 1, 1))
    ax.figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(ax.figure)


def run(work_dir, november_dir, old=None):
    if old is None:
        # 저장된 DB를 재사용해서 기존 자료를 다시 받을 필요가 없게 한다.
        database_file = work_dir / "documents.db"
        if database_file.exists():
            with sqlite3.connect(database_file) as database:
                old = pd.read_sql_query("SELECT * FROM documents", database)
        else:
            old = prepare_data(work_dir)

    raw = november_dir / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    ai_file, human_file = raw / "november-stories.zip", raw / "human-stories.parquet"
    download(WRITING_URL, ai_file)
    download(HUMAN_URL, human_file)
    ai = read_model_stories(ai_file)
    sizes = ai["split"].value_counts()
    human = read_human_stories(human_file, sizes["train"], sizes["test"],
                               pd.concat([old["text"], ai["text"]]))
    november = pd.concat([ai, human], ignore_index=True)

    data = pd.concat([old, november, read_pilot(raw)], ignore_index=True)
    data = data[~(data["dataset"].eq(NOVEMBER) & data["text"].isin(old["text"]))].reset_index(drop=True)
    training = data["split"].eq("train")
    testing = data["split"].eq("test")
    assert set(data.loc[training, "group_id"]).isdisjoint(data.loc[testing, "group_id"])
    assert set(data.loc[training, "text"]).isdisjoint(data.loc[testing, "text"])
    features = extract_features_df(data["text"])

    old_train = training & data["dataset"].eq("RAID")
    epoch_train = training & ~data["dataset"].eq(NOVEMBER)
    # 앞선 실험과 같은 방식으로 출처와 사람·AI별 총 학습 가중치를 맞춘다.
    sources = data.loc[training, "dataset"].nunique()
    group_sizes = data.loc[training].groupby(["dataset", "label"])["label"].transform("size")
    weights = training.sum() / (2 * sources * group_sizes)
    train_masks = [
        (MODEL_NAMES[0], old_train, None),
        (MODEL_NAMES[1], epoch_train, mixed_weights(data, epoch_train)),
        (MODEL_NAMES[2], training, weights),
    ]
    print(data.groupby(["dataset", "split", "label"]).size().unstack(fill_value=0), flush=True)
    metrics, guesses = compare(data, features, train_masks, testing)

    # 출처별 문단 편집 방식이 성능을 좌우하는지 문단 수를 빼고 다시 확인한다.
    final_test = testing & data["dataset"].eq(NOVEMBER)
    without_paragraphs = features.drop(columns="paragraph_count")
    sensitivity, _ = compare(data, without_paragraphs, train_masks, final_test, True)

    current = guesses[guesses["dataset"].eq(NOVEMBER)].copy()
    current["ai_call"] = current["prediction"].eq(1).astype(int)
    current["generator"] = current["generator"].replace("human", "사람 글 오탐")
    by_model = current.groupby(["generator", "detector"])["ai_call"].agg(
        positive_calls="sum", n="size"
    ).reset_index()
    by_model["rate"] = by_model["positive_calls"] / by_model["n"]

    pd.concat([metrics, sensitivity]).to_csv(november_dir / "metrics.csv", index=False, encoding="utf-8-sig")
    by_model.to_csv(november_dir / "model_results.csv", index=False, encoding="utf-8-sig")
    current.to_csv(november_dir / "predictions.csv", index=False, encoding="utf-8-sig")
    pilot_results = guesses[guesses["dataset"].eq(PILOT)].groupby(
        ["generator", "detector"], sort=False
    )["prediction"].agg(detected="sum", n="size").reset_index()
    pilot_results.to_csv(november_dir / "orivel_pilot.csv", index=False, encoding="utf-8-sig")

    final_metrics = metrics[metrics["dataset"].eq(NOVEMBER)]
    output = Path(__file__).resolve().parent / "figures" / "07_november_models.png"
    save_chart(by_model, final_metrics, output)

    print(final_metrics[["detector", "n", "balanced_accuracy", "tp", "fn", "fp", "auc"]].to_string(index=False))
    print(by_model.to_string(index=False))
    print(pilot_results.to_string(index=False))
    print(f"결과 표: {november_dir}")
    print(f"발표 그래프: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="11월 글로 학습한 결과를 비교한다.")
    parser.add_argument("--work-dir", type=Path, required=True, help="기존 분석의 documents.db가 있는 폴더")
    parser.add_argument("--november-dir", type=Path, required=True, help="11월 자료와 결과를 저장할 폴더")
    args = parser.parse_args()
    run(args.work_dir.resolve(), args.november_dir.resolve())
