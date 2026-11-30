"""공개 자료를 받아 글을 정리하고 학습용과 평가용으로 나눈다."""

import re
import shutil
import sqlite3
import zipfile
from pathlib import Path

import pandas as pd
import requests
from sklearn.model_selection import train_test_split

from src.features import normalize_text

SEED = 42
WORD_LIMIT = 150
RAID_SHARDS = {0: "abstracts", 2: "books", 6: "news"}
RAID_URL = (
    "https://huggingface.co/datasets/liamdugan/raid/resolve/"
    "7fa64ec8ecd834d86993ece8dfd81440c9c15348/raid/partial-train/"
)
EPOCH_URL = (
    "https://codeload.github.com/jaeholee-brown/ai-text-detectors/"
    "zip/3f5ed200e212ef5ca957b6f5675d99ed29ff3c3c"
)
SEPTEMBER_URL = (
    "https://huggingface.co/datasets/wasitaigeneratedcom/"
    "ai-detector-benchmark-2026-09/resolve/"
    "aa4757f4b151606382161fb57f37484a22d8a8a7/data/benchmark.parquet"
)
EPOCH_MODELS = {
    "claude": "Claude Opus 4.8",
    "gemini": "Gemini 3.1 Pro",
    "gpt": "GPT-5.5",
}
COLUMNS = ["dataset", "group_id", "genre", "condition", "generator", "label", "text"]


def download(url, path):
    if path.exists():
        return
    print(f"다운로드 중: {path.name}", flush=True)
    partial = path.with_suffix(".partial")
    with requests.get(url, stream=True, timeout=60) as response:
        response.raise_for_status()
        with partial.open("wb") as file:
            shutil.copyfileobj(response.raw, file)
    partial.replace(path)


def clean(text):
    # 모든 글에서 같은 수의 단어를 사용한다. 글 안의 줄바꿈은 남긴다.
    text = normalize_text(text)
    words = list(re.finditer(r"\S+", text))
    if len(words) < WORD_LIMIT:
        return ""
    return text[:words[WORD_LIMIT - 1].end()]


def load_raid(cache):
    frames = []
    columns = ["id", "source_id", "domain", "model", "attack", "generation"]
    for shard, genre in RAID_SHARDS.items():
        path = cache / f"raid-{shard}.parquet"
        download(RAID_URL + f"{shard:04}.parquet", path)
        data = pd.read_parquet(
            path, columns=columns, filters=[("domain", "==", genre), ("attack", "==", "none")]
        ).dropna(subset=["generation", "source_id"])
        data["group_id"] = "raid:" + data["source_id"]
        data["text"] = data["generation"].map(clean)
        data = data[data["text"].ne("")]
        human = data[data["model"].eq("human")].drop_duplicates("group_id")
        ai = data[data["model"].ne("human") & data["group_id"].isin(human["group_id"])]
        # 원문마다 AI 결과를 하나 뽑아 같은 주제의 사람 글과 1:1로 맞춘다.
        ai = ai.sample(frac=1, random_state=SEED).drop_duplicates("group_id")
        ai = ai.head(450)
        human = human[human["group_id"].isin(ai["group_id"])]
        pair = pd.concat([human, ai]).rename(columns={"domain": "genre", "model": "generator"})
        pair["dataset"] = "RAID"
        pair["condition"] = "original"
        pair["label"] = pair["generator"].ne("human").astype(int)
        frames.append(pair[COLUMNS])
    return pd.concat(frames, ignore_index=True)


def load_epoch(cache):
    path = cache / "epoch.zip"
    download(EPOCH_URL, path)
    rows = []
    with zipfile.ZipFile(path) as archive:
        for name in sorted(archive.namelist()):
            if not name.endswith(".txt"):
                continue
            parts = name.split("/")
            if len(parts) == 5 and parts[1] == "corpus":
                _, _, genre, author, filename = parts
                if not filename.startswith("snippet_"):
                    continue
                condition, generator, label = "human", "human", 0
            elif len(parts) == 6 and parts[1] == "stages":
                _, _, stage, genre, author, filename = parts
                if stage not in {"vanilla", "style_transfer"}:
                    continue
                condition = "basic" if stage == "vanilla" else "imitation"
                generator = EPOCH_MODELS[Path(filename).stem]
                label = 1
            else:
                continue
            text = clean(archive.read(name).decode("utf-8-sig"))
            if text:
                group = f"epoch:{genre}/{author}"
                rows.append(["Epoch 2026", group, genre, condition, generator, label, text])
    return pd.DataFrame(rows, columns=COLUMNS)


def load_september(cache):
    path = cache / "september.parquet"
    download(SEPTEMBER_URL, path)
    data = pd.read_parquet(
        path, columns=["id", "label", "group", "lang", "generator", "text", "text_available"]
    )
    # 영어 사람 글과 AI 원문만 사용한다. 편집·재작성 글은 이번 분류 범위에서 뺀다.
    eligible = data["label"].eq("human") | (data["group"].eq("ai_raw") & data["label"].eq("ai"))
    data = data[eligible & data["lang"].eq("en") & data["text_available"]].dropna(subset=["text"]).copy()
    data["text"] = data["text"].map(clean)
    data = data[data["text"].ne("")].copy()
    data["dataset"] = "September 2026"
    data["group_id"] = "september:" + data["id"]
    data["genre"] = "mixed"
    data["condition"] = data["group"]
    data["generator"] = data["generator"].fillna("human")
    data["label"] = data["label"].eq("ai").astype(int)
    return data[COLUMNS]


def split_groups(data):
    # 같은 원문이나 같은 작가에서 나온 글이 학습과 평가에 동시에 들어가지 않게 한다.
    groups = data[["group_id", "genre"]].drop_duplicates()
    train, test = train_test_split(
        groups, test_size=0.30, random_state=SEED, stratify=groups["genre"]
    )
    assert set(train["group_id"]).isdisjoint(test["group_id"])
    data = data.copy()
    data["split"] = data["group_id"].isin(train["group_id"]).map({True: "train", False: "test"})
    # 내용이 같은 글이 양쪽에 남아 있으면 평가에서 빼 준다.
    train_texts = data.loc[data["split"].eq("train"), "text"]
    duplicate = data["split"].eq("test") & data["text"].isin(train_texts)
    return data[~duplicate]


def prepare_data(work_dir):
    cache = work_dir / "raw"
    cache.mkdir(parents=True, exist_ok=True)
    raid = split_groups(load_raid(cache))
    epoch = split_groups(load_epoch(cache))
    september = load_september(cache).assign(split="test")
    train_texts = pd.concat([raid, epoch]).query("split == 'train'")["text"]
    data = pd.concat([raid, epoch, september], ignore_index=True)
    data = data[~(data["split"].eq("test") & data["text"].isin(train_texts))]
    data = data.drop_duplicates(["dataset", "text"]).reset_index(drop=True)
    raid_rows = data["dataset"].eq("RAID")
    pair_sizes = data.loc[raid_rows].groupby("group_id")["label"].transform("size")
    incomplete_pairs = pair_sizes[pair_sizes.ne(2)].index
    data = data.drop(index=incomplete_pairs).reset_index(drop=True)

    with sqlite3.connect(work_dir / "documents.db") as database:
        data.to_sql("documents", database, if_exists="replace", index=False)
    print(data.groupby(["dataset", "split", "label"]).size().unstack(fill_value=0))
    return data
