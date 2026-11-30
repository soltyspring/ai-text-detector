"""AI 작성 글 판별에 쓸 문체 변수 추출

대소문자, 문장부호, 불용어도 판별 단서가 될 수 있어서
소문자 변환이나 문장부호 제거는 하지 않고 원문 그대로 계산한다.
"""
import math
import re
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

_WORD_RE = re.compile(r"[A-Za-z']+")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_PUNCT_RE = re.compile(r"[^\w\s]")

FEATURE_NAMES = [
    "char_count",
    "word_count",
    "sentence_count",
    "avg_word_length",
    "avg_sentence_length",
    "sentence_length_std",
    "unique_word_ratio",
    "vocabulary_entropy",
    "punctuation_ratio",
    "comma_count",
    "question_ratio",
    "exclamation_ratio",
    "uppercase_ratio",
    "repetition_ratio",
    "stopword_ratio",
    "paragraph_count",
]


def extract_features(text: str) -> dict:
    """글 하나에서 문체 변수 16개를 계산해 dict로 반환"""
    words = _WORD_RE.findall(text)
    sentences = [s for s in _SENT_SPLIT_RE.split(text.strip()) if s]
    paragraphs = [p for p in re.split(r"\n\s*\n", text) if p.strip()]

    n_chars = len(text)
    n_words = len(words)
    n_sents = max(len(sentences), 1)

    sent_lengths = [len(_WORD_RE.findall(s)) for s in sentences] or [0]
    lower_words = [w.lower() for w in words]
    counts = Counter(lower_words)

    if n_words:
        probs = np.array(list(counts.values())) / n_words
        entropy = float(-(probs * np.log2(probs)).sum())
        repeated = sum(c for c in counts.values() if c > 1)
    else:
        entropy = 0.0
        repeated = 0

    letters = [c for c in text if c.isalpha()]

    return {
        "char_count": n_chars,
        "word_count": n_words,
        "sentence_count": len(sentences),
        "avg_word_length": np.mean([len(w) for w in words]) if words else 0.0,
        "avg_sentence_length": float(np.mean(sent_lengths)),
        "sentence_length_std": float(np.std(sent_lengths)),
        "unique_word_ratio": len(counts) / n_words if n_words else 0.0,
        "vocabulary_entropy": entropy,
        "punctuation_ratio": len(_PUNCT_RE.findall(text)) / n_chars if n_chars else 0.0,
        "comma_count": text.count(","),
        "question_ratio": sum(s.rstrip().endswith("?") for s in sentences) / n_sents,
        "exclamation_ratio": sum(s.rstrip().endswith("!") for s in sentences) / n_sents,
        "uppercase_ratio": sum(c.isupper() for c in letters) / len(letters) if letters else 0.0,
        "repetition_ratio": repeated / n_words if n_words else 0.0,
        "stopword_ratio": sum(w in ENGLISH_STOP_WORDS for w in lower_words) / n_words if n_words else 0.0,
        "paragraph_count": len(paragraphs),
    }


def extract_features_df(texts) -> pd.DataFrame:
    """여러 글을 받아서 문체 변수 DataFrame으로 만든다"""
    return pd.DataFrame([extract_features(t) for t in texts], columns=FEATURE_NAMES)


def normalize_text(text: str) -> str:
    """서식만 정리한다 (공백, 유니코드, 마크다운). 문체는 건드리지 않음"""
    import unicodedata

    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"^\s*#{1,6}\s*", "", text, flags=re.MULTILINE)   # 마크다운 제목 (#)
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)                     # 굵은 글씨 (**)
    text = re.sub(r"^\s*[-*]\s+", "", text, flags=re.MULTILINE)     # 목록 기호 (-, *)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def truncate_words(text: str, max_words: int = 300) -> str:
    """max_words 단어까지만 남긴다. 가능하면 마지막 문장이 끝나는 곳에서 자른다"""
    words = text.split()
    if len(words) <= max_words:
        return text
    cut = " ".join(words[:max_words])
    last_end = max(cut.rfind("."), cut.rfind("!"), cut.rfind("?"))
    return cut[: last_end + 1] if last_end > len(cut) // 2 else cut
