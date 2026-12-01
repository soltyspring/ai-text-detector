"""분류 성능, 오판 사례, 문체 차이를 그래프로 그린다."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.ticker import PercentFormatter

COLORS = ["#687787", "#46758a", "#308479", "#bd5d36"]
FEATURE_LABELS = {
    "char_count": "글자 수", "word_count": "영어 단어 수",
    "sentence_count": "문장 수", "paragraph_count": "문단 수",
    "avg_word_length": "평균 단어 길이", "avg_sentence_length": "평균 문장 길이",
    "sentence_length_std": "문장 길이의 편차", "unique_word_ratio": "서로 다른 단어 비율",
    "vocabulary_entropy": "어휘 엔트로피", "punctuation_ratio": "문장부호 비율",
    "comma_count": "쉼표 수", "question_ratio": "물음표 문장 비율",
    "exclamation_ratio": "느낌표 문장 비율", "uppercase_ratio": "대문자 비율",
    "repetition_ratio": "반복 단어 비율", "stopword_ratio": "영어 불용어 비율",
}


def finish(fig, path):
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def draw_plots(data, features, predictions, metrics, holdouts, september_models, coefficients, folder):
    folder.mkdir(parents=True, exist_ok=True)
    fonts = {font.name for font in font_manager.fontManager.ttflist}
    for font in ["Malgun Gothic", "AppleGothic", "Noto Sans CJK KR", "NanumGothic"]:
        if font in fonts:
            plt.rcParams["font.family"] = font
            break
    plt.rcParams["axes.unicode_minus"] = False

    # 사람 글과 AI 글을 맞힌 비율을 같은 비중으로 계산한 점수다.
    table = metrics.pivot(index="dataset", columns="detector", values="balanced_accuracy")
    table = table.loc[["RAID", "Epoch 2026", "September 2026"], metrics["detector"].unique()]
    ax = table.plot.bar(figsize=(11, 5), color=COLORS, width=0.75)
    for bars in ax.containers:
        ax.bar_label(bars, labels=[f"{bar.get_height():.0%}" for bar in bars], padding=3, fontsize=9)
    totals = metrics.groupby("dataset")["n"].first()
    ax.set_xticklabels([f"{name}\n{totals[name]:,}개" for name in table.index], rotation=0)
    ax.axhline(0.5, color="#4d555c", linestyle=":", linewidth=1)
    ax.set(title="기존 자료로 학습한 판별기는 2026년 자료에서도 통할까?",
           xlabel="", ylabel="균형 정확도", ylim=(0, 1.12))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(loc="upper center", ncol=2, frameon=False)
    finish(ax.figure, folder / "01_accuracy.png")

    # 상대적으로 적은 생성 모델 표본도 분모와 함께 보여 준다.
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    for ax, metric, color, count, denominator, title in [
        (axes[0], "recall", COLORS[2], "tp", ("tp", "fn"), "AI 글을 잡아낸 비율"),
        (axes[1], "false_positive_rate", COLORS[3], "fp", ("tn", "fp"), "사람 글을 AI로 잘못 분류한 비율"),
    ]:
        bars = ax.barh(holdouts["generator"], holdouts[metric], color=color)
        labels = []
        for _, row in holdouts.iterrows():
            total = row[denominator[0]] + row[denominator[1]]
            labels.append(f"{row[count]:.0f}/{total:.0f} ({row[metric]:.0%})")
        ax.bar_label(bars, labels=labels, padding=4, fontsize=9)
        ax.set(title=title, xlim=(0, 1.25))
        ax.set_xticks(np.linspace(0, 1, 5))
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.invert_yaxis()
    fig.suptitle("학습에서 각각 제외한 2026년 생성 모델로 평가 · Epoch 2026", fontsize=15)
    finish(fig, folder / "02_unseen_models.png")

    modern = predictions[predictions["dataset"].eq("Epoch 2026")]
    combined_names = metrics["detector"].unique()[-2:]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7), sharey=True, layout="constrained")
    bins = np.linspace(0, 1, 16)
    for ax, name in zip(axes, combined_names):
        rows = modern[modern["detector"].eq(name)]
        for condition, label, color in [
            ("human", "사람 글", COLORS[1]),
            ("basic", "AI 기본 생성", COLORS[2]),
            ("imitation", "AI 문체 모방", COLORS[3]),
        ]:
            scores = rows.loc[rows["condition"].eq(condition), "score"]
            weights = np.full(len(scores), 1 / len(scores))
            ax.hist(scores, bins=bins, weights=weights, histtype="step", lw=2,
                    color=color, label=f"{label} ({len(scores)}개)")
        ax.axvline(0.5, linestyle=":", color="#4d555c", label="판별 기준 0.5")
        ax.set(title=name, xlabel="AI 쪽 점수", xlim=(0, 1))
    axes[0].set_ylabel("각 그룹 내 비율")
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1].legend(frameon=False, fontsize=9)
    fig.suptitle("사람 글과 AI 글의 점수가 겹치는 구간 · Epoch 2026", fontsize=15)
    finish(fig, folder / "03_score_overlap.png")

    training = data["dataset"].eq("RAID") & data["split"].eq("train")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3), layout="constrained")
    for ax, feature in zip(axes, ["avg_sentence_length", "repetition_ratio", "punctuation_ratio"]):
        values = [features.loc[training & data["label"].eq(label), feature] for label in (0, 1)]
        ax.boxplot(values, showfliers=False)
        ax.set_xticks([1, 2], ["사람 글", "AI 글"])
        ax.set_title(FEATURE_LABELS[feature])
        if feature.endswith("_ratio"):
            ax.yaxis.set_major_formatter(PercentFormatter(1))
    fig.suptitle("사람 글과 AI 글의 문체 차이 · RAID 학습 자료", fontsize=15)
    finish(fig, folder / "04_text_features.png")

    top = sorted(coefficients, key=lambda name: abs(coefficients[name]))[-8:]
    fig, ax = plt.subplots(figsize=(8.4, 4.8), layout="constrained")
    values = [coefficients[name] for name in top]
    ax.barh([FEATURE_LABELS[name] for name in top], values,
            color=[COLORS[3] if value > 0 else COLORS[1] for value in values])
    ax.axvline(0, color="#4d555c", linewidth=1)
    ax.set(title="판별에 많이 반영된 문체 변수 · 2026 자료를 추가한 모델",
           xlabel="회귀 계수 (표준편차 1 기준)   ← 사람 쪽     AI 쪽 →")
    finish(fig, folder / "05_style_coefficients.png")


    # 최신 모델 중 일부를 골라 외부 자료에서 몇 편을 잡았는지 표시한다.
    names = ["gpt-6-astra", "gpt-6-luna", "claude-opus-5.5",
             "gemini-3.8-flash", "deepseek-v4-pro-0813"]
    external = september_models[september_models["generator"].isin(names)]
    rates = external.pivot(index="generator", columns="detector", values="recall")
    rates = rates.loc[names, combined_names]
    ax = rates.plot.barh(figsize=(10, 5), color=[COLORS[2], COLORS[3]], width=0.65)
    for bars, name in zip(ax.containers, combined_names):
        rows = external[external["detector"].eq(name)].set_index("generator").loc[names]
        labels = [f"{row.detected:.0f}/{row.n:.0f}" for row in rows.itertuples()]
        ax.bar_label(bars, labels=labels, padding=3)
    ax.set(title="외부 자료에서 최신 AI 모델의 글을 몇 편 잡았을까?",
           xlabel="AI 글을 잡아낸 비율", ylabel="", xlim=(0, 1.15))
    ax.set_xticks(np.linspace(0, 1, 5))
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.invert_yaxis()
    ax.legend(frameon=False, loc="lower right")
    finish(ax.figure, folder / "06_september_models.png")

def draw_korean_results(katfish, ko_detect, neon, path):
    available = {font.name for font in font_manager.fontManager.ttflist}
    for font in ["Malgun Gothic", "AppleGothic", "Noto Sans CJK KR", "NanumGothic"]:
        if font in available:
            plt.rcParams["font.family"] = font
            break

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    names = ["정확도", "AI 글 검출률", "사람 글 오탐률"]
    columns = ["accuracy", "recall", "false_positive_rate"]
    x = np.arange(len(names))
    for move, result, label, color in [
        (-0.18, katfish.iloc[0], "KatFish 내부 평가", COLORS[1]),
        (0.18, ko_detect.iloc[0], "Ko-Detect v2 외부 평가", COLORS[3]),
    ]:
        bars = axes[0].bar(x + move, result[columns].tolist(), width=0.35, label=label, color=color)
        axes[0].bar_label(bars, fmt=lambda value: f"{value:.1%}", padding=3, fontsize=9)
    axes[0].set(ylim=(0, 1.19), title="같은 한국어 판별기의 내부·외부 평가")
    axes[0].set_xticks(x, names)
    axes[0].yaxis.set_major_formatter(PercentFormatter(1.0))
    axes[0].set_yticks(np.linspace(0, 1, 6))
    axes[0].legend(loc="upper center", frameon=False, fontsize=9, ncol=2)

    topics = ["SNS 실명제", "교육 평가", "학교폭력 예방", "성별과 진로"]
    scores = neon.set_index("file")["ai_score"].reindex([f"neon_ko_{i:02}.txt" for i in range(1, 5)])
    ax = axes[1]
    ax.axvline(0.50, linestyle="--", color="#687787", label="판별 기준 0.50")
    ax.scatter(scores, topics, color=COLORS[2], zorder=3)
    for topic, score in zip(topics, scores):
        ax.annotate(f"{score:.3f}", (score, topic), xytext=(5, 0), textcoords="offset points", va="center")
    ax.set(xlim=(0.48, 0.57), xlabel="AI 쪽 점수", title="직접 생성한 Gemini 4 Neon 논설문")
    ax.invert_yaxis()
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    path.parent.mkdir(parents=True, exist_ok=True)
    finish(fig, path)
