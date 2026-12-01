# 한국어 AI 글 판별기 실험

데이터분석 기말 프로젝트입니다. **공개 데이터로 학습한 판별기가 2026년에 직접 모은 GPT·Claude·Gemini 글도 잡을 수 있는지** 확인했습니다. 영어 공개 자료에서 시작해 한국어 데이터 수집, 전처리, 재학습으로 이어갔습니다.

- **직접 수집한 생성 글 300편**에서 기존 두 판별기는 같은 **1편만 검출(0.3%)**했습니다.
- 재학습 전후에 **같은 평가용 생성 글 60편**을 넣자 검출 편수는 **0편에서 60편**으로 늘었습니다. 같은 사람 글 137편에서 오탐은 **1편에서 4편(0.7% → 2.9%)**으로 늘었습니다.

[재학습 결과](#3-직접-수집한-글과-사람-글을-더해-재학습했습니다) · [코랩 실행 화면](#google-colab-실행-화면) · [실험 재현](#실험-재현)

## 1. 공개 데이터에서 기준을 잡았습니다

사람과 ChatGPT가 쓴 단편을 비교한 실험에서는 424명 중 167명(39.4%)이 사람이 쓴 글을 맞혔습니다. 판별기도 사람 글을 AI 글로 오인할 수 있어, 이 프로젝트에서는 AI 글 검출률과 사람 글 오탐률을 함께 봤습니다. [단편 비교 논문](https://doi.org/10.1017/jdm.2026.10042) · [판별기 오탐 사례](https://www.newsis.com/view/NISX20260821_0003757862)

| 진행 순서 | 확인한 결과 |
|---|---|
| **영어 공개 자료** | [RAID](https://aclanthology.org/2024.acl-long.674/)와 [EvoBench](https://aclanthology.org/2025.findings-acl.754/)를 참고했습니다. RAID로만 학습한 판별기에 별도 2026년 영어 글 830편을 넣으니 균형 정확도가 **39.0%**였습니다. Epoch AI의 2026년 글을 학습에 보태자 **66.5%**로 올랐고, 이후 11월 공개 단편도 추가로 확인했습니다. [영어 실험](reports/results.md) · [11월 추가 검증](reports/november-results.md) |
| **한국어 기준 모델** | [KatFish](https://aclanthology.org/2025.acl-long.1030/)로 학습한 모델은 KatFish 내부 평가 267편에서 정확도 **96.6%**, Ko-Detect v2 외부 평가 714편에서 **69.5%**였습니다. [한국어 외부 평가](reports/korean-external-results.md) |
| **한국어 학습 자료 보강** | Ko-Detect v1 글 3,008편을 학습에 보탰습니다. 두 판별기를 같은 Ko-Detect v2 글 **316편**에 넣으니 AI 글 검출률은 **41.4% → 86.2%**, 사람 글 오탐률은 **5.6% → 1.4%**로 바뀌었습니다. [공개 자료 보강 실험](reports/korean-improvement.md) |

11월 단편을 추가한 영어 판별기는 같은 단편 평가 720편에서 기준 모델의 **25.0%**보다 높은 **96.9%**의 균형 정확도를 기록했습니다. 별도 9월 자료 830편에서 11월 자료를 보탠 효과는 **66.5% → 69.9%**였습니다. 평가 자료에 따라 개선 폭이 달라졌습니다. [11월 추가 검증](reports/november-results.md)

**전처리와 판별 방법.** 한국어 글의 서식과 공백을 정리하고, 짧은 글과 중복을 확인한 뒤 **앞 100어절**로 맞췄습니다. 이어진 글자 2~4개를 TF-IDF로 수치화해 로지스틱 회귀로 분류했습니다. AI 글 판정 기준은 **0.50**으로 고정했습니다.

## 2. 한국어 생성 글 300편을 직접 평가했습니다

공개 데이터에서 오른 성능이 직접 수집한 글에도 이어지는지 확인했습니다. 글짓기·대안 제시·설명·주장·찬반 글로 [공통 주제 100개](prompts/korean-100.txt)를 만들고 모델마다 100편씩 받았습니다.

| 생성 모델 | KatFish 기준 | Ko-Detect 보강 |
|---|---:|---:|
| GPT Astra 6.2 | 0/100 | 0/100 |
| Claude Opus 5.5 | 0/100 | 0/100 |
| Gemini Neon | 1/100 | 1/100 |
| **합계** | **1/300 (0.3%)** | **1/300 (0.3%)** |

두 판별기가 잡은 글은 같은 Gemini 응답 한 편이었습니다. 세 모델 모두 목표 분량을 지킨 공통 주제 28개의 **84편**만 따로 봐도 두 판별기 모두 0편을 검출했습니다. [생성 글 원본](data/ai100) · [300편 평가 보고서](reports/korean-ai100-results.md) · [판별 점수 분포](figures/10_korean_ai100_scores.png)

## 3. 직접 수집한 글과 사람 글을 더해 재학습했습니다

같은 주제의 세 모델 응답을 한 묶음으로 나눴습니다. **80개 주제의 생성 글 240편**과 Ko-Detect v1의 **사람 글 220편**을 기존 학습 자료에 추가했습니다. 남겨 둔 **20개 주제의 생성 글 60편**과 학습 주제와 겹치는 글을 제외한 **사람 글 137편**으로 세 판별기를 똑같이 평가했습니다.

| 같은 평가 자료 | KatFish 기준 | Ko-Detect 보강 | 이번 재학습 |
|---|---:|---:|---:|
| GPT Astra 6.2 검출 | 0/20 | 0/20 | **20/20 (100%)** |
| Claude Opus 5.5 검출 | 0/20 | 0/20 | **20/20 (100%)** |
| Gemini Neon 검출 | 0/20 | 0/20 | **20/20 (100%)** |
| 사람 글 오탐 | 7/137 (5.1%) | 1/137 (0.7%) | **4/137 (2.9%)** |

앞서 검출한 Gemini 한 편은 평가용 60편에 포함되지 않았습니다. 이번 100%는 **같은 세 생성 모델과 공통 프롬프트 형식에서 주제를 바꿔 평가한 결과**입니다. 사람 글은 별도 공개 자료에서 가져왔으므로, 같은 주제로 쓴 사람 글이나 새 생성 모델에서의 성능은 별도 평가가 필요합니다. [재학습 보고서와 발표 대본](reports/korean-ai100-retraining.md)

## Google Colab 실행 화면

실제 코랩에서 재학습과 평가를 실행해 로컬과 같은 결과를 확인했습니다.

![Google Colab에서 실행한 GPT·Claude·Gemini 검출률과 사람 글 오탐률 비교](figures/colab-retraining-comparison.jpg)

[코랩 노트북 열기](https://colab.research.google.com/drive/1qT6kUIW8g6sTn684HEjQt4PMQpS_H65V) · [검출·오탐 편수 표 캡처](figures/colab-retraining-table.jpg)

## 4. 주제 단어를 빼고 문체를 비교했습니다

명사 워드클라우드에는 ‘동네’, ‘사회’처럼 자료의 주제를 보여주는 단어가 많았습니다. 그래서 추가 학습에 쓰인 글에서 **종결어미와 문장 첫머리의 연결 표현**만 세었습니다. 문장 100개당 ‘-다/-ㄴ다/-는다’ 계열은 AI 글 **97.4회**, 사람 글 **52.7회**였습니다. 글쓰기 지시와 수집 방식도 문체에 영향을 줄 수 있습니다. [문체 비교 그래프](figures/12_korean_style_comparison.png)

## 실험 재현

Python 3.11을 사용했습니다. 첫 실행에서 공개 자료를 다운로드합니다. 영어 실험에는 공개 데이터 약 660MB가 필요합니다. 한글 그래프에는 맑은 고딕, Noto Sans CJK KR 등의 한글 글꼴이 필요합니다.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_korean_retraining.py --work-dir .\data\raw\korean --output-dir .\data\processed\korean-retraining
```

위 명령은 저장소의 생성 글 300편을 사용하고, 결과 폴더에 학습·평가 분할표, 판별 점수, 검출률·오탐률 표와 그래프를 저장합니다. 결과 폴더는 실행할 때마다 새 이름을 지정합니다.

<details>
<summary>이전 실험과 문체 분석 실행 방법</summary>

```powershell
# 영어 기준 실험과 11월 추가 검증
.\.venv\Scripts\python.exe run_analysis.py --work-dir .\data\raw\english
.\.venv\Scripts\python.exe run_november.py --work-dir .\data\raw\english --november-dir .\data\raw\november

# 한국어 공개 자료 평가와 Ko-Detect 보강
.\.venv\Scripts\python.exe run_korean.py --work-dir .\data\raw\korean --ko-detect
.\.venv\Scripts\python.exe run_korean_improvement.py --work-dir .\data\raw\korean --output-dir .\data\processed\korean-improvement

# 직접 수집한 한국어 300편 외부 평가
.\.venv\Scripts\python.exe run_korean_batch_evaluation.py --gpt data/ai100/gpt_Astra6.2_medium_korean_short_texts.json --claude data/ai100/claude_opus5.5_medium_korean_texts.jsonl --gemini data/ai100/gemini_NEON_medium_korean_short_texts.jsonl --gpt-model "GPT Astra 6.2" --claude-model "Claude Opus 5.5" --gemini-model "Gemini Neon" --work-dir .\data\raw\korean --output-dir .\data\processed\korean-ai100

# 문장 끝맺음과 연결 표현 비교
.\.venv\Scripts\python.exe -m pip install kiwipiepy==0.25.1
.\.venv\Scripts\python.exe run_korean_style.py --work-dir .\data\raw\korean --output-dir .\data\processed\korean-style
```

[영어 분석 코랩](notebooks/ai_text_detector_colab.ipynb) · [한국어 공개 자료 개선 코랩](notebooks/korean_improvement_colab.ipynb)

</details>

### 수업 내용과의 연결

| 수업 내용 | 프로젝트 적용 |
|---|---|
| pandas 데이터 정리 | 누락·중복 검사, 길이 정리, 그룹별 글 수 집계 |
| 기술통계와 상관분석 | 영어 글의 문장 길이와 단어 반복 등 문체 변수 탐색 |
| 분류와 평가 | TF-IDF, 로지스틱 회귀, 혼동행렬과 검출률·오탐률 비교 |
| Matplotlib 시각화 | 판별 점수 분포, 모델별 결과, 한국어 문장 끝맺음 비교 |
