# AI Text Detector

데이터분석 기말 프로젝트입니다. 사람과 AI가 쓴 영어 글의 차이를 살펴보고, 2024년 글로 학습한 판별기가 2026년 모델의 글에서도 통하는지 확인했습니다.

[실험 결과와 그래프](reports/results.md)

## 실행 방법

Python 3.11 환경에서 실행했습니다. 그래프의 한글 표시에는 맑은 고딕, Noto Sans CJK KR 등의 한글 글꼴이 필요합니다. 첫 실행에서는 공개 데이터 약 660MB를 내려받습니다.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_analysis.py --work-dir 'Z:\.solty\junk\ai-text-detector\재실행'
```

`--work-dir`에 원자료, SQLite DB, 집계 CSV를 저장합니다. 그래프는 `figures/`에 저장합니다. 사용하는 데이터의 출처와 포함 기준은 결과 보고서에 적었습니다.

## 코드 읽는 순서

1. `src/prepare_data.py`에서 자료를 받아 앞 150단어로 맞추고, 같은 원문과 같은 작가가 학습·평가에 겹치지 않게 나눕니다.
2. `src/features.py`에서 평균 문장 길이와 반복 단어 비율 등 문체 변수 16개를 계산합니다.
3. `run_analysis.py`에서 TF-IDF와 로지스틱 회귀로 분류하고, 기존 자료만 썼을 때와 2026년 자료를 추가했을 때를 비교합니다.
4. `src/plots.py`에서 Matplotlib으로 정확도, 오판, 점수 분포와 문체 차이를 그립니다.

## Google Colab에서 실행

[코랩 노트북](notebooks/ai_text_detector_colab.ipynb)을 Colab에서 열고 위에서부터 실행합니다. 2번 단계에서 `ai-text-detector-colab.zip`을 올립니다. ZIP 루트에는 `run_analysis.py`와 `src/`가 있어야 합니다. 데이터 다운로드부터 평가표와 그래프까지 노트북에서 확인할 수 있습니다.

### 수업 실습과 연결되는 코드

| 주차 | 코랩에서 직접 실행하는 내용 |
|---|---|
| 3~5주차 | pandas로 행 확인, 결측치·중복 검사, 그룹별 개수 집계 |
| 5주차, 7주차 | `describe()`와 `corr()`로 문체 변수 탐색 |
| 10주차 | 로지스틱 회귀, 정확도·정밀도·재현율, 혼동행렬 |
| 11주차 | Matplotlib 히스토그램과 분류 결과 그래프 |
| 13주차 | `TfidfVectorizer`로 텍스트를 수치화하고 분류 |

공개 자료 다운로드와 원문·작가 단위 분할은 `src/prepare_data.py`에 있습니다. 여러 학습 조건을 반복하는 코드는 `run_analysis.py`에 있습니다.

## 11월 공개 응답으로 추가 실험

[11월 추가 평가 보고서](reports/november-results.md)에서 GPT-6.2 Astra, Claude Fable 5.2, Gemini 4 Carbon의 모델별 검출 결과와 Gemini 4 Neon을 포함한 별도 소규모 확인 결과를 볼 수 있습니다.

```powershell
.\.venv\Scripts\python.exe run_november.py --work-dir 'Z:\.solty\junk\ai-text-detector\재실행' --november-dir 'Z:\.solty\junk\ai-text-detector\11월-재실행'
```

`--work-dir`에는 앞선 실험의 SQLite DB를 재사용합니다. `--november-dir`에는 새 원자료 및 집계 CSV가 저장됩니다.

## 한국어 논설문 실험

영어 실험과 별도로 [KatFish 논설문](https://aclanthology.org/2025.acl-long.1030/)에서 한국어 기준 모델을 학습합니다. 글을 앞 100어절로 맞추고, 주제 단위로 학습과 평가를 나눕니다. 글자 2~4개 단위의 TF-IDF와 로지스틱 회귀를 사용합니다.

```powershell
.\.venv\Scripts\python.exe run_korean.py --work-dir 'Z:\.solty\junk\ai-text-detector\한국어-재실행'
```

`--samples-dir`로 한국어 Neon 응답을 담은 TXT 폴더를 지정하면 각 응답의 판별 결과도 CSV에 기록합니다. AI 응답만 제출하면 검출 편수만 확인할 수 있습니다.

`--ko-detect`를 추가하면 KatFish와 겹치는 글을 제외한 Ko-Detect v2 외부 평가도 함께 실행합니다. [한국어 외부 평가 결과와 발표 대본](reports/korean-external-results.md)

### 한국어 모델 개선 비교

[개선 전후 결과와 발표 대본](reports/korean-improvement.md)에서 Ko-Detect v1 학습 자료를 추가한 효과를 확인할 수 있습니다. 주제별 학습·검증·평가 분할과 결과 표는 다음 명령으로 재현합니다.

```powershell
.\.venv\Scripts\python.exe run_korean_improvement.py --work-dir 'Z:\.solty\junk\ai-text-detector\한국어-재실행' --output-dir 'Z:\.solty\junk\ai-text-detector\한국어-개선-재실행'
```

`--samples-dir`에 Neon TXT 폴더를 지정하면 두 모델에서 나온 각 응답의 점수도 출력합니다.

### GPT·Claude·Gemini 한국어 생성 글 비교

[공통 프롬프트](prompts/korean-100.txt)를 각 서비스에 붙여 넣고 이어서 10편씩 받습니다. 응답을 서비스별 UTF-8 JSONL 또는 JSON 배열 파일로 모으고, 화면에 표시된 모델 이름을 기록합니다. [직접 수집한 300편의 결과와 발표 대본](reports/korean-ai100-results.md)

```powershell
.\.venv\Scripts\python.exe run_korean_batch_evaluation.py --gpt gpt.jsonl --claude claude.jsonl --gemini gemini.jsonl --work-dir 'Z:\.solty\junk\ai-text-detector\한국어-재실행' --output-dir 'Z:\.solty\junk\ai-text-detector\한국어-300편-평가'
```

세 서비스 모두에서 유효한 응답을 받은 주제로 검출률을 비교합니다. 생성 글은 평가에만 쓰며, 결과 폴더에 모델별 그래프와 모델·장르별 표, 누락과 중복 기록을 남깁니다. `--gpt-model`, `--claude-model`, `--gemini-model`로 실제 모델 이름을 지정할 수 있습니다.

별도 재학습 실험은 생성 글을 주제로 나누고 사람 글을 더해 세 판별기를 비교합니다. [재학습 결과, 발표 대본 및 재실행 방법](reports/korean-ai100-retraining.md)

### 한국어 문장 끝맺음과 연결 표현 비교

재학습에 추가한 AI 글 240편과 사람 글 220편의 앞 100어절에서 완결 문장을 골랐습니다. 종결어미와 문장 첫머리의 연결 표현을 문장 100개당 몇 번 쓰는지 비교했습니다. 글쓰기 지시와 장르가 달라 이 결과는 이번 자료에서 관찰한 문체 차이입니다. [문체 비교 그래프](figures/12_korean_style_comparison.png)

```powershell
.\.venv\Scripts\python.exe -m pip install kiwipiepy==0.25.1
.\.venv\Scripts\python.exe run_korean_style.py --work-dir 'Z:\.solty\junk\ai-text-detector\한국어-재실행' --output-dir 'Z:\.solty\junk\ai-text-detector\한국어-문체-비교'
```
