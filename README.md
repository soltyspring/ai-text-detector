# AI Text Detector

머신러닝 기반 생성형 AI 작성 문서 판별 모델 개발 및 주요 판별 요인 분석

(Development of a Machine Learning–Based AI-Generated Text Detector and Analysis of Key Discriminative Features)

## 프로젝트 소개

AI가 쓴 글과 사람이 쓴 글을 구별하는 머신러닝 모델을 만들고, 모델이 어떤 특징을 보고 판별하는지 분석하는 프로젝트입니다.

이번 프로젝트에서 확인하려는 것은 세 가지입니다.

1. 어떤 모델이 가장 잘 판별하는지 (Logistic Regression, Decision Tree, Random Forest, SVM, XGBoost)
2. 어떤 특징을 쓸 때 가장 잘 판별하는지 (문체 변수, TF-IDF, 둘을 합친 것)
3. AI 글을 구별하는 데 중요한 특징이 무엇인지 (Feature Importance, 회귀 계수)

## 진행 계획

아직 초기 단계라 노트북 파일은 앞으로 만들 예정입니다. 지금은 특징 추출 코드(`src/features.py`)만 있습니다.

| 단계 | 할 일 | 파일 (예정) |
|---|---|---|
| 1. 데이터 수집 | Hugging Face RAID에서 사람 글 1만 개, AI 글 1만 개 수집 (`attack == none`만 사용) | `01_collect.ipynb` |
| 2. 저장 | SQLite에 저장 (`data/processed/documents.db`) | `01_collect.ipynb` |
| 3. 전처리 | 서식 정리, 길이 맞추기, 1:1 비율 맞추기, `source_id` 기준으로 학습/평가 분할 | `02_preprocess.ipynb` |
| 4. EDA | 기술통계, 상관계수, 사람 글과 AI 글의 분포 비교 | `03_eda.ipynb` |
| 5. 특징 추출 | 문체 변수 16개, TF-IDF | `src/features.py` |
| 6. 모델링 | 모델 5개 × 특징 3종류 성능 비교 | `04_modeling.ipynb` |
| 7. 요인 분석 | Feature Importance, LR 계수, TF-IDF 상위 단어 | `05_analysis.ipynb` |
| 8. 오류 분석 | 장르별, 길이별 성능과 잘못 판별한 사례 | `05_analysis.ipynb` |
| (선택) 추가 검증 | TextSight 2026 데이터, GPT-6.2로 만든 글로 검증 | `06_validation.ipynb` |

## 전처리할 때 지킬 것

- 문체를 그대로 남깁니다. 대소문자, 문장부호, 불용어도 사람 글과 AI 글을 구별하는 단서가 될 수 있어서 소문자 변환이나 문장부호 제거는 하지 않습니다.
- 글 길이나 서식(마크다운 등), 클래스 개수 차이만 보고 맞히는 일이 없도록 이런 조건은 미리 맞춰 둡니다.
- 데이터 누수를 막기 위해 TF-IDF와 스케일러는 학습 데이터로만 fit합니다. 정답을 알려 줄 수 있는 `model`, `source_id`, `decoding`, `attack` 컬럼은 입력에서 뺍니다.

## 문체 변수 (16개)

`src/features.py`의 `extract_features()`에서 계산합니다.

- 길이: `char_count`, `word_count`, `sentence_count`, `paragraph_count`
- 단어, 문장: `avg_word_length`, `avg_sentence_length`, `sentence_length_std`
- 어휘 다양성: `unique_word_ratio`, `vocabulary_entropy`, `repetition_ratio`, `stopword_ratio`
- 문장부호, 대소문자: `punctuation_ratio`, `comma_count`, `question_ratio`, `exclamation_ratio`, `uppercase_ratio`

## 데이터

| 데이터셋 | 용도 | 링크 |
|---|---|---|
| RAID (ACL 2024) | 학습, 기본 평가 | https://huggingface.co/datasets/liamdugan/raid |
| TextSight AI Text Detection Benchmark 2026 | (선택) 최신 모델 글로 검증 | https://huggingface.co/datasets/textsightai/ai-text-detection-benchmark-2026 |
| Defactify Text Dataset | (선택) 다른 출처 데이터로 검증 | https://arxiv.org/abs/2510.22874 |

원본 데이터와 DB 파일은 용량이 커서 저장소에 올리지 않았습니다. 노트북을 실행하면 `data/` 폴더 아래에 만들어집니다.

## 실행 방법

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
jupyter lab
```

## 폴더 구조

```
ai-text-detector/
├── notebooks/     단계별 Jupyter 노트북
├── src/           공통으로 쓰는 함수 (특징 추출 등)
├── data/
│   ├── raw/       원본 데이터 (git에 올리지 않음)
│   └── processed/ SQLite DB, 전처리 결과 (git에 올리지 않음)
├── figures/       그래프, 시각화 결과
└── reports/       최종 보고서, 발표 자료 PDF
```

## 생성형 AI 사용 내역

- ChatGPT, Claude: 주제 선정, 실험 설계 조언, 코드 작성 보조
- GPT-6.2: (선택 실험) 검증용 AI 작성 문서 생성
