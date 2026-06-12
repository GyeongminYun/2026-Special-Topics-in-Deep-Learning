# NH3 Concentration Prediction — Sensor Feature Combination Study

> **[한국어](#한국어) | [English](#english)**

---

<a name="한국어"></a>
# 한국어

축산 악취 센서 데이터를 이용한 NH3(암모니아) 농도 예측 실험.  
LSTM, TSMixer, TimeXER 3가지 모델에 대해 16가지 센서 조합 × 3가지 예측 구간을 비교 분석합니다.

---

## 저장소 구조

```
2026-Special-Topics-in-Deep-Learning/
├── NH3_LSTM_Prediction/       # LSTM 기반 예측 실험
├── NH3_TSMixer_Prediction/    # TSMixer 기반 예측 실험
└── NH3_TimeXER_Prediction/    # TimeXER 기반 예측 실험
```

각 폴더는 독립적으로 실행 가능하며, 동일한 환경과 데이터를 사용합니다.

---

## 실험 개요

| 항목 | 내용 |
|------|------|
| 예측 대상 | NH3 (암모니아, ppm) |
| 입력 길이 | 48 steps (24시간, 30분 간격) |
| 예측 구간 | 1 step (30분 후) / 4 step (2시간 후) / 8 step (4시간 후) |
| 센서 조합 | 16가지 (c01~c16): NH3 단독 ~ NH3+온도+습도+미세먼지+대기압 |
| 전처리 조건 | 조건 B: NH3 > 10 ppm 스파이크 선형 보간 제거 |
| 데이터 분할 | train 80% / val 10% / test 10% |
| 정규화 | MinMaxScaler (train set 기준 fit) |

---

## 환경 설정

### environment.yml 사용 (권장)

```bash
conda env create -f NH3_LSTM_Prediction/environment.yml
conda activate op
```

> 3개 폴더의 `environment.yml`은 동일합니다. 어느 폴더 것을 사용해도 됩니다.

### 주요 패키지

| 패키지 | 버전 |
|--------|------|
| Python | 3.10 |
| PyTorch | 2.5.1 |
| NumPy | 2.2.6 |
| Pandas | 2.3.3 |
| scikit-learn | 1.7.2 |
| matplotlib | 3.10.8 |
| openpyxl | 3.1.5 |

> GPU 사용 시 (CUDA 12.1): PyTorch가 자동으로 GPU를 감지합니다. CPU 환경에서도 정상 동작합니다.

---

## 데이터 준비

원본 데이터(xlsx)는 비공개입니다. 데이터를 보유한 경우 아래와 같이 경로를 설정하세요.

**방법 1: 환경변수 설정 (권장)**
```bash
# Windows
set NH3_DATA_PATH=C:\path\to\250722_칠성양돈(사무실,외부)(15010342)_악취데이터.xlsx
```

**방법 2: load_data.py 직접 수정**
```python
# preprocessing/load_data.py 의 _CANDIDATES 리스트에 경로 추가
_CANDIDATES = [
    Path(r"C:\your\path\to\data.xlsx"),
    ...
]
```

---

## 실행 방법

원하는 모델 폴더로 이동 후 실행합니다.

```bash
cd NH3_LSTM_Prediction      # 또는 NH3_TSMixer_Prediction / NH3_TimeXER_Prediction
```

### 1단계: 전처리 (처음 한 번만)
```bash
python run_experiment.py --preprocess
```

### 2단계: 학습 및 평가

```bash
# 단일 조합 테스트
python run_experiment.py --combo c01 --pred_len 1

# 전체 실험 (16조합 × 3 pred_len = 48회)
python run_experiment.py --all

# 특정 pred_len만 실행
python run_experiment.py --all --pred_lens 1
python run_experiment.py --all --pred_lens 4 8

# 평가만 재실행 (체크포인트 존재 시)
python run_experiment.py --evaluate
```

---

## 모델 설명

### LSTM (`NH3_LSTM_Prediction/`)
```
2-layer LSTM (hidden=64) → LayerNorm → Linear → (batch, pred_len)
```

### TSMixer (`NH3_TSMixer_Prediction/`)
Google Research (2023). Temporal Mixing + Feature Mixing 블록 기반 All-MLP 아키텍처.
```
TemporalMixing (shared Linear, seq_len→seq_len)
FeatureMixing  (2-layer MLP, n_features→d_model→n_features)  ×2
→ Linear (seq_len→pred_len, NH3 채널만 사용)
```

### TimeXER (`NH3_TimeXER_Prediction/`)
NeurIPS 2024. NH3를 내생 변수, 나머지 센서를 외생 변수로 분리하는 패치 Transformer.
```
NH3      → 비중첩 패치(8step×6개) + global token → endogenous tokens
기타 센서 → Linear(48→d_model) → exogenous tokens
Encoder ×2: Self-Attention + Cross-Attention(global→exog) + FFN
→ global token → Linear → (batch, pred_len)
```

---

## 결과 파일

학습 완료 후 각 폴더의 `results/` 에 저장됩니다.

```
results/
├── checkpoints/     모델 가중치 (.pt)
├── logs/            에포크별 학습 손실
├── _pred_cache/     예측값 캐시 (.npy)
└── Exp{N}_{MODEL}_results_by_step.csv   최종 성능 (R², RMSE, MAE)
```

---

## 센서 조합 목록 (c01~c16)

| ID | 조합 | feature 수 |
|----|------|-----------|
| c01 | NH3 | 1 |
| c02 | NH3+온도 | 2 |
| c03 | NH3+습도 | 2 |
| c04 | NH3+미세먼지 | 2 |
| c05 | NH3+대기압 | 2 |
| c06 | NH3+온도+습도 | 3 |
| c07 | NH3+온도+미세먼지 | 3 |
| c08 | NH3+온도+대기압 | 3 |
| c09 | NH3+습도+미세먼지 | 3 |
| c10 | NH3+습도+대기압 | 3 |
| c11 | NH3+미세먼지+대기압 | 3 |
| c12 | NH3+온도+습도+미세먼지 | 4 |
| c13 | NH3+온도+습도+대기압 | 4 |
| c14 | NH3+온도+미세먼지+대기압 | 4 |
| c15 | NH3+습도+미세먼지+대기압 | 4 |
| c16 | NH3+온도+습도+미세먼지+대기압 | 5 |

---

<a name="english"></a>
# English

Prediction experiments for NH3 (ammonia) concentration using livestock odor sensor data.  
Compares 3 models (LSTM, TSMixer, TimeXER) across 16 sensor feature combinations × 3 prediction horizons.

---

## Repository Structure

```
2026-Special-Topics-in-Deep-Learning/
├── NH3_LSTM_Prediction/       # LSTM-based prediction
├── NH3_TSMixer_Prediction/    # TSMixer-based prediction
└── NH3_TimeXER_Prediction/    # TimeXER-based prediction
```

Each folder is self-contained and can be run independently.

---

## Experiment Overview

| Item | Details |
|------|---------|
| Target | NH3 (ammonia, ppm) |
| Input length | 48 steps (24 hours, 30-min intervals) |
| Prediction horizons | 1 step (30 min) / 4 steps (2 hours) / 8 steps (4 hours) |
| Feature combos | 16 combinations (c01–c16): NH3 only → NH3 + temp + humidity + dust + pressure |
| Preprocessing | Condition B: NH3 > 10 ppm spike removal via linear interpolation |
| Data split | train 80% / val 10% / test 10% |
| Normalization | MinMaxScaler fitted on train set |

---

## Environment Setup

### Using environment.yml (recommended)

```bash
conda env create -f NH3_LSTM_Prediction/environment.yml
conda activate op
```

> All 3 folders share the same `environment.yml`. Any one of them can be used.

### Key packages

| Package | Version |
|---------|---------|
| Python | 3.10 |
| PyTorch | 2.5.1 |
| NumPy | 2.2.6 |
| Pandas | 2.3.3 |
| scikit-learn | 1.7.2 |
| matplotlib | 3.10.8 |
| openpyxl | 3.1.5 |

> With GPU (CUDA 12.1): PyTorch detects GPU automatically. CPU-only environments also work.

---

## Data Preparation

The original dataset (xlsx) is not publicly available.  
If you have access to the data file, configure the path using one of the methods below.

**Method 1: Environment variable (recommended)**
```bash
# Windows
set NH3_DATA_PATH=C:\path\to\250722_칠성양돈(사무실,외부)(15010342)_악취데이터.xlsx

# Linux / macOS
export NH3_DATA_PATH=/path/to/250722_칠성양돈(사무실,외부)(15010342)_악취데이터.xlsx
```

**Method 2: Edit load_data.py directly**
```python
# Add your path to the _CANDIDATES list in preprocessing/load_data.py
_CANDIDATES = [
    Path(r"C:\your\path\to\data.xlsx"),
    ...
]
```

---

## How to Run

Navigate to the desired model folder first.

```bash
cd NH3_LSTM_Prediction      # or NH3_TSMixer_Prediction / NH3_TimeXER_Prediction
```

### Step 1: Preprocessing (once only)
```bash
python run_experiment.py --preprocess
```

### Step 2: Training and Evaluation

```bash
# Single combination test
python run_experiment.py --combo c01 --pred_len 1

# Full experiment (16 combos × 3 pred_len = 48 runs)
python run_experiment.py --all

# Specific pred_len only
python run_experiment.py --all --pred_lens 1
python run_experiment.py --all --pred_lens 4 8

# Evaluation only (if checkpoints exist)
python run_experiment.py --evaluate
```

---

## Model Descriptions

### LSTM (`NH3_LSTM_Prediction/`)
```
2-layer LSTM (hidden=64) → LayerNorm → Linear → (batch, pred_len)
```

### TSMixer (`NH3_TSMixer_Prediction/`)
Google Research (2023). All-MLP architecture with Temporal and Feature Mixing blocks.
```
TemporalMixing: shared Linear (seq_len → seq_len), applied per feature
FeatureMixing:  2-layer MLP (n_features → d_model → n_features), applied per timestep  ×2
→ Linear (seq_len → pred_len, NH3 channel only)
```

### TimeXER (`NH3_TimeXER_Prediction/`)
NeurIPS 2024. Patch Transformer that separates NH3 as endogenous and other sensors as exogenous variables.
```
NH3      → non-overlapping patches (8 steps × 6) + global token → endogenous tokens
Others   → Linear(48 → d_model) per sensor → exogenous tokens
Encoder ×2: Self-Attention + Cross-Attention(global → exog) + FFN
→ global token → Linear → (batch, pred_len)
```

---

## Output Files

After training, results are saved in `results/` inside each model folder.

```
results/
├── checkpoints/     model weights (.pt)
├── logs/            per-epoch training loss
├── _pred_cache/     prediction cache (.npy)
└── Exp{N}_{MODEL}_results_by_step.csv   final metrics (R², RMSE, MAE)
```

---

## Sensor Combination List (c01–c16)

| ID | Features | # features |
|----|----------|-----------|
| c01 | NH3 | 1 |
| c02 | NH3 + Temperature | 2 |
| c03 | NH3 + Humidity | 2 |
| c04 | NH3 + PM (fine dust) | 2 |
| c05 | NH3 + Pressure | 2 |
| c06 | NH3 + Temp + Humidity | 3 |
| c07 | NH3 + Temp + PM | 3 |
| c08 | NH3 + Temp + Pressure | 3 |
| c09 | NH3 + Humidity + PM | 3 |
| c10 | NH3 + Humidity + Pressure | 3 |
| c11 | NH3 + PM + Pressure | 3 |
| c12 | NH3 + Temp + Humidity + PM | 4 |
| c13 | NH3 + Temp + Humidity + Pressure | 4 |
| c14 | NH3 + Temp + PM + Pressure | 4 |
| c15 | NH3 + Humidity + PM + Pressure | 4 |
| c16 | NH3 + Temp + Humidity + PM + Pressure | 5 |
