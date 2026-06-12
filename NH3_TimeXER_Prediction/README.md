# NH3 Concentration Prediction — TimeXER

축산 악취 센서 데이터를 이용한 NH3(암모니아) 농도 예측 실험.  
**TimeXER 모델** 기반으로 16가지 센서 조합 × 3가지 예측 구간(30분·2시간·4시간)을 비교 분석.

## 실험 개요

| 항목 | 내용 |
|------|------|
| 예측 대상 | NH3 (암모니아, ppm) |
| 입력 길이 | 48 steps (24시간, 30분 간격) |
| 예측 구간 | pred_len = 1 (30분 후), 4 (2시간 후), 8 (4시간 후) |
| 센서 조합 | 16가지 (c01~c16): NH3 단독 ~ NH3+온도+습도+미세먼지+대기압 |
| 전처리 조건 | 조건 B: NH3 > 10 ppm 스파이크 선형 보간 |
| 정규화 | MinMaxScaler (train set 기준 fit) |
| 데이터 분할 | train 80% / val 10% / test 10% |

## 모델 구조

TimeXER (NeurIPS 2024): NH3를 내생 변수(endogenous), 나머지 센서를 외생 변수(exogenous)로 분리하는 패치 Transformer.

```
입력: (batch, 48, n_features)
  ├─ NH3 (index 0)
  │   → 비중첩 패치 (8 steps × 6개)
  │   → patch embedding + positional embedding
  │   + learnable global token
  │   → 7 endogenous tokens
  │
  └─ 나머지 센서 (index 1~)
      → 각 센서별 Linear(48 → d_model)
      → n_exog tokens

Encoder × 2:
  Self-Attention (endogenous tokens 간)
  Cross-Attention (global token → exogenous tokens)  ← NH3 단독 시 생략
  FFN

global token → Linear → (batch, pred_len)
```

- EarlyStopping: patience=20, min_delta=1e-6
- Optimizer: Adam, lr=1e-3
- Max epochs: 300, Batch size: 64

## 환경 설정

```bash
conda env create -f environment.yml
conda activate op
```

> **GPU 사용 시 (CUDA 12.1):** PyTorch는 자동으로 GPU를 감지합니다.  
> CPU 전용 환경에서도 정상 동작합니다.

## 데이터 준비

이 실험에 사용된 원본 데이터는 공개되지 않습니다.  
데이터 파일(xlsx)을 보유한 경우 아래 방법으로 경로를 설정하세요.

**방법 1: 환경변수 설정 (권장)**
```bash
# Windows
set NH3_DATA_PATH=C:\path\to\250722_칠성양돈(사무실,외부)(15010342)_악취데이터.xlsx
```

**방법 2: preprocessing/load_data.py 직접 수정**
```python
# load_data.py 상단의 _CANDIDATES 리스트에 경로 추가
_CANDIDATES = [
    Path(r"C:\your\path\to\data.xlsx"),
    ...
]
```

## 실행 방법

### 1단계: 전처리 (처음 한 번만)
```bash
python run_experiment.py --preprocess
```
→ `data/processed/condition_B/` 에 .npy 파일 생성

### 2단계: 학습 및 평가

**단일 조합 테스트 (smoke test)**
```bash
python run_experiment.py --combo c01 --pred_len 1
```

**전체 실험 (16조합 × 3 pred_len = 48회)**
```bash
python run_experiment.py --all
```

**특정 pred_len만 실행**
```bash
python run_experiment.py --all --pred_lens 1
python run_experiment.py --all --pred_lens 4 8
```

**평가만 재실행 (체크포인트 존재 시)**
```bash
python run_experiment.py --evaluate
```

## 결과 파일

```
results/
├── checkpoints/    timexer_B_c01_pred1.pt ~ timexer_B_c16_pred8.pt  (48개)
├── logs/           에포크별 학습 손실 로그
├── _pred_cache/    예측값 .npy (시각화용)
└── Exp4_TimeXER_results_by_step.csv   최종 성능 (R², RMSE, MAE)
```

CSV 컬럼: `case_id, model, combo_id, combo_name, n_features, pred_len, horizon_step, n_samples, r2_ppm, rmse_ppm, mae_ppm, r2_scaled, rmse_scaled, mae_scaled`

## 센서 조합 목록

| ID | 조합 | 입력 feature 수 |
|----|------|----------------|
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

## 파일 구조

```
NH3_TimeXER_Prediction/
├── README.md
├── environment.yml
├── config.py               센서 조합 정의 (c01~c16)
├── preprocessing/
│   ├── load_data.py        Excel 로드 + 세그먼트 분리
│   ├── spike_detector.py   NH3 스파이크 제거 (조건 B)
│   ├── normalizer.py       MinMaxScaler fit/save/load
│   └── window_generator.py 슬라이딩 윈도우 생성
├── timexer_model.py        TimeXER 모델 정의
├── train.py                학습 루프 + EarlyStopping
├── evaluate.py             평가 + CSV/그래프 생성
├── run_experiment.py       실험 진입점 (CLI)
└── results/
    ├── checkpoints/
    ├── logs/
    └── _pred_cache/
```
