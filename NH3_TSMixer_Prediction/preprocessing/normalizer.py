"""
normalizer.py
Train set 기준 MinMaxScaler fit/transform/저장/로드.
"""

import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import MinMaxScaler

SCALER_DIR = Path(__file__).resolve().parent.parent / "data" / "scalers"
FEATURE_COLS = ['암모니아[ppm]', '온도[°C]', '습도[%]', '미세먼지[μg/m³]', '대기압[hPa]']


def fit_scaler(train_df: pd.DataFrame) -> MinMaxScaler:
    """Train set 기준으로 MinMaxScaler를 fit."""
    scaler = MinMaxScaler()
    scaler.fit(train_df[FEATURE_COLS].values)
    return scaler


def transform(df: pd.DataFrame, scaler: MinMaxScaler) -> np.ndarray:
    """정규화 변환. Returns shape (n_samples, 5) float32."""
    return scaler.transform(df[FEATURE_COLS].values).astype(np.float32)


def save_scaler(scaler: MinMaxScaler, condition: str) -> Path:
    """스케일러를 pkl로 저장."""
    SCALER_DIR.mkdir(parents=True, exist_ok=True)
    path = SCALER_DIR / f"scaler_{condition}.pkl"
    with open(path, 'wb') as f:
        pickle.dump(scaler, f)
    print(f"[normalizer] Scaler saved → {path}")
    return path


def load_scaler(condition: str) -> MinMaxScaler:
    """저장된 스케일러 로드."""
    path = SCALER_DIR / f"scaler_{condition}.pkl"
    if not path.exists():
        raise FileNotFoundError(
            f"Scaler not found: {path}\n"
            f"Run preprocessing first: python run_experiment.py --preprocess"
        )
    with open(path, 'rb') as f:
        return pickle.load(f)


def inverse_transform_nh3(y_scaled: np.ndarray, scaler: MinMaxScaler) -> np.ndarray:
    """NH3 컬럼(index 0)만 역정규화."""
    nh3_min = scaler.data_min_[0]
    nh3_max = scaler.data_max_[0]
    return y_scaled * (nh3_max - nh3_min) + nh3_min
