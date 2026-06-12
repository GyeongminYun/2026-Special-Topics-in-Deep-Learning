"""
load_data.py
xlsx 파일 로드, 컬럼 정리, 시간 gap 기준 세그먼트 분리.

데이터 경로 설정 방법 (우선순위):
  1. 환경변수 NH3_DATA_PATH 에 xlsx 파일 경로를 지정
     Windows: set NH3_DATA_PATH=C:\\path\\to\\data.xlsx
  2. 환경변수가 없으면 아래 _CANDIDATES 경로를 순서대로 시도
"""

import os
import pandas as pd
from pathlib import Path

_FNAME = "250722_칠성양돈(사무실,외부)(15010342)_악취데이터.xlsx"

# 환경변수 우선, 없으면 기본 경로 탐색
_ENV_PATH = os.environ.get('NH3_DATA_PATH')
_CANDIDATES = [
    Path(r"D:\OP_Mamba\code_op_Mamba\data\dataset") / _FNAME,
    Path(r"D:\OP_Mamba\code_op_Mamba\dataset") / _FNAME,
    Path(__file__).resolve().parent.parent / "data" / "raw" / _FNAME,
]
DATA_PATH = Path(_ENV_PATH) if _ENV_PATH else next(
    (p for p in _CANDIDATES if p.exists()), _CANDIDATES[0]
)

HEADER_ROW = 6
GAP_THRESHOLD = pd.Timedelta(hours=2)

TIME_COL = '생성시각'
FEATURE_COLS = ['암모니아[ppm]', '온도[°C]', '습도[%]', '미세먼지[μg/m³]', '대기압[hPa]']


def load_raw_data() -> pd.DataFrame:
    """Excel 로드, 필요 컬럼만 선택, 시간순 정렬."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Data file not found: {DATA_PATH}\n"
            f"Set the NH3_DATA_PATH environment variable to your xlsx file path.\n"
            f"  Windows: set NH3_DATA_PATH=C:\\path\\to\\{_FNAME}"
        )
    df = pd.read_excel(DATA_PATH, header=HEADER_ROW)
    df = df[[TIME_COL] + FEATURE_COLS].copy()
    df[TIME_COL] = pd.to_datetime(df[TIME_COL])
    df = df.sort_values(TIME_COL).reset_index(drop=True)

    for col in FEATURE_COLS:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    df = df.dropna(subset=[TIME_COL]).reset_index(drop=True)
    return df


def assign_segments(df: pd.DataFrame, gap_threshold: pd.Timedelta = GAP_THRESHOLD) -> pd.DataFrame:
    """연속 행 사이 시간 gap > gap_threshold 기준으로 세그먼트 ID 부여."""
    df = df.copy()
    gaps = df[TIME_COL].diff()
    breaks = gaps > gap_threshold
    df['segment_id'] = breaks.cumsum().astype(int)
    return df


def load_and_segment(gap_threshold: pd.Timedelta = GAP_THRESHOLD) -> pd.DataFrame:
    """
    데이터 로드 + 세그먼트 분리.

    Returns:
        DataFrame with columns: 생성시각, 암모니아[ppm], 온도[°C], 습도[%],
                                 미세먼지[μg/m³], 대기압[hPa], segment_id
    """
    df = load_raw_data()
    df = assign_segments(df, gap_threshold)

    n_segs = df['segment_id'].nunique()
    print(f"[load_data] Loaded {len(df):,} rows → {n_segs} segments "
          f"(gap threshold: {gap_threshold})")
    return df


if __name__ == '__main__':
    df = load_and_segment()
    print(df.head())
    print(df['segment_id'].value_counts().sort_index().head(10))
