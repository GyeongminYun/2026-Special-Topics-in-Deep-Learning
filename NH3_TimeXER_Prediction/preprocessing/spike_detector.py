"""
spike_detector.py
조건 B 전처리: 암모니아 10ppm 초과 값을 NaN으로 마킹 후 선형 보간.
"""

import numpy as np
import pandas as pd

SPIKE_THRESHOLD = 10.0
TARGET_COL = '암모니아[ppm]'


def remove_spikes(
    df: pd.DataFrame,
    threshold: float = SPIKE_THRESHOLD,
    target_col: str = TARGET_COL,
) -> pd.DataFrame:
    """
    threshold 초과 값을 NaN으로 대체한 뒤 선형 보간 (조건 B).
    transform을 사용해 segment_id 컬럼을 보존.
    """
    df = df.copy()
    spike_mask = df[target_col] > threshold
    n_spikes = spike_mask.sum()

    df.loc[spike_mask, target_col] = np.nan

    df[target_col] = df.groupby('segment_id')[target_col].transform(
        lambda g: g.interpolate(method='linear', limit_direction='both')
    )

    print(f"[spike_detector] Removed {n_spikes} spikes (>{threshold} ppm) "
          f"and interpolated linearly.")
    return df
