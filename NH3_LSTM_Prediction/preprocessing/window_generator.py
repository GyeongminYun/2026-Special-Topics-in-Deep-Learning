"""
window_generator.py
슬라이딩 윈도우 생성. 세그먼트 경계를 절대 넘지 않음.
"""

import numpy as np

INPUT_LEN = 48  # 24시간 (30분 × 48)


def make_windows(
    scaled_array: np.ndarray,
    segment_ids: np.ndarray,
    input_len: int = INPUT_LEN,
    pred_len: int = 1,
    timestamps: np.ndarray | None = None,
) -> tuple:
    """
    세그먼트별 슬라이딩 윈도우 생성.

    Args:
        scaled_array: (n_samples, n_features) 정규화된 numpy array (5개 feature 전체)
        segment_ids:  (n_samples,) 세그먼트 ID array
        input_len:    입력 시퀀스 길이 (기본 48)
        pred_len:     예측 길이 (1, 4, 8)
        timestamps:   (n_samples,) datetime64 array (옵션)

    Returns:
        X:   (n_windows, input_len, n_features)
        y:   (n_windows, pred_len) — NH3(feature index 0) 값만
        ts:  (n_windows,) datetime64 — 각 윈도우의 예측 시작 시각 (timestamps 제공 시)
    """
    X_list, y_list, ts_list = [], [], []
    min_seg_len = input_len + pred_len

    for seg_id in np.unique(segment_ids):
        mask = segment_ids == seg_id
        seg = scaled_array[mask]
        seg_ts = timestamps[mask] if timestamps is not None else None

        if len(seg) < min_seg_len:
            continue

        for i in range(len(seg) - min_seg_len + 1):
            X_list.append(seg[i: i + input_len])
            y_list.append(seg[i + input_len: i + input_len + pred_len, 0])
            if seg_ts is not None:
                ts_list.append(seg_ts[i + input_len])

    if not X_list:
        n_feat = scaled_array.shape[1]
        result = (
            np.empty((0, input_len, n_feat), dtype=np.float32),
            np.empty((0, pred_len), dtype=np.float32),
        )
        if timestamps is not None:
            result = result + (np.empty(0, dtype='datetime64[ns]'),)
        return result

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.float32)

    if timestamps is not None:
        ts = np.array(ts_list, dtype='datetime64[ns]')
        return X, y, ts
    return X, y
