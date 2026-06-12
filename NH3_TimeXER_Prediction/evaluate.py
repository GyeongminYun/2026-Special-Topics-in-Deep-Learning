"""
evaluate.py — NH3_TimeXER_Prediction
TimeXER 모델 평가 및 결과 취합.

출력: results/Exp4_TimeXER_results_by_step.csv
"""

import sys
from pathlib import Path
_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(_ROOT))

import numpy as np
import torch
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from timexer_model import TimeXERForecast
from config import FEATURE_COMBINATIONS, CONDITION

from preprocessing.normalizer import load_scaler, inverse_transform_nh3

DATA_DIR    = _ROOT / 'data' / 'processed' / f'condition_{CONDITION}'
RESULTS_DIR = _ROOT / 'results'
CKPT_DIR    = RESULTS_DIR / 'checkpoints'

MODEL_NAME  = 'timexer'
EXP_NAME    = 'Exp4_TimeXER'
D_MODEL     = 64
N_LAYERS    = 2


def get_model(n_features: int, pred_len: int) -> torch.nn.Module:
    return TimeXERForecast(n_features=n_features, d_model=D_MODEL,
                           n_layers=N_LAYERS, pred_len=pred_len)


def evaluate_single(combo_id: str, pred_len: int = 1,
                    device: str | None = None) -> list[dict]:
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    feature_indices = FEATURE_COMBINATIONS[combo_id]['indices']
    combo_name      = FEATURE_COMBINATIONS[combo_id]['name']
    n_features      = len(feature_indices)

    X_test  = np.load(DATA_DIR / f'X_test_pred{pred_len}.npy')[:, :, feature_indices]
    y_test  = np.load(DATA_DIR / f'y_test_pred{pred_len}.npy')
    ts_test = np.load(DATA_DIR / f'ts_test_pred{pred_len}.npy', allow_pickle=True)

    scaler    = load_scaler(CONDITION)
    ckpt_path = CKPT_DIR / f'{MODEL_NAME}_B_{combo_id}_pred{pred_len}.pt'

    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    model = get_model(n_features, pred_len)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model = model.to(device).eval()

    with torch.no_grad():
        y_pred_scaled = model(torch.from_numpy(X_test).to(device)).cpu().numpy()

    y_true_ppm = inverse_transform_nh3(y_test,        scaler)
    y_pred_ppm = inverse_transform_nh3(y_pred_scaled, scaler)

    case_id   = f'{MODEL_NAME}_B_{combo_id}_pred{pred_len}'
    n_samples = len(X_test)

    rows = []
    for step in range(1, pred_len + 1):
        t_ppm = y_true_ppm[:, step - 1]
        p_ppm = y_pred_ppm[:, step - 1]
        t_sc  = y_test[:, step - 1]
        p_sc  = y_pred_scaled[:, step - 1]

        rows.append({
            'case_id':      case_id,
            'model':        MODEL_NAME,
            'combo_id':     combo_id,
            'combo_name':   combo_name,
            'n_features':   n_features,
            'pred_len':     pred_len,
            'horizon_step': step,
            'n_samples':    n_samples,
            'r2_ppm':       round(r2_score(t_ppm, p_ppm),                   6),
            'rmse_ppm':     round(np.sqrt(mean_squared_error(t_ppm, p_ppm)), 6),
            'mae_ppm':      round(mean_absolute_error(t_ppm, p_ppm),         6),
            'r2_scaled':    round(r2_score(t_sc, p_sc),                      6),
            'rmse_scaled':  round(np.sqrt(mean_squared_error(t_sc, p_sc)),   6),
            'mae_scaled':   round(mean_absolute_error(t_sc, p_sc),           6),
        })

    print(f"[eval] {case_id} | "
          f"RMSE={rows[0]['rmse_ppm']:.4f} ppm  R²={rows[0]['r2_ppm']:.4f}")

    _cache_predictions(case_id, ts_test, y_true_ppm, y_pred_ppm)
    return rows


def _cache_predictions(case_id, ts, y_true, y_pred):
    cache_dir = RESULTS_DIR / '_pred_cache'
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(cache_dir / f'{case_id}_ts.npy',   ts)
    np.save(cache_dir / f'{case_id}_true.npy', y_true)
    np.save(cache_dir / f'{case_id}_pred.npy', y_pred)


def evaluate_all() -> pd.DataFrame:
    ckpt_files = sorted(CKPT_DIR.glob(f'{MODEL_NAME}_B_*.pt'))
    if not ckpt_files:
        print(f"[eval_all] No checkpoints found in {CKPT_DIR}")
        return pd.DataFrame()

    device   = 'cuda' if torch.cuda.is_available() else 'cpu'
    all_rows = []

    for ckpt in ckpt_files:
        stem  = ckpt.stem
        parts = stem.split('_')
        try:
            pred_len = int(parts[-1][4:])
            combo_id = parts[-2]
        except Exception:
            print(f"  [skip] Cannot parse: {ckpt.name}")
            continue

        if combo_id not in FEATURE_COMBINATIONS:
            print(f"  [skip] Unknown combo: {combo_id}")
            continue

        try:
            rows = evaluate_single(combo_id, pred_len, device)
            all_rows.extend(rows)
        except Exception as e:
            print(f"  [ERROR] {stem}: {e}")

    if not all_rows:
        print("[eval_all] No results.")
        return pd.DataFrame()

    df = pd.DataFrame(all_rows)

    combo_order = {c: i for i, c in enumerate(FEATURE_COMBINATIONS.keys())}
    df['_combo_ord'] = df['combo_id'].map(combo_order).fillna(99)
    df = df.sort_values(
        ['pred_len', '_combo_ord', 'horizon_step']
    ).drop(columns=['_combo_ord']).reset_index(drop=True)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = RESULTS_DIR / f'{EXP_NAME}_results_by_step.csv'
    df.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f"\n[eval_all] Saved → {csv_path}  ({len(df)} rows)")

    _plot_summary(df)
    _print_table(df)
    return df


def _plot_summary(df: pd.DataFrame) -> None:
    step1     = df[df['horizon_step'] == 1].copy()
    pred_lens = sorted(step1['pred_len'].unique())

    fig, axes = plt.subplots(1, len(pred_lens),
                             figsize=(6 * len(pred_lens), 4),
                             squeeze=False)

    for col_idx, pred_len in enumerate(pred_lens):
        ax  = axes[0][col_idx]
        sub = step1[step1['pred_len'] == pred_len].sort_values('combo_id')

        if sub.empty:
            ax.set_visible(False)
            continue

        combos = sub['combo_id'].tolist()
        rmses  = sub['rmse_ppm'].tolist()
        x      = range(len(combos))

        bars = ax.bar(x, rmses, color='mediumpurple')
        ax.set_xticks(x)
        ax.set_xticklabels(combos, rotation=45, ha='right', fontsize=7)
        ax.set_ylabel('RMSE (ppm)')
        ax.set_title(f'{MODEL_NAME.upper()} | pred={pred_len}({pred_len*30}min)', fontsize=9)
        for b, v in zip(bars, rmses):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.001,
                    f'{v:.3f}', ha='center', va='bottom', fontsize=6)

    plt.suptitle(f'{EXP_NAME} — Sensor Combination RMSE (step 1)', fontsize=12)
    plt.tight_layout()
    path = RESULTS_DIR / f'{EXP_NAME}_summary.png'
    plt.savefig(path, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"[plot] Saved → {path}")


def _print_table(df: pd.DataFrame) -> None:
    print('\n' + '=' * 80)
    print(f'{EXP_NAME} 성능 요약 (horizon_step=1)')
    print('=' * 80)
    cols = ['case_id', 'combo_name', 'n_features', 'pred_len', 'r2_ppm', 'rmse_ppm', 'mae_ppm']
    print(df[df['horizon_step'] == 1][cols].to_string(index=False))


if __name__ == '__main__':
    evaluate_all()
