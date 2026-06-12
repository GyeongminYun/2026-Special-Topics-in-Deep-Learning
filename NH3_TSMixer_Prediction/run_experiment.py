"""
run_experiment.py — NH3_TSMixer_Prediction
TSMixer 실험 진입점.

사용법:
  python run_experiment.py --preprocess
  python run_experiment.py --combo c01 --pred_len 1
  python run_experiment.py --all
  python run_experiment.py --all --pred_lens 4 8
  python run_experiment.py --evaluate
"""

import sys
import argparse
import traceback
from pathlib import Path
_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

import numpy as np
from config import FEATURE_COMBINATIONS, CONDITION

MODEL_NAME    = 'tsmixer'
RUN_PRED_LENS = [1, 4, 8]

TRAIN_RATIO = 0.8
VAL_RATIO   = 0.1


def run_preprocess() -> None:
    from preprocessing.load_data import load_and_segment
    from preprocessing.spike_detector import remove_spikes
    from preprocessing.normalizer import fit_scaler, transform, save_scaler
    from preprocessing.window_generator import make_windows

    out_dir = _HERE / 'data' / 'processed' / f'condition_{CONDITION}'
    if all((out_dir / f'X_train_pred{p}.npy').exists() for p in [1, 4, 8]):
        print(f"[preprocess] Data already exists at {out_dir} — skipping.")
        return

    print(f"\n{'='*60}")
    print(f"[preprocess] Condition {CONDITION}")
    print('=' * 60)

    df = load_and_segment()
    df = remove_spikes(df)

    n     = len(df)
    t_end = int(n * TRAIN_RATIO)
    v_end = int(n * (TRAIN_RATIO + VAL_RATIO))

    train_df = df.iloc[:t_end].reset_index(drop=True)
    val_df   = df.iloc[t_end:v_end].reset_index(drop=True)
    test_df  = df.iloc[v_end:].reset_index(drop=True)

    print(f"  Split: train={len(train_df):,} / val={len(val_df):,} / test={len(test_df):,}")

    scaler = fit_scaler(train_df)
    save_scaler(scaler, CONDITION)

    train_scaled = transform(train_df, scaler)
    val_scaled   = transform(val_df,   scaler)
    test_scaled  = transform(test_df,  scaler)

    train_seg = train_df['segment_id'].values
    val_seg   = val_df['segment_id'].values
    test_seg  = test_df['segment_id'].values

    train_ts = train_df['생성시각'].values.astype('datetime64[ns]')
    val_ts   = val_df['생성시각'].values.astype('datetime64[ns]')
    test_ts  = test_df['생성시각'].values.astype('datetime64[ns]')

    out_dir.mkdir(parents=True, exist_ok=True)

    for pred_len in [1, 4, 8]:
        X_train, y_train, _ = make_windows(train_scaled, train_seg, pred_len=pred_len, timestamps=train_ts)
        X_val,   y_val,   _ = make_windows(val_scaled,   val_seg,   pred_len=pred_len, timestamps=val_ts)
        X_test,  y_test, ts_test = make_windows(test_scaled, test_seg, pred_len=pred_len, timestamps=test_ts)

        np.save(out_dir / f'X_train_pred{pred_len}.npy', X_train)
        np.save(out_dir / f'y_train_pred{pred_len}.npy', y_train)
        np.save(out_dir / f'X_val_pred{pred_len}.npy',   X_val)
        np.save(out_dir / f'y_val_pred{pred_len}.npy',   y_val)
        np.save(out_dir / f'X_test_pred{pred_len}.npy',  X_test)
        np.save(out_dir / f'y_test_pred{pred_len}.npy',  y_test)
        np.save(out_dir / f'ts_test_pred{pred_len}.npy', ts_test)

        print(f"  pred_len={pred_len}: X_train{X_train.shape} | "
              f"X_val{X_val.shape} | X_test{X_test.shape}")

    print(f"[preprocess] Done → {out_dir}")


def _ensure_data(pred_len: int) -> None:
    data_file = _HERE / 'data' / 'processed' / f'condition_{CONDITION}' / f'X_train_pred{pred_len}.npy'
    if not data_file.exists():
        print(f"[run] Data not found for pred_len={pred_len}. Running preprocessing...")
        run_preprocess()


def run_single(combo_id: str, pred_len: int) -> list[dict]:
    from train import train
    from evaluate import evaluate_single

    _ensure_data(pred_len)
    train(combo_id=combo_id, pred_len=pred_len)
    return evaluate_single(combo_id=combo_id, pred_len=pred_len)


def build_parser() -> argparse.ArgumentParser:
    combos = list(FEATURE_COMBINATIONS.keys())
    p = argparse.ArgumentParser(
        description=f'NH3 센서 조합 실험 — {MODEL_NAME.upper()}',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument('--preprocess', action='store_true', help='전처리만 실행')
    p.add_argument('--combo', choices=combos, help='센서 조합: c01~c16')
    p.add_argument('--pred_len', type=int, choices=[1, 4, 8], default=1,
                   help='예측 horizon: 1(30분) / 4(2시간) / 8(4시간)')
    p.add_argument('--all', action='store_true', dest='run_all',
                   help='전체 조합 일괄 실행')
    p.add_argument('--pred_lens', type=int, nargs='+', choices=[1, 4, 8],
                   default=RUN_PRED_LENS,
                   help='실행할 pred_len 목록 (기본: 1 4 8). 예: --pred_lens 8')
    p.add_argument('--evaluate', action='store_true', help='결과 취합 및 CSV 생성')
    return p


def main() -> None:
    parser = build_parser()
    args   = parser.parse_args()

    if args.preprocess:
        run_preprocess()
        return

    if args.run_all:
        run_preprocess()

        combos = list(FEATURE_COMBINATIONS.keys())
        total  = len(combos) * len(args.pred_lens)
        done   = 0
        failed = []

        for pred_len in args.pred_lens:
            for combo_id in combos:
                done += 1
                tag = f'{MODEL_NAME}_B_{combo_id}_pred{pred_len}'
                print(f'\n[{done}/{total}] {tag}')
                try:
                    run_single(combo_id, pred_len)
                except Exception as e:
                    print(f'[ERROR] {tag}: {e}')
                    traceback.print_exc()
                    failed.append(tag)

        from evaluate import evaluate_all
        evaluate_all()

        if failed:
            print(f'\n[완료] 실패: {len(failed)}/{total}')
            for f in failed:
                print(f'  - {f}')
        else:
            print(f'\n[완료] 전체 {total}가지 실험 성공!')
        return

    if args.evaluate:
        from evaluate import evaluate_all
        evaluate_all()
        return

    if args.combo:
        run_single(args.combo, args.pred_len)
        return

    parser.print_help()
    sys.exit(1)


if __name__ == '__main__':
    main()
