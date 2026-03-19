"""
MIMIC-IV-ECG 캐시 생성 스크립트.

wfdb.rdrecord() + scipy 전처리를 1회만 수행하고
numpy memmap으로 저장 → 이후 학습 시 디스크 I/O 없이 즉시 로드.

Usage:
    conda run -n biosignal python cache_mimic.py \
        --data_dir ./datasets/mimic-ecg \
        --max_records 30000 \
        --out_dir ./datasets/mimic-ecg-cache \
        --num_workers 16
"""
import os
import sys
import argparse
import numpy as np
import pandas as pd
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data.preprocessing import PreprocessingPipeline


def process_record(args):
    """단일 레코드 처리. ProcessPoolExecutor에서 호출."""
    rel_path, data_dir = args
    import wfdb
    abs_path = os.path.join(data_dir, rel_path)
    preprocessor = PreprocessingPipeline(
        sample_rate=500, mode="standard", notch_freq=60.0, normalize=False
    )
    try:
        record = wfdb.rdrecord(abs_path)
        signal = record.p_signal.T.astype(np.float32)  # (12, 5000)
        signal = preprocessor(signal).astype(np.float32)
        if not np.isfinite(signal).all():
            signal = np.nan_to_num(signal, nan=0.0, posinf=0.0, neginf=0.0)
        # shape 맞추기
        if signal.shape != (12, 5000):
            out = np.zeros((12, 5000), dtype=np.float32)
            r = min(signal.shape[0], 12)
            c = min(signal.shape[1], 5000)
            out[:r, :c] = signal[:r, :c]
            signal = out
    except Exception:
        signal = np.zeros((12, 5000), dtype=np.float32)
    return signal


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir",    default="./datasets/mimic-ecg")
    parser.add_argument("--max_records", type=int, default=30000)
    parser.add_argument("--out_dir",     default="./datasets/mimic-ecg-cache")
    parser.add_argument("--num_workers", type=int, default=16)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    cache_path  = os.path.join(args.out_dir, f"mimic_{args.max_records}rec.npy")
    index_path  = os.path.join(args.out_dir, f"mimic_{args.max_records}rec_paths.txt")

    if os.path.exists(cache_path):
        print(f"캐시 이미 존재: {cache_path}")
        arr = np.load(cache_path, mmap_mode='r')
        print(f"  shape: {arr.shape}  ({arr.nbytes/1e9:.2f} GB)")
        return

    # ── 레코드 목록 ──
    csv_path = os.path.join(args.data_dir, "record_list.csv")
    df = pd.read_csv(csv_path)
    paths = df["path"].tolist()
    rng = np.random.default_rng(42)
    idx = rng.permutation(len(paths))[:args.max_records]
    selected = [paths[i] for i in idx]

    print(f"레코드: {len(selected):,}  →  {len(selected)*12:,} 샘플")
    print(f"저장 경로: {cache_path}")
    print(f"예상 크기: {len(selected)*12*5000*4/1e9:.2f} GB")

    # ── 병렬 전처리 ──
    results = [None] * len(selected)
    jobs = [(p, args.data_dir) for p in selected]

    with ProcessPoolExecutor(max_workers=args.num_workers) as exe:
        futures = {exe.submit(process_record, j): i for i, j in enumerate(jobs)}
        for fut in tqdm(as_completed(futures), total=len(futures), desc="전처리"):
            i = futures[fut]
            results[i] = fut.result()

    # ── numpy 저장 ──
    print("numpy 저장 중...")
    arr = np.stack(results, axis=0)  # (N, 12, 5000)
    np.save(cache_path, arr)

    with open(index_path, "w") as f:
        f.write("\n".join(selected))

    print(f"완료: {arr.shape}  ({arr.nbytes/1e9:.2f} GB)")
    print(f"  캐시: {cache_path}")
    print(f"  인덱스: {index_path}")


if __name__ == "__main__":
    main()
