"""
전체 데이터셋 캐시 생성 스크립트.

wfdb 로딩 + scipy 전처리를 1회만 수행하고 numpy로 저장.
이후 학습 시 시작 시간을 수 분 → 수 초로 단축.

캐시 대상:
  PTB-XL     → cache/ptbxl_signals.npy (N,12,5000), labels.npy, folds.npy
  MIT-BIH    → cache/mitbih_segments.npy (N,1,5000)
               cache/mitbih_beats.npy (N,1,360) + labels.npy
  MIMIC-ECG  → cache_mimic.py 에서 별도 생성

Usage:
    conda run -n biosignal python cache_all.py \
        --ptbxl_dir  ./datasets/ptb-xl/1.0.3 \
        --mitbih_dir ./datasets/mitdb/1.0.0 \
        --cache_dir  ./datasets/cache
"""
import os
import sys
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def cache_ptbxl(ptbxl_dir: str, cache_dir: str):
    from data.real_datasets import PTBXLLoader as PTBXLDataset

    sig_path = os.path.join(cache_dir, "ptbxl_signals.npy")
    lbl_path = os.path.join(cache_dir, "ptbxl_labels.npy")
    fld_path = os.path.join(cache_dir, "ptbxl_folds.npy")

    if os.path.exists(sig_path):
        arr = np.load(sig_path, mmap_mode='r')
        print(f"[PTB-XL] 캐시 이미 존재: {arr.shape}  ({arr.nbytes/1e9:.2f} GB)")
        return

    print("\n[PTB-XL] 캐시 생성 중...")
    ds = PTBXLDataset(ptbxl_dir, sampling_rate=500)
    signals, labels, folds = ds.load_dataset(
        label_mode="single",
        split="all",
        exclude_no_label=False,
    )

    np.save(sig_path, signals)
    np.save(lbl_path, labels)
    np.save(fld_path, folds)
    print(f"[PTB-XL] 완료: {signals.shape}  ({signals.nbytes/1e9:.2f} GB)")
    print(f"  {sig_path}")


def cache_mitbih_segments(mitbih_dir: str, cache_dir: str, target_length: int = 5000):
    from data.real_datasets import MITBIHLoader

    seg_path = os.path.join(cache_dir, "mitbih_segments.npy")

    if os.path.exists(seg_path):
        arr = np.load(seg_path, mmap_mode='r')
        print(f"[MIT-BIH segments] 캐시 이미 존재: {arr.shape}")
        return

    print("\n[MIT-BIH] segments 캐시 생성 중...")
    ds = MITBIHLoader(mitbih_dir)
    segs = ds.load_segments(
        segment_length=target_length,
        target_rate=500,
        leads="lead1",
    )
    np.save(seg_path, segs)
    print(f"[MIT-BIH segments] 완료: {segs.shape}  ({segs.nbytes/1e6:.1f} MB)")
    print(f"  {seg_path}")


def cache_mitbih_beats(mitbih_dir: str, cache_dir: str):
    from data.real_datasets import MITBIHLoader

    beat_path = os.path.join(cache_dir, "mitbih_beats.npy")
    lbl_path  = os.path.join(cache_dir, "mitbih_beat_labels.npy")

    if os.path.exists(beat_path):
        arr = np.load(beat_path, mmap_mode='r')
        print(f"[MIT-BIH beats] 캐시 이미 존재: {arr.shape}")
        return

    print("\n[MIT-BIH] beats 캐시 생성 중...")
    ds = MITBIHLoader(mitbih_dir)
    beats, labels = ds.load_beats(window_size=360, target_length=360, leads="lead1")
    np.save(beat_path, beats)
    np.save(lbl_path, labels)
    print(f"[MIT-BIH beats] 완료: {beats.shape}  ({beats.nbytes/1e6:.1f} MB)")
    print(f"  {beat_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ptbxl_dir",  default="./datasets/ptb-xl/1.0.3")
    parser.add_argument("--mitbih_dir", default="./datasets/mitdb/1.0.0")
    parser.add_argument("--cache_dir",  default="./datasets/cache")
    parser.add_argument("--skip_ptbxl",  action="store_true")
    parser.add_argument("--skip_mitbih", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.cache_dir, exist_ok=True)
    print(f"캐시 저장 위치: {args.cache_dir}")

    if not args.skip_ptbxl and os.path.isdir(args.ptbxl_dir):
        cache_ptbxl(args.ptbxl_dir, args.cache_dir)
    elif not os.path.isdir(args.ptbxl_dir):
        print(f"[PTB-XL] 경로 없음, 건너뜀: {args.ptbxl_dir}")

    if not args.skip_mitbih and os.path.isdir(args.mitbih_dir):
        cache_mitbih_segments(args.mitbih_dir, args.cache_dir)
        cache_mitbih_beats(args.mitbih_dir, args.cache_dir)

    elif not os.path.isdir(args.mitbih_dir):
        print(f"[MIT-BIH] 경로 없음, 건너뜀: {args.mitbih_dir}")

    print("\n=== 캐시 생성 완료 ===")
    for f in os.listdir(args.cache_dir):
        path = os.path.join(args.cache_dir, f)
        size = os.path.getsize(path) / 1e9
        print(f"  {f:40s}  {size:.2f} GB")


if __name__ == "__main__":
    main()
