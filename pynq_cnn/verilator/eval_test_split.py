#!/usr/bin/env python3
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from sim_helpers import build_if_needed, parse_runner_output, write_mem


SEED = 42
FRAME_PIXELS = 128 * 128

def load_genre_map(path: Path) -> dict[int, str]:
    out: dict[int, str] = {}
    if not path.exists():
        return out
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split(maxsplit=1)
        if len(parts) != 2:
            continue
        try:
            idx = int(parts[0])
        except ValueError:
            continue
        out[idx] = parts[1]
    return out


def load_test_split(data_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    x = np.load(data_dir / "X_128.npy")
    y = np.load(data_dir / "y_128.npy")
    x = (x - x.min()) / (x.max() - x.min())
    _, x_test, _, y_test = train_test_split(
        x, y, test_size=0.20, random_state=SEED, stratify=y
    )
    return x_test, y_test

def run_one(exe: Path, mem_dir: Path, frame_u8: np.ndarray, max_cycles: int) -> tuple[int, int | None, int | None, int | None]:
    frame_list = [int(v) for v in frame_u8.reshape(-1)]
    if len(frame_list) != FRAME_PIXELS:
        raise RuntimeError(f"Expected {FRAME_PIXELS} pixels, got {len(frame_list)}")

    temp_frame = mem_dir / "verilator_eval_frame.mem"
    write_mem(temp_frame, frame_list)

    cmd = [str(exe), "--frame", str(temp_frame), "--max-cycles", str(max_cycles)]
    proc = subprocess.run(cmd, cwd=mem_dir, text=True, capture_output=True)
    done, genre, wait_cycles = parse_runner_output(proc.stdout or "")
    return proc.returncode, done, genre, wait_cycles


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate the exact sklearn test split through the Verilated CNN."
    )
    parser.add_argument("--num-cases", type=int, default=1000, help="How many held-out test samples to evaluate")
    parser.add_argument("--data-dir", default="../data", help="Directory containing X_128.npy and y_128.npy")
    parser.add_argument("--max-cycles", type=int, default=3_000_000)
    parser.add_argument("--build", action="store_true", help="Build simulator before running")
    parser.add_argument("--exe", default="obj_dir/genre_cnn_top_sim", help="Simulator executable path")
    parser.add_argument("--genres-map", default="../data/genres.txt", help="Optional idx->genre mapping file")
    parser.add_argument("--verbose", action="store_true", help="Print every prediction")
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    project_dir = script_dir.parent
    mem_dir = project_dir / "mem"
    data_dir = (script_dir / args.data_dir).resolve() if not Path(args.data_dir).is_absolute() else Path(args.data_dir)
    genres_map_path = (script_dir / args.genres_map).resolve() if not Path(args.genres_map).is_absolute() else Path(args.genres_map)
    genres_map = load_genre_map(genres_map_path)

    x_test, y_test = load_test_split(data_dir)
    n = min(max(args.num_cases, 1), len(x_test))

    exe = build_if_needed(script_dir, args.exe, args.build)

    correct = 0
    done_count = 0
    total_wait = 0
    num_classes = int(np.max(y_test)) + 1
    per_class_total = [0] * num_classes
    per_class_correct = [0] * num_classes

    print(f"Evaluating {n} held-out test samples with simulator: {exe}")
    for idx in range(n):
        frame_u8 = np.round(x_test[idx] * 255.0).clip(0.0, 255.0).astype(np.uint8)
        rc, done, pred, wait_cycles = run_one(exe, mem_dir, frame_u8, args.max_cycles)
        if rc != 0:
            print(f"\nSample {idx}: simulator returned rc={rc}", file=sys.stderr)
            return rc

        label = int(y_test[idx])
        per_class_total[label] += 1
        if done == 1:
            done_count += 1
        if wait_cycles is not None:
            total_wait += int(wait_cycles)
        if pred == label:
            correct += 1
            per_class_correct[label] += 1

        if args.verbose:
            print(
                f"{idx:4d}: pred={pred} label={label} done={done} wait_cycles={wait_cycles}"
            )
        elif (idx + 1) % 25 == 0 or idx + 1 == n:
            acc = 100.0 * correct / float(idx + 1)
            print(f"{idx + 1:4d}/{n}  acc={acc:6.2f}%")

    final_acc = 100.0 * correct / float(n)
    avg_wait = (total_wait / float(n)) if n else 0.0
    print("\nResults")
    print(f"  Accuracy   : {correct}/{n} = {final_acc:.2f}%")
    print(f"  Done count : {done_count}/{n}")
    print(f"  Avg wait   : {avg_wait:.1f} cycles")
    print(f"  Split      : sklearn test split with random_state={SEED}")
    print("  Per class  :")
    for class_idx, total in enumerate(per_class_total):
        if total == 0:
            continue
        class_acc = 100.0 * per_class_correct[class_idx] / float(total)
        class_name = genres_map.get(class_idx, f"class_{class_idx}")
        print(
            f"    {class_idx:2d} {class_name:<12s} "
            f"{per_class_correct[class_idx]:4d}/{total:<4d} = {class_acc:6.2f}%"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
