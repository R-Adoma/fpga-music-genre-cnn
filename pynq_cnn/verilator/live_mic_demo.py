#!/usr/bin/env python3
from __future__ import annotations

import argparse
import random
import shlex
import subprocess
import sys
from pathlib import Path

try:
    import numpy as np
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "Missing dependency: numpy. Install with: pip install numpy"
    ) from exc

try:
    import librosa  # type: ignore
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "Missing dependency: librosa. Install with: pip install librosa"
    ) from exc

from sim_helpers import build_if_needed, parse_runner_output, resolve_exe

SAMPLE_RATE = 22050
N_MELS = 128
N_FFT = 2048
HOP_LENGTH = 512
TIME_FRAMES = 128
FRAME_PIXELS = 128 * 128
CLIP_SECONDS = 3.0


def _import_sounddevice():
    try:
        import sounddevice as sd  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Missing dependency: sounddevice. Install with: pip install sounddevice"
        ) from exc
    return sd


def _hostapi_name(sd, info: dict) -> str:
    try:
        host_idx = int(info.get("hostapi", -1))
        hostapis = sd.query_hostapis()
        if 0 <= host_idx < len(hostapis):
            return str(hostapis[host_idx].get("name", "")).lower()
    except Exception:
        pass
    return ""


def _find_named_device(sd, want_input: bool, name_prefs: list[str]) -> int | None:
    best_idx: int | None = None
    best_score = -1
    for idx, info in enumerate(sd.query_devices()):
        chans = int(info["max_input_channels"] if want_input else info["max_output_channels"])
        if chans <= 0:
            continue
        name = str(info.get("name", "")).lower()
        host = _hostapi_name(sd, info)
        score = -1
        for rank, token in enumerate(name_prefs):
            if token in name:
                score = 100 - rank * 10
                break
        if score < 0:
            continue
        if "wasapi" in host:
            score += 5
        if score > best_score:
            best_score = score
            best_idx = idx
    return best_idx


def pick_default_input_device(sd) -> int | None:
    # Preferred exact target from your setup:
    # 22 Microphone (USB PnP Sound Device), Windows WASAPI
    try:
        info22 = sd.query_devices(22)
        name22 = str(info22.get("name", "")).lower()
        host22 = _hostapi_name(sd, info22)
        if int(info22["max_input_channels"]) > 0 and "usb pnp sound device" in name22 and "wasapi" in host22:
            return 22
    except Exception:
        pass

    idx = _find_named_device(
        sd,
        want_input=True,
        name_prefs=[
            "usb pnp sound device",
            "surface stereo microphones",
            "surface microphone",
            "surface",
            "microphone",
        ],
    )
    if idx is not None:
        return idx

    try:
        dflt = int(sd.default.device[0])
        if dflt >= 0:
            return dflt
    except Exception:
        pass
    return None


def pick_default_output_device(sd) -> int | None:
    idx = _find_named_device(
        sd,
        want_input=False,
        name_prefs=[
            "surface omnisonic speakers",
            "surface",
            "speaker",
        ],
    )
    if idx is not None:
        return idx

    try:
        dflt = int(sd.default.device[1])
        if dflt >= 0:
            return dflt
    except Exception:
        pass
    return None


def _device_default_samplerate(sd, device: int | None, want_input: bool) -> int | None:
    try:
        dev_idx = device
        if dev_idx is None:
            dflt = sd.default.device[0 if want_input else 1]
            dev_idx = int(dflt) if dflt is not None else None
        if dev_idx is None or int(dev_idx) < 0:
            return None
        info = sd.query_devices(int(dev_idx))
        sr = float(info.get("default_samplerate", 0.0))
        if sr > 0.0:
            return int(round(sr))
    except Exception:
        pass
    return None


def record_audio(seconds: float, sample_rate: int, device: int | None) -> np.ndarray:
    sd = _import_sounddevice()
    num_samples = int(round(seconds * sample_rate))
    print(f"Recording {seconds:.2f}s from mic at {sample_rate} Hz...")
    try:
        audio = sd.rec(num_samples, samplerate=sample_rate, channels=1, dtype="float32", device=device)
        sd.wait()
        return np.squeeze(audio, axis=1)
    except Exception as exc:
        # Common on Windows WASAPI/MME devices: request at unsupported sample rate.
        if "Invalid sample rate" in str(exc):
            fb_sr = _device_default_samplerate(sd, device, want_input=True)
            if fb_sr is not None and fb_sr != sample_rate:
                print(
                    f"Requested {sample_rate} Hz unsupported on input device; "
                    f"retrying at {fb_sr} Hz then resampling to {sample_rate} Hz..."
                )
                num_fb = int(round(seconds * fb_sr))
                audio_fb = sd.rec(num_fb, samplerate=fb_sr, channels=1, dtype="float32", device=device)
                sd.wait()
                y = np.squeeze(audio_fb, axis=1).astype(np.float32, copy=False)
                y = librosa.resample(y, orig_sr=fb_sr, target_sr=sample_rate).astype(np.float32, copy=False)
                if y.size >= num_samples:
                    y = y[:num_samples]
                else:
                    y = np.pad(y, (0, num_samples - y.size), mode="constant")
                return y
        raise RuntimeError(
            f"Microphone capture failed ({exc}). Run with --list-devices and pass --device <id>."
        ) from exc


def play_audio(signal: np.ndarray, sample_rate: int, device: int | None) -> None:
    sd = _import_sounddevice()
    clip_sec = float(signal.size) / float(sample_rate)
    print(f"Playing {clip_sec:.2f}s clip on speakers...")
    try:
        sd.play(signal.astype(np.float32, copy=False), samplerate=sample_rate, device=device)
        sd.wait()
    except Exception as exc:
        if "Invalid sample rate" in str(exc):
            fb_sr = _device_default_samplerate(sd, device, want_input=False)
            if fb_sr is not None and fb_sr != sample_rate:
                print(
                    f"Requested {sample_rate} Hz unsupported on output device; "
                    f"retrying playback at {fb_sr} Hz..."
                )
                y = signal.astype(np.float32, copy=False)
                y_fb = librosa.resample(y, orig_sr=sample_rate, target_sr=fb_sr).astype(np.float32, copy=False)
                sd.play(y_fb, samplerate=fb_sr, device=device)
                sd.wait()
                return
        raise RuntimeError(
            "Audio playback failed. Run with --list-devices and pass --play-device <id>."
        ) from exc


def load_audio_file(path: Path, sample_rate: int) -> np.ndarray:
    signal, _ = librosa.load(str(path), sr=sample_rate, mono=True)
    return signal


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


def no_mic_message() -> str:
    return (
        "No microphone input device was found.\n"
        "Use --list-devices to inspect available inputs, or run with:\n"
        "  --wav /path/to/file.wav\n"
        "  --mode gtzan"
    )


def find_gtzan_files(root: Path) -> list[Path]:
    if not root.exists():
        raise RuntimeError(f"GTZAN root not found: {root}")
    return sorted(p for p in root.rglob("*.wav") if p.is_file())


def fit_clip(signal: np.ndarray, sample_rate: int, seconds: float) -> np.ndarray:
    target = int(round(seconds * sample_rate))
    if target <= 0:
        raise RuntimeError("Clip length must be positive")
    if signal.size >= target:
        return signal[:target]
    pad = target - signal.size
    return np.pad(signal, (0, pad), mode="constant")


def audio_to_frame_u8(signal: np.ndarray, sample_rate: int) -> np.ndarray:
    mel = librosa.feature.melspectrogram(
        y=signal,
        sr=sample_rate,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)
    if mel_db.shape[1] >= TIME_FRAMES:
        mel_db = mel_db[:, :TIME_FRAMES]
    else:
        pad_w = TIME_FRAMES - mel_db.shape[1]
        mel_db = np.pad(mel_db, ((0, 0), (0, pad_w)), mode="constant")

    mel_db = mel_db.astype(np.float32, copy=False)
    min_v = float(np.min(mel_db))
    max_v = float(np.max(mel_db))
    scale = max(max_v - min_v, 1e-8)
    norm = (mel_db - min_v) / scale
    frame_u8 = np.round(norm * 255.0).clip(0.0, 255.0).astype(np.uint8)
    if frame_u8.size != FRAME_PIXELS:
        raise RuntimeError(f"Expected {FRAME_PIXELS} pixels, got {frame_u8.size}")
    return frame_u8


def write_mem_hex(path: Path, frame_u8: np.ndarray) -> None:
    flat = frame_u8.reshape(-1)
    path.write_text("".join(f"{int(v):02x}\n" for v in flat), encoding="utf-8")


def to_wsl_path(path: Path) -> str:
    p = str(path.resolve())
    if len(p) >= 3 and p[1] == ":" and (p[2] == "\\" or p[2] == "/"):
        drive = p[0].lower()
        rest = p[3:].replace("\\", "/")
        return f"/mnt/{drive}/{rest}"
    return p.replace("\\", "/")


def run_verilator(frame_mem: Path, max_cycles: int, build: bool, debug: bool, runner: str) -> tuple[int, int | None, int | None, int | None]:
    script_dir = Path(__file__).resolve().parent
    project_dir = script_dir.parent
    mem_dir = project_dir / "mem"
    exe = resolve_exe(script_dir, "obj_dir/genre_cnn_top_sim")
    if runner == "wsl":
        script_wsl = to_wsl_path(script_dir)
        mem_wsl = to_wsl_path(mem_dir)
        exe_wsl = to_wsl_path(exe)
        frame_wsl = to_wsl_path(frame_mem)
        build_prefix = ""
        if build or not exe.exists():
            build_prefix = f"make -C {shlex.quote(script_wsl)} all && "
        debug_flag = " --debug" if debug else ""
        cmd_str = (
            f"{build_prefix}"
            f"cd {shlex.quote(mem_wsl)} && "
            f"{shlex.quote(exe_wsl)} --frame {shlex.quote(frame_wsl)} "
            f"--max-cycles {max_cycles}{debug_flag}"
        )
        cmd = ["wsl.exe", "-e", "bash", "-lc", cmd_str]
        proc = subprocess.run(cmd, text=True, capture_output=True)
    else:
        exe = build_if_needed(script_dir, "obj_dir/genre_cnn_top_sim", build)
        cmd = [str(exe), "--frame", str(frame_mem), "--max-cycles", str(max_cycles)]
        if debug:
            cmd.append("--debug")
        proc = subprocess.run(cmd, cwd=mem_dir, text=True, capture_output=True)
    if proc.stdout:
        print(proc.stdout, end="")
    if proc.stderr:
        print(proc.stderr, end="", file=sys.stderr)
    done, genre, wait_cycles = parse_runner_output(proc.stdout or "")
    return proc.returncode, done, genre, wait_cycles


def genre_name(genre_idx: int | None, mapping: dict[int, str]) -> str:
    if genre_idx is None:
        return "unknown"
    return mapping.get(genre_idx, f"idx_{genre_idx}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Live demo runner: mic capture or GTZAN sample(s) -> 128x128 uint8 frame -> Verilated genre_cnn_top."
    )
    parser.add_argument("--mode", choices=("mic", "gtzan"), default="mic", help="Input source mode")
    parser.add_argument("--wav", default=None, help="Optional WAV/audio file path. If set, this overrides --mode.")
    parser.add_argument("--seconds", type=float, default=CLIP_SECONDS, help="Clip duration in seconds (default: 3.0)")
    parser.add_argument("--sample-rate", type=int, default=SAMPLE_RATE, help="Mic capture sample rate")
    parser.add_argument("--device", type=int, default=None, help="Optional sounddevice input device index")
    parser.add_argument("--list-devices", action="store_true", help="List sounddevice devices and exit")
    parser.add_argument("--num-gtzan", type=int, default=5, help="Number of GTZAN samples to run when --mode gtzan")
    parser.add_argument("--gtzan-root", default="gtzan/Data/genres_original", help="Root folder containing GTZAN genre subfolders")
    parser.add_argument("--gtzan-genre", default=None, help="Optional single genre folder to sample from (e.g. classical)")
    parser.add_argument(
        "--gtzan-index",
        type=int,
        default=None,
        help="Optional fixed index into sorted GTZAN file list (after --gtzan-genre filter). Overrides --num-gtzan.",
    )
    parser.add_argument("--gtzan-seed", type=int, default=0, help="Random seed for GTZAN file selection")
    parser.add_argument("--genres-map", default="pynq_cnn/data/genres.txt", help="Optional idx->genre mapping file")
    parser.add_argument(
        "--play-audio",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Play source clip on speakers before inference (default: enabled).",
    )
    parser.add_argument("--play-device", type=int, default=None, help="Optional sounddevice output device index")
    parser.add_argument("--max-cycles", type=int, default=3_000_000)
    parser.add_argument(
        "--runner",
        choices=("native", "wsl"),
        default="native",
        help="Simulation backend: native (this OS) or wsl.",
    )
    parser.add_argument("--build", action="store_true", help="Build Verilator executable before run")
    parser.add_argument("--debug", action="store_true", help="Dump internal GAP/FC vectors from simulator")
    parser.add_argument(
        "--out-mem",
        default=None,
        help="Optional output .mem path. If multiple runs are executed, _<n> is appended.",
    )
    args = parser.parse_args()

    if args.list_devices:
        try:
            sd = _import_sounddevice()
        except RuntimeError as exc:
            raise SystemExit(str(exc)) from exc
        print(sd.query_devices())
        return 0

    selected_in = args.device
    selected_out = args.play_device
    try:
        sd = _import_sounddevice()
        if selected_in is None and (args.mode == "mic") and (args.wav is None):
            selected_in = pick_default_input_device(sd)
        if selected_out is None and args.play_audio:
            selected_out = pick_default_output_device(sd)
    except RuntimeError:
        sd = None

    if (args.mode == "mic") and (args.wav is None):
        if selected_in is not None and sd is not None:
            print(f"Using input device {selected_in}: {sd.query_devices(selected_in)['name']}")
        elif args.device is None:
            print("Warning: no input device could be auto-selected.", file=sys.stderr)
            raise SystemExit(no_mic_message())
        else:
            raise SystemExit(
                f"Requested input device {args.device} is unavailable.\n"
                "Use --list-devices to inspect available inputs, or run with:\n"
                "  --wav /path/to/file.wav\n"
                "  --mode gtzan"
            )
    if args.play_audio:
        if selected_out is not None and sd is not None:
            print(f"Using output device {selected_out}: {sd.query_devices(selected_out)['name']}")
        elif args.play_device is None:
            print("Warning: no output device could be auto-selected.", file=sys.stderr)

    root_dir = Path(__file__).resolve().parents[2]
    genre_map = load_genre_map((root_dir / args.genres_map).resolve() if not Path(args.genres_map).is_absolute() else Path(args.genres_map))
    jobs: list[tuple[str, str | None, np.ndarray]] = []

    if args.wav:
        wav_path = Path(args.wav).resolve()
        if not wav_path.exists():
            raise SystemExit(f"Audio file does not exist: {wav_path}")
        audio = load_audio_file(wav_path, args.sample_rate)
        jobs.append((str(wav_path.name), None, audio))
    elif args.mode == "mic":
        try:
            audio = record_audio(args.seconds, args.sample_rate, selected_in)
        except RuntimeError as exc:
            raise SystemExit(
                f"{exc}\n"
                "If this machine has no microphone, run with:\n"
                "  --wav /path/to/file.wav\n"
                "  --mode gtzan"
            ) from exc
        jobs.append(("mic_live", None, audio))
    else:
        gtzan_root = Path(args.gtzan_root)
        if not gtzan_root.is_absolute():
            gtzan_root = (root_dir / gtzan_root).resolve()
        if args.gtzan_genre:
            gtzan_root = gtzan_root / args.gtzan_genre
        wavs = find_gtzan_files(gtzan_root)
        if not wavs:
            raise SystemExit(f"No .wav files found under: {gtzan_root}")
        if args.gtzan_index is not None:
            if args.gtzan_index < 0 or args.gtzan_index >= len(wavs):
                raise SystemExit(f"--gtzan-index out of range: 0..{len(wavs)-1}")
            chosen = [wavs[args.gtzan_index]]
        else:
            count = min(max(args.num_gtzan, 1), len(wavs))
            rng = random.Random(args.gtzan_seed)
            chosen = rng.sample(wavs, count)
        for wav in chosen:
            true_genre = wav.parent.name
            audio = load_audio_file(wav, args.sample_rate)
            jobs.append((str(wav), true_genre, audio))

    project_dir = Path(__file__).resolve().parent.parent
    base_out = Path(args.out_mem).resolve() if args.out_mem else (project_dir / "mem" / "live_demo_frame.mem")
    base_out.parent.mkdir(parents=True, exist_ok=True)

    build_flag = args.build
    overall_rc = 0
    for idx, (source_name, true_genre, audio_raw) in enumerate(jobs):
        audio = fit_clip(audio_raw, args.sample_rate, args.seconds)
        if args.play_audio:
            try:
                play_audio(audio, args.sample_rate, selected_out)
            except RuntimeError as exc:
                print(f"Warning: {exc}", file=sys.stderr)
        frame_u8 = audio_to_frame_u8(audio, args.sample_rate)

        if len(jobs) == 1:
            out_mem = base_out
        else:
            out_mem = base_out.with_name(f"{base_out.stem}_{idx}.mem")
        write_mem_hex(out_mem, frame_u8)
        print(f"\n[{idx+1}/{len(jobs)}] Source: {source_name}")
        if true_genre is not None:
            print(f"True genre: {true_genre}")
        print(f"Frame: {out_mem}")
        print(f"Frame min/max: {int(frame_u8.min())}/{int(frame_u8.max())}")

        rc, done, genre_idx, wait_cycles = run_verilator(out_mem, args.max_cycles, build_flag, args.debug, args.runner)
        build_flag = False
        pred_name = genre_name(genre_idx, genre_map)
        print(f"Verdict: done={done} genre_idx={genre_idx} ({pred_name}) wait_cycles={wait_cycles} rc={rc}")
        if rc != 0:
            overall_rc = rc

    return overall_rc


if __name__ == "__main__":
    raise SystemExit(main())
