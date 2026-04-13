#!/usr/bin/env python3
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


FRAME_PIXELS = 128 * 128


def write_mem(path: Path, frame: list[int]) -> None:
    path.write_text("".join(f"{v:02x}\n" for v in frame), encoding="utf-8")


def resolve_exe(script_dir: Path, user_path: str) -> Path:
    p = Path(user_path)
    if not p.is_absolute():
        p = (script_dir / p).resolve()
    if p.exists():
        return p
    if p.suffix == "" and Path(str(p) + ".exe").exists():
        return Path(str(p) + ".exe")
    return p


def pick_make_tool() -> str:
    for tool in ("make", "mingw32-make"):
        if shutil.which(tool):
            return tool
    raise RuntimeError(
        "No make tool found in PATH (tried 'make' and 'mingw32-make'). "
        "Install make or add it to PATH."
    )


def parse_runner_output(stdout: str) -> tuple[int | None, int | None, int | None]:
    done = None
    genre = None
    wait_cycles = None
    for raw in stdout.splitlines():
        line = raw.strip()
        parts = line.split()
        if len(parts) != 2:
            continue
        if parts[0] == "DONE":
            try:
                done = int(parts[1], 0)
            except ValueError:
                pass
        elif parts[0] == "GENRE":
            try:
                genre = int(parts[1], 0)
            except ValueError:
                pass
        elif parts[0] == "WAIT_CYCLES":
            try:
                wait_cycles = int(parts[1], 0)
            except ValueError:
                pass
    return done, genre, wait_cycles


def build_if_needed(script_dir: Path, exe_arg: str, build: bool) -> Path:
    exe = resolve_exe(script_dir, exe_arg)
    if build or not exe.exists():
        if shutil.which("verilator") is None:
            raise RuntimeError(
                "Verilator not found in PATH. Open a new shell and verify 'verilator --version'."
            )
        make_tool = pick_make_tool()
        subprocess.check_call([make_tool, "-C", str(script_dir), "all"])
        exe = resolve_exe(script_dir, exe_arg)
        if not exe.exists():
            raise RuntimeError(f"Built simulator not found at {exe}")
    return exe
