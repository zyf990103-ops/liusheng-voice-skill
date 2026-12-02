#!/usr/bin/env python3
"""Portable entry point for Liusheng, based on the Kaikou voice Skill."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "tools"))
COMMANDS = {
    "doctor": "doctor.py", "record": "recorder/server.py",
    "audition": "audition/server.py", "voice": "voice.py",
    "voices": "voice_library.py", "prepare": "ref_prep.py",
    "lint": "lint_script.py", "tempo": "tempo.py", "pace": "pace.py",
    "timeline": "timeline.py", "fx": "fx.py",
}


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help", "help"):
        print("留声\n用法：python liusheng.py <命令> [参数]\n命令：" + " / ".join(COMMANDS))
        return
    command, *args = sys.argv[1:]
    if command not in COMMANDS:
        raise SystemExit("未知命令；运行 python liusheng.py --help 查看用法。")
    if command == "voice":
        from voice_library import resolve_voice
        try:
            for index, value in enumerate(args):
                if value == "--voice":
                    if index + 1 >= len(args):
                        raise ValueError("--voice 后面需要填写声音名字或声音包路径")
                    args[index + 1] = resolve_voice(args[index + 1])
                elif value.startswith("--voice="):
                    args[index] = "--voice=" + resolve_voice(value.split("=", 1)[1])
        except (OSError, ValueError, KeyError) as error:
            raise SystemExit(str(error))
        if not any(a == "--model" or a.startswith("--model=") for a in args):
            args += ["--model", "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-4bit"]
    script = ROOT / "tools" / COMMANDS[command]
    os.execv(sys.executable, [sys.executable, str(script), *args])


if __name__ == "__main__":
    main()
