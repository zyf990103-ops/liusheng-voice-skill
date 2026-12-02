#!/usr/bin/env python3
"""把几个已经配好的版本整理成一轮盲听：复制、改名、头尾静音统一、响度拉平，再写好试听稿。原文件不动。

用法：
  python make_round.py <这一轮的文件夹> --text 试听稿.txt 名字=来源 [名字=来源 ...] [--real 真录音.wav]

  每个候选写成「名字=来源」；只写来源时，文件名（不带扩展名）就是名字。
  名字按「参考__模型__变体」写，揭晓时会拆开显示：B3__qwen__base、B3__qwen__t07、C2__voxcpm__base。
  模型写 qwen、voxcpm、longcat。
  来源可以是一个音频文件，也可以是 voice.py 的输出文件夹：把 lines/ 里的句子按稿子里写的停顿接起来。

  --text     试听稿：一个文件，或者直接写一段文字，存成这一轮的 text.txt
  --real     你自己的一段真录音（没进参考的那种，比如 ref_prep.py 切出来的 like/ 里的一句），存成 _real.wav
  --lufs     响度目标，默认 -23
  --no-trim  不动头尾静音
  --force    同名的版本已经在文件夹里，也照样覆盖（默认不覆盖）

写出：<名字>.wav（24 bit）、text.txt、_real.wav、sources.json（每个版本从哪来、调了多少 dB）。
文件夹里原有的别的版本不删，会一起出现在盲听里。
然后：python server.py <这一轮的文件夹>
"""
import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(os.path.abspath(__file__)).parent
sys.path.insert(0, str(HERE))
from server import METHOD, level_target, loudness, peak_db, read_mono, soft_limit, trim  # noqa: E402

BAD = re.compile(r'[\\/:*?"<>|\x00-\x1f]')


def read_any(p):
    """soundfile 读得了就直接读（wav、flac、aiff）；读不了的（比如 m4a）先用 ffmpeg 转成 wav"""
    try:
        return read_mono(p)
    except Exception:
        if not shutil.which("ffmpeg"):
            sys.exit(f"读不了 {p}：先转成 wav，或者装上 ffmpeg")
        with tempfile.TemporaryDirectory() as t:
            w = Path(t) / "a.wav"
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(p), "-vn", "-c:a", "pcm_f32le", str(w)],
                           check=True, capture_output=True, timeout=120)
            return read_mono(w)


def load_source(src):
    """返回 (音频, 采样率, 来源说明)。voice.py 的输出文件夹：lines/ 里的句子按每句 .json 里的停顿接起来"""
    p = Path(src).expanduser()
    if p.is_dir():
        lines = sorted((p / "lines").glob("L*.wav"))
        if not lines:
            sys.exit(f"{p} 不像 voice.py 的输出文件夹：里面没有 lines/L*.wav")
        parts, sr = [], None
        for i, w in enumerate(lines):
            y, s = read_mono(w)
            if sr is None:
                sr = s
            elif s != sr:
                sys.exit(f"{w} 的采样率和前面的句子不一样")
            parts.append(y)
            if i < len(lines) - 1:
                try:
                    pause = float(json.loads(w.with_suffix(".json").read_text("utf-8")).get("pause", 0.4))
                except Exception:
                    pause = 0.4
                parts.append(np.zeros(int(pause * sr), np.float32))
        return np.concatenate(parts), sr, f"{p.resolve()}（voice.py 的 {len(lines)} 句）"
    if not p.is_file():
        sys.exit(f"找不到：{p}")
    y, sr = read_any(p)
    return y, sr, str(p.resolve())


def parse_item(item):
    """「名字=来源」或者只写来源。名字里不能有路径符号，所以第一个 = 前面带 / 的就整个当来源"""
    if "=" in item:
        name, src = item.split("=", 1)
        if name and not BAD.search(name):
            name = name.strip()
            return (name[:-4] if name.lower().endswith(".wav") else name), src
    return Path(item).stem, item


def main():
    ap = argparse.ArgumentParser(description="整理一轮盲听")
    ap.add_argument("round_dir", help="这一轮的文件夹，没有会自己建")
    ap.add_argument("items", nargs="+", help="名字=来源，或者只写来源")
    ap.add_argument("--text", default="", help="试听稿文件，或者直接写一段文字")
    ap.add_argument("--real", default="", help="你自己的一段真录音，存成 _real.wav")
    ap.add_argument("--lufs", type=float, default=-23.0)
    ap.add_argument("--no-trim", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    d = Path(a.round_dir).expanduser().resolve()
    d.mkdir(parents=True, exist_ok=True)
    jobs, seen = [], set()
    for item in a.items:
        name, src = parse_item(item)
        if not name or name.startswith((".", "_")) or BAD.search(name) or len(name) > 100:
            sys.exit(f"名字不行：{name!r}（不能以 . 或 _ 开头，不能有 / \\ : * ? \" < > |，最多 100 个字符）")
        if name in seen:
            sys.exit(f"名字重复了：{name}")
        seen.add(name)
        if (d / f"{name}.wav").exists() and not a.force:
            sys.exit(f"{d / (name + '.wav')} 已经有了。换个名字，或者加 --force 覆盖")
        jobs.append((name, src))

    # 先全部读进来量好，再定一个大家都够得着的响度
    got = []
    for name, src in jobs:
        y, sr, desc = load_source(src)
        if not a.no_trim:
            y = trim(y, sr)
        got.append({"name": name, "y": y, "sr": sr, "from": desc, "loud": loudness(y, sr), "peak": peak_db(y)})
    real = None
    if a.real:
        y, sr, desc = load_source(a.real)
        if not a.no_trim:
            y = trim(y, sr)
        real = {"name": "_real", "y": y, "sr": sr, "from": desc, "loud": loudness(y, sr), "peak": peak_db(y)}
    target = level_target(got + ([real] if real else []), a.lufs)

    src_file = d / "sources.json"
    try:
        sources = json.loads(src_file.read_text("utf-8"))
    except Exception:
        sources = {}
    for c in got + ([real] if real else []):
        g = target - c["loud"]
        out = soft_limit(c["y"] * np.float32(10 ** (g / 20)))
        sf.write(str(d / f"{c['name']}.wav"), out, c["sr"], subtype="PCM_24")
        sources[c["name"]] = {"from": c["from"], "loudness_before": round(c["loud"], 1), "gain_db": round(g, 2) + 0.0,
                              "peak_after": round(peak_db(out), 1), "seconds": round(len(out) / c["sr"], 2),
                              "trim": not a.no_trim, "made": time.strftime("%Y-%m-%d %H:%M:%S")}
        print(f"  {c['name']}.wav  {len(out) / c['sr']:.1f} 秒，{g:+.1f} dB", flush=True)
    sources["_level"] = {"method": METHOD, "target": target}
    src_file.write_text(json.dumps(sources, ensure_ascii=False, indent=1), "utf-8")

    if a.text:
        t = Path(a.text).expanduser()
        text = t.read_text("utf-8") if t.is_file() else a.text
        (d / "text.txt").write_text(text.strip() + "\n", "utf-8")
    elif not (d / "text.txt").exists():
        print("提示：没给 --text，页面上不显示试听稿", file=sys.stderr, flush=True)

    others = sorted(p.name for p in d.glob("*.wav") if not p.name.startswith((".", "_")) and p.stem not in seen)
    if others:
        print(f"文件夹里原来还有 {len(others)} 个版本，也会一起出现在盲听里：{'、'.join(others)}", flush=True)
    print(f"响度统一到 {target} {METHOD}。这一轮在 {d}", flush=True)
    print(f"下一步：python {shlex.quote(str(HERE / 'server.py'))} {shlex.quote(str(d))}", flush=True)


if __name__ == "__main__":
    main()
