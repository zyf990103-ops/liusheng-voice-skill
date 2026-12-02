#!/usr/bin/env python3
"""开口的盲听页：同一段试听稿的几个克隆版本，打乱顺序、藏起名字，凭自己的听感选一个。
只监听 127.0.0.1，音频和选择结果只在这台电脑上。

用法：
  python server.py <这一轮的文件夹> [--port 8766] [--lufs -23] [--real 真录音.wav] [--no-level] [--no-trim]

这一轮的文件夹里：
  *.wav       候选，一个文件一个版本。名字按「参考__模型__变体」写（比如 B3__qwen__base.wav），
              揭晓时会拆开显示；别的名字也行，整个文件名就是它的名字。. 和 _ 开头的文件不算候选
  text.txt    试听稿（可省略；也认旧的 test_text.txt）
  _real.wav   你自己的一段真录音（可省略），页面上可以先听一下找感觉。不要用参考段本身
写出：
  seed.json        打乱顺序用的种子。种子不变，刷新页面顺序就不变
  picks.json       选中的版本、备注与听音进度；再存一次时，旧的那份改名成 picks.prev.json
文件夹里的音频不会被改动：响度拉平和头尾静音统一，都是发给页面之前在内存里做的。
"""
import argparse
import hashlib
import io
import json
import os
import random
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import soundfile as sf

try:
    import pyloudnorm as pyln
except ImportError:
    pyln = None

HERE = Path(os.path.abspath(__file__)).parent   # 不解开软链接：skill 链进项目里时，页面上显示的还是链接的路径
TOOLS = HERE.parent
MODELS = {"qwen": "千问", "voxcpm": "VoxCPM", "longcat": "LongCat"}
METHOD = "LUFS" if pyln else "dBFS"
CEIL_DB = -1.0              # 拉平以后峰值不超过这个（再高才软压）
LEAD, TAIL = 0.15, 0.30     # 头尾静音统一留这么长（秒）
GIVE_DB = 8.0               # 为了不削波，目标响度最多往下让这么多
MAX_BODY = 1_000_000


# ---------- 声音 ----------

def read_mono(path):
    """读成单声道 float32。两边差不多就混成一路，一边没声音就取响的那一边（和录音页一样）"""
    y, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if y.shape[1] > 1:
        rms = np.sqrt((y ** 2).mean(0))
        c = np.corrcoef(y.T)[0, 1] if rms.min() > 1e-6 else 0
        y = y.mean(1) if c > 0.9 else y[:, int(rms.argmax())]
    else:
        y = y[:, 0]
    return np.ascontiguousarray(y, dtype=np.float32), sr


def frames_db(y, sr, win):
    hop = max(1, int(win * sr))
    n = max(1, len(y) // hop)
    y = np.pad(y, (0, max(0, n * hop - len(y))))
    return 20 * np.log10(np.sqrt(np.mean(y[: n * hop].reshape(n, hop) ** 2, axis=1)) + 1e-9)


def loudness(y, sr):
    """说话部分的响度。装了 pyloudnorm 用 ITU BS.1770 的 LUFS（自带门限，停顿不算进去）；
    没装就按 50 毫秒一帧算均方根，只算比最响的那些帧低 30 dB 以内的帧"""
    if pyln is not None and len(y) > 0.5 * sr:
        v = pyln.Meter(sr).integrated_loudness(y.astype(np.float64))
        if np.isfinite(v):
            return float(v)
    db = frames_db(y, sr, 0.05)
    keep = db[db > max(np.percentile(db, 95) - 30, -70)]
    return float(10 * np.log10(np.mean(10 ** (keep / 10)) + 1e-12))


def peak_db(y):
    return float(20 * np.log10(np.abs(y).max() + 1e-9))


def trim(y, sr, lead=LEAD, tail=TAIL):
    """头尾静音统一成 0.15 秒和 0.3 秒，不够就补。有的模型句头空出半秒（VoxCPM 是 0.4 到 0.7 秒），
    按下播放晚半拍才开口，一听就知道是谁"""
    hop = max(1, int(0.01 * sr))
    db = frames_db(y, sr, 0.01)
    on = np.nonzero(db > max(db.max() - 45, -55))[0]
    if not len(on):
        return y
    a, b = on[0] * hop, min(len(y), (on[-1] + 1) * hop)
    la, lt = int(lead * sr), int(tail * sr)
    head, end = y[max(0, a - la):a], y[b:b + lt]
    out = np.concatenate([np.zeros(la - len(head), np.float32), head, y[a:b], end,
                          np.zeros(lt - len(end), np.float32)])
    f = min(int(0.005 * sr), len(out) // 4)   # 切口各淡入淡出 5 毫秒，不出咔哒声
    if f:
        ramp = np.linspace(0, 1, f, dtype=np.float32)
        out[:f] *= ramp
        out[-f:] *= ramp[::-1]
    return out


def soft_limit(y, knee_db=CEIL_DB, ceil_db=-0.1):
    """只在极少数让不开的时候起作用：高过 -1 dBFS 的峰值软压到 -0.1 dBFS 以下，-1 以下的一点不动"""
    k, c = 10 ** (knee_db / 20), 10 ** (ceil_db / 20)
    a = np.abs(y)
    over = a > k
    if not over.any():
        return y
    y = y.copy()
    y[over] = np.sign(y[over]) * (k + (c - k) * np.tanh((a[over] - k) / (c - k)))
    return y


def level_target(stats, want, give=GIVE_DB):
    """所有版本拉到同一个响度。默认 -23；哪个版本峰值高、拉上去会削波，就整体往下让，
    让每个版本都不用压峰值。最多让 8 dB，再多就只把那几个的峰值软压一下"""
    room = min(s["loud"] + CEIL_DB - s["peak"] for s in stats)
    return round(max(min(want, room), want - give), 1)


def prepare(path, do_trim=True):
    y, sr = read_mono(path)
    if len(y) < sr * 0.3:
        raise ValueError(f"{path.name} 太短（不到 0.3 秒）")
    if do_trim:
        y = trim(y, sr)
    return {"y": y, "sr": sr, "loud": loudness(y, sr), "peak": peak_db(y), "dur": len(y) / sr}


def leveled(c, target):
    """按目标响度加减音量，返回 (音频, 调了多少 dB)"""
    g = target - c["loud"]
    return soft_limit(c["y"] * np.float32(10 ** (g / 20))), round(g, 2) + 0.0


def wav_bytes(y, sr):
    buf = io.BytesIO()
    sf.write(buf, y, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


# ---------- 这一轮 ----------

def parse_name(cid):
    """B3__qwen__base -> 参考 B3、模型 qwen（千问）、变体 base。不是这种写法就不拆"""
    parts = cid.split("__")
    if len(parts) < 2 or not parts[0] or not parts[1]:
        return {}
    return {"ref": parts[0], "model": parts[1], "model_label": MODELS.get(parts[1].lower(), parts[1]),
            "variant": "__".join(parts[2:])}


def show(p):
    """页面上显示的路径：在当前文件夹里就写相对路径，不然把家目录写成 ~"""
    p = Path(os.path.abspath(p))
    try:
        return str(p.relative_to(os.path.abspath(os.getcwd())))
    except ValueError:
        home = str(Path.home())
        return "~" + str(p)[len(home):] if str(p).startswith(home + os.sep) else str(p)


def next_dir(d):
    m = re.match(r"^(.*?)(\d+)$", d.name)
    stem, k = (m[1], int(m[2]) + 1) if m else (d.name + "_", 2)
    while (d.parent / f"{stem}{k}").exists():
        k += 1
    return d.parent / f"{stem}{k}"



class Round:
    def __init__(self, d, want, do_level, do_trim, real):
        self.dir, self.do_level, self.do_trim = d, do_level, do_trim
        self.lock = threading.Lock()
        txt = next((d / n for n in ("text.txt", "test_text.txt") if (d / n).exists()), None)
        self.text = txt.read_text("utf-8").strip() if txt else ""
        self.text_file = txt.name if txt else None
        files = sorted(p for p in d.glob("*.wav") if not p.name.startswith((".", "_")))
        if not files:
            sys.exit(f"{d} 里没有候选的 wav")
        self.items = {p.stem: prepare(p, do_trim) for p in files}
        real = Path(real) if real else d / "_real.wav"
        self.real = prepare(real, do_trim) if real.exists() else None
        stats = list(self.items.values()) + ([self.real] if self.real else [])
        self.target = level_target(stats, want) if do_level else None
        self.audio = {}
        for key, c in list(self.items.items()) + ([("real", self.real)] if self.real else []):
            y, c["gain"] = leveled(c, self.target) if do_level else (c["y"], 0.0)
            self.audio[key] = wav_bytes(y, c["sr"])
            del c["y"]
        self.load_seed()

    # 打乱：种子存在 seed.json 里，只存种子不存顺序，翻文件夹也看不出第几版是谁
    def load_seed(self):
        try:
            seed = int(json.loads((self.dir / "seed.json").read_text("utf-8"))["seed"])
        except Exception:
            seed = None
        self.set_seed(seed if seed else random.SystemRandom().randrange(1, 10 ** 9), save=not seed)

    def set_seed(self, seed, save=True):
        ids = sorted(self.items)
        random.Random(seed).shuffle(ids)
        self.seed, self.order = seed, ids
        self.key = hashlib.sha1(f"{seed}|{'|'.join(sorted(self.items))}".encode()).hexdigest()[:12]
        if save:
            (self.dir / "seed.json").write_text(json.dumps(
                {"seed": seed, "note": "盲听页打乱顺序用的种子。删掉它，下次打开就重新打乱"}, ensure_ascii=False), "utf-8")

    def reshuffle(self):
        """换一个种子，而且保证顺序真的变了（只有两三个版本时，新种子常常排出一样的顺序）"""
        with self.lock:
            old, rng = self.order, random.SystemRandom()
            for _ in range(100):
                seed = rng.randrange(1, 10 ** 9)
                ids = sorted(self.items)
                random.Random(seed).shuffle(ids)
                if seed != self.seed and (ids != old or len(ids) < 2):
                    break
            self.set_seed(seed)

    def picks(self):
        """picks.json 是不是这一次打乱的结果：是的话页面直接显示揭晓"""
        try:
            p = json.loads((self.dir / "picks.json").read_text("utf-8"))
        except Exception:
            return None
        return p if p.get("seed") == self.seed and p.get("order") == self.order else None

    def save(self, body):
        n = len(self.order)
        chosen = body.get("chosen")
        if not isinstance(chosen, int) or isinstance(chosen, bool) or not 1 <= chosen <= n:
            raise ValueError("chosen 不对")
        cards = body.get("cards") if isinstance(body.get("cards"), dict) else {}
        rows = []
        for i, cid in enumerate(self.order, 1):
            c = cards.get(str(i)) if isinstance(cards.get(str(i)), dict) else {}
            try:
                heard = round(min(1.0, max(0.0, float(c.get("heard") or 0))), 2)
            except (TypeError, ValueError):
                heard = 0.0
            rows.append({"number": i, "id": cid, **parse_name(cid),
                         "note": str(c.get("note") or "").strip()[:500], "heard": heard,
                         "chosen": i == chosen, "gain_db": self.items[cid]["gain"]})

        picks = {
            "round": self.dir.name,
            "saved": time.strftime("%Y-%m-%d %H:%M:%S"),
            "text": self.text,
            "seed": self.seed,
            "order": self.order,
            "chosen": self.order[chosen - 1],
            "chosen_number": chosen,
            "selection_mode": "listen_and_choose",
            "candidates": rows,
            "level": {"method": METHOD, "target": self.target, "trim": self.do_trim},
        }
        with self.lock:
            f = self.dir / "picks.json"
            prev = f.exists()
            if prev:
                f.replace(self.dir / "picks.prev.json")
            tmp = self.dir / ".picks.tmp"
            tmp.write_text(json.dumps(picks, ensure_ascii=False, indent=1), "utf-8")
            tmp.replace(f)
        return prev

    def state(self):
        p = self.picks()
        s = {
            "round": self.dir.name,
            "dir": show(self.dir),
            "text": self.text,
            "n": len(self.order),
            "key": self.key,
            "cards": [{"n": i, "dur": round(self.items[cid]["dur"], 2)} for i, cid in enumerate(self.order, 1)],
            "real": round(self.real["dur"], 2) if self.real else None,
            "level": {"method": METHOD, "target": self.target, "trim": self.do_trim},
            "tools": show(TOOLS),
            "next_dir": show(next_dir(self.dir)),
            "text_file": self.text_file,
            "revealed": bool(p),
        }
        if p:
            s["picks"] = p
        return s


R = None
PORT = 8766


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send_json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_bytes(self, body, ctype):
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def host_ok(self):
        return self.headers.get("Host", "") in (f"127.0.0.1:{PORT}", f"localhost:{PORT}")

    def do_GET(self):
        if not self.host_ok():
            return self.send_json({"error": "bad host"}, 403)
        path = self.path.split("?")[0]
        if path == "/":
            return self.send_bytes((HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
        if path == "/voices":
            library = Path(os.environ.get("KAIKOU_LIBRARY", str(Path.home() / ".local/share/kaikou/voices/voices.json"))).expanduser()
            page = library.parent / "我的声音试听.html"
            if page.is_file():
                return self.send_bytes(page.read_bytes(), "text/html; charset=utf-8")
            return self.send_json({"error": "先运行 kaikou voices --page 生成试听页"}, 404)
        if path == "/api/round":
            return self.send_json(R.state())
        # 音频只按"第几版"取，地址里没有名字
        m = re.match(r"^/api/audio/(\d{1,3}|real)$", path)
        if m:
            k = m[1]
            if k == "real" and "real" in R.audio:
                return self.send_bytes(R.audio["real"], "audio/wav")
            if k.isdigit() and 1 <= int(k) <= len(R.order):
                return self.send_bytes(R.audio[R.order[int(k) - 1]], "audio/wav")
        self.send_json({"error": "not found"}, 404)

    def do_PUT(self):
        # 自定义请求头会触发跨域预检，这个服务从不放行预检，所以浏览器里别的网站写不进来
        if not self.host_ok() or self.headers.get("X-Audition") != "1":
            return self.send_json({"error": "forbidden"}, 403)
        path = self.path.split("?")[0]
        size = int(self.headers.get("Content-Length", 0) or 0)
        if not 0 <= size <= MAX_BODY:
            return self.send_json({"error": "bad request"}, 400)
        raw = self.rfile.read(size) if size else b"{}"
        try:
            body = json.loads(raw or b"{}")
        except ValueError:
            return self.send_json({"error": "bad json"}, 400)
        if path == "/api/pick":
            try:
                prev = R.save(body if isinstance(body, dict) else {})
            except ValueError as e:
                return self.send_json({"error": str(e)}, 400)
            return self.send_json({**R.state(), "saved_prev": prev})
        if path == "/api/reshuffle":
            R.reshuffle()
            return self.send_json(R.state())
        self.send_json({"error": "not found"}, 404)


def main():
    global R, PORT
    ap = argparse.ArgumentParser(description="开口盲听页")
    ap.add_argument("round_dir", help="这一轮的文件夹：候选 wav 加上 text.txt")
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--lufs", type=float, default=-23.0, help="响度拉平的目标（默认 -23 LUFS）")
    ap.add_argument("--real", default="", help="你自己的一段真录音，默认用文件夹里的 _real.wav")
    ap.add_argument("--no-level", action="store_true", help="不拉平响度")
    ap.add_argument("--no-trim", action="store_true", help="不动头尾静音")
    a = ap.parse_args()
    d = Path(a.round_dir).expanduser().resolve()
    if not d.is_dir():
        sys.exit(f"找不到文件夹：{d}")
    PORT = a.port
    R = Round(d, a.lufs, not a.no_level, not a.no_trim, a.real)
    # 终端里只报数量和调了多少，不列名字：开着终端的人也看不到谁是谁
    print(f"这一轮：{d}（{len(R.order)} 个版本{'，有原声' if R.real else ''}）", flush=True)
    if not R.text:
        print("提示：没有 text.txt，页面上不显示试听稿", file=sys.stderr, flush=True)
    if R.target is not None:
        most = max(abs(c["gain"]) for c in R.items.values())
        print(f"响度：统一到 {R.target} {METHOD}（最多调了 {most:.1f} dB）", flush=True)
    print(f"打开 http://127.0.0.1:{PORT}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()
