"""人声音效预设：空谷回响、老式录音机、水下说话。

每种效果都是一条固定的处理链，全部用 numpy/scipy 算出来，不依赖音效素材，所以结果可复现，也能随 skill 一起分发。
处理前后的响度保持一致（按 ITU-R BS.1770 量），套上效果不会忽大忽小。

用法：
  python tools/fx.py canyon 输入.wav 输出.wav
  python tools/fx.py tape   输入.wav 输出.wav [--seed 3]
  python tools/fx.py water  输入.wav 输出.wav
  python tools/fx.py all    输入.wav 输出目录/
参数都写在下面的 PRESETS 里，每个数字后面写了为什么。
"""
import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, fftconvolve, sosfilt

SR = 48000

PRESETS = {
    # 空谷回响：长混响打底，再叠几次越来越弱、越来越远的回声。
    "canyon": dict(
        rt60=3.2,          # 混响衰减 60 dB 的时间。山谷是开阔空间，尾巴长但不浓
        predelay=0.045,    # 混响前留 45 毫秒，让原声先被听清
        wet=0.22,          # 混响的比例。第一版 0.30 时频谱上 0 到 3 kHz 糊成一片，字听不清
        tail_lp=3500,      # 尾巴越往后越暗：远处的高频被空气吸掉
        echoes=4,          # 回声次数
        gap=0.55,          # 回声间隔（秒）。比字长一点，回声才不会和下一个字叠在一起
        decay_db=6.5,      # 每次回声弱多少分贝
        echo_lp=(5200, 3600, 2500, 1700),  # 每次回声的低通：越远越闷
    ),
    # 老式录音机：电话那样的窄频带、一点失真、磁带转速不稳带来的音高晃动、沙沙的底噪。
    "tape": dict(
        band=(320, 3600),  # 频率范围，和电话差不多
        drive=2.2,         # 软削波的推动量，太大会变成破音
        wow_hz=0.55, wow_ms=1.6,        # 慢晃（转速忽快忽慢），1.6 毫秒的延时摆动 ≈ 0.55% 的音高变化
        flutter_hz=7.5, flutter_ms=0.12,  # 快抖
        hiss_db=-54,       # 底噪电平（dBFS）。第一版 -44 在频谱上和人声一样亮，抢字
        hum_db=-58,        # 一点 50 赫兹的电源嗡声
    ),
    # 水下说话：高频几乎全部滤掉，声音轻轻摇晃，再配一串气泡。
    "water": dict(
        lp=700,            # 低通截止。水对高频衰减得很快；再低就一个字都听不出了
        lp_order=4,
        sway_hz=0.7, sway_ms=2.2,  # 慢慢摇晃
        bubbles=10,        # 每 10 秒的气泡数
        rumble_db=-50,     # 水里的低频环境声
        wet_body=0.25,     # 一点短混响，模拟被水包住的感觉
    ),
}


def load(path):
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    y = y.mean(1)
    if sr != SR:
        import librosa
        y = librosa.resample(y, orig_sr=sr, target_sr=SR, res_type="soxr_hq")
    return y.astype(np.float64)


def lufs(y):
    import pyloudnorm as pyln
    y2 = y if y.ndim == 2 else y[:, None]
    return pyln.Meter(SR).integrated_loudness(y2)


def match_loudness(y, ref):
    g = 10 ** ((lufs(ref) - lufs(y)) / 20)
    y = y * g
    peak = np.max(np.abs(y))
    return y / peak * 0.891 if peak > 0.891 else y  # 峰值不超过 -1 dBFS


def sos(kind, f, order=4):
    return butter(order, f, kind, fs=SR, output="sos")


def mod_delay(x, base_ms, depth_ms, hz, phase=0.0, extra=None):
    """可变延时：用来做音高晃动。extra 是另一条叠加的调制（毫秒）。"""
    n = np.arange(len(x))
    d = base_ms + depth_ms * np.sin(2 * np.pi * hz * n / SR + phase)
    if extra is not None:
        d = d + extra
    pos = n - d * SR / 1000
    i = np.clip(np.floor(pos).astype(int), 0, len(x) - 2)
    f = np.clip(pos - i, 0, 1)
    return x[i] * (1 - f) + x[i + 1] * f


def synth_ir(rt60, predelay, lp, rng, stereo=True):
    n = int((rt60 * 1.2 + predelay) * SR)
    t = np.arange(n) / SR
    env = np.exp(-6.91 * t / rt60)
    chans = []
    for _ in range(2 if stereo else 1):
        noise = rng.standard_normal(n) * env
        noise = sosfilt(sos("lowpass", lp, 2), noise)
        noise[: int(predelay * SR)] = 0
        chans.append(noise / np.sqrt(np.sum(noise**2)))
    return np.stack(chans, 1)


def canyon(x, p, rng):
    pad = np.concatenate([x, np.zeros(int(SR * (p["rt60"] + p["gap"] * p["echoes"] + 0.5)))])
    ir = synth_ir(p["rt60"], p["predelay"], p["tail_lp"], rng)
    wet = np.stack([fftconvolve(pad, ir[:, c])[: len(pad)] for c in (0, 1)], 1)
    out = np.stack([pad, pad], 1) * (1 - p["wet"]) + wet * p["wet"] * 1.4
    for k in range(1, p["echoes"] + 1):
        sh = int(p["gap"] * k * SR)
        e = sosfilt(sos("lowpass", p["echo_lp"][min(k - 1, len(p["echo_lp"]) - 1)], 2), pad)
        e = np.concatenate([np.zeros(sh), e])[: len(pad)] * 10 ** (-p["decay_db"] * k / 20)
        pan = 0.5 + (0.22 if k % 2 else -0.22)  # 回声左右交替，像从两边的山壁弹回来
        e_wet = np.stack([fftconvolve(e, ir[:, c])[: len(pad)] for c in (0, 1)], 1)
        out += np.stack([e * (1 - pan), e * pan], 1) * 1.1 + e_wet * 0.22  # 回声本身干一点，才分得清一次一次
    return out


def tape(x, p, rng):
    n = len(x)
    y = sosfilt(sos("bandpass", p["band"], 4), x)
    y = np.tanh(y / (np.max(np.abs(y)) + 1e-9) * p["drive"]) / np.tanh(p["drive"])
    # 转速不稳：慢晃加快抖，慢晃的速度本身也有一点漂移
    drift = np.cumsum(rng.standard_normal(n)) / SR
    drift = sosfilt(sos("lowpass", 0.3, 1), drift)
    drift = drift / (np.max(np.abs(drift)) + 1e-9) * 0.6
    flutter = p["flutter_ms"] * np.sin(2 * np.pi * p["flutter_hz"] * np.arange(n) / SR)
    y = mod_delay(y, 4.0, p["wow_ms"], p["wow_hz"], extra=flutter + drift)
    hiss = sosfilt(sos("bandpass", (1500, 7000), 2), rng.standard_normal(n))  # 老机器的高频本来就到不了 10 kHz 以上
    hiss *= 10 ** (p["hiss_db"] / 20) / (np.sqrt(np.mean(hiss**2)) + 1e-9)
    hum = 10 ** (p["hum_db"] / 20) * np.sin(2 * np.pi * 50 * np.arange(n) / SR)
    y = y * 0.6 + hiss + hum
    return np.stack([y, y], 1)


def bubble(rng, dur=0.09):
    """一颗气泡：频率快速往上滑的正弦，按指数衰减（Minnaert 共振的简化）。"""
    t = np.arange(int(dur * SR)) / SR
    f0 = rng.uniform(380, 900)
    f = f0 * (1 + 1.6 * t / dur)
    ph = 2 * np.pi * np.cumsum(f) / SR
    return np.sin(ph) * np.exp(-t / (dur / 4)) * rng.uniform(0.3, 1.0)


def water(x, p, rng):
    n = len(x)
    y = mod_delay(x, 6.0, p["sway_ms"], p["sway_hz"])
    y = sosfilt(sos("lowpass", p["lp"], p["lp_order"]), y)
    y = sosfilt(sos("highpass", 90, 2), y)
    ir = synth_ir(0.35, 0.008, 900, rng, stereo=False)[:, 0]
    y = y * (1 - p["wet_body"]) + fftconvolve(y, ir)[:n] * p["wet_body"] * 3
    bub = np.zeros(n)
    for _ in range(max(1, int(p["bubbles"] * n / SR / 10))):
        b = bubble(rng); s = rng.integers(0, max(1, n - len(b)))
        bub[s : s + len(b)] += b
        if rng.random() < 0.5:  # 气泡常常一串一串地冒
            for k in range(rng.integers(2, 5)):
                b2 = bubble(rng, rng.uniform(0.05, 0.08)); s2 = s + int(rng.uniform(0.04, 0.12) * SR * (k + 1))
                if s2 + len(b2) < n: bub[s2 : s2 + len(b2)] += b2 * 0.7
    bub = bub / (np.max(np.abs(bub)) + 1e-9) * 0.06
    rum = sosfilt(sos("lowpass", 140, 2), rng.standard_normal(n))
    rum *= 10 ** (p["rumble_db"] / 20) / (np.sqrt(np.mean(rum**2)) + 1e-9)
    L = y + bub * 0.9 + rum; R = y + bub * 0.6 + rum
    return np.stack([L, R], 1)


FX = {"canyon": canyon, "tape": tape, "water": water}


def run(kind, src, dst, seed=3):
    x = load(src)
    rng = np.random.default_rng(seed)
    y = FX[kind](x, PRESETS[kind], rng)
    y = match_loudness(y, x)
    # 尾部去掉 -70 dB 以下的静音，前后各加 8 毫秒淡入淡出，避免咔哒声
    env = np.max(np.abs(y), 1); keep = np.where(env > 10 ** (-70 / 20))[0]
    y = y[: keep[-1] + int(0.05 * SR)] if len(keep) else y
    f = int(0.008 * SR); r = np.linspace(0, 1, f)[:, None]
    y[:f] *= r; y[-f:] *= r[::-1]
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    sf.write(dst, y.astype(np.float32), SR, subtype="PCM_24")
    return dst


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=[*FX, "all"]); ap.add_argument("src"); ap.add_argument("dst")
    ap.add_argument("--seed", type=int, default=3)
    a = ap.parse_args()
    if a.kind == "all":
        for k in FX:
            print(run(k, a.src, str(Path(a.dst) / f"{Path(a.src).stem}_{k}.wav"), a.seed))
    else:
        print(run(a.kind, a.src, a.dst, a.seed))
