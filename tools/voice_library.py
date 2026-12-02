"""List saved personal voices and resolve their names to reusable voice packages."""
import argparse
import base64
import html
import json
import os
import unicodedata
from pathlib import Path


DEFAULT_LIBRARY = Path(os.environ.get("KAIKOU_LIBRARY", str(Path.home() / ".local/share/kaikou/voices/voices.json"))).expanduser()


def normalise(value):
    return unicodedata.normalize("NFKC", str(value)).strip().casefold()


def load_library(path=DEFAULT_LIBRARY):
    path = Path(path).expanduser()
    data = json.loads(path.read_text("utf-8"))
    voices = data.get("voices", [])
    if not voices:
        raise ValueError("声音库是空的")
    names, ids = {}, set()
    for voice in voices:
        if voice["id"] in ids:
            raise ValueError("声音编号重复：" + voice["id"])
        ids.add(voice["id"])
        for name in [voice["id"], voice["name"], *voice.get("aliases", [])]:
            key = normalise(name)
            if not key or (key in names and names[key] != voice["id"]):
                raise ValueError("声音名称为空或重复：" + name)
            names[key] = voice["id"]
    if data.get("default_voice") not in ids:
        raise ValueError("默认声音不在声音库里")
    for voice in voices:
        for field in ("path", "preview_wav", "preview_mp3", "source_round", "source_raw"):
            if voice.get(field):
                value = Path(voice[field]).expanduser()
                voice[field] = str(value if value.is_absolute() else (path.parent / value).resolve())
    return data


def find_voice(name, path=DEFAULT_LIBRARY):
    data = load_library(path)
    key = normalise(name) if name else data["default_voice"]
    for voice in data["voices"]:
        if key in {normalise(x) for x in [voice["id"], voice["name"], *voice.get("aliases", [])]}:
            return voice
    raise ValueError("没有叫“" + str(name) + "”的声音。可用：" + "、".join(v["name"] for v in data["voices"]))


def validate_package(path):
    path = Path(path).expanduser().resolve()
    cfg = json.loads((path / "voice.json").read_text("utf-8"))
    required = ["voiceprint.npy"] if cfg.get("voiceprint_only") else ["ref.wav", "ref.txt"]
    for filename in required:
        if not (path / filename).is_file():
            raise ValueError("声音包缺少 " + filename + "：" + str(path))
    return path


def resolve_voice(name, path=DEFAULT_LIBRARY):
    candidate = Path(name).expanduser()
    if candidate.is_dir() or "/" in str(name) or str(name).startswith((".", "~")):
        return str(validate_package(candidate))
    return str(validate_package(find_voice(name, path)["path"]))


def write_listening_page(library=DEFAULT_LIBRARY):
    """One offline page: each saved name immediately followed by its audio player."""
    library = Path(library).expanduser().resolve()
    data = load_library(library)
    sections = []
    for index, voice in enumerate(data["voices"]):
        name = html.escape(voice["name"])
        recording = Path(voice["preview_mp3"]).expanduser().read_bytes()
        audio = base64.b64encode(recording).decode("ascii")
        sections.append(
            f'<section aria-labelledby="voice-{index}"><h2 id="voice-{index}">{name}</h2>'
            f'<audio controls preload="metadata" aria-label="{name}试听" '
            f'src="data:audio/mpeg;base64,{audio}"></audio>'
            '<p class="error" hidden>这段音频暂时无法播放，请告诉我是哪一版。</p></section>'
        )
    document = '''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>留声 · 声音试听</title><link rel="icon" href="data:,">
<style>
:root{color-scheme:light;--bg:#fff;--ink:#172b46;--muted:#65758c;--line:#dbe4f0}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.6 -apple-system,BlinkMacSystemFont,"PingFang SC",sans-serif}
main{max-width:680px;margin:0 auto;padding:38px 28px 28px}h1{font-size:29px;line-height:1.4;margin:0 0 26px;font-weight:650}
section{padding:0 0 24px;margin-bottom:24px;border-bottom:1px solid var(--line)}section:last-child{border:0;margin-bottom:0}
h2{font-size:22px;font-weight:600;margin:0 0 12px}audio{display:block;width:100%;height:54px}audio:focus-visible{outline:3px solid #285edd;outline-offset:4px;border-radius:28px}
.error{font-size:14px;color:#b22c44;margin:10px 0 0}[hidden]{display:none!important}
@media(prefers-color-scheme:dark){:root{color-scheme:dark;--bg:#101827;--ink:#e7eefb;--muted:#a9b8cf;--line:#32425c}}
@media(max-width:480px){main{padding:25px 20px}h1{font-size:26px;margin-bottom:25px}h2{font-size:21px}}
</style></head><body><main><h1>留声 · 声音试听</h1>'''+"\n".join(sections)+'''</main>
<script>
const players=Array.from(document.querySelectorAll('audio'));
players.forEach(player=>{
 player.addEventListener('play',()=>players.forEach(other=>{if(other!==player)other.pause();}));
 player.addEventListener('error',()=>{player.nextElementSibling.hidden=false;});
});
</script></body></html>'''
    target = library.parent / "我的声音试听.html"
    target.write_text(document, "utf-8")
    return target


def main():
    parser = argparse.ArgumentParser(description="查看已保存的声音；配音时可直接使用 --voice 聊天版")
    parser.add_argument("name", nargs="?", help="声音名字或别名，不写则列出所有声音")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--page", action="store_true", help="生成名字下面直接播放的单页试听文件")
    parser.add_argument("--library", type=Path, default=DEFAULT_LIBRARY)
    args = parser.parse_args()
    try:
        if args.page:
            print(write_listening_page(args.library))
            return
        data = load_library(args.library)
        voices = [find_voice(args.name, args.library)] if args.name else data["voices"]
        for voice in voices:
            validate_package(voice["path"])
        if args.json:
            print(json.dumps({"default_voice": data["default_voice"], "voices": voices}, ensure_ascii=False, indent=2))
        else:
            print("留声 · 我的声音库")
            for voice in voices:
                suffix = "（默认）" if voice["id"] == data["default_voice"] else ""
                print(f"\n{voice['name']}{suffix} · 原试听第{voice['audition_number']}版")
                print("特点：" + voice["description"])
                print("适合：" + "、".join(voice["uses"]))
                print("调用：用" + voice["name"] + "配音")
                if args.name:
                    print("声音包：" + voice["path"])
                    print("试听：" + voice["preview_mp3"])
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, str(error) + "\n")


if __name__ == "__main__":
    main()
