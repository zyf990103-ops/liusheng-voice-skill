"""稿子检查：把写稿那一步的规矩变成能跑的检查，不靠记性。

查的东西：破折号、"不是……而是"句式、禁用词、一口气太长的短语、字幕切段后每行字数和关键词个数、估算时长。
开口加的：AI 稿的高频写法（"有两个""只有一个"这类总结框架、"在……的今天"这类套话）、每段句子长短是不是太整齐、
语气词和口头禅的频率、一段里成语俗语是不是超过一处、"这是克隆的声音"是不是说了不止一次。
用法: python tools/lint_script.py script.txt [--cps 5.0] [--max-line 16] [--idioms idioms.txt]
（从《卡字》的同名工具改来）
"""
import argparse
import re
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("script")
ap.add_argument("--cps", type=float, default=5.0, help="估算用的语速（字/秒）")
ap.add_argument("--max-line", type=int, default=16, help="字幕每行最多几个字")
ap.add_argument("--max-breath", type=int, default=22, help="两个标点之间最多几个字")
ap.add_argument("--idioms", default="", help="成语俗语清单，一行一个；查一段里是不是超过一处")
ap.add_argument("--tics", default="然后,的话,就是", help="要数的口头禅，逗号分开")
a = ap.parse_args()
said = []

UNIT = re.compile(r"[A-Za-z0-9][A-Za-z0-9.\-']*|[㐀-鿿]")
BREAK = "，。？！；：、,.?!;:"
BANNED = ["最强", "颠覆", "一键", "零门槛", "总结一下", "赋能", "干货满满", "保姆级"]
END_ONLY = ["最后", "总之"]  # 只允许出现在结尾段

problems, total, sec_t, cur = [], 0.0, {}, None
lines = Path(a.script).read_text("utf-8").splitlines()
sections = [l.strip()[1:-1] for l in lines if l.strip().startswith("[")]
last_sec = sections[-1] if sections else None
for n, raw in enumerate(lines, 1):
    l = raw.strip()
    if not l or l.startswith("#"):
        continue
    if l.startswith("@gap"):
        d = float(l.split()[1]); total += d; sec_t[cur] = sec_t.get(cur, 0) + d
        continue
    if l.startswith("["):
        cur = l[1:-1]
        continue
    pause = 0.4
    if "|" in l:
        l, p = l.rsplit("|", 1); pause = float(p); l = l.strip()
    say = re.sub(r"\{([^}]*)=>[^}]*\}", r"\1", l).replace("*", "")
    show = re.sub(r"\{[^}]*=>([^}]*)\}", r"\1", l)
    dur = len(UNIT.findall(say)) / a.cps + pause
    total += dur; sec_t[cur] = sec_t.get(cur, 0) + dur
    where = f"第 {n} 行 [{cur}]"
    if "【" in l:
        problems.append(f"{where} 占位句，还没定稿")
    if "—" in l or "——" in l:
        problems.append(f"{where} 有破折号")
    if re.search(r"不是[^，。？！]{0,14}[，,]?(而是|是)", say):
        problems.append(f"{where} 有\"不是……是……\"句式：{say[:30]}")
    for w in BANNED:
        if w in say:
            problems.append(f"{where} 禁用词「{w}」")
    for w in END_ONLY:
        if w in say and cur != last_sec:
            problems.append(f"{where} 「{w}」只该出现在结尾段")
    for ph in re.split(f"[{BREAK}]", say):
        if len(UNIT.findall(ph)) > a.max_breath:
            problems.append(f"{where} 一口气太长（{len(UNIT.findall(ph))} 字）：{ph}")
    # 模拟字幕切段：按标点切短语，再贪心拼成不超过 max-line 的小段
    plain, keys, on = [], [], False
    for ch in show:
        if ch == "*":
            on = not on; continue
        plain.append(ch); keys.append(on)
    phrases, buf = [], []
    for ch, k in zip(plain, keys):
        buf.append((ch, k))
        if ch in BREAK:
            phrases.append(buf); buf = []
    if buf:
        phrases.append(buf)
    width = lambda cs: sum(0.55 if re.match(r"[A-Za-z0-9 .\-']", c) else 0 if c in BREAK else 1 for c, _ in cs)
    chunks, acc = [], []
    for ph in phrases:
        if width(acc) + width(ph) <= a.max_line:
            acc += ph
        else:
            if acc: chunks.append(acc)
            acc = ph
    if acc: chunks.append(acc)
    for c in chunks:
        txt = "".join(ch for ch, _ in c)
        if width(c) > a.max_line:
            problems.append(f"{where} 字幕一行 {width(c):.0f} 字超过 {a.max_line}：{txt}")
        nk = len(re.findall(r"(?:^|(?<=False))True", "".join(str(k) for _, k in c)))
        runs = sum(1 for i, (_, k) in enumerate(c) if k and (i == 0 or not c[i - 1][1]))
        if runs > 1:
            problems.append(f"{where} 一条字幕里有 {runs} 个关键词：{txt}")

    said.append((cur, say))

# ---------- 开口加的"人话"检查（规矩和原因见 docs/05_改文案.md） ----------
import statistics
han = lambda s: len(re.findall(r"[㐀-鿿]", s))
alltxt = "".join(s for _, s in said)
N = max(1, han(alltxt))
# AI 稿的高频写法：之前实测的 AI 初稿里，"有两个""只有一个"这类框架 2.52 次/千字，真人最多 0.43
for pat, why in [(r"(有|分为|就)(两|三|四)(个|点|条|种)", "总结框架"), (r"只有一个", "总结框架"),
                 (r"在[^，。]{2,14}的今天", "套话"), (r"随着[^，。]{2,14}的(快速)?发展", "套话"), (r"日益|不断提升|至关重要|值得注意的是", "套话")]:
    for sec, s in said:
        for m in re.finditer(pat, s):
            problems.append(f"[{sec}] {why}「{m.group(0)}」：{s[:28]}")
# 长短句：真人写的中文句子长短变化更大（朱君辉等 2023）。每段算句长的变异系数，太整齐就提醒
by_sec = {}
for sec, s in said:
    for sent in re.split(r"[。？！]", s):
        if han(sent) >= 2: by_sec.setdefault(sec, []).append(han(sent))
for sec, ls in by_sec.items():
    if len(ls) >= 5:
        cv = statistics.pstdev(ls) / statistics.mean(ls)
        if cv < 0.3: problems.append(f"[{sec}] 句子长短太整齐（变异系数 {cv:.2f}，低于 0.3），穿插一两句短的")
# 语气词、口头禅、成语、"这是克隆的声音"
PART = re.findall(r"[吧呢嘛啊呀啦哈](?=[，。？！；]|$)", "".join(s + "。" for _, s in said))
TICS = sum(alltxt.count(w) for w in a.tics.split(","))
CLONE = len(re.findall(r"(你|大家)(现在|刚才)?听到的(这个)?(声音|旁白)[^。]{0,4}(就是|是)?(克隆|AI)", alltxt))
if CLONE > 1: problems.append(f"「这是克隆的声音」说了 {CLONE} 次，全片只说一次")
if a.idioms and Path(a.idioms).exists():
    ids = [w.strip() for w in Path(a.idioms).read_text("utf-8").splitlines() if w.strip() and not w.startswith("#")]
    per = {}
    for sec, s in said:
        for w in ids:
            if w in s and w not in per.get(sec, []): per.setdefault(sec, []).append(w)
    for sec, ws in per.items():
        if len(ws) > 1: problems.append(f"[{sec}] 一段里用了 {len(ws)} 处成语俗语：{'、'.join(ws)}（一段最多一处）")
    print(f"成语俗语：全片 {sum(len(v) for v in per.values())} 处")

# 双字词：口语的节奏是两个字一拍，书面的单字词（已、需、仅、均……）念出来短促，像在念公文。
# 书面单字一律提醒；单字动词只数比例，大部分换成双字，故意留几个单字，别全换（规矩和原因见 docs/05_改文案.md）
BOOK1 = [
    (r"(?<!而)已(?!经)", "已经"), (r"(?<![必急所无])需(?![要求])", "需要"), (r"仅(?!仅)", "只、只有"),
    (r"(?<!平)均(?![匀衡值])", "都"), (r"(?<![比计])较(?!量)", "比较"), (r"亦", "也"), (r"皆", "都"),
    (r"(?<![即大武])将(?![来近军领])", "要、把"), (r"(?<![尤极])其(?![他它实中次余宗])", "它的、他的"),
    (r"因此", "所以"), (r"此外", "另外"), (r"此时", "这时候"), (r"(?<![因如彼从由在为借据此])此(?![外后前刻时])", "这"),
    (r"该(?=[模方工功步项视文问版句段款套种])", "这个"), (r"(?<![将从尚])未(?![来知])", "没、没有"),
    (r"无(?=[需须法])", "不用、没办法"), (r"若(?!干)", "如果"), (r"(?<!原)因(?![为此素子])", "因为"),
    (r"(?<!缘)故(?![事意障乡])", "所以"), (r"虽(?!然)", "虽然"), (r"并[非未]", "并不是、并没有"),
    (r"即可", "就行、就可以"), (r"(?<![方顺随轻])便(?![宜利捷是于])", "就"),
    (r"(?<![对由关属等终至位基处在低高大小介善])于(?!是)", "在、对"), (r"(?<![参给赋])与(?!其)", "和、跟"),
    (r"(?<![规原否准法])则", "就"), (r"乃", "是"),
]
VERB1 = [  # (单字, 不算单字的上下文, 双字说法)
    (r"(?<![实检预推观监探评自烟])测(?![试量评算验])", "测试"), (r"(?<![评预高低])估(?![计算值])", "估计、估算"),
    (r"(?<![检调审排])查(?![看找询验])", "检查、查看"), (r"(?<![保储生])存(?![在储档])", "保存"),
    (r"删(?![除掉])", "删掉"), (r"剪(?![辑掉切])", "剪掉、剪辑"), (r"(?<![记收纪目])录(?![音制像入])", "录音、录制"),
    (r"(?<![搭分支匹])配(?![音置合上套])", "配音"), (r"挑(?![选出战剔衅])", "挑选、挑出"), (r"(?<![挑精筛候])选(?![择项手题出])", "选择"),
]
VERB2 = r"生成|删减|测试|估计|估算|检查|查看|保存|删掉|删除|剪掉|剪辑|录音|录制|配音|挑选|挑出|选择|选出"
book_hits = 0
unq = lambda s: re.sub(r"[\"“「『][^\"”」』]*[\"”」』]", lambda m: "□" * len(m.group(0)), s)  # 引号里是举例，不算
for sec, s0 in said:
    s = unq(s0)
    for pat, sug in BOOK1:
        for m in re.finditer(pat, s):
            book_hits += 1
            problems.append(f"[{sec}] 书面单字「{m.group(0)}」，口语说「{sug}」：{s0[max(0, m.start() - 8):m.end() + 8]}")
v1 = [(m.group(0), sug, s0, m.start()) for sec, s0 in said for pat, sug in VERB1 for m in re.finditer(pat, unq(s0))]
v2 = len(re.findall(VERB2, unq(alltxt)))

print("\n".join(problems) if problems else "没有发现问题")

print(f"\n语气词 {len(PART)} 个，每千字 {len(PART) / N * 1000:.1f} 个（建议 3 到 5 个；放在问句和反应句的句尾）")
print(f"口头禅（{a.tics}）{TICS} 次，每千字 {TICS / N * 1000:.1f} 次（自己平时说话的频率先量一下，稿子里留一小部分）")
nv = len(v1) + v2
if nv:
    r = v2 / nv
    tip = ("单字偏多，大部分换成双字" if r < 0.6 else "全是双字，故意留一两个单字，别太整齐" if r == 1 and nv >= 8 else "比例合适")
    print(f"双字动词 {v2} 个、单字动词 {len(v1)} 个，双字占 {r:.0%}（建议七到八成五：{tip}）")
    for w, sug, s, i in v1[:40]:
        print(f"  单字「{w}」→「{sug}」？ {s[max(0, i - 8):i + 9]}")
print(f"书面单字 {book_hits} 处（应该是 0）")
print(f"\n估算总长 {total / 60:.2f} 分钟（语速按每秒 {a.cps} 字，含停顿和空当）")
for k, v in sec_t.items():
    print(f"  {k or '(开头)'}: {v:.0f} 秒")
