# 开口（kaikou）

这个仓库是一个给 AI 编程助手用的 skill：用开源模型克隆声音，从录音到成片，让克隆的声音听起来像真人在说话。

- 入口说明在 `SKILL.md`，先读它，再按需要读 `docs/` 里对应的一步。
- `tools/`、`docs/` 都在 SKILL.md 旁边；命令里的相对路径都相对这个目录。
- 用户让你"装上这个 skill"时：
  - Claude Code：把整个目录放到 `~/.claude/skills/kaikou/`（或项目里的 `.claude/skills/kaikou/`）。
  - 其他支持 skill 的助手：放到它约定的 skills 目录里，名字叫 `kaikou`。我们只在 Claude Code 上实测过。
  - 然后跑 `pip install -r tools/requirements.txt` 和 `python tools/doctor.py` 看环境。
- 克隆别人的声音之前，先确认用户取得了本人同意。
