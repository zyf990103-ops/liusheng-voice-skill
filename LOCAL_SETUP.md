# 留声 · 安装与使用

此提交包包含 Skill 源码与界面；使用者需录制自己的参考声音并下载本地模型。作者电脑上的私人参考录音、声纹与模型缓存未打包。

已验证的配音环境为苹果芯片 Mac、Python 3.12、mlx-audio 0.6.5；Windows/Linux 的录音和页面可单独使用，克隆引擎需按原项目文档适配，不保证直接运行。

在仓库目录运行：

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r tools/requirements.txt
.venv/bin/python liusheng.py doctor
```

还需要 ffmpeg 和 ffprobe（Mac 可用 `brew install ffmpeg`）。首次生成会下载相应模型，之后可复用本地缓存。若模型仍未缓存，离线环境无法首次生成。

将整个仓库放入 `~/.codex/skills/kaikou`，或 Claude Code 的 `~/.claude/skills/kaikou`。可把仓库链接发给 AI 助手并让它按此说明安装。避免覆盖自己已改过的同名 Skill。

启动录音页：

```bash
.venv/bin/python liusheng.py record --out ./my-project/ref/raw
```

打开终端显示的 localhost 地址，照每遍的提示录音。后续参考清理与逐句生成见 `SKILL.md` 及 `docs/`。

声音库默认位于 `~/.local/share/kaikou/voices/voices.json`，也可设置 `KAIKOU_LIBRARY`。登记格式见 `examples/voices.example.json`，登记文件里的相对路径相对于该文件所在目录。

```bash
.venv/bin/python liusheng.py voices
.venv/bin/python liusheng.py voice 稿子.txt 输出目录 --voice 故事版
.venv/bin/python liusheng.py voices --page
```

`--page` 生成“我的声音试听.html”，名字在上、播放器在下，三版音频在同一页。它可以直接用浏览器离线打开；盲听服务运行时访问它的 `/voices` 路径也可查看。

Skill 对外名称已改为“留声”；调用示例：“调用留声，用故事版给下面文案配音。” 技术标识与原有命令继续兼容 kaikou。
