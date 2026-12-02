# 留声 Liusheng

把本人参考录音保存为讲解版、聊天版和故事版，之后直接按名字配音。故事版是这份作业的默认讲法，单次指定其他版不会修改默认设置。

“留声”是本个人改进版的名称，原有“开口”叫法也可以识别。

这是基于 [syydaniel/kaikou](https://github.com/syydaniel/kaikou) 的个人改进作业，沿用原项目的本地克隆与后期流程。录音提示、试听界面、声音库和调用规则是这次的主要改动。

## 本次改进

- 每遍录音提供单独的语气、氛围、情境和具体读法，默认中文清单含15段不同短稿。
- 移除人工星星评分，试听后直接选用，保留历史录音和其他版本。
- 讲解版、聊天版、故事版分别保存参考、逐字稿、参数与试听，按名称或别名定位。
- 试听页只有名字和其下方的音频播放器，所有已保存版本放在同一页。
- 默认故事版；一次换版只影响当前配音，明确要求后才修改默认声音。

## 界面展示

### 每遍都有录音情境和读法

![录音页面](assets/recording.png)

### 三个名字，三个直接播放的音频

![同页试听](assets/voices.png)

上图来自作者本机实际运行结果。仓库提供界面源码；首次安装的使用者需要先录自己的参考、保存声音包，再生成自己的试听页。

## 安装与使用

把本仓库链接交给支持 Skill 的 AI 助手，并说：“帮我安装这个留声 Skill，按照 LOCAL_SETUP.md 配置。”

手动安装、环境要求与启动命令见 [LOCAL_SETUP.md](LOCAL_SETUP.md)。本地克隆已验证环境为苹果芯片 Mac；首次需要下载模型。

给 AI 的日常调用示例：

> 调用留声，用故事版给下面这段文案配音，大约35秒：【粘贴文案】

> 用留声的聊天版，给这段日常分享配音：【粘贴文案】

> 用讲解版，给这段教程配音：【粘贴文案】

命令行使用方式：

```bash
python liusheng.py doctor
python liusheng.py record --out ./my-project/ref/raw
python liusheng.py voices
python liusheng.py voice examples/日常分享稿.txt ./my-project/vo --voice 故事版
python liusheng.py voices --page
```

后面三条需要已录制并登记使用者自己的声音包，结构见 [声音库规则](docs/08_声音库.md) 和 [登记示例](examples/voices.example.json)。

## 作业说明

问题：原始录音提示过于笼统；试听评分和多层文件跳转使声音难以辨认和复用。

结果：每遍有具体情境可照读；不同声音都有名字；同页直接试听；之后按名字调用，减少重复录音和反复选择。

本机已完成三个参考的声音克隆、逐句四遍生成、筛选、35秒后期与声音包加载验证。仓库提交前另外验证安装包的名称解析、相对路径、页面生成和 Skill 结构。

## 来源和许可

原项目作者：Yiyang。原项目地址：[syydaniel/kaikou](https://github.com/syydaniel/kaikou)。原说明保留在 [UPSTREAM_README.md](UPSTREAM_README.md)。

保留原 [LICENSE](LICENSE)：代码采用 MIT；文档与原项目指定媒体采用 CC BY 4.0。本仓库是改进版，不把原项目的克隆模型与整套工作流列为原创。克隆他人声音前取得本人同意。
