# 语义 VAD 运行与观察工程

本工程的核心产物是**逐块五态流**：`idle / nonidle / incomplete / complete / backchannel`。音频先经模型得到原始 token、候选五态概率与模型原生状态，再经本工程可配置的五态后处理，输出最终五态。模型原始结果和每次修正原因同时保留，便于比较。

SoulX 真实模型已接入；脚本五态组件只用于无权重测试。回答系统是独立消费者：它根据最终五态、可选 ASR 文本及自身状态驱动 Mock LLM/TTS。没有 ASR 或关闭回答时，语义 VAD 仍可独立运行。浏览器用于观察波形、模型状态、对外五态和模拟回答，并非语义 VAD 的必需环节。

## 设计文档

从 [文档索引](docs/README.md)开始。核心边界与配置详见 [系统总览](docs/01_系统总览.md)和[五态后处理](docs/02_语义VAD后处理.md)。旧版方案保留在 Git 历史，当前目录中的设计文档以这些文件为准。

## 启动与验证

```bash
cd /Users/iselin/code/FullDuplex/duplex_system
PYTHONPATH=src .venv-soulx/bin/python -m duplex_system
PYTHONPATH=src .venv-soulx/bin/python -m unittest discover -s tests -q
```

页面地址为 `http://127.0.0.1:8765/`。当前音频入口是浏览器 16 kHz PCM 和未压缩 PCM WAV；服务端对 WAV 做单声道转换和重采样。WebSocket 逐块输出是后续传输目标，**本次未实现**；当前可通过已有 HTTP 会话事件流观察 `semantic_vad.output`。

`config/system.json` 选择默认组合。`config/profiles/*.json` 选择模型、ASR、回答和策略文件。`config/policies/default_semantic_vad.json` 控制对外五态后处理；`config/components/semantic_soulx_local.json` 控制 SoulX 模型内部已接通的四个分支；`config/policies/default_turn.json` 只控制模拟对话系统。
