# Duplex System

本目录实现一套可扩展的全双工语音运行系统。

当前默认运行真实 SoulX 语义状态模型与其原生最终 ASR，回答侧使用 Mock LLM/TTS；声学能量观察与五态状态分开，浏览器界面显示输入波形、实际模型状态、系统已执行动作及 Agent 播放状态。另有显式测试 profile 可用脚本状态检查 TurnEngine，不把它当作真实 VAD 结果。

技术方案直接存放在本工程目录：

- `docs/技术实现方案.md`

## 启动

```bash
cd /Users/iselin/code/FullDuplex/duplex_system
PYTHONPATH=src python3 -m duplex_system
```

打开 `http://127.0.0.1:8765`。

当前音频入口支持：

- 浏览器麦克风实时输入：页面转换为单声道 16 kHz PCM S16LE 后分块上传；
- WAV 文件：支持未压缩整数 PCM WAV（8/16/24/32 bit），服务端自动合并声道并重采样到 16 kHz；
- WAV 文件大小上限默认 32 MB。

MP3、FLAC、M4A、OGG/WebM 以及 WebSocket 实时通道尚未接入。

## 当前运行方式

浏览器页面可以完成以下验证：

1. 默认 SoulX profile 下通过麦克风或 WAV 自动运行模型推理和原生转写；
2. 查看音频波形、模型逐块五态、实际系统命令、Agent 状态和回答文本；
3. 选择 `mock_full_duplex` 测试 profile，验证状态到 TurnEngine、Mock LLM/TTS 和打断行为；
4. 设置 Agent 初始为 listening 或 speaking，检查实际模拟响应与打断；
5. 编辑工程策略或 SoulX 原生推理开关并保存回配置文件。

工程采用分层结构：`domain` 保存协议、状态和 TurnEngine 规则，`ports` 定义组件接口，`components` 装载真实/Mock 实现，`application` 编排会话和命令，`transport` 处理 HTTP 与浏览器数据格式，`infrastructure` 负责配置、事件存储和会话注册。完整边界、数据格式、时序图和目录说明见 `docs/技术实现方案.md`。

## 验证

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```
