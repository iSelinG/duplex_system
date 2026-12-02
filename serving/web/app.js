/* Browser demo for the SoulX five-state turn API.
 *
 * Mic (16 kHz PCM16) -> WS /v1/stream -> block/event/done rendering.
 * The WebSocket URL is derived from location, so it works both through
 * an SSH tunnel (127.0.0.1:18002) and behind nginx (wss://host).
 */

const STATES = ["idle", "nonidle", "complete", "incomplete", "backchannel"];
const COLORS = {
  idle: "#94a3b8",
  nonidle: "#f59e0b",
  complete: "#22c55e",
  incomplete: "#a78bfa",
  backchannel: "#22d3ee",
};

const el = (id) => document.getElementById(id);
const connDot = el("connDot");
const connText = el("connText");
const sessionPill = el("sessionPill");
const stateName = el("stateName");
const reportedName = el("reportedName");
const modelState = el("modelState");
const blockIndex = el("blockIndex");
const frameStart = el("frameStart");
const frameEnd = el("frameEnd");
const decisionMs = el("decisionMs");
const bars = el("bars");
const eventsBox = el("events");
const summaryBox = el("summary");
const startBtn = el("startBtn");
const stopBtn = el("stopBtn");
const wavInput = el("wavInput");
const uploadBtn = el("uploadBtn");
const wavResult = el("wavResult");
const wsFileInput = el("wsFileInput");
const wsFileBtn = el("wsFileBtn");
const wsFileStatus = el("wsFileStatus");

let ws = null;
let mic = null;
let running = false;
let finished = false;
let sessionId = null;
let lastEventCount = 0;

function setConnection(kind, text) {
  connDot.className = "dot" + (kind === "on" ? " on" : kind === "err" ? " err" : "");
  connText.textContent = text;
}

function wsUrlFor(path) {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  return `${proto}://${location.host}${path}`;
}

function resetBars() {
  bars.innerHTML = "";
  for (const name of STATES) {
    const row = document.createElement("div");
    row.className = "bar-row";
    row.innerHTML = `<span>${name}</span><span class="bar"><i data-bar="${name}"></i></span><span class="mono" data-prob="${name}">0.000</span>`;
    bars.appendChild(row);
  }
}

function setState(name) {
  const safe = STATES.includes(name) ? name : "idle";
  stateName.textContent = safe;
  stateName.className = `state-name state-${safe}`;
}

function setBars(probs) {
  for (const name of STATES) {
    const p = Number(probs?.[name] ?? 0);
    const bar = bars.querySelector(`[data-bar="${name}"]`);
    const label = bars.querySelector(`[data-prob="${name}"]`);
    if (bar) {
      bar.style.width = `${Math.max(0, Math.min(1, p)) * 100}%`;
      bar.style.background = COLORS[name];
    }
    if (label) label.textContent = p.toFixed(3);
  }
}

function addTurn(turn) {
  lastEventCount += 1;
  if (eventsBox.querySelector(".hint")) eventsBox.innerHTML = "";
  const kind = turn?.state || "turn";
  const node = document.createElement("div");
  node.className = `event ${kind === "complete" ? "confirm" : kind === "cancelled" ? "cancel" : ""}`;
  const frame = `${turn?.frame_start_ms ?? "-"}–${turn?.frame_end_ms ?? "-"}`;
  const endLine =
    kind === "complete"
      ? `confirmed_ms=${turn?.confirmed_ms ?? "-"}`
      : kind === "cancelled"
      ? `cancelled_ms=${turn?.cancelled_ms ?? "-"}`
      : `dropped_ms=${turn?.dropped_ms ?? "-"}`;
  node.innerHTML = `
    <b>${kind}</b>
    <span class="state-badge">block ${turn?.block ?? "-"}</span>
    <div class="meta mono">
      frame_ms=${frame}<br>
      candidate_ms=${turn?.candidate_ms ?? "-"} · deadline_ms=${turn?.deadline_ms ?? "-"}<br>
      ${endLine}${turn?.emitted_ms != null ? ` · emitted_ms=${turn.emitted_ms}` : ""}${turn?.reason ? ` · reason=${turn.reason}` : ""}
    </div>`;
  eventsBox.appendChild(node);
  eventsBox.scrollTop = eventsBox.scrollHeight;
}

function renderState(msg) {
  setState(msg.state);
  reportedName.textContent = msg.reported ?? "-";
  modelState.textContent = msg.model_state ?? "-";
  blockIndex.textContent = msg.block ?? "-";
  frameStart.textContent = msg.frame_start_ms ?? "-";
  frameEnd.textContent = msg.frame_end_ms ?? "-";
  decisionMs.textContent = msg.decision_ms ?? "-";
  setBars(msg.probabilities);
}

function renderDone(msg) {
  finished = true;
  running = false;
  setConnection("", "已结束");
  summaryBox.textContent = JSON.stringify(msg, null, 2);
  startBtn.disabled = false;
  stopBtn.disabled = true;
  closeMic();
  if (ws && ws.readyState === WebSocket.OPEN) {
    setTimeout(() => {
      try { ws.close(); } catch {}
    }, 100);
  }
}

function renderReady(msg) {
  sessionId = msg.request_id || msg.session_id || "-";
  sessionPill.textContent = `session: ${sessionId}`;
  setConnection("on", "已连接");
  summaryBox.textContent = JSON.stringify({
    protocol: msg.protocol,
    sample_rate: msg.sample_rate,
    block_ms: msg.block_ms,
    lookahead_ms: msg.lookahead_ms,
    hold_ms: msg.config?.hold_ms,
    bias: msg.config?.bias,
    states: msg.states,
  }, null, 2);
  attachMic();
}

function handleMessage(raw) {
  let msg;
  try {
    msg = JSON.parse(raw);
  } catch {
    return;
  }
  switch (msg.type) {
    case "ready":
      renderReady(msg);
      break;
    case "state":
      renderState(msg);
      break;
    case "turn":
      addTurn(msg);
      break;
    case "done":
      renderDone(msg);
      break;
    case "error":
      setConnection("err", `错误: ${msg.error || "unknown"}`);
      summaryBox.textContent = JSON.stringify(msg, null, 2);
      break;
    case "pong":
      break;
    default:
      break;
  }
}

function floatToPcm16(input) {
  const out = new Int16Array(input.length);
  for (let i = 0; i < input.length; i++) {
    const v = Math.max(-1, Math.min(1, input[i]));
    out[i] = v < 0 ? v * 32768 : v * 32767;
  }
  return out;
}

function resampleTo16k(input, fromRate) {
  if (fromRate === 16000) return input;
  const ratio = fromRate / 16000;
  const outLen = Math.max(1, Math.floor(input.length / ratio));
  const out = new Float32Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const pos = i * ratio;
    const i0 = Math.floor(pos);
    const frac = pos - i0;
    const a = input[i0] ?? 0;
    const b = input[i0 + 1] ?? a;
    out[i] = a + (b - a) * frac;
  }
  return out;
}

async function openMic() {
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: {
      channelCount: 1,
      echoCancellation: true,
      noiseSuppression: true,
      autoGainControl: true,
    },
  });
  const ctx = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: 16000 });
  if (ctx.state === "suspended") await ctx.resume();
  const source = ctx.createMediaStreamSource(stream);
  const processor = ctx.createScriptProcessor(2048, 1, 1);
  const mute = ctx.createGain();
  mute.gain.value = 0;
  processor.onaudioprocess = (event) => {
    if (!running || !ws || ws.readyState !== WebSocket.OPEN) return;
    const input = event.inputBuffer.getChannelData(0);
    const resampled = resampleTo16k(input, ctx.sampleRate);
    const pcm = floatToPcm16(resampled);
    if (pcm.length) ws.send(pcm.buffer);
  };
  source.connect(processor);
  processor.connect(mute);
  mute.connect(ctx.destination);
  return { stream, ctx, source, processor, mute };
}

function attachMic() {
  if (!mic) {
    setConnection("err", "麦克风未就绪");
    return;
  }
  running = true;
  startBtn.disabled = true;
  stopBtn.disabled = false;
  setConnection("on", "正在收音");
}

function closeMic() {
  if (!mic) return;
  const { stream, ctx, source, processor, mute } = mic;
  mic = null;
  try { processor.disconnect(); } catch {}
  try { source.disconnect(); } catch {}
  try { mute.disconnect(); } catch {}
  try { stream.getTracks().forEach((t) => t.stop()); } catch {}
  try { ctx.close(); } catch {}
}

async function start() {
  if (running) return;
  if (!navigator.mediaDevices?.getUserMedia) {
    setConnection("err", "浏览器不支持麦克风采集");
    return;
  }
  finished = false;
  lastEventCount = 0;
  eventsBox.innerHTML = "";
  resetBars();
  setState("idle");
  reportedName.textContent = "-";
  modelState.textContent = "-";
  blockIndex.textContent = "-";
  frameStart.textContent = "-";
  frameEnd.textContent = "-";
  decisionMs.textContent = "-";
  summaryBox.textContent = "正在连接…";
  startBtn.disabled = true;

  try {
    mic = await openMic();
  } catch (err) {
    setConnection("err", `麦克风失败: ${err.message || err}`);
    startBtn.disabled = false;
    return;
  }

  setConnection("", "正在连接 WebSocket…");
  ws = new WebSocket(wsUrlFor("/v1/stream"));
  ws.binaryType = "arraybuffer";
  ws.onopen = () => setConnection("", "WebSocket 已连接，等待 ready…");
  ws.onmessage = (event) => handleMessage(event.data);
  ws.onerror = () => setConnection("err", "WebSocket 错误");
  ws.onclose = (event) => {
    if (!finished) {
      setConnection("err", `连接关闭 (${event.code})`);
    }
    running = false;
    startBtn.disabled = false;
    stopBtn.disabled = true;
    closeMic();
  };
}

function stop() {
  if (!ws || ws.readyState !== WebSocket.OPEN) return;
  stopBtn.disabled = true;
  setConnection("", "正在结束，等待 confirm/done…");
  try {
    ws.send(JSON.stringify({ type: "end" }));
  } catch {}
  closeMic();
}

async function uploadWav() {
  const file = wavInput.files?.[0];
  if (!file) {
    wavResult.textContent = "请选择一个 WAV 文件。";
    return;
  }
  uploadBtn.disabled = true;
  wavResult.textContent = "上传中…";
  const form = new FormData();
  form.append("audio", file, file.name);
  try {
    const response = await fetch("/v1/turn", { method: "POST", body: form });
    const data = await response.json();
    if (!response.ok) {
      wavResult.textContent = JSON.stringify(data, null, 2);
      return;
    }
    wavResult.textContent = JSON.stringify({
      request_id: data.request_id,
      audio_ms: data.audio_ms,
      observed_until_ms: data.observed_until_ms,
      summary: data.summary,
      events: data.events,
      first_blocks: data.blocks?.slice(0, 4),
    }, null, 2);
  } catch (err) {
    wavResult.textContent = `请求失败: ${err.message || err}`;
  } finally {
    uploadBtn.disabled = false;
  }
}

async function streamWavFile() {
  const file = wsFileInput.files?.[0];
  if (!file) {
    wsFileStatus.textContent = "请选择一个 WAV 文件。";
    return;
  }

  eventsBox.innerHTML = "";
  resetBars();
  setState("idle");
  reportedName.textContent = "-";
  modelState.textContent = "-";
  blockIndex.textContent = "-";
  frameStart.textContent = "-";
  frameEnd.textContent = "-";
  decisionMs.textContent = "-";
  summaryBox.textContent = "读取文件…";
  wsFileBtn.disabled = true;

  const data = await file.arrayBuffer();
  wsFileStatus.textContent = "连接 WebSocket…";
  const socket = new WebSocket(wsUrlFor("/v1/stream_file"));
  socket.binaryType = "arraybuffer";

  socket.onmessage = (event) => {
    let msg;
    try {
      msg = JSON.parse(event.data);
    } catch {
      return;
    }
    switch (msg.type) {
      case "ready": {
        wsFileStatus.textContent = "发送文件…";
        const chunk = 65536;
        for (let offset = 0; offset < data.byteLength; offset += chunk) {
          socket.send(data.slice(offset, offset + chunk));
        }
        socket.send(JSON.stringify({ type: "end" }));
        wsFileStatus.textContent = "处理中…";
        break;
      }
      case "processing":
        wsFileStatus.textContent = `处理中… ${msg.states} 帧 / ${msg.audio_ms} ms`;
        break;
      case "state":
        renderState(msg);
        break;
      case "turn":
        addTurn(msg);
        break;
      case "done":
        summaryBox.textContent = JSON.stringify(msg, null, 2);
        wsFileStatus.textContent = "完成";
        wsFileBtn.disabled = false;
        try { socket.close(); } catch {}
        break;
      case "error":
        wsFileStatus.textContent = `错误: ${msg.error || "unknown"}`;
        summaryBox.textContent = JSON.stringify(msg, null, 2);
        wsFileBtn.disabled = false;
        try { socket.close(); } catch {}
        break;
      default:
        break;
    }
  };
  socket.onerror = () => {
    wsFileStatus.textContent = "WebSocket 错误";
    wsFileBtn.disabled = false;
  };
  socket.onclose = (event) => {
    if (event.code !== 1000 && wsFileStatus.textContent !== "完成") {
      wsFileStatus.textContent = `连接关闭 (${event.code})`;
    }
    wsFileBtn.disabled = false;
  };
}

startBtn.addEventListener("click", start);
stopBtn.addEventListener("click", stop);
uploadBtn.addEventListener("click", uploadWav);
wsFileBtn.addEventListener("click", streamWavFile);
window.addEventListener("beforeunload", () => {
  if (ws && ws.readyState === WebSocket.OPEN) {
    try { ws.send(JSON.stringify({ type: "end" })); } catch {}
    try { ws.close(); } catch {}
  }
  closeMic();
});

resetBars();
