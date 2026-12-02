/* 策略工作台只调用服务端协议；保存后的配置由新会话加载，网页不复制策略算法。 */
const $ = (id) => document.getElementById(id);
let policy = null;
let catalog = null;
let polling = null;
const localFile = location.protocol === 'file:';
const wsEndpoint = localFile ? '请通过服务页面打开' : `${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/v1/decision`;
$('wsEndpoint').textContent = wsEndpoint;
$('wsEndpointInline').textContent = wsEndpoint;

function nodeAt(path) { return path.split('.').reduce((node, key) => node[key], policy); }
function setAt(path, value) {
  const parts = path.split('.');
  const name = parts.pop();
  parts.reduce((node, key) => node[key], policy)[name] = value;
  $('preview').textContent = JSON.stringify(policy, null, 2);
}
function status(id, message, error = false) {
  const target = $(id);
  target.textContent = message;
  target.className = `status ${error ? 'err' : 'ok'}`;
}
async function jsonRequest(url, options = {}) {
  const response = await fetch(url, options);
  const body = await response.json();
  if (!response.ok) throw new Error(body.detail || body.error || `HTTP ${response.status}`);
  return body;
}
function renderField(item) {
  const box = document.createElement('div');
  box.className = 'field';
  const label = document.createElement('label');
  label.textContent = item.name;
  box.appendChild(label);
  if (item.depends_on) {
    const tag = document.createElement('span');
    tag.className = 'tag';
    tag.textContent = `依赖 ${item.depends_on}`;
    label.appendChild(tag);
  }
  if (!item.service_available) {
    const tag = document.createElement('span'); tag.className = 'tag';
    tag.textContent = '当前服务未接入'; label.appendChild(tag);
  }
  const value = nodeAt(item.path);
  let input;
  if (typeof value === 'boolean') {
    input = document.createElement('input'); input.type = 'checkbox'; input.checked = value;
    label.insertBefore(input, label.firstChild);
    input.addEventListener('change', () => {
      setAt(item.path, input.checked);
      if (item.path === 'runtime.score.fsm.table.enabled' && input.checked && !nodeAt('runtime.score.fsm.table.allowed')) {
        setAt('runtime.score.fsm.table.allowed', structuredClone(catalog.fsm_tables.five_class));
        renderPolicy();
      }
    });
  } else if (item.values) {
    input = document.createElement('select');
    for (const choice of item.values) {
      const option = document.createElement('option'); option.value = choice;
      option.textContent = item.path === 'runtime.score.fsm.table.allowed'
        ? (choice === 'old' ? 'Streaming 参考表' : '本工程附和态扩展表') : choice;
      input.appendChild(option);
    }
    if (item.path === 'runtime.score.fsm.table.allowed') {
      input.value = JSON.stringify(value) === JSON.stringify(catalog.fsm_tables.old) ? 'old' : 'five_class';
      input.addEventListener('change', () => setAt(item.path, structuredClone(catalog.fsm_tables[input.value])));
    } else {
      input.value = String(value);
      input.addEventListener('change', () => setAt(item.path, input.value));
    }
  } else {
    input = document.createElement('input'); input.type = 'number'; input.value = value;
    input.step = Number.isInteger(value) ? '1' : 'any';
    input.addEventListener('change', () => setAt(item.path, Number(input.value)));
  }
  if (input.type !== 'checkbox') {
    input.className = 'value'; box.appendChild(input);
  }
  if (!item.service_available && item.path !== 'runtime.events.far_field_reset.require_no_speech') input.disabled = true;
  const description = document.createElement('div'); description.className = 'desc';
  description.textContent = item.description;
  box.appendChild(description);
  const origin = document.createElement('div'); origin.className = 'desc';
  origin.textContent = `来源：${item.origin}`; box.appendChild(origin);
  const technical = document.createElement('details'); technical.className = 'field-path';
  const summary = document.createElement('summary'); summary.textContent = '配置字段';
  const path = document.createElement('code'); path.textContent = item.path;
  technical.append(summary, path); box.appendChild(technical);
  return box;
}
function renderPolicy() {
  const parent = $('strategyForm'); parent.replaceChildren();
  const groups = new Map();
  for (const entry of catalog.strategies) {
    if (!groups.has(entry.group)) groups.set(entry.group, []);
    groups.get(entry.group).push(entry);
  }
  for (const [name, entries] of groups) {
    const section = document.createElement('details'); section.className = 'group';
    section.open = name === '分数与解码';
    const heading = document.createElement('summary'); heading.textContent = `${name} · ${entries.length} 个配置项`;
    const explanations = {
      '分数与解码':'模型给出五态分数后、选状态前：调整分数或限制候选。',
      '块级状态':'本块已选出状态后：根据上下文和置信度决定是否改判。',
      '端点与时序':'跨多个音频块：决定何时确认结束、等待续说或撤回候选。',
      '端点与重置':'清理过长或异常的当前轮次，避免历史持续影响后续判断。'
    };
    const intro = document.createElement('p'); intro.className = 'muted small'; intro.textContent = explanations[name] || '';
    const fields = document.createElement('div'); fields.className = 'fields';
    entries.forEach((entry) => fields.appendChild(renderField(entry)));
    section.append(heading, intro, fields); parent.appendChild(section);
  }
  const fixed = document.createElement('p'); fixed.className = 'muted small';
  fixed.textContent = catalog.fixed_fields.join(' '); parent.appendChild(fixed);
  $('preview').textContent = JSON.stringify(policy, null, 2);
}
async function reloadPolicy() {
  if (localFile) {
    const parent = $('strategyForm'); parent.replaceChildren();
    const message = document.createElement('p');
    message.textContent = '当前是本地 HTML 文件。策略控件需要从服务读取当前配置，因此这里不会显示或保存策略。';
    const link = document.createElement('a');
    link.href = 'http://127.0.0.1:18876/config';
    link.textContent = '打开策略工作台预览';
    link.style.fontWeight = '700';
    parent.append(message, link);
    $('preview').textContent = '本地文件未连接配置服务。请打开上方工作台链接。';
    $('applyBtn').disabled = true;
    $('startRun').disabled = true;
    $('runWav').disabled = true;
    status('status', '请通过工作台服务地址打开，不能直接打开 HTML 文件', true);
    return;
  }
  try {
    const [config, saved, available, runs] = await Promise.all([
      jsonRequest('/v1/config'), jsonRequest('/v1/policy'),
      jsonRequest('/v1/policy/catalog'), jsonRequest('/v1/runs')
    ]);
    policy = saved.policy; catalog = available;
    $('revision').textContent = `策略 rev ${saved.revision}`;
    $('storePath').textContent = saved.store || '未启用持久化';
    $('modelPath').textContent = config.model;
    $('dataRoot').textContent = runs.data_root;
    $('resultsRoot').textContent = runs.results_root;
    renderPolicy(); renderRuns(runs.runs);
    if (config.preview) {
      $('applyBtn').disabled = true;
      $('startRun').disabled = true;
      $('runWav').disabled = true;
      status('status', '仅界面预览：未连接模型服务');
    } else {
      status('status', '已加载当前生效策略');
    }
  } catch (error) { status('status', error.message, true); }
}
async function applyPolicy() {
  $('applyBtn').disabled = true;
  try {
    const saved = await jsonRequest('/v1/policy', {
      method:'PUT', headers:{'Content-Type':'application/json'}, body:JSON.stringify(policy)
    });
    policy = saved.policy;
    $('revision').textContent = `策略 rev ${saved.revision}`;
    status('status', `rev ${saved.revision} 已保存，新会话生效`);
    renderPolicy();
  } catch (error) { status('status', `保存失败：${error.message}`, true); }
  finally { $('applyBtn').disabled = false; }
}
function renderRuns(runs) {
  const table = $('runTable'); table.replaceChildren();
  if (!runs.length) { const row = table.insertRow(); row.insertCell().textContent = '当前没有结果'; return; }
  for (const run of runs) {
    const row = table.insertRow();
    const button = document.createElement('button'); button.textContent = run.run_id;
    button.addEventListener('click', () => showRun(run.run_id));
    row.insertCell().appendChild(button);
    row.insertCell().textContent = run.status;
    row.insertCell().textContent = `${run.completed_samples ?? run.selected_samples ?? '—'} / ${run.selected_samples ?? '—'}`;
    row.insertCell().textContent = run.n_errors ?? '—';
  }
}
async function refreshRuns() {
  try { const value = await jsonRequest('/v1/runs'); renderRuns(value.runs); }
  catch (error) { status('runStatus', error.message, true); }
}
async function showRun(runId) {
  try {
    const run = await jsonRequest(`/v1/runs/${encodeURIComponent(runId)}`);
    $('runDetails').textContent = JSON.stringify(run, null, 2);
    if (run.status === 'running') {
      clearTimeout(polling); polling = setTimeout(() => showRun(runId), 1000);
    } else { await refreshRuns(); }
  } catch (error) { status('runStatus', error.message, true); }
}
async function startRun() {
  $('startRun').disabled = true;
  try {
    const kind = $('inputKind').value;
    const run = await jsonRequest('/v1/runs', {
      method:'POST', headers:{'Content-Type':'application/json'},
      body:JSON.stringify({[kind]:$('inputPath').value.trim(), sample_id:$('sampleId').value.trim(), run_id:$('runId').value.trim()})
    });
    status('runStatus', `运行 ${run.run_id} 已启动；策略 rev ${run.policy_revision}`);
    await refreshRuns(); await showRun(run.run_id);
  } catch (error) { status('runStatus', error.message, true); }
  finally { $('startRun').disabled = false; }
}
const stateColors = {idle:'#75899d',nonidle:'#16846e',complete:'#1584b2',incomplete:'#d18a22',backchannel:'#8065c6'};
function renderTimeline(result) {
  const track = $('stateTrack'); track.replaceChildren();
  const total = Math.max(result.audio_ms || 0, ...result.states.map(item => item.frame_end_ms || 0), 1);
  for (const item of result.states) {
    const block = document.createElement('span');
    const name = item.reported || item.state;
    block.className = 'timeline-state';
    block.style.background = stateColors[name] || '#60778c';
    block.style.width = `${Math.max(0, (item.frame_end_ms - item.frame_start_ms) / total * 100)}%`;
    block.title = `${item.frame_start_ms}–${item.frame_end_ms} ms · ${name} · 原始 ${item.model_state || '—'}`;
    block.textContent = name;
    track.appendChild(block);
  }
  const events = $('eventTrack'); events.replaceChildren();
  for (const item of result.turns || []) {
    const tag = document.createElement('span');
    tag.textContent = `${item.confirmed_ms ?? item.at_ms ?? '—'} ms · ${item.state || item.kind || '端点'}`;
    events.appendChild(tag);
  }
  if (!events.childNodes.length) events.textContent = '此音频未确认端点';
}
async function drawWaveform(file) {
  const canvas = $('waveform');
  const context = canvas.getContext('2d');
  canvas.width = Math.max(400, Math.round(canvas.clientWidth * devicePixelRatio));
  canvas.height = 70 * devicePixelRatio;
  context.clearRect(0,0,canvas.width,canvas.height);
  const audioContext = new (window.AudioContext || window.webkitAudioContext)();
  try {
    const buffer = await audioContext.decodeAudioData(await file.arrayBuffer());
    const samples = buffer.getChannelData(0);
    const middle = canvas.height / 2;
    context.fillStyle = '#1687ad';
    for (let x=0; x<canvas.width; x++) {
      const from = Math.floor(x * samples.length / canvas.width);
      const to = Math.min(samples.length, Math.ceil((x+1) * samples.length / canvas.width));
      let peak=0;
      for (let i=from; i<to; i++) peak=Math.max(peak,Math.abs(samples[i]));
      const height=Math.max(1,peak*(middle-3));
      context.fillRect(x,middle-height,1,height*2);
    }
  } finally { await audioContext.close(); }
}
async function runWav() {
  const file = $('wavFile').files[0];
  if (!file) { $('singleResult').textContent = '先选择 WAV'; return; }
  const form = new FormData(); form.append('audio', file);
  $('runWav').disabled = true;
  try {
    const result = await jsonRequest('/v1/turn', {method:'POST', body:form});
    renderTimeline(result);
    try { await drawWaveform(file); } catch (error) { $('waveform').title = `波形解码失败：${error.message}`; }
    $('singleSummary').textContent = `${file.name} · ${result.audio_ms} ms · ${result.states.length} 个五态块 · ${result.turns.length} 个端点 · 统计运行 ${result.statistics_run_id || '—'} · 模型 ${result.model} · 策略 ${result.config.policy_fingerprint}`;
    $('singleResult').textContent = JSON.stringify(result, null, 2);
    await refreshRuns();
  } catch (error) { $('singleSummary').textContent = `分析失败：${error.message}`; $('singleResult').textContent = error.message; }
  finally { $('runWav').disabled = false; }
}
$('protocolExample').textContent = JSON.stringify({
  input:{type:'audio',session_id:'opaque-001',audio:'<base64 float32 mono 16k>',chunk_start_ms:0,chunk_end_ms:160,client_wall_ms:123456.7},
  output:{type:'turn_state',session_id:'opaque-001',frame_start_ms:0,frame_end_ms:160,decision_ms:200,raw_state:'complete',decoded_state:'complete',output_state:'nonidle',state:'nonidle',corrections:[],policy_revision:1,policy_fingerprint:'<sha256>'},
  later:{type:'decision_event',session_id:'opaque-001',event:{state:'complete',confirmed_ms:440}}
}, null, 2);
$('reloadBtn').addEventListener('click', reloadPolicy);
$('applyBtn').addEventListener('click', applyPolicy);
$('refreshRuns').addEventListener('click', refreshRuns);
$('startRun').addEventListener('click', startRun);
$('runWav').addEventListener('click', runWav);
reloadPolicy();
