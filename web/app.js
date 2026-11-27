// The dashboard requires the local API server. Opening index.html directly
// would make /api requests resolve to file:///api and show stale/failed state.
if (location.protocol === 'file:') location.replace('http://127.0.0.1:8765/');

const ui = {
  connection: document.querySelector('.connection'), connectionText: document.getElementById('connectionText'),
  sessionId: document.getElementById('sessionId'), audioTime: document.getElementById('audioTime'),
  acoustic: document.getElementById('acousticState'), semantic: document.getElementById('semanticState'),
  turn: document.getElementById('turnPhase'), llm: document.getElementById('llmState'),
  tts: document.getElementById('ttsState'), playback: document.getElementById('playbackState'),
  generated: document.getElementById('generatedText'), llmComponent: document.getElementById('llmComponent'),
  ttsComponent: document.getElementById('ttsComponent'), events: document.getElementById('events'),
  filter: document.getElementById('eventFilter'), config: document.getElementById('configView'),
  startMic: document.getElementById('startMic'), stopMic: document.getElementById('stopMic'),
  wavFile: document.getElementById('wavFile'), uploadWav: document.getElementById('uploadWav'), wavStatus: document.getElementById('wavStatus'), timelineTailMs: document.getElementById('timelineTailMs'), inputTailSilenceMs: document.getElementById('inputTailSilenceMs'),
  exampleAudio: document.getElementById('exampleAudio'), loadExample: document.getElementById('loadExample'),
  traceInputSummary: document.getElementById('traceInputSummary'), traceSemanticSummary: document.getElementById('traceSemanticSummary'), traceDecisionSummary: document.getElementById('traceDecisionSummary'), traceAgentSummary: document.getElementById('traceAgentSummary'),
  applyPolicy: document.getElementById('applyPolicy'), lastPolicy: document.getElementById('lastPolicy'),
  applyInference: document.getElementById('applyInference'), inferenceResult: document.getElementById('inferenceResult'),
  wave: document.getElementById('wave'),
  sourcePlayer: document.getElementById('sourcePlayer'), playSource: document.getElementById('playSource'), traceCursor: document.getElementById('traceCursor'),
  tracePlayerHint: document.getElementById('tracePlayerHint'),
  traceInputState: document.getElementById('traceInputState'), initialAgentState: document.getElementById('initialAgentState'), profileSelect: document.getElementById('profileSelect'), newSessionWithAgent: document.getElementById('newSessionWithAgent'),
  traceCursorText: document.getElementById('traceCursorText'), traceStart: document.getElementById('traceStart'), traceDuration: document.getElementById('traceDuration'),
  traceSelectedTime: document.getElementById('traceSelectedTime'), traceSelectedEvents: document.getElementById('traceSelectedEvents'),
  traceAudio: document.getElementById('traceAudio'), traceWaveform: document.getElementById('traceWaveform'), traceGroundTruth: document.getElementById('traceGroundTruth'), traceState: document.getElementById('traceState'),
  traceDecision: document.getElementById('traceDecision'), traceAgent: document.getElementById('traceAgent'),
  traceReply: document.getElementById('traceReply'), traceHistory: document.getElementById('traceHistory'), strategyCatalog: document.getElementById('strategyCatalog')
};

let sessionId = '', lastSequence = 0, pollTimer = null;
let sessionRecovery = false;
let inputEnded = false;
let policyDirty = false;
let inferenceDirty = false;
const seenSequences = new Set();
const traceEvents = [];
let traceDurationMs = 1000, traceAudioEndMs = 0, traceFollow = true, sourceObjectUrl = null;
const waveformBins=[]; const waveformBinSamples=160; let waveformSampleCount=0, waveformBucketMin=1, waveformBucketMax=-1;
let selectedSample = null, sampleCatalog = [];
let micStream = null, micContext = null, micProcessor = null, micSource = null, uploadChain = Promise.resolve();
let playContext = null, playAt = 0, playbackStarted = false, playbackTimer = null, playbackProgressTimer = null, progressRequestActive = false;
const playbackChunks=[];
const activeSources = new Set();
const waveContext = ui.wave.getContext('2d');

async function api(path, options = {}) {
  const response = await fetch(path, options); const data = await response.json();
  if (!response.ok) throw new Error(data.error || `HTTP ${response.status}`); return data;
}
function postJson(path, body) { return api(path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}); }

function applySnapshot(snapshot) {
  if (!snapshot) return;
  inputEnded=!!snapshot.audio_input_ended;
  ui.audioTime.textContent = `${(snapshot.audio_time_ms/1000).toFixed(2)} s`;
  ui.traceInputState.textContent = snapshot.audio_input_ended ? '输入已结束' : (snapshot.audio_time_ms > 0 ? '音频输入中' : '尚未输入音频');
  const tailEvent=traceEvents.find(e=>e.event_type==='audio.tail_silence_added');
  const sourceEndMs=Number(tailEvent?.payload?.source_end_ms ?? (waveformSampleCount ? waveformSampleCount/16 : snapshot.audio_time_ms));
  ui.traceInputSummary.textContent = snapshot.audio_input_ended ? `原音频结束 · ${(sourceEndMs/1000).toFixed(2)} s${tailEvent?`；模型输入至 ${(snapshot.audio_time_ms/1000).toFixed(2)} s`:''}` : (snapshot.audio_time_ms > 0 ? `录入中 · ${(snapshot.audio_time_ms/1000).toFixed(2)} s` : '未开始');
  ui.traceSemanticSummary.textContent = snapshot.components?.semantic_turn==='scripted_five_state_mock' ? '模型未接入' : `${snapshot.semantic_state} · ${snapshot.components?.semantic_turn||'模型'}`;
  ui.traceAgentSummary.textContent = String(snapshot.agent_state||'listening').toUpperCase();
  ui.acoustic.textContent = snapshot.acoustic_vad_state; ui.semantic.textContent = snapshot.components?.semantic_turn==='scripted_five_state_mock' ? '未接入' : snapshot.semantic_state;
  ui.turn.textContent = snapshot.turn_phase; ui.llm.textContent = snapshot.llm_state;
  ui.tts.textContent = snapshot.tts_state; ui.playback.textContent = snapshot.playback_state;
  ui.generated.textContent = snapshot.last_assistant_text || '等待生成…';
  ui.traceReply.textContent = snapshot.last_assistant_text || '尚未生成回复';
  ui.traceHistory.textContent = snapshot.assistant_history?.length ? snapshot.assistant_history.join('  /  ') : '暂无';
  if(snapshot.last_policy_trigger?.commands?.length)ui.traceDecisionSummary.textContent=snapshot.last_policy_trigger.commands.map(x=>actionLabel(x.type)).filter(Boolean).join(' · ')||'无系统动作';
  traceAudioEndMs = Math.max(traceAudioEndMs, Number(snapshot.audio_time_ms)||0);
  traceDurationMs = Math.max(traceDurationMs, Number(snapshot.audio_time_ms)||0, 1000);
  renderTrace();
  applyPolicySnapshot(snapshot);
  applyInferenceSnapshot(snapshot);
  ui.llmComponent.textContent = snapshot.components.llm; ui.ttsComponent.textContent = snapshot.components.tts;
  highlight(snapshot);
}
function highlight(s) {
  document.querySelectorAll('.pipeline article').forEach(x=>x.classList.remove('active'));
  let stage='audio';
  if (s.playback_state!=='idle'||s.tts_state==='streaming') stage='tts';
  else if (!['idle','completed','cancelled','failed'].includes(s.llm_state)) stage='llm';
  else if (s.turn_phase!=='listening') stage='turn';
  else if (s.semantic_state!=='idle') stage='semantic';
  else if (s.acoustic_vad_state!=='silence') stage='acoustic';
  document.querySelector(`[data-stage="${stage}"]`)?.classList.add('active');
}

function addEvents(events=[]) {
  for (const event of events) {
    if(seenSequences.has(event.sequence)) continue;
    seenSequences.add(event.sequence);
    lastSequence=Math.max(lastSequence,event.sequence); handleEvent(event);
    traceEvents.push(event); if(traceEvents.length>2500)traceEvents.shift();
    const row=document.createElement('div'); row.className='event'; row.dataset.source=event.source;
    row.innerHTML='<span class="seq"></span><span class="source"></span><span class="type"></span><span class="payload"></span>';
    row.querySelector('.seq').textContent=`#${event.sequence}`; row.querySelector('.source').textContent=event.source;
    row.querySelector('.type').textContent=event.event_type;
    const visiblePayload={...event.payload};
    if(visiblePayload.pcm_base64){visiblePayload.pcm_base64=`[PCM ${visiblePayload.pcm_base64.length} base64 chars]`;}
    row.querySelector('.payload').textContent=JSON.stringify(visiblePayload);
    const filter=ui.filter.value; if(filter&&filter!==event.source) row.hidden=true;
    ui.events.prepend(row); if(ui.events.children.length>220) ui.events.lastElementChild.remove();
  }
  renderTrace();
}
function traceLabel(event){
  const p=event.payload||{};
  if(event.event_type==='semantic_turn.predicted')return `${p.state||'state'} · ${p.model||'model'}`;
  if(event.event_type==='model_service.action')return `SoulX 服务 ${p.state||'idle'}（原生五态 ${p.native_state||'—'}）`;
  if(event.event_type==='command.completed')return actionLabel(p.command)||'系统命令';
  if(event.event_type==='agent.state_changed')return String(p.state||'listening').toUpperCase();
  if(event.event_type==='agent.reply_updated'||event.event_type==='agent.mock_reply')return 'Agent 回复';
  if(event.event_type==='audio.tail_silence_added')return `原音频结束；模型另收 ${p.tail_silence_ms} ms 静音`;
  if(event.event_type==='audio.input_ended')return '模型输入结束';
  return event.event_type;
}
function traceLane(event){
  if(event.event_type==='audio.frame'||event.event_type==='audio.wav_decoded'||event.event_type==='audio.input_ended'||event.event_type==='audio.tail_silence_added')return 'audio';
  if(event.event_type==='semantic_turn.predicted')return 'state';
  if(event.event_type==='model_service.action'&&(event.payload?.state==='speak'||event.payload?.state==='nonidle'||(event.payload?.state==='idle'&&event.payload?.native_state==='nonidle')))return 'decision';
  if(event.event_type==='command.completed'&&['start_llm','cancel_llm','cancel_tts','stop_playback'].includes(event.payload?.command))return 'decision';
  if(event.event_type==='agent.state_changed')return 'agent';
  return null;
}
function tracePosition(event, eventAxis){if(eventAxis)return Math.max(1,Number(event.sequence||1))*160;if(event.event_type==='semantic_turn.predicted')return Math.max(0,Number(event.payload?.audio_end_ms)||0);if(event.event_type==='audio.tail_silence_added')return Math.max(0,Number(event.payload?.source_end_ms)||0);return Math.max(0,Number(event.audio_time_ms)||0);}
function renderTrace(){
  if(!ui.traceCursor)return;
  const eventAxis=traceAudioEndMs===0&&waveformSampleCount===0;
  // Input length is fixed by the waveform/end marker. Later model or agent
  // events can extend the display, but must not change the reported WAV length.
  const inputEnded=traceEvents.find(e=>e.event_type==='audio.input_ended');
  const audioEnd=Math.max(waveformSampleCount/16,Number(inputEnded?.audio_time_ms)||0,traceAudioEndMs,0);
  const tailMs=Math.max(0,Math.min(5000,Number(ui.timelineTailMs?.value)||0));
  const duration=eventAxis?Math.max((lastSequence||1)*160,160):Math.max(audioEnd+tailMs,1000);
  // Every lane shares the same 160 ms audio-time grid as the state intervals.
  // The last grid cell may be shorter than 160 ms when the WAV ends mid-block.
  if(!eventAxis)traceDurationMs=duration;
  // Playback/seek belongs to the source WAV, not to padded inference input or
  // the extra display space to its right.
  const sourceEnd=waveformSampleCount ? waveformSampleCount/16 : audioEnd;
  ui.traceCursor.max=String(Math.ceil(eventAxis?duration:sourceEnd));
  ui.traceCursor.style.width=eventAxis?'calc(100% - 18px)':`calc((100% - 18px) * ${Math.min(1,sourceEnd/duration)})`;
  if(traceFollow)ui.traceCursor.value=String(Math.ceil(eventAxis?duration:sourceEnd));
  const selected=Number(ui.traceCursor.value)||0;
  ui.traceStart.textContent=eventAxis?'事件 #1':'0 s';
  ui.traceDuration.textContent=eventAxis?`事件 #${lastSequence||1}`:`${(duration/1000).toFixed(2)} s`;
  ui.traceCursorText.textContent=eventAxis?`事件 #${Math.max(1,Math.ceil(selected/160))} / #${lastSequence||1}`:`原音频 ${(Math.min(selected,sourceEnd)/1000).toFixed(2)} / ${(sourceEnd/1000).toFixed(2)} s · 模型输入 ${(audioEnd/1000).toFixed(2)} s · 轨道 ${(duration/1000).toFixed(2)} s`;
  ui.traceSelectedTime.textContent=eventAxis?`事件 #${Math.max(1,Math.ceil(selected/160))}`:`音频 ${(selected/1000).toFixed(2)} s`;
  const tracks={audio:ui.traceAudio,state:ui.traceState,decision:ui.traceDecision,agent:ui.traceAgent};
  // The waveform canvas lives inside the audio lane. Keep the canvas itself,
  // but discard previously rendered event marks before rebuilding the trace.
  // Without this, every render duplicated the input-end marker and looked
  // like a persistent dot/incorrect endpoint.
  ui.traceAudio.replaceChildren(ui.traceWaveform);
  [tracks.state,tracks.decision,tracks.agent].forEach(x=>x.replaceChildren());
  drawTimelineWaveform(duration,selected);
  ui.traceGroundTruth.replaceChildren();
  if(selectedSample){const label=document.createElement('span');label.className='ground-truth-label';label.textContent=`数据集标签：${selectedSample.name.split('_')[0]}（整段）`;ui.traceGroundTruth.append(label);}
  const lastComponentState={};
  const visible=traceEvents.filter(e=>{
    if(!traceLane(e)||e.event_type==='audio.frame'||e.event_type==='tts.audio_chunk')return false;
    if(['llm.state_changed','tts.state_changed','playback.state_changed'].includes(e.event_type)){
      const previous=lastComponentState[e.event_type];lastComponentState[e.event_type]=e.payload?.state;
      return previous!==e.payload?.state;
    }
    return true;
  });
  // SoulX reports service nonidle on every active chunk. Keep every event in
  // the raw log, but show only transitions on the overview timeline so a
  // repeated observation cannot be mistaken for repeated system commands.
  let previousServiceState=null;
  const overview=visible.filter(e=>{
    if(e.event_type!=='model_service.action')return true;
    const current=e.payload?.state||'idle';
    const changed=current!==previousServiceState;
    previousServiceState=current;
    return changed;
  });
  const rendered=overview.slice(-450);
  // Three cancellation commands from one policy decision share audio time and
  // reason. Render one grouped badge, while keeping all individual events in
  // the inspector and raw event log.
  const groupedStops=new Map();
  for(const event of rendered){
    if(event.event_type!=='command.completed'||!['cancel_llm','cancel_tts','stop_playback'].includes(event.payload?.command))continue;
    const key=`${tracePosition(event,eventAxis)}:${event.payload?.reason||''}`;
    if(!groupedStops.has(key))groupedStops.set(key,[]);
    groupedStops.get(key).push(event);
  }
  const drawnStopGroups=new Set();
  for(const event of rendered){
    const lane=traceLane(event),t=tracePosition(event,eventAxis),mark=document.createElement('button');
    let stopGroup=null;
    if(event.event_type==='command.completed'&&['cancel_llm','cancel_tts','stop_playback'].includes(event.payload?.command)){
      const key=`${t}:${event.payload?.reason||''}`;
      if(drawnStopGroups.has(key))continue;
      drawnStopGroups.add(key);stopGroup=groupedStops.get(key)||[event];
    }
    mark.type='button';mark.className=`trace-mark trace-${lane}`;mark.style.left=`${Math.min(99.5,t/duration*100)}%`;
    if(event.event_type==='semantic_turn.predicted'){
      const state=String(event.payload?.state||'idle');
      mark.classList.add(`state-${state}`);
      mark.textContent=state;
      const start=Math.max(0,Number(event.payload?.audio_start_ms??t));
      const end=Math.max(start,Number(event.payload?.audio_end_ms??t));
      mark.style.left=`${Math.min(99.5,start/duration*100)}%`;
      mark.style.width=`${Math.max(.4,(end-start)/duration*100)}%`;
    }
    if(event.event_type==='command.completed'){
      mark.textContent=stopGroup?stopGroup.map(item=>actionLabel(item.payload.command)).join(' · '):actionLabel(event.payload?.command);
      mark.style.width='auto';
      mark.classList.add('trace-command');
    }
    if(event.event_type==='model_service.action'){
      const service=event.payload?.state, raw=event.payload?.native_state;
      mark.textContent=service==='speak'?'SPEAK':service==='nonidle'?'服务 NONIDLE':'服务 IDLE';
      mark.style.width='auto';
      mark.classList.add('trace-command','trace-model-speak');
      if(service==='idle'&&raw==='nonidle')mark.classList.add('trace-model-suppressed');
    }
    if(event.event_type==='agent.state_changed'){
      const currentIndex=rendered.indexOf(event);
      const next=rendered.slice(currentIndex+1).find(item=>item.event_type==='agent.state_changed');
      const end=next?tracePosition(next,eventAxis):duration;
      const briefSpeech=event.payload?.state==='speaking'&&next&&end===t;
      const wallDuration=briefSpeech?Math.max(0,Number(next.wall_time_ms)-Number(event.wall_time_ms)):0;
      mark.textContent=briefSpeech?`SPEAKING ${wallDuration} ms（墙钟）`:String(event.payload?.state||'listening').toUpperCase();
      mark.classList.add(`agent-${event.payload?.state||'listening'}`,'trace-agent-span');
      mark.style.left=`${Math.min(99.5,t/duration*100)}%`;
      if(briefSpeech){mark.classList.add('trace-agent-brief');mark.style.width='auto';}
      else mark.style.width=`${Math.max(.7,Math.max(0,end-t)/duration*100)}%`;
    }
    if(event.event_type==='audio.input_ended'||event.event_type==='audio.tail_silence_added')mark.classList.add('trace-end-mark');
    mark.title=`${eventAxis?'#'+event.sequence:(t/1000).toFixed(2)+'s'} · ${stopGroup?stopGroup.map(item=>traceLabel(item)).join(' / '):traceLabel(event)}${event.event_type==='semantic_turn.predicted'?` · 对应音频 ${Number(event.payload?.audio_start_ms||0).toFixed(0)}–${Number(event.payload?.audio_end_ms||0).toFixed(0)} ms；处理时刻 ${Number(event.payload?.observed_at_ms||t).toFixed(0)} ms`:''}`;
    mark.setAttribute('aria-label',mark.title);mark.dataset.time=String(t);
    mark.addEventListener('click',()=>{traceFollow=false;ui.traceCursor.value=String(t);renderTrace();});
    tracks[lane].append(mark);
  }
  if(!eventAxis&&audioEnd>0){
    const predicted=traceEvents.filter(e=>e.event_type==='semantic_turn.predicted');
    const lastStateEnd=Math.max(0,...predicted.map(e=>Number(e.payload?.audio_end_ms)||0));
    if(lastStateEnd<audioEnd-1){
      const tail=document.createElement('span');tail.className='trace-unpredicted-tail';
      tail.style.left=`${lastStateEnd/duration*100}%`;
      tail.style.width=`${(audioEnd-lastStateEnd)/duration*100}%`;
      tail.title=`最后 ${(audioEnd-lastStateEnd).toFixed(0)} ms 模型输入没有状态覆盖（可能含显式补静音）；未伪造 chunk`;
      ui.traceState.append(tail);
    }
  }
  const nearby=traceEvents.filter(e=>Math.abs(tracePosition(e,eventAxis)-selected)<=80&&traceLane(e)&&e.event_type!=='tts.audio_chunk'&&e.event_type!=='audio.frame').slice(-12);
  ui.traceSelectedEvents.replaceChildren();
  if(!nearby.length)ui.traceSelectedEvents.textContent='此时刻附近无状态变化或系统动作；输入音频仍按 32 ms 帧送入模型。';
  for(const e of nearby){const row=document.createElement('div');row.className='trace-selected-row';row.textContent=`${eventAxis?'#'+e.sequence:(tracePosition(e,false)/1000).toFixed(2)+'s'}  ${traceLabel(e)}`;ui.traceSelectedEvents.append(row);}
}
function handleEvent(event) {
  const p=event.payload;
  if(event.event_type==='acoustic_vad.changed') ui.acoustic.textContent=p.state;
  if(event.event_type==='semantic_turn.predicted') ui.semantic.textContent=p.state;
  if(event.event_type==='turn.phase_changed') ui.turn.textContent=p.state;
  if(event.event_type==='llm.state_changed') ui.llm.textContent=p.state;
  if(event.event_type==='llm.text_delta') {ui.generated.textContent=p.text;ui.traceReply.textContent=p.text||'尚未生成回复';}
  if(event.event_type==='agent.reply_updated'||event.event_type==='agent.mock_reply')ui.traceReply.textContent=p.text||ui.traceReply.textContent;
  if(event.event_type==='agent.state_changed')ui.traceAgentSummary.textContent=String(p.state||'listening').toUpperCase();
  if(event.event_type==='model_service.action'&&p.state==='speak')ui.traceDecisionSummary.textContent='SPEAK';
  if(event.event_type==='command.completed'&&p.accepted!==false&&['start_llm','cancel_llm','cancel_tts','stop_playback'].includes(p.command))ui.traceDecisionSummary.textContent=actionLabel(p.command);
  if(event.event_type==='tts.state_changed') ui.tts.textContent=p.state;
  if(event.event_type==='playback.state_changed') { ui.playback.textContent=p.state; if(p.state==='stopped') stopPlayback(); }
  if(event.event_type==='tts.audio_chunk') enqueuePcm(p);
  if(event.event_type==='response.audio_completed') schedulePlaybackFinished();
}

function actionLabel(command){return ({start_llm:'START_LLM',cancel_llm:'STOP_LLM',cancel_tts:'STOP_TTS',stop_playback:'STOP_PLAYBACK'})[command]||'';}

function applyPolicySnapshot(snapshot){
  const values=snapshot.effective_policy||{};
  document.querySelectorAll('[data-policy]').forEach(input=>{const key=input.dataset.policy;if(!(key in values))return;const source=snapshot.policy_sources?.[key]||'profile';if(!policyDirty){if(input.type==='checkbox')input.checked=!!values[key];else input.value=values[key];}input.title=`来源：${source}`;input.closest('label')?.setAttribute('data-source',source==='session_override'?'未保存的会话覆盖':source==='config_saved'?'已保存配置':'配置默认');});
  const p=snapshot.last_policy_trigger||{};ui.lastPolicy.textContent=snapshot.policy_config_path?`配置文件：${snapshot.policy_config_path}${p.policy?` · 最近原因：${p.reason}`:''}`:(p.policy?`${p.policy} · ${p.reason}`:'尚未触发');
}
function applyInferenceSnapshot(snapshot){
  const values=snapshot.semantic_inference||{};
  if(!inferenceDirty)document.querySelectorAll('[data-inference]').forEach(input=>{const key=input.dataset.inference;input.checked=Boolean(values[key]);});
  if(ui.inferenceResult)ui.inferenceResult.textContent=snapshot.semantic_inference_config_path||'当前模型没有可编辑的原生推理开关';
  const soulx=snapshot.components?.semantic_turn==='soulx_local';
  for(const input of document.querySelectorAll('[data-policy]')){
    if(['incomplete_timeout_enabled','incomplete_timeout_ms'].includes(input.dataset.policy))input.disabled=soulx;
  }
}

let creatingSession=null;
async function createSession(){
  // A cold CPU model load may take a minute. Reuse the same in-flight request
  // when the user clicks a load button during initialization.
  if(creatingSession)return creatingSession;
  creatingSession=_createSession();
  try{return await creatingSession;}finally{creatingSession=null;}
}
async function _createSession() {
  ui.connectionText.textContent='正在加载状态模型并创建会话…';
  if(pollTimer)clearInterval(pollTimer);
  if(sessionId){try{await api(`/api/sessions/${sessionId}/reset`,{method:'POST'});}catch(error){ui.connectionText.textContent=error.message;}}
  ui.sourcePlayer.pause();if(sourceObjectUrl){URL.revokeObjectURL(sourceObjectUrl);sourceObjectUrl=null;}ui.sourcePlayer.removeAttribute('src');ui.sourcePlayer.load();ui.playSource.disabled=true;ui.playSource.textContent='▶ 播放';ui.tracePlayerHint.hidden=false;
  ui.events.replaceChildren();
  const selectedProfile=ui.profileSelect.value||'';
  const result=await postJson('/api/sessions',{profile:selectedProfile,initial_agent_state:ui.initialAgentState.value}); sessionId=result.snapshot.session_id; lastSequence=0; seenSequences.clear();
  traceEvents.length=0;traceDurationMs=1000;traceAudioEndMs=0;traceFollow=true;resetWaveform();playbackChunks.length=0;clearInterval(playbackProgressTimer);playbackProgressTimer=null;
  ui.sessionId.textContent=sessionId.slice(0,12); ui.connection.classList.add('ready'); ui.connectionText.textContent='系统已连接';
  applySnapshot(result.snapshot); applyInferenceSnapshot(result.snapshot); addEvents(result.events); pollTimer=setInterval(pollEvents,250);
  ui.loadExample.disabled=false;ui.uploadWav.disabled=false;
  const activeConfig=await api(`/api/config?profile=${encodeURIComponent(selectedProfile)}`);renderConfig(activeConfig);renderStrategyCatalog(strategyCatalogItems,activeConfig);
}
async function pollEvents() {
  if(!sessionId)return;
  try { const result=await api(`/api/sessions/${sessionId}/events?after=${lastSequence}`); addEvents(result.events); applySnapshot(result.snapshot); }
  catch(error){
    if(error.message==='session_not_found'&&!sessionRecovery){
      sessionRecovery=true;
      try{await createSession();}catch(recoveryError){ui.connectionText.textContent=recoveryError.message;}
      finally{sessionRecovery=false;}
      return;
    }
    ui.connectionText.textContent=error.message;
  }
}

function drawWave(input) {
  const w=ui.wave.width,h=ui.wave.height; waveContext.fillStyle='#f6faff'; waveContext.fillRect(0,0,w,h);
  waveContext.strokeStyle='#087fa4'; waveContext.lineWidth=2; waveContext.beginPath(); const step=Math.max(1,Math.floor(input.length/w));
  for(let x=0;x<w;x++){const value=input[Math.min(x*step,input.length-1)]||0,y=h/2-value*h*.42;x?waveContext.lineTo(x,y):waveContext.moveTo(x,y);} waveContext.stroke();
}
function resetWaveform(){waveformBins.length=0;waveformSampleCount=0;waveformBucketMin=1;waveformBucketMax=-1;}
function appendWaveformSamples(samples){
  for(const value of samples){
    const sample=Math.max(-1,Math.min(1,Number(value)||0));
    waveformBucketMin=Math.min(waveformBucketMin,sample);waveformBucketMax=Math.max(waveformBucketMax,sample);
    waveformSampleCount++;
    if(waveformSampleCount%waveformBinSamples===0){waveformBins.push([waveformBucketMin,waveformBucketMax]);waveformBucketMin=1;waveformBucketMax=-1;}
  }
}
function drawTimelineWaveform(duration,selected){
  const canvas=ui.traceWaveform, cssWidth=Math.max(1,canvas.clientWidth),cssHeight=Math.max(1,canvas.clientHeight),ratio=window.devicePixelRatio||1;
  const width=Math.round(cssWidth*ratio),height=Math.round(cssHeight*ratio);
  if(canvas.width!==width||canvas.height!==height){canvas.width=width;canvas.height=height;}
  const ctx=canvas.getContext('2d');ctx.clearRect(0,0,width,height);
  const mid=height/2;ctx.strokeStyle='#b8d7e5';ctx.lineWidth=ratio;ctx.beginPath();ctx.moveTo(0,mid);ctx.lineTo(width,mid);ctx.stroke();
  if(waveformSampleCount){
    const totalBins=Math.ceil(waveformSampleCount/waveformBinSamples);let maxAmplitude=0.06;
    for(const bin of waveformBins)maxAmplitude=Math.max(maxAmplitude,Math.abs(bin[0]),Math.abs(bin[1]));
    if(waveformBucketMin!==1)maxAmplitude=Math.max(maxAmplitude,Math.abs(waveformBucketMin),Math.abs(waveformBucketMax));
    const visibleWidth=Math.max(1,width*(waveformSampleCount/16)/duration),binsPerPixel=totalBins/visibleWidth;
    ctx.fillStyle='#168fb1';
    for(let x=0;x<Math.min(width,Math.ceil(visibleWidth));x++){
      const first=Math.floor(x*binsPerPixel),last=Math.min(totalBins,Math.max(first+1,Math.ceil((x+1)*binsPerPixel)));
      let magnitude=0;
      for(let i=first;i<last;i++){const bin=waveformBins[i]||(i===waveformBins.length?[waveformBucketMin,waveformBucketMax]:null);if(bin)magnitude=Math.max(magnitude,Math.abs(bin[0]),Math.abs(bin[1]));}
      const half=Math.max(ratio,magnitude/maxAmplitude*(height*.43));ctx.fillRect(x,mid-half,Math.max(1,ratio),half*2);
    }
  }
  ctx.fillStyle='#e49a32';ctx.fillRect(Math.min(width-1,selected/duration*width),0,Math.max(1,ratio),height);
}
function resample(input,sourceRate,targetRate=16000){if(sourceRate===targetRate)return input;const n=Math.max(1,Math.round(input.length*targetRate/sourceRate)),out=new Float32Array(n),scale=sourceRate/targetRate;for(let i=0;i<n;i++){const pos=i*scale,l=Math.floor(pos),r=Math.min(l+1,input.length-1),mix=pos-l;out[i]=input[l]*(1-mix)+input[r]*mix;}return out;}
function toPcm16(input){const out=new Int16Array(input.length);for(let i=0;i<input.length;i++)out[i]=Math.max(-1,Math.min(1,input[i]))*32767;return out;}
async function startMic(){
  if(inputEnded)await createSession();
  selectedSample=null;
  micStream=await navigator.mediaDevices.getUserMedia({audio:{channelCount:1,echoCancellation:true}}); micContext=new AudioContext({latencyHint:'interactive'});
  micSource=micContext.createMediaStreamSource(micStream); micProcessor=micContext.createScriptProcessor(512,1,1); micSource.connect(micProcessor); micProcessor.connect(micContext.destination);
  micProcessor.onaudioprocess=e=>{const input=e.inputBuffer.getChannelData(0).slice();drawWave(input);const resampled=resample(input,micContext.sampleRate);appendWaveformSamples(resampled);const pcm=toPcm16(resampled);uploadChain=uploadChain.then(async()=>{const r=await api(`/api/sessions/${sessionId}/audio`,{method:'POST',headers:{'Content-Type':'application/octet-stream'},body:pcm.buffer});addEvents(r.events);applySnapshot(r.snapshot);}).catch(e=>ui.connectionText.textContent=e.message);};
  ui.startMic.disabled=true;ui.stopMic.disabled=false;
}
function configuredTailSilence(){const value=Number(ui.inputTailSilenceMs.value);if(!Number.isInteger(value)||value<0||value>5000)throw new Error('模型输入尾部静音必须是 0–5000 ms 的整数');return value;}
async function stopMic(){if(!micStream)return;micProcessor?.disconnect();micSource?.disconnect();micStream?.getTracks().forEach(t=>t.stop());micContext?.close();micStream=micContext=micProcessor=micSource=null;ui.startMic.disabled=true;ui.stopMic.disabled=true;await uploadChain;const r=await postJson(`/api/sessions/${sessionId}/audio/end`,{tail_silence_ms:configuredTailSilence()});addEvents(r.events);applySnapshot(r.snapshot);ui.startMic.disabled=false;}

async function uploadWav(){
  const file=ui.wavFile.files[0]; if(!file){ui.wavStatus.textContent='请先选择 WAV 文件';return;}
  if(micStream)await stopMic();
  ui.uploadWav.disabled=true;ui.wavStatus.textContent=`正在创建会话并加载 ${file.name}…`;
  stopPlayback();await createSession();
  selectedSample=null;
  await loadWavFile(file);
}
async function loadWavFile(file){
  ui.uploadWav.disabled=true;ui.wavStatus.textContent=`正在处理 ${file.name}…`;
  try{
    if(sourceObjectUrl)URL.revokeObjectURL(sourceObjectUrl);sourceObjectUrl=URL.createObjectURL(file);ui.sourcePlayer.src=sourceObjectUrl;ui.playSource.disabled=false;ui.tracePlayerHint.hidden=true;
    // Browser decoding provides a progressive 160 ms preview. Some valid PCM WAV variants
    // cannot be decoded by Web Audio; the server WAV decoder remains the fallback.
    let decoded, decodeContext;
    try{
      decodeContext=new AudioContext();decoded=await decodeContext.decodeAudioData(await file.arrayBuffer());
    }catch(decodeError){
      const result=await api(`/api/sessions/${sessionId}/audio/wav`,{method:'POST',headers:{'Content-Type':'audio/wav','X-Audio-Filename':encodeURIComponent(file.name),'X-Tail-Silence-Ms':String(configuredTailSilence())},body:await file.arrayBuffer()});
      addEvents(result.events);applySnapshot(result.snapshot);
      ui.wavStatus.textContent=`已输入 ${file.name} · 服务端 WAV 解码 · ${traceEvents.filter(e=>e.event_type==='semantic_turn.predicted').length} 个模型状态`;
      return;
    }finally{if(decodeContext)await decodeContext.close();}
    const mono=decoded.getChannelData(0);drawWave(mono);
    const resampled=resample(mono,decoded.sampleRate);appendWaveformSamples(resampled);const pcm=toPcm16(resampled);const chunkSamples=2560;renderTrace();
    for(let offset=0;offset<pcm.length;offset+=chunkSamples){
      const chunk=pcm.subarray(offset,Math.min(offset+chunkSamples,pcm.length));
      const r=await api(`/api/sessions/${sessionId}/audio`,{method:'POST',headers:{'Content-Type':'application/octet-stream'},body:chunk.slice().buffer});
      addEvents(r.events);applySnapshot(r.snapshot);
      ui.wavStatus.textContent=`${file.name} · 正在推理 ${(r.snapshot.audio_time_ms/1000).toFixed(2)} / ${(pcm.length/16000).toFixed(2)} s`;
    }
    const done=await postJson(`/api/sessions/${sessionId}/audio/end`,{tail_silence_ms:configuredTailSilence()});addEvents(done.events);applySnapshot(done.snapshot);
    ui.wavStatus.textContent=`已输入 ${file.name} · ${(done.snapshot.audio_time_ms/1000).toFixed(2)} s · ${traceEvents.filter(e=>e.event_type==='semantic_turn.predicted').length} 个模型状态`;
  }catch(error){ui.wavStatus.textContent=`加载失败：${error.message}。请检查 WAV 格式、模型服务和浏览器控制台。`; throw error;}
  finally{ui.uploadWav.disabled=false;}
}
async function loadExample(){
  const sample=sampleCatalog.find(item=>item.name===ui.exampleAudio.value);
  if(!sample){ui.wavStatus.textContent='请先选择示例音频';return;}
  try{
    if(micStream)await stopMic();
    ui.loadExample.disabled=true;ui.wavStatus.textContent=`正在创建会话并加载 ${sample.name}…`;
    stopPlayback();await createSession();selectedSample=sample;
    ui.wavStatus.textContent=`正在读取 ${sample.name}…`;
    const response=await fetch(`/api/samples/${encodeURIComponent(sample.name)}`);
    if(!response.ok)throw new Error(`示例音频读取失败：HTTP ${response.status}`);
    const file=new File([await response.blob()],sample.name,{type:'audio/wav'});
    await loadWavFile(file);
    ui.wavStatus.textContent=`${sample.name} · 数据集标签 ${sample.name.split('_')[0]} · ${traceEvents.filter(e=>e.event_type==='semantic_turn.predicted').length} 个模型状态`;
  }catch(error){ui.wavStatus.textContent=`示例音频失败：${error.message}`;}
  finally{ui.loadExample.disabled=false;}
}

function base64Bytes(value){const raw=atob(value),out=new Uint8Array(raw.length);for(let i=0;i<raw.length;i++)out[i]=raw.charCodeAt(i);return out;}
async function enqueuePcm(payload){
  playContext ||= new AudioContext({sampleRate:payload.sample_rate}); if(playContext.state==='suspended')await playContext.resume();
  const bytes=base64Bytes(payload.pcm_base64),view=new DataView(bytes.buffer),samples=new Float32Array(bytes.length/2);for(let i=0;i<samples.length;i++)samples[i]=view.getInt16(i*2,true)/32768;
  const buffer=playContext.createBuffer(1,samples.length,payload.sample_rate);buffer.copyToChannel(samples,0);const source=playContext.createBufferSource();source.buffer=buffer;source.connect(playContext.destination);
  playAt=Math.max(playAt,playContext.currentTime+.04);const startAt=playAt;source.start(startAt);playAt+=buffer.duration;activeSources.add(source);source.onended=()=>activeSources.delete(source);
  playbackChunks.push({responseId:payload.response_id,segmentId:payload.segment_id,startAt,endAt:playAt,durationMs:buffer.duration*1000});
  if(!playbackProgressTimer)playbackProgressTimer=setInterval(()=>reportPlaybackProgress(false).catch(e=>ui.connectionText.textContent=e.message),500);
  if(!playbackStarted){playbackStarted=true;await playbackAck('playing');}
}
function schedulePlaybackFinished(){clearTimeout(playbackTimer);if(!playContext||!playbackStarted)return;const wait=Math.max(0,(playAt-playContext.currentTime)*1000+40);playbackTimer=setTimeout(async()=>{await reportPlaybackProgress(true);playbackStarted=false;clearInterval(playbackProgressTimer);playbackProgressTimer=null;await playbackAck('completed');},wait);}
function stopPlayback(){clearTimeout(playbackTimer);clearInterval(playbackProgressTimer);playbackProgressTimer=null;for(const s of activeSources){try{s.stop();}catch{}}activeSources.clear();playAt=0;playbackStarted=false;}
async function reportPlaybackProgress(isFinal){
  if(!playContext||!playbackChunks.length)return;
  if(progressRequestActive){if(!isFinal)return;while(progressRequestActive)await new Promise(resolve=>setTimeout(resolve,20));}
  const responseId=playbackChunks[playbackChunks.length-1].responseId;
  const chunks=playbackChunks.filter(chunk=>chunk.responseId===responseId);
  if(!responseId||!chunks.length)return;
  const now=playContext.currentTime;
  const playedMs=chunks.reduce((sum,chunk)=>sum+Math.max(0,Math.min(chunk.durationMs,(now-chunk.startAt)*1000)),0);
  const totalMs=chunks.reduce((sum,chunk)=>sum+chunk.durationMs,0);
  progressRequestActive=true;
  try{const result=await postJson(`/api/sessions/${sessionId}/playback/progress`,{response_id:responseId,played_ms:isFinal?totalMs:Math.min(playedMs,totalMs),total_ms:totalMs,is_final:isFinal});addEvents(result.events);applySnapshot(result.snapshot);}
  finally{progressRequestActive=false;}
}
async function playbackAck(state){if(!sessionId)return;const r=await postJson(`/api/sessions/${sessionId}/playback`,{state});addEvents(r.events);applySnapshot(r.snapshot);}

document.getElementById('policyControls').addEventListener('input',()=>policyDirty=true);
document.getElementById('policyControls').addEventListener('change',()=>policyDirty=true);
document.getElementById('inferenceControls').addEventListener('input',()=>inferenceDirty=true);
document.getElementById('inferenceControls').addEventListener('change',()=>inferenceDirty=true);
ui.applyPolicy.addEventListener('click',async()=>{const values={};document.querySelectorAll('[data-policy]').forEach(input=>{values[input.dataset.policy]=input.type==='checkbox'?input.checked:(input.type==='number'?Number(input.value):input.value);});values.save_to_config=true;const r=await postJson(`/api/sessions/${sessionId}/policy`,values);policyDirty=false;addEvents(r.events);applySnapshot(r.snapshot);ui.lastPolicy.textContent=`已保存至 ${r.snapshot.policy_config_path||'策略配置'}；新会话生效`;await refreshStrategyStatus();});
ui.applyInference.addEventListener('click',async()=>{const values={};document.querySelectorAll('[data-inference]').forEach(input=>values[input.dataset.inference]=input.checked);const r=await postJson(`/api/sessions/${sessionId}/inference`,{...values,save_to_config:true});inferenceDirty=false;addEvents(r.events);applySnapshot(r.snapshot);ui.inferenceResult.textContent=`已保存至 ${r.snapshot.semantic_inference_config_path}；下一个音频块生效`;await refreshStrategyStatus();});
document.querySelector('.component-panel').addEventListener('click',async e=>{const {component,action}=e.target.dataset;if(!component)return;const r=await postJson(`/api/sessions/${sessionId}/mock/${component}`,{action});applySnapshot(r.snapshot);});
ui.startMic.addEventListener('click',()=>startMic().catch(e=>alert(e.message)));ui.stopMic.addEventListener('click',()=>stopMic().catch(e=>ui.connectionText.textContent=e.message));
ui.uploadWav.addEventListener('click',()=>uploadWav().catch(e=>ui.wavStatus.textContent=`本地音频失败：${e.message}`));
ui.loadExample.addEventListener('click',()=>loadExample().catch(e=>ui.wavStatus.textContent=e.message));
ui.wavFile.addEventListener('change',()=>{if(ui.wavFile.files[0])ui.wavStatus.textContent=`已选择 ${ui.wavFile.files[0].name}；点击“加载本地音频”查看`;});
ui.newSessionWithAgent.addEventListener('click',async()=>{if(micStream)await stopMic();stopPlayback();await createSession();});
document.getElementById('resetSession').addEventListener('click',async()=>{stopPlayback();const r=await api(`/api/sessions/${sessionId}/reset`,{method:'POST'});traceEvents.length=0;traceAudioEndMs=0;traceDurationMs=1000;traceFollow=true;resetWaveform();ui.events.replaceChildren();addEvents(r.events);applySnapshot(r.snapshot);});
ui.timelineTailMs.addEventListener('input',renderTrace);
ui.traceCursor.addEventListener('input',()=>{traceFollow=false;if(ui.sourcePlayer.src)ui.sourcePlayer.currentTime=Math.min(Number(ui.traceCursor.value)/1000,Number.isFinite(ui.sourcePlayer.duration)?ui.sourcePlayer.duration:Infinity);renderTrace();});
new ResizeObserver(()=>renderTrace()).observe(ui.traceAudio);
ui.playSource.addEventListener('click',async()=>{if(ui.sourcePlayer.paused){if(ui.sourcePlayer.ended)ui.sourcePlayer.currentTime=0;await ui.sourcePlayer.play();}else ui.sourcePlayer.pause();});
ui.sourcePlayer.addEventListener('play',()=>ui.playSource.textContent='❚❚ 暂停');
ui.sourcePlayer.addEventListener('pause',()=>ui.playSource.textContent='▶ 播放');
ui.sourcePlayer.addEventListener('timeupdate',()=>{if(!ui.sourcePlayer.paused){traceFollow=false;ui.traceCursor.value=String(Math.round(ui.sourcePlayer.currentTime*1000));renderTrace();}});
ui.sourcePlayer.addEventListener('ended',()=>{traceFollow=true;ui.traceCursor.value=String(Math.round((ui.sourcePlayer.duration||0)*1000));renderTrace();ui.playSource.textContent='▶ 播放';});
document.getElementById('clearEvents').addEventListener('click',()=>ui.events.innerHTML='');ui.filter.addEventListener('change',()=>document.querySelectorAll('.event').forEach(x=>x.hidden=!!ui.filter.value&&x.dataset.source!==ui.filter.value));

function renderConfig(c){
  const mock=c.components.semantic_turn.name==='scripted_five_state_mock';
  const soulx=c.components.semantic_turn.name==='soulx_local';
  document.querySelector('.trace-badge').textContent=mock?'脚本状态 Mock':soulx?'SoulX 真实推理':c.components.semantic_turn.name;
  document.querySelector('.trace-panel .panel-head p').textContent=mock?'此组合用脚本状态验证工程决策，不代表真实语义 VAD':'音频自动进入所选状态模型；状态轨只显示后端实际输出';
  document.querySelector('.model-readiness-panel .panel-head p').textContent=soulx?'SoulX 在本机 CPU 推理；回答 LLM 和 TTS 使用 Mock':'当前组件状态以选择的 profile 和后端事件为准';
  const readiness=document.querySelectorAll('.model-readiness-panel strong');
  readiness[0].textContent=mock?'脚本状态 Mock':soulx?'SoulX-Duplug-0.6B · CPU':c.components.semantic_turn.name;
  readiness[1].textContent=c.components.asr.name==='no_transcript'?'未接入（无 ASR）':soulx?'SoulX 内部级联 ASR 终稿':c.components.asr.name==='manual_transcript_mock'?'测试转写桩':c.components.asr.name;
  const rows=[['当前组合',c.profile.name],['音频格式',`${c.transport.sample_format} · ${c.transport.sample_rate} Hz`],['声学观察',c.components.acoustic_vad.name],['状态模型',c.components.semantic_turn.name],['可选 ASR / 回答转写',c.components.asr.name],['回答 LLM',c.components.llm.name],['TTS',c.components.tts.name],['工程 Incomplete 超时',`${c.turn_policy.incomplete_timeout_enabled?'启用':'关闭'} · ${c.turn_policy.incomplete_timeout_ms} ms`],['Complete grace',`${c.turn_policy.complete_grace_period_ms} ms`],['已播回复历史',c.turn_policy.history_commit_mode||'none'],['非法转移处理',c.turn_policy.invalid_transition_action],['Backchannel 打断',c.turn_policy.backchannel_interrupts?'启用':'关闭']];
  ui.config.innerHTML=rows.map(([k,v])=>`<div class="config-row"><span>${k}</span><code>${v}</code></div>`).join('');
  for(const input of document.querySelectorAll('[data-inference]')){input.disabled=!soulx;input.checked=Boolean(c.components.semantic_turn.inference?.[input.dataset.inference]);}
  ui.applyInference.disabled=!soulx;
  if(!soulx)ui.inferenceResult.textContent='该 profile 没有已接入的模型原生策略开关';
  for(const input of document.querySelectorAll('[data-policy]'))input.disabled=soulx&&['incomplete_timeout_enabled','incomplete_timeout_ms','backchannel_interrupts'].includes(input.dataset.policy);
}
async function refreshStrategyStatus(){const selected=ui.profileSelect.value||'';const config=await api(`/api/config?profile=${encodeURIComponent(selected)}`);renderStrategyCatalog(strategyCatalogItems,config);}
function renderStrategyCatalog(items,config){
  ui.strategyCatalog.replaceChildren();
  document.querySelector('.strategy-catalog-panel .panel-head p')?.replaceChildren(document.createTextNode(`策略目录是只读的来源/可用性说明；当前组合：${config.profile.name}。可编辑项只在上方工程策略表单中保存。`));
  for(const group of [...new Set(items.map(x=>x.group))]){
    const section=document.createElement('section');section.className='strategy-group';
    const heading=document.createElement('h3');heading.textContent=group;section.append(heading);
    for(const item of items.filter(x=>x.group===group)){
      const row=document.createElement('div');row.className='strategy-row';
      const title=document.createElement('strong');title.textContent=`${item.id} ${item.name}`;
      const detail=document.createElement('small');detail.textContent=item.origin;
      const status=document.createElement('span');
      // Map catalog entries to the effective backend configuration. Unavailable
      // strategies stay explicitly unavailable instead of looking like switches.
      const inferenceFields={I08:'enable_far_field_filter',I14:'enable_boundary_rejudge',I15:'enable_incomplete_wait',I17:'enable_idle_history_reset'};
      const engineeringFields={E02:'nonidle_interrupts_response',E03:'backchannel_interrupts',E06:'history_commit_mode'};
      const model=config.components?.semantic_turn;
      let current;
      if(model?.name==='soulx_local'&&inferenceFields[item.id])current=model.inference?.[inferenceFields[item.id]];
      if(engineeringFields[item.id])current=config.turn_policy?.[engineeringFields[item.id]];
      status.textContent=`${item.status}${current===undefined?'':` · 当前：${typeof current==='boolean'?(current?'开启':'关闭'):current}`}`;status.className='strategy-status';
      row.append(title,detail,status);section.append(row);
    }
    ui.strategyCatalog.append(section);
  }
}
let strategyCatalogItems=[];
Promise.all([api('/api/config'),api('/api/strategies'),api('/api/samples')]).then(([c,strategies,samples])=>{
  strategyCatalogItems=strategies;renderConfig(c);renderStrategyCatalog(strategies,c);sampleCatalog=samples;
  ui.inputTailSilenceMs.value=String(c.transport.tail_silence_ms??0);
  for(const profile of c.available_profiles||[]){const option=document.createElement('option');option.value=profile.name;option.textContent=`${profile.name} · ${profile.semantic_model}${profile.response_enabled===false?' · 纯状态':''}`;ui.profileSelect.append(option);}
  ui.profileSelect.value=c.profile.name;
  for(const sample of samples){const option=document.createElement('option');option.value=sample.name;option.textContent=`${sample.name.split('_')[0]} · ${sample.duration_s.toFixed(2)} s`;ui.exampleAudio.append(option);}
  return createSession();
}).catch(e=>ui.connectionText.textContent=e.message);
window.addEventListener('beforeunload',()=>{clearInterval(pollTimer);stopMic();stopPlayback();if(sourceObjectUrl)URL.revokeObjectURL(sourceObjectUrl);});
