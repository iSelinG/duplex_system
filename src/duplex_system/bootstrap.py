"""Build one configured session and connect its model, transcript, policy, answer, and event components."""

from uuid import uuid4
from threading import Lock

from .components import EnergyAcousticVadMock, ManualTranscriptMock, NoTranscript, ScriptedSemanticTurnMock, StreamingLlmMock, StreamingTtsMock
from .application import AudioPipeline, PlaybackGateway, ResponsePipeline, SessionApplication, TextSegmenter
from .audio import AudioIngress
from .domain.turn_engine import TurnEngine, TurnSettings
from .infrastructure.config import RuntimeConfig
from .infrastructure.config import persist_semantic_inference, persist_turn_policy
from .infrastructure.event_store import EventStore

_soulx_hosts = {}
_soulx_hosts_lock = Lock()


def build_session(config: RuntimeConfig) -> SessionApplication:
    if config.semantic_turn["name"] == "soulx_local" and config.turn_policy.get("incomplete_timeout_enabled", False):
        raise ValueError("soulx_service_does_not_expose_incomplete_to_turn_engine")
    session_id = uuid4().hex
    acoustic = EnergyAcousticVadMock(
        threshold=float(config.acoustic_vad["speech_threshold"]),
        speech_end_frames=int(config.acoustic_vad["speech_end_frames"]),
    )
    if config.semantic_turn["name"] == "soulx_local":
        from .components.semantic.soulx_local import SoulXModelHost, SoulXSemanticTurn
        key = str(config.root / config.semantic_turn["model_config"])
        # HTTP requests are threaded. Cold loading must happen once per model
        # configuration, or concurrent session creation can load several GB of
        # weights repeatedly and make the browser appear stuck.
        with _soulx_hosts_lock:
            if key not in _soulx_hosts:
                _soulx_hosts[key] = SoulXModelHost(config.root, config.semantic_turn["model_config"])
            host = _soulx_hosts[key]
        semantic = SoulXSemanticTurn(host, config.semantic_turn.get("inference", {}))
    else:
        semantic = ScriptedSemanticTurnMock(float(config.semantic_turn["default_confidence"]))
    if config.asr["name"] == "no_transcript":
        asr = NoTranscript()
    elif config.asr["name"] == "manual_transcript_mock":
        asr = ManualTranscriptMock()
    elif config.asr["name"] == "soulx_native_transcript":
        from .components.asr.soulx_native import SoulXNativeTranscript
        asr = SoulXNativeTranscript(semantic)
    else:
        raise ValueError(f"unsupported_asr:{config.asr['name']}")
    llm = StreamingLlmMock(
        queued_ms=int(config.llm["queued_ms"]),
        first_token_ms=int(config.llm["first_token_ms"]),
        chunk_ms=int(config.llm["chunk_ms"]),
        response_template=str(config.llm["response_template"]),
    )
    tts = StreamingTtsMock(
        sample_rate=int(config.tts["sample_rate"]),
        first_chunk_ms=int(config.tts["first_chunk_ms"]),
        chunk_duration_ms=int(config.tts["chunk_duration_ms"]),
        audio_duration_ms=int(config.tts["audio_duration_ms"]),
        tone_hz=float(config.tts["tone_hz"]),
    )
    settings = TurnSettings(
        incomplete_timeout_ms=int(config.turn_policy["incomplete_timeout_ms"]),
        incomplete_timeout_enabled=bool(config.turn_policy.get("incomplete_timeout_enabled", False)),
        complete_grace_period_ms=int(config.turn_policy["complete_grace_period_ms"]),
        allow_complete_without_nonidle=bool(config.turn_policy["allow_complete_without_nonidle"]),
        backchannel_interrupts=bool(config.turn_policy["backchannel_interrupts"]),
        nonidle_interrupts_response=bool(config.turn_policy["nonidle_interrupts_response"]),
        invalid_transition_action=str(config.turn_policy["invalid_transition_action"]),
        history_commit_mode=str(config.turn_policy.get("history_commit_mode", "none")),
    )
    ingress = AudioIngress(session_id, int(config.transport["sample_rate"]), int(config.acoustic_vad["frame_samples"]))
    audio_pipeline = AudioPipeline(ingress, acoustic, semantic, asr)
    turn_engine = TurnEngine(settings, response_enabled=bool(config.profile.get("response_enabled", True)))
    events = EventStore(session_id, int(config.system["session"]["event_capacity"]))
    holder = {}

    def emit(source, event_type, payload, task_id):
        holder["session"].on_response_event(source, event_type, payload, task_id)

    response = ResponsePipeline(llm, tts, TextSegmenter(), emit)
    policy_name = config.profile["policies"]["turn"]
    policy_path = str((config.root / "config" / "policies" / f"{policy_name}.json").relative_to(config.root))
    inference_component = config.profile["components"]["semantic_turn"]
    inference_path = str((config.root / "config" / "components" / f"{inference_component}.json").relative_to(config.root))
    session = SessionApplication(
        session_id=session_id,
        profile_name=str(config.profile["name"]),
        audio_pipeline=audio_pipeline,
        semantic_turn=semantic,
        asr=asr,
        turn_engine=turn_engine,
        response_pipeline=response,
        playback_gateway=PlaybackGateway(),
        events=events,
        persist_policy=lambda values: persist_turn_policy(config, values),
        policy_config_path=policy_path,
        persist_inference=lambda values: persist_semantic_inference(config, values),
        inference_config_path=inference_path if config.semantic_turn.get("name") == "soulx_local" else "",
    )
    holder["session"] = session
    return session
