"""编排单个会话中的音频、StateStep、模型服务结果、策略、回答与事件日志。"""

from threading import RLock
from time import monotonic
from typing import Any, Callable, Dict, List, Optional
from copy import deepcopy
from math import isfinite

from ..audio import decode_pcm_wav
from ..domain.messages import PlaybackProgress, PolicyDecision, RuntimeEvent, StateStep, TranscriptEvent
from ..domain.states import AcousticVadState, CommandType, LlmState, PlaybackState, SemanticState, TtsState, TurnPhase
from ..domain.turn_engine import TurnEngine
from ..domain.semantic_postprocess import SemanticPostprocessSettings, SemanticVadPostprocessor
from ..infrastructure.event_store import EventStore
from ..ports import SemanticTurnPort, AsrTranscriptPort
from .audio_pipeline import AudioPipeline
from .command_executor import CommandExecutor
from .playback_gateway import PlaybackGateway
from .response_pipeline import ResponsePipeline


class SessionApplication:
    """管理单个会话，连接模型输出、策略决策、回答任务与事件历史。"""
    def __init__(
        self,
        session_id: str,
        profile_name: str,
        audio_pipeline: AudioPipeline,
        semantic_turn: SemanticTurnPort,
        asr: AsrTranscriptPort,
        turn_engine: TurnEngine,
        response_pipeline: ResponsePipeline,
        playback_gateway: PlaybackGateway,
        events: EventStore,
        persist_policy: Optional[Callable[[Dict[str, Any]], str]] = None,
        policy_config_path: str = "",
        persist_inference: Optional[Callable[[Dict[str, Any]], str]] = None,
        inference_config_path: str = "",
        semantic_postprocessor: Optional[SemanticVadPostprocessor] = None,
    ) -> None:
        self.id = session_id
        self.profile_name = profile_name
        self.audio_pipeline = audio_pipeline
        self.semantic_turn = semantic_turn
        self.semantic_postprocessor = semantic_postprocessor or SemanticVadPostprocessor(SemanticPostprocessSettings())
        self.asr = asr
        self.turn_engine = turn_engine
        self.response = response_pipeline
        self.playback = playback_gateway
        self.events = events
        self.persist_policy = persist_policy
        self.persist_inference = persist_inference
        self.inference_config_path = inference_config_path
        self._lock = RLock()
        self._event_audio_time_ms: Optional[float] = None
        self.acoustic_state = AcousticVadState.SILENCE
        self.semantic_state = SemanticState.IDLE
        self.last_error = ""
        self._latest_final_transcript = ""
        self.audio_input_ended = False
        self.initial_agent_state = "listening"
        self.agent_state = "listening"
        self.policy_config_path = policy_config_path
        self.last_policy_trigger: Dict[str, Any] = {}
        self._playback_progress_by_response: Dict[str, float] = {}
        self._playback_total_by_response: Dict[str, float] = {}
        self._history_committed_responses = set()
        self.assistant_history: List[str] = []
        self.policy_sources = {key: "config_file" for key in self.turn_engine.settings.to_dict()}
        self.executor = CommandExecutor(
            publish=self._publish_simple,
            commit_user_turn=self._commit_user_turn,
            start_llm=self._start_llm_from_command,
            cancel_llm=self.response.cancel_llm,
            cancel_tts=self.response.cancel_tts,
            stop_playback=self._stop_playback,
        )
        self._publish("session", "session.created", {"profile": profile_name})
        self._publish("agent", "agent.state_changed", {"state": self.agent_state, "reason": "session_created"})

    @property
    def audio_time_ms(self) -> float:
        return self.audio_pipeline.ingress.timeline.audio_time_ms

    def _publish(
        self,
        source: str,
        event_type: str,
        payload: Optional[Dict[str, Any]] = None,
        task_id: Optional[str] = None,
        causation_id: Optional[str] = None,
        at_audio_ms: Optional[float] = None,
    ) -> RuntimeEvent:
        if at_audio_ms is None and self._event_audio_time_ms is not None:
            at_audio_ms = self._event_audio_time_ms
        return self.events.publish(
            source=source,
            event_type=event_type,
            payload=payload or {},
            turn_id=self.turn_engine.turn_id,
            task_id=task_id,
            audio_time_ms=round(self.audio_time_ms if at_audio_ms is None else at_audio_ms, 2),
            causation_id=causation_id,
        )

    def _publish_simple(self, source: str, event_type: str, payload: dict) -> None:
        self._publish(source, event_type, payload, self.response.response_id or None)

    def _publish_phase(self, reason: str) -> None:
        self._publish("turn_engine", "turn.phase_changed", {"state": self.turn_engine.phase.value, "reason": reason})

    def _set_agent_state(self, state: str, reason: str) -> None:
        if state not in ("listening", "speaking"):
            raise ValueError("invalid_agent_state")
        if state == self.agent_state:
            return
        self.agent_state = state
        self._publish("agent", "agent.state_changed", {"state": state, "reason": reason}, self.response.response_id or None)

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "session_id": self.id,
                "turn_id": self.turn_engine.turn_id,
                "response_id": self.response.response_id,
                "profile": self.profile_name,
                "audio_time_ms": round(self.audio_time_ms, 2),
                "audio_input_ended": self.audio_input_ended,
                "initial_agent_state": self.initial_agent_state,
                "agent_state": self.agent_state,
                "acoustic_vad_state": self.acoustic_state.value,
                "semantic_state": self.semantic_state.value,
                "semantic_postprocess": self.semantic_postprocessor.settings.to_dict(),
                "turn_phase": self.turn_engine.phase.value,
                "llm_state": self.response.llm_state.value,
                "tts_state": self.response.tts_state.value,
                "playback_state": self.playback.state.value,
                "transcript": self.asr.current_transcript(),
                "last_assistant_text": self.response.last_text,
                "assistant_history": list(self.assistant_history),
                "last_error": self.last_error,
                "effective_policy": self.turn_engine.settings.to_dict(),
                "semantic_inference": dict(getattr(self.semantic_turn, "inference_options", {})),
                "semantic_inference_config_path": self.inference_config_path,
                "policy_sources": dict(self.policy_sources),
                "policy_config_path": self.policy_config_path,
                "last_policy_trigger": dict(self.last_policy_trigger),
                "components": {
                    "acoustic_vad": self.audio_pipeline.acoustic_vad.name,
                    "semantic_turn": self.semantic_turn.name,
                    "asr": self.asr.name,
                    "llm": self.response.llm.name,
                    "tts": self.response.tts.name,
                },
            }

    def accept_pcm_s16le(self, payload: bytes) -> List[RuntimeEvent]:
        before = self.events.last_sequence
        if self.audio_input_ended:
            raise ValueError("audio_input_already_ended")
        result = self.audio_pipeline.accept_pcm_s16le(payload)
        self._handle_audio_result(result)
        return self.events.after(before)

    def _handle_audio_result(self, result) -> None:
        for frame in result.frames:
            self._publish("audio_pipeline", "audio.frame", {"sequence": frame.sequence, "samples": len(frame.samples), "start_ms": round(frame.start_ms, 2), "end_ms": round(frame.end_ms, 2), "peak": round(max(abs(sample) for sample in frame.samples), 4)}, at_audio_ms=frame.end_ms)
        for event in result.acoustic_events:
            self.acoustic_state = event.state
            self._publish(
                "acoustic_vad", "acoustic_vad.changed",
                {"state": event.state.value, "confidence": round(event.confidence, 4), "rms": round(event.rms, 6), "audio_end_ms": round(event.audio_end_ms, 2)}, at_audio_ms=event.audio_end_ms,
            )
            if event.state is AcousticVadState.SPEECH_START and self.turn_engine.assistant_active:
                self._publish("policy", "policy.observed", {"policy": "acoustic_candidate_barge_in", "action": "observe_only"})
        ordered = [((step.observed_at_ms if step.observed_at_ms is not None else step.audio_end_ms), 1, step) for step in result.state_steps]
        ordered += [(event.audio_end_ms, 0, event) for event in result.transcript_events]
        for _, kind, item in sorted(ordered, key=lambda row: (row[0], row[1])):
            previous_time = self._event_audio_time_ms
            self._event_audio_time_ms = item.audio_end_ms if kind == 0 else (item.observed_at_ms if item.observed_at_ms is not None else item.audio_end_ms)
            try:
                if kind == 0:
                    self._publish_transcript(item)
                else:
                    self._handle_prediction(item)
            finally:
                self._event_audio_time_ms = previous_time

    def accept_wav(self, payload: bytes, filename: str = "", tail_silence_ms: int = 0) -> List[RuntimeEvent]:
        before = self.events.last_sequence
        decoded = decode_pcm_wav(payload, self.audio_pipeline.ingress.sample_rate)
        self._publish(
            "audio_pipeline", "audio.wav_decoded",
            {
                "filename": filename,
                "source_sample_rate": decoded.source_sample_rate,
                "source_channels": decoded.source_channels,
                "source_sample_width_bits": decoded.source_sample_width_bits,
                "source_frames": decoded.source_frames,
                "target_sample_rate": decoded.target_sample_rate,
                "target_samples": decoded.target_samples,
                "duration_ms": round(decoded.duration_ms, 2),
            },
        )
        packet_bytes = self.audio_pipeline.ingress.frame_samples * 2 * 10
        for offset in range(0, len(decoded.pcm_s16le), packet_bytes):
            self.accept_pcm_s16le(decoded.pcm_s16le[offset : offset + packet_bytes])
        self.finish_audio_input("wav_upload", tail_silence_ms)
        return self.events.after(before)

    def finish_audio_input(self, reason: str, tail_silence_ms: int = 0) -> List[RuntimeEvent]:
        before = self.events.last_sequence
        if self.audio_input_ended:
            return []
        if isinstance(tail_silence_ms, bool) or not isinstance(tail_silence_ms, int) or not 0 <= tail_silence_ms <= 5000:
            raise ValueError("tail_silence_ms_must_be_integer_0_to_5000")
        ingress = self.audio_pipeline.ingress
        source_end_ms = (ingress.timeline.total_samples + ingress.pending_samples) * 1000 / ingress.sample_rate
        if tail_silence_ms:
            sample_count = round(tail_silence_ms * self.audio_pipeline.ingress.sample_rate / 1000)
            packet_samples = self.audio_pipeline.ingress.frame_samples * 10
            for offset in range(0, sample_count, packet_samples):
                self.accept_pcm_s16le(bytes(min(packet_samples, sample_count - offset) * 2))
            self._publish("audio_pipeline", "audio.tail_silence_added", {
                "source_end_ms": round(source_end_ms, 2), "tail_silence_ms": tail_silence_ms,
                "padded_end_ms": round(source_end_ms + tail_silence_ms, 2),
            })
        pending = self.audio_pipeline.ingress.pending_samples
        self._handle_audio_result(self.audio_pipeline.finish())
        self.audio_input_ended = True
        self._publish("audio_pipeline", "audio.input_ended", {"reason": reason, "audio_end_ms": round(self.audio_time_ms, 2), "final_partial_samples": pending})
        return self.events.after(before)

    def set_initial_agent_state(self, state: str) -> None:
        if state not in ("listening", "speaking"):
            raise ValueError("invalid_initial_agent_state")
        self.initial_agent_state = state
        self._publish("session", "agent.initial_state", {"state": state})
        if state == "speaking":
            self.turn_engine.phase = TurnPhase.ASSISTANT_SPEAKING
            self._set_agent_state("speaking", "initial_agent_state")
            self.response.last_text = "你好，我正在说明当前任务；如果你开口，我会让出话权。"
            self.playback.mark_buffering()
            self._publish_phase("initial_agent_speaking_mock")
            self._publish("agent", "agent.mock_reply", {"text": self.response.last_text, "state": "speaking"})
            self.response.start_tts(self.id, self.turn_engine.turn_id, self.response.last_text)

    def inject_transcript(self, text: str) -> List[RuntimeEvent]:
        before = self.events.last_sequence
        self._publish_transcript(self.asr.inject_transcript(text, self.audio_time_ms))
        return self.events.after(before)

    def _publish_transcript(self, event: TranscriptEvent) -> None:
        if event.is_final and event.text.strip():
            self._latest_final_transcript = event.text.strip()
        self._publish("asr", "asr.transcript_updated", {"text": event.text, "is_final": event.is_final, "source": event.source, "audio_end_ms": event.audio_end_ms}, at_audio_ms=event.audio_end_ms)

    def inject_semantic(self, state: SemanticState, confidence: float = 0.99) -> List[RuntimeEvent]:
        before = self.events.last_sequence
        prediction = self.semantic_turn.inject(state, self.audio_time_ms, confidence)
        self._handle_prediction(prediction)
        return self.events.after(before)

    def _handle_prediction(self, prediction: StateStep) -> None:
        """先记录模型原生状态，再生成对外五态；对话工程只消费后者。"""
        predicted = self._publish(
            "semantic_turn", "semantic_turn.predicted",
            {
                "raw_state": prediction.raw_state,
                "state": prediction.state.value,
                "probabilities": prediction.probabilities,
                "score_scope": prediction.score_scope,
                "model_time_ms": round(prediction.model_time_ms, 3),
                "model": prediction.model_name,
                "model_version": prediction.model_version,
                "native_details": prediction.native_details,
                "audio_start_ms": round(prediction.audio_start_ms if prediction.audio_start_ms is not None else prediction.audio_end_ms, 2),
                "audio_end_ms": round(prediction.audio_end_ms, 2),
                "observed_at_ms": round(prediction.observed_at_ms if prediction.observed_at_ms is not None else prediction.audio_end_ms, 2),
            },
            at_audio_ms=prediction.observed_at_ms if prediction.observed_at_ms is not None else prediction.audio_end_ms,
        )
        if prediction.model_name == "soulx_local":
            service_state = (prediction.native_details or {}).get("service_state")
            self._publish(
                "semantic_turn", "model_service.action",
                {"state": service_state, "native_state": prediction.state.value},
                at_audio_ms=prediction.observed_at_ms if prediction.observed_at_ms is not None else prediction.audio_end_ms,
                causation_id=predicted.event_id,
            )
        output = self.semantic_postprocessor.process(prediction)
        self.semantic_state = output.state
        public_event = self._publish(
            "semantic_vad", "semantic_vad.output",
            {
                "raw_state": output.raw_state,
                "model_state": prediction.state.value,
                "state": output.state.value,
                "probabilities": output.probabilities,
                "score_scope": output.score_scope,
                "reasons": list(output.reasons),
                "model": output.model_name,
                "audio_start_ms": round(output.audio_start_ms if output.audio_start_ms is not None else output.audio_end_ms, 2),
                "audio_end_ms": round(output.audio_end_ms, 2),
                "observed_at_ms": round(output.observed_at_ms if output.observed_at_ms is not None else output.audio_end_ms, 2),
            },
            at_audio_ms=output.observed_at_ms if output.observed_at_ms is not None else output.audio_end_ms,
            causation_id=predicted.event_id,
        )
        decision = self.turn_engine.handle_semantic(output.state, monotonic())
        self._apply_decision(decision, public_event.event_id)

    def _apply_decision(self, decision: PolicyDecision, causation_id: Optional[str] = None) -> None:
        if not decision.transition_valid:
            self._publish(
                "turn_engine", "semantic.transition_invalid",
                {"message": decision.transition_message, "action": self.turn_engine.settings.invalid_transition_action},
                causation_id=causation_id,
            )
        commands = [{"type": item.type.value, "reason": item.reason} for item in decision.commands]
        self.last_policy_trigger = {
            "policy": decision.policy_name,
            "reason": decision.reason,
            "commands": commands,
            "transition_valid": decision.transition_valid,
        }
        policy_event = self._publish(
            "policy", "policy.decision",
            {"policy": decision.policy_name, "reason": decision.reason, "next_phase": decision.next_phase.value, "commands": commands, "transition_valid": decision.transition_valid},
            causation_id=causation_id,
        )
        self._publish_phase(decision.reason)
        self.executor.execute(decision.commands)
        if not self.turn_engine.response_enabled and any(item.type is CommandType.COMMIT_USER_TURN for item in decision.commands):
            self.turn_engine.response_finished()
            self._publish_phase("state_only_turn_committed")

    def _commit_user_turn(self, reason: str) -> None:
        self._publish("session", "user_turn.committed", {"text": self.asr.current_transcript(), "reason": reason})

    def _start_llm_from_command(self, reason: str) -> bool:
        prompt = self._latest_final_transcript
        if not prompt:
            self._publish("response_pipeline", "response.start_rejected", {"reason": "final_transcript_unavailable"})
            return False
        accepted = self.response.start_llm(self.id, self.turn_engine.turn_id, prompt, True, tuple(self.assistant_history))
        if accepted:
            self._publish("response_pipeline", "response.started", {"reason": reason}, self.response.response_id)
        return accepted

    def _stop_playback(self, reason: str) -> None:
        self._commit_played_history(self.response.response_id, interrupted=True)
        self.playback.stop()
        self._publish("playback", "playback.command", {"command": "stop", "reason": reason}, self.response.response_id)
        self._publish("playback", "playback.state_changed", {"state": self.playback.state.value, "reason": reason}, self.response.response_id)
        self._set_agent_state("listening", reason)

    def on_response_event(self, source: str, event_type: str, payload: Dict[str, Any], task_id: Optional[str]) -> None:
        with self._lock:
            if task_id and task_id != self.response.response_id:
                self._publish("response_pipeline", "response.stale_output_dropped", {"source": source, "event_type": event_type}, task_id)
                return
            if source == "llm" and event_type == "llm.state_changed":
                state = LlmState(payload["state"])
                if state in (LlmState.QUEUED, LlmState.GENERATING, LlmState.STREAMING):
                    if self.turn_engine.phase is not TurnPhase.ASSISTANT_GENERATING:
                        self.turn_engine.response_started()
                        self._publish_phase("llm_active")
                if state is LlmState.FAILED:
                    self.last_error = payload.get("error", "")
                    self.turn_engine.response_finished()
                    self._publish_phase("llm_failed")
                elif state is LlmState.CANCELLED and self.turn_engine.phase is not TurnPhase.INTERRUPTED:
                    self.turn_engine.response_finished()
                    self._publish_phase("llm_cancelled")
            if source == "tts" and event_type == "tts.state_changed" and payload["state"] == TtsState.FAILED.value:
                self.last_error = payload.get("error", "")
                self.turn_engine.response_finished()
                self._publish_phase("tts_failed")
            if event_type == "response.text_completed":
                self.turn_engine.response_finished()
                self._publish_phase("text_response_completed")
            if source == "llm" and event_type == "llm.text_delta":
                self._publish("agent", "agent.reply_updated", {"text": payload.get("text", "")}, task_id)
            if event_type == "tts.audio_chunk" and self.playback.state in (PlaybackState.IDLE, PlaybackState.COMPLETED, PlaybackState.STOPPED):
                self.playback.mark_buffering()
                self._publish("playback", "playback.state_changed", {"state": self.playback.state.value, "reason": "first_tts_chunk"}, task_id)
            self._publish(source, event_type, payload, task_id)

    def update_policy(self, values: Dict[str, Any], save_to_config: bool = False) -> List[RuntimeEvent]:
        before = self.events.last_sequence
        values = dict(values)
        candidate = deepcopy(self.turn_engine.settings)
        effective = candidate.update(values)
        if self.inference_config_path and effective["incomplete_timeout_enabled"]:
            raise ValueError("soulx_service_does_not_expose_incomplete_to_turn_engine")
        if save_to_config:
            if self.persist_policy is None:
                raise ValueError("policy_persistence_unavailable")
            self.policy_config_path = self.persist_policy(effective)
        self.turn_engine.settings.update(values)
        for key in values:
            self.policy_sources[key] = "config_saved" if save_to_config else "session_override"
        scope = "config_and_session" if save_to_config else "session"
        self._publish("policy", "policy.config_updated", {"updated": values, "effective": effective, "scope": scope, "config_path": self.policy_config_path or None})
        return self.events.after(before)

    def update_inference(self, values: Dict[str, Any], save_to_config: bool = False) -> List[RuntimeEvent]:
        before = self.events.last_sequence
        update = getattr(self.semantic_turn, "update_inference", None)
        if update is None:
            raise ValueError("semantic_inference_settings_unsupported_for_selected_model")
        values = dict(values)
        if save_to_config:
            if self.persist_inference is None:
                raise ValueError("semantic_inference_persistence_unavailable")
            path = self.persist_inference(values)
            self.inference_config_path = path
        else:
            path = ""
        update(values)
        self._publish("semantic_turn", "semantic_turn.inference_config_updated", {
            "updated": values,
            "effective": dict(getattr(self.semantic_turn, "inference_options", {})),
            "scope": "config_and_session" if save_to_config else "session",
            "config_path": path or None,
        })
        return self.events.after(before)

    def tick(self) -> None:
        decision = self.turn_engine.tick(monotonic())
        if decision is not None:
            self._apply_decision(decision)

    def playback_update(self, state: PlaybackState) -> List[RuntimeEvent]:
        before = self.events.last_sequence
        self.playback.acknowledge(state)
        self._publish("playback", "playback.state_changed", {"state": state.value, "reason": "client_ack"}, self.response.response_id)
        if state is PlaybackState.PLAYING:
            self.turn_engine.playback_started()
            self._publish_phase("playback_started")
            self._set_agent_state("speaking", "playback_started")
        elif state is PlaybackState.COMPLETED:
            self._commit_played_history(self.response.response_id, interrupted=False)
            self.turn_engine.response_finished()
            self.semantic_state = SemanticState.IDLE
            self.asr.reset()
            self._latest_final_transcript = ""
            self._publish_phase("playback_completed")
            self._publish("session", "response.finished", {}, self.response.response_id)
            self._set_agent_state("listening", "playback_completed")
        elif state in (PlaybackState.STOPPED, PlaybackState.FAILED):
            self._set_agent_state("listening", f"playback_{state.value}")
        return self.events.after(before)

    def report_playback_progress(self, response_id: str, played_ms: float, total_ms: float, is_final: bool = False) -> List[RuntimeEvent]:
        before = self.events.last_sequence
        if not response_id or response_id != self.response.response_id:
            raise ValueError("stale_playback_response")
        played_ms, total_ms = float(played_ms), float(total_ms)
        if not isfinite(played_ms) or not isfinite(total_ms) or played_ms < 0 or total_ms < 0 or played_ms > total_ms + 1:
            raise ValueError("invalid_playback_progress")
        previous = self._playback_progress_by_response.get(response_id, 0.0)
        if played_ms + 1 < previous:
            raise ValueError("playback_progress_regressed")
        progress = PlaybackProgress(response_id, min(played_ms, total_ms), total_ms, bool(is_final))
        self._playback_progress_by_response[response_id] = progress.played_ms
        self._playback_total_by_response[response_id] = progress.total_ms
        accepted = self.response.report_playback_progress(progress)
        self._publish("playback", "playback.progress", {
            "response_id": response_id,
            "played_ms": round(progress.played_ms, 2),
            "total_ms": round(progress.total_ms, 2),
            "is_final": progress.is_final,
            "llm_received": accepted,
        }, response_id)
        return self.events.after(before)

    def _commit_played_history(self, response_id: str, interrupted: bool) -> None:
        """按所选模式只提交已确认或估计播出的助手文本。

        ``time_ratio`` 按已播毫秒数与总毫秒数的比例估计文本前缀；
        这种会话内估计不如逐片段播放回执准确。
        """
        if not response_id or response_id in self._history_committed_responses:
            return
        self._history_committed_responses.add(response_id)
        mode = self.turn_engine.settings.history_commit_mode
        full_text = self.response.last_text
        if mode == "none" or not full_text:
            self._publish("session", "assistant_history.skipped", {"response_id": response_id, "mode": mode}, response_id)
            return
        if interrupted:
            total = self._playback_total_by_response.get(response_id, 0.0)
            played = self._playback_progress_by_response.get(response_id, 0.0)
            ratio = min(1.0, played / total) if total > 0 else 0.0
            text = full_text[:int(len(full_text) * ratio)]
        else:
            ratio = 1.0
            text = full_text
        if text:
            self.assistant_history.append(text)
        self._publish("session", "assistant_history.committed", {
            "response_id": response_id, "mode": mode, "interrupted": interrupted,
            "played_ratio": round(ratio, 4), "text": text,
        }, response_id)

    def control_mock(self, component: str, action: str) -> bool:
        if component == "llm":
            if action == "start":
                return self.response.start_llm(self.id, self.turn_engine.turn_id, self.asr.current_transcript(), False)
            if action == "fail":
                self.response.fail_next_llm()
                return self.response.start_llm(self.id, self.turn_engine.turn_id, self.asr.current_transcript(), False)
            if action == "cancel":
                self.response.cancel_llm()
                return True
        if component == "tts":
            if action == "start":
                return self.response.start_tts(self.id, self.turn_engine.turn_id, "Mock TTS 独立合成测试。")
            if action == "fail":
                self.response.fail_next_tts()
                return self.response.start_tts(self.id, self.turn_engine.turn_id, "Mock TTS 失败注入。")
            if action == "cancel":
                self.response.cancel_tts()
                return True
        raise ValueError("unsupported_mock_control")

    def events_after(self, sequence: int) -> List[RuntimeEvent]:
        self.tick()
        return self.events.after(sequence)

    def reset(self) -> List[RuntimeEvent]:
        before = self.events.last_sequence
        self.response.reset()
        self.audio_pipeline.reset()
        self.semantic_postprocessor.reset()
        self.audio_input_ended = False
        self.turn_engine.reset()
        self.acoustic_state = AcousticVadState.SILENCE
        self.semantic_state = SemanticState.IDLE
        self.playback.reset()
        self._playback_progress_by_response.clear()
        self._playback_total_by_response.clear()
        self._history_committed_responses.clear()
        self.assistant_history.clear()
        self.last_error = ""
        self._latest_final_transcript = ""
        self.last_policy_trigger = {}
        self._publish("session", "session.reset", {})
        self._publish_phase("session_reset")
        return self.events.after(before)
