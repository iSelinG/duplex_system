"""把标准化音频帧送往声学观察、语义模型及可选转写来源。"""

from dataclasses import dataclass
from typing import Tuple

from ..audio import AudioIngress
from ..domain.messages import AcousticVadEvent, AudioFrame, StateStep, TranscriptEvent
from ..ports import AcousticVadPort, SemanticTurnPort, AsrTranscriptPort


@dataclass(frozen=True)
class AudioPipelineResult:
    """收集一批输入产生的声学观察、语义状态和转写事件。"""
    frames: Tuple[AudioFrame, ...]
    acoustic_events: Tuple[AcousticVadEvent, ...]
    state_steps: Tuple[StateStep, ...]
    transcript_events: Tuple[TranscriptEvent, ...]


class AudioPipeline:
    """将每帧音频分别交给声学观察、状态模型和转写接口。"""
    def __init__(
        self,
        ingress: AudioIngress,
        acoustic_vad: AcousticVadPort,
        semantic_turn: SemanticTurnPort,
        asr: AsrTranscriptPort,
    ) -> None:
        self.ingress = ingress
        self.acoustic_vad = acoustic_vad
        self.semantic_turn = semantic_turn
        self.asr = asr

    def accept_pcm_s16le(self, payload: bytes) -> AudioPipelineResult:
        return self._process(tuple(self.ingress.accept_pcm_s16le(payload)))

    def finish(self) -> AudioPipelineResult:
        return self._process(tuple(self.ingress.finish()))

    def _process(self, frames: Tuple[AudioFrame, ...]) -> AudioPipelineResult:
        acoustic = []
        semantic = []
        text = []
        for frame in frames:
            acoustic.extend(self.acoustic_vad.accept_audio(frame))
            semantic.extend(self.semantic_turn.accept_audio(frame))
            text.extend(self.asr.accept_audio(frame))
        return AudioPipelineResult(frames, tuple(acoustic), tuple(semantic), tuple(text))

    def reset(self) -> None:
        self.ingress.reset()
        self.acoustic_vad.reset()
        self.semantic_turn.reset()
        self.asr.reset()
