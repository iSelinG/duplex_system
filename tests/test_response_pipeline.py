import time
import unittest

from duplex_system.components.llm import StreamingLlmMock
from duplex_system.components.tts import StreamingTtsMock
from duplex_system.application import ResponsePipeline, TextSegmenter


class ResponsePipelineTest(unittest.TestCase):
    def build(self, llm_delay=1, tts_delay=1):
        events = []
        pipeline = ResponsePipeline(
            StreamingLlmMock(llm_delay, llm_delay, llm_delay, "收到：{prompt}。第二句。"),
            StreamingTtsMock(16000, tts_delay, 5, 10, 440),
            TextSegmenter(max_characters=20),
            lambda source, event_type, payload, task_id: events.append((source, event_type, payload, task_id)),
        )
        return pipeline, events

    def test_prompt_segment_and_tts_chain(self) -> None:
        pipeline, events = self.build()
        self.assertTrue(pipeline.start_llm("s", "t", "你好", True))
        time.sleep(0.12)
        requested = [item for item in events if item[1] == "llm.requested"]
        self.assertEqual(requested[0][2]["prompt"], "你好")
        self.assertTrue(any(item[1] == "text.segmented" for item in events))
        self.assertTrue(any(item[1] == "tts.audio_chunk" for item in events))
        self.assertTrue(any(item[1] == "response.audio_completed" for item in events))

    def test_tts_cancel_is_independent_from_llm_cancel(self) -> None:
        pipeline, events = self.build(llm_delay=10)
        pipeline.start_llm("s", "t", "保持 LLM", True)
        pipeline.cancel_tts()
        time.sleep(0.15)
        llm_states = [item[2]["state"] for item in events if item[1] == "llm.state_changed"]
        self.assertIn("completed", llm_states)
        self.assertNotIn("cancelled", llm_states)
