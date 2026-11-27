"""执行 TurnEngine 发给 LLM、TTS 和播放器的命令，分别处理取消效果。"""

from typing import Callable, Iterable

from ..domain.messages import Command
from ..domain.states import CommandType


class CommandExecutor:
    """对回答与播放组件执行策略命令，并记录执行结果。"""
    def __init__(
        self,
        publish: Callable[[str, str, dict], None],
        commit_user_turn: Callable[[str], None],
        start_llm: Callable[[str], bool],
        cancel_llm: Callable[[], None],
        cancel_tts: Callable[[], None],
        stop_playback: Callable[[str], None],
    ) -> None:
        self.publish = publish
        self.commit_user_turn = commit_user_turn
        self.start_llm = start_llm
        self.cancel_llm = cancel_llm
        self.cancel_tts = cancel_tts
        self.stop_playback = stop_playback

    def execute(self, commands: Iterable[Command]) -> None:
        for command in commands:
            self.publish("command_executor", "command.requested", {"command": command.type.value, "reason": command.reason})
            accepted = True
            if command.type is CommandType.COMMIT_USER_TURN:
                self.commit_user_turn(command.reason)
            elif command.type is CommandType.START_LLM:
                accepted = self.start_llm(command.reason)
            elif command.type is CommandType.CANCEL_LLM:
                self.cancel_llm()
            elif command.type is CommandType.CANCEL_TTS:
                self.cancel_tts()
            elif command.type is CommandType.STOP_PLAYBACK:
                self.stop_playback(command.reason)
            self.publish(
                "command_executor",
                "command.completed" if accepted else "command.rejected",
                {"command": command.type.value, "reason": command.reason, "accepted": accepted},
            )
