"""Execute TurnEngine commands against LLM, TTS, and playback with separate cancellation effects."""

from typing import Callable, Iterable

from ..domain.messages import Command
from ..domain.states import CommandType


class CommandExecutor:
    """Apply policy commands to response and playback components and record outcomes."""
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
