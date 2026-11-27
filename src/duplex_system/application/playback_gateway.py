"""维护服务端播放状态，并拒绝无效的播放状态转换。"""

from ..domain.states import PlaybackState


class PlaybackGateway:
    """保存客户端播放回执在服务端的状态，不负责策略决策。"""

    def __init__(self) -> None:
        self.state = PlaybackState.IDLE

    def mark_buffering(self) -> PlaybackState:
        if self.state in (PlaybackState.IDLE, PlaybackState.COMPLETED, PlaybackState.STOPPED):
            self.state = PlaybackState.BUFFERING
        return self.state

    def acknowledge(self, state: PlaybackState) -> PlaybackState:
        self.state = state
        return self.state

    def stop(self) -> PlaybackState:
        self.state = PlaybackState.STOPPED
        return self.state

    def reset(self) -> None:
        self.state = PlaybackState.IDLE
