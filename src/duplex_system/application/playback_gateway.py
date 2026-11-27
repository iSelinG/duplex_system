"""Track server-side playback state and reject invalid playback transitions."""

from ..domain.states import PlaybackState


class PlaybackGateway:
    """Owns server-side knowledge of client playback and produces no policy decisions."""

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
