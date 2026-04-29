class ASREvent:
    def __init__(self, text: str, stable: bool = False):
        self.text = text
        self.stable = stable


class ASREngine:
    async def start(self):
        pass

    async def accept_audio_chunk(self, pcm_bytes: bytes, sample_rate: int, audio_ts_ms: int):
        """
        Return list[ASREvent].
        """
        return []

    async def finish(self):
        return []
