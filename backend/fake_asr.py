from backend.asr_adapter import ASREvent


class FakeASR:
    def __init__(self):
        self.fired: set[str] = set()

    async def start(self):
        self.fired.clear()

    async def accept_audio_chunk(self, pcm_bytes: bytes, sample_rate: int, audio_ts_ms: int):
        events = []
        if audio_ts_ms >= 800 and "a" not in self.fired:
            self.fired.add("a")
            events.append(ASREvent("我想咨询一下学校的支持服务", stable=False))
        if audio_ts_ms >= 1600 and "b" not in self.fired:
            self.fired.add("b")
            events.append(ASREvent("我想咨询一下学校的支持服务和可以申请的资源", stable=True))
        return events

    async def finish(self):
        return []
