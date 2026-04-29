import sys
import wave

for path in sys.argv[1:]:
    with wave.open(path, "rb") as w:
        print(path)
        print("  channels:", w.getnchannels())
        print("  sample_rate:", w.getframerate())
        print("  sample_width:", w.getsampwidth())
        print("  frames:", w.getnframes())
        print("  duration_sec:", round(w.getnframes() / w.getframerate(), 2))
