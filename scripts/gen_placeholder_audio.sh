#!/usr/bin/env bash
# Generate 16 kHz mono PCM WAV placeholders for replay tests (Step 4 / MVP).
# Outputs are gitignored; run once per machine: bash scripts/gen_placeholder_audio.sh

set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${ROOT}/data/audio"
mkdir -p "${OUT}"

mk_wav() {
  local base="$1"
  local path="${OUT}/${base}.wav"
  ffmpeg -y -loglevel error -f lavfi -i "anullsrc=r=16000:cl=mono" -t 5 -acodec pcm_s16le "${path}"
  echo "wrote ${path}"
}

for base in zh_clear en_clear mixed_clear; do
  mk_wav "${base}"
done

echo "Done. Verify with: python scripts/check_audio.py ${OUT}/*.wav"
