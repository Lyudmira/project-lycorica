#!/usr/bin/env bash
# Synthetic silent WAV fixtures for machinery tests — not a substitute for real samples
# such as French_example.mp3 / French_example.wav. Default duration 40 s; shorten for CI:
#   DURATION_SECONDS=5 bash scripts/gen_placeholder_audio.sh

set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${ROOT}/data/audio"
mkdir -p "${OUT}"

DURATION_SECONDS="${DURATION_SECONDS:-40}"

mk_wav() {
  local base="$1"
  local path="${OUT}/${base}.wav"
  ffmpeg -y -loglevel error -f lavfi -i "anullsrc=r=16000:cl=mono" -t "${DURATION_SECONDS}" -acodec pcm_s16le "${path}"
  echo "wrote ${path}"
}

for base in zh_clear en_clear mixed_clear; do
  mk_wav "${base}"
done

echo "Done (${DURATION_SECONDS}s each). Inspect: python scripts/check_audio.py ${OUT}/*.wav"
echo "Strict Step 4 gates: python scripts/verify_step4_audio.py ${OUT}/*.wav"
