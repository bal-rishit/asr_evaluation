from pathlib import Path
import time
import json
from faster_whisper import WhisperModel

AUDIO_DIR = Path("data/sampled_audio")
OUTPUT_DIR = Path("results/transcripts")
MODEL_SIZE = "small"   # good balance for CPU
DEVICE = "cpu"         # change to "cuda" if you have GPU
COMPUTE_TYPE = "int8"  # efficient on CPU

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    model = WhisperModel(
        MODEL_SIZE,
        device=DEVICE,
        compute_type=COMPUTE_TYPE
    )

    audio_files = list(AUDIO_DIR.glob("*"))
    print(f"Found {len(audio_files)} audio files.")

    results = []

    for audio_path in audio_files:
        start_time = time.time()

        segments, info = model.transcribe(
            str(audio_path),
            beam_size=5,
            vad_filter=True,
            language="hi"
        )

        text = " ".join(segment.text for segment in segments).strip()
        latency = time.time() - start_time

        results.append({
            "file": audio_path.name,
            "text": text,
            "language": info.language,
            "duration": info.duration,
            "latency_sec": round(latency, 3)
        })

        print(f"Transcribed {audio_path.name} | {latency:.2f}s")

    output_file = OUTPUT_DIR / "faster_whisper.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\nSaved Faster-Whisper results to {output_file}")

if __name__ == "__main__":
    main()
