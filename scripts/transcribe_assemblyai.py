import assemblyai as aai
from pathlib import Path
import time
import json
import os
from dotenv import load_dotenv

load_dotenv()

AUDIO_DIR = Path("data/sampled_audio")
OUTPUT_DIR = Path("results/transcripts")

def main():
    api_key = os.getenv("ASSEMBLYAI_API_KEY")
    if not api_key:
        raise RuntimeError("ASSEMBLYAI_API_KEY not found")

    aai.settings.api_key = api_key
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    transcriber = aai.Transcriber()

    audio_files = list(AUDIO_DIR.glob("*.wav"))
    print(f"Found {len(audio_files)} audio files.")

    results = []

    for audio_path in audio_files:
        config = aai.TranscriptionConfig(
            language_code="hi",
            punctuate=True,
            format_text=True
        )

        start_time = time.time()
        transcript = transcriber.transcribe(
            str(audio_path),
            config=config
        )
        latency = time.time() - start_time

        text = ""
        if transcript.status == aai.TranscriptStatus.completed:
            text = transcript.text
        else:
            print(f"Failed for {audio_path.name}: {transcript.status}")

        results.append({
            "file": audio_path.name,
            "text": text.strip(),
            "latency_sec": round(latency, 3)
        })

        print(f"Transcribed {audio_path.name} | {latency:.2f}s")

    output_file = OUTPUT_DIR / "assemblyai.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\nSaved AssemblyAI results to {output_file}")

if __name__ == "__main__":
    main()
