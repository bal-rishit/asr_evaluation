import json
from pathlib import Path
from normalize_text import normalize_text

INPUT_DIR = Path("results/transcripts")
OUTPUT_DIR = Path("results/transcripts_normalized")

ASR_FILES = [
    "faster_whisper.json",
    "deepgram.json",
    "google.json",
    "assemblyai.json"
]

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for filename in ASR_FILES:
        input_path = INPUT_DIR / filename
        output_path = OUTPUT_DIR / filename

        if not input_path.exists():
            print(f"Skipping missing file: {filename}")
            continue

        with open(input_path, encoding="utf-8") as f:
            data = json.load(f)

        normalized_data = []

        for item in data:
            normalized_text = normalize_text(item.get("text", ""))

            normalized_item = {
                **item,
                "text": normalized_text
            }

            normalized_data.append(normalized_item)

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(normalized_data, f, indent=2, ensure_ascii=False)

        print(f"Normalized → {output_path}")

    print("\nAll transcripts normalized successfully.")

if __name__ == "__main__":
    main()
