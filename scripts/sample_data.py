from pathlib import Path
import random
import shutil

AUDIO_DIR = Path("data/audio")
SAMPLED_DIR = Path("data/sampled_audio")
SAMPLE_SIZE = 250
SEED = 42

def main():
    random.seed(SEED)
    SAMPLED_DIR.mkdir(parents=True, exist_ok=True)

    audio_files = list(AUDIO_DIR.glob("*"))
    print(f"Total audio files found: {len(audio_files)}")

    if len(audio_files) < SAMPLE_SIZE:
        raise ValueError("Not enough audio files to sample from.")

    sampled_files = random.sample(audio_files, SAMPLE_SIZE)

    for audio in sampled_files:
        shutil.copy(audio, SAMPLED_DIR / audio.name)

    print(f"Sampled {len(sampled_files)} audio files.")

if __name__ == "__main__":
    main()
