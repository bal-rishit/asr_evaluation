import re
import unicodedata

# Digits to spoken English words (extend if needed)
DIGIT_TO_WORD = {
    "0": "zero",
    "1": "one",
    "2": "two",
    "3": "three",
    "4": "four",
    "5": "five",
    "6": "six",
    "7": "seven",
    "8": "eight",
    "9": "nine",
    "10": "ten"
}

def normalize_digits_to_words(text: str) -> str:
    """
    Convert numeric digits to spoken English words.
    Example: '10 din' -> 'ten din'
    """
    for digit, word in DIGIT_TO_WORD.items():
        text = re.sub(rf"\b{digit}\b", word, text)
    return text

def normalize_text(text: str) -> str:
    """
    Final normalization pipeline for ASR evaluation.
    """
    if not text:
        return ""

    # 1. Unicode normalization (critical)
    text = unicodedata.normalize("NFKC", text)

    # 2. Lowercase (affects English only)
    text = text.lower()

    # 3. Normalize digits to spoken words
    text = normalize_digits_to_words(text)

    # 4. Remove punctuation
    # Keep:
    # - English letters
    # - Digits (already converted)
    # - Devanagari block (\u0900-\u097F)
    text = re.sub(r"[^\w\s\u0900-\u097F]", "", text)

    # 5. Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text
