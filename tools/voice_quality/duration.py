"""Check sentence headers before assembling chapters or running speech models."""
import re
from pathlib import Path
from statistics import median

def letters(text:str)->int:
    spoken = re.sub(r'\[[^\]]+\]', '', text)
    return sum(1 if char.isalpha() else 4 if char.isdigit() else 0 for char in spoken)

def duration_flags(samples:list[tuple[str, float]])->dict[int, str]:
    # Use the same length limits as check_audiobook_hallucinations, with a
    # per-chapter baseline available before the first export.
    sizes = [letters(text) for text, _ in samples]
    rates = [duration / size for size, (_, duration) in zip(sizes, samples) if size >= 20 and duration > 0]
    rate = median(rates) if len(rates) >= 20 else None
    flags = {}
    for index, (size, (_, duration)) in enumerate(zip(sizes, samples)):
        if not size:
            continue
        longest = rate * size * 2 + 1.5 if rate is not None else size * 0.25 + 4
        shortest = max(0.1, rate * size * 0.35) if rate is not None and size >= 20 else 0.1
        if duration > longest:
            flags[index] = 'too_long'
        elif duration < shortest:
            flags[index] = 'too_short'
    return flags

def chapter_warnings(directory:Path, sentences:list[str], extension:str)->dict[int, str]:
    import soundfile as sf
    samples = []
    indices = []
    for index, text in enumerate(sentences):
        path = directory / f'{index}.{extension}'
        if path.is_file() and letters(text):
            samples.append((text, sf.info(path).duration))
            indices.append(index)
    return {indices[index]: reason for index, reason in duration_flags(samples).items()}
