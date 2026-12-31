import csv
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch
import torchaudio.compliance.kaldi as kaldi
from scipy.signal import resample_poly


ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
SESSION = next((ROOT / 'tmp').glob('proc-SESSION_ID/*/__saved*.json'))
BLOCKS = json.loads(SESSION.read_text(encoding='utf-8'))['blocks']
ROWS = json.loads((OUT / 'sentences.json').read_text(encoding='utf-8'))
ROWS.sort(key=lambda row: (row['block'], row['sentence']))
torch.set_num_threads(2)
options = ort.SessionOptions()
options.intra_op_num_threads = 2
options.inter_op_num_threads = 1
model = ort.InferenceSession(
    str(ROOT / 'models/quality-review/wespeaker-voxceleb-resnet34/voxceleb_resnet34.onnx'),
    sess_options=options,
    providers=['CPUExecutionProvider'],
)


def normalized(vector):
    return vector / max(float(np.linalg.norm(vector)), 1e-12)


def load_audio(path, start=0, seconds=None):
    with sf.SoundFile(path) as stream:
        stream.seek(min(round(start * stream.samplerate), len(stream)))
        audio = stream.read(
            frames=-1 if seconds is None else round(seconds * stream.samplerate),
            dtype='float32', always_2d=True,
        ).mean(axis=1)
        rate = stream.samplerate
    if rate != 16000:
        divisor = np.gcd(rate, 16000)
        audio = resample_poly(audio, 16000 // divisor, rate // divisor)
    return np.asarray(audio, dtype=np.float32)


def embed(audio):
    waveform = torch.from_numpy(audio.copy()).unsqueeze(0) * 32768
    features = kaldi.fbank(
        waveform, num_mel_bins=80, frame_length=25, frame_shift=10,
        dither=0.0, sample_frequency=16000, window_type='hamming', use_energy=False,
    )
    features -= features.mean(dim=0)
    return normalized(model.run(['embs'], {'feats': features.unsqueeze(0).numpy()})[0].reshape(-1))


def main():
    voice = next((ROOT / 'voices/__sessions/voice-SESSION_ID/eng').glob('sf-1.wav'))
    reference_audio = load_audio(voice)
    references = [embed(reference_audio)]
    for start in range(0, len(reference_audio) - 48000 + 1, 48000):
        chunk = reference_audio[start:start + 64000]
        if np.sqrt(np.mean(chunk ** 2)) > 0.005:
            references.append(embed(chunk))
    centroid = normalized(np.mean(references, axis=0))
    reference_matrix = np.stack(references)
    embeddings = []
    results = []
    started = time.monotonic()
    fields = ['block', 'sentence', 'part', 'start', 'end', 'duration', 'words', 'wpm',
              'reference_cosine', 'best_reference_cosine', 'window_min_cosine']
    with (OUT / 'voice_scores.csv').open('w', encoding='utf-8', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        for index, row in enumerate(ROWS):
            path = SESSION.parent / 'chapters/sentences' / BLOCKS[row['block']]['id'] / f"{row['sentence']}.flac"
            duration = sf.info(path).duration
            starts = [0] if duration <= 18 else [0, duration / 2 - 4, max(0, duration - 8)]
            vectors = [embed(load_audio(path, start, min(duration, 12) if duration <= 18 else 8)) for start in starts]
            vector = normalized(np.mean(vectors, axis=0))
            embeddings.append(vector)
            result = {key: row[key] for key in fields if key in row}
            result.update(
                reference_cosine=round(float(vector @ centroid), 5),
                best_reference_cosine=round(float(np.max(reference_matrix @ vector)), 5),
                window_min_cosine=round(min(float(v @ centroid) for v in vectors), 5),
            )
            results.append(result)
            writer.writerow(result)
            if (index + 1) % 100 == 0 or index + 1 == len(ROWS):
                output.flush()
                elapsed = time.monotonic() - started
                print(json.dumps({'done': index + 1, 'total': len(ROWS), 'elapsed_seconds': round(elapsed),
                                  'remaining_minutes': round(elapsed / (index + 1) * (len(ROWS) - index - 1) / 60, 1)}), flush=True)
    matrix = np.stack(embeddings)
    np.savez_compressed(OUT / 'speaker_embeddings.npz', sentences=matrix, reference=centroid,
                        reference_chunks=reference_matrix)
    generated_center = normalized(np.median(matrix, axis=0))
    for row, vector in zip(results, matrix):
        row['narrator_cosine'] = round(float(vector @ generated_center), 5)
    (OUT / 'voice_results.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
    print('COMPLETE', flush=True)


if __name__ == '__main__':
    main()
