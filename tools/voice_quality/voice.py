"""Speaker screening for the dashboard, using the installed local models."""
import os
from pathlib import Path
import re
import numpy as np
from .neighbors import analyze_neighbors
from .qwen import hash_file
from .speakers import SAMPLE_RATE, SpeakerEncoder, SpeechActivity, cache_vector, normalized, read_snapshot

class XttsEncoder(SpeakerEncoder):
    """Use only the XTTS speaker network. Do not initialize a TTS engine."""
    def __init__(self, model:Path, cache:Path, device:str):
        import torch
        from TTS.encoder.models.resnet import ResNetSpeakerEncoder
        from TTS.tts.models.xtts import XttsAudioConfig, XttsArgs
        from TTS.config.shared_configs import BaseDatasetConfig
        self.torch = torch
        self.device = 'cuda' if device == 'cuda' and torch.cuda.is_available() else 'cpu'
        self.cache = cache
        cache.mkdir(parents=True, exist_ok=True)
        self.model_sha256 = hash_file(model)
        config = dict(fft_size=512, win_length=400, hop_length=160, sample_rate=SAMPLE_RATE,
            preemphasis=0.97, num_mels=64)
        self.model = ResNetSpeakerEncoder(input_dim=64, proj_dim=512, log_input=True,
            use_torch_spec=True, audio_config=config)
        # The installed Coqui package exposes the classes under newer module names.
        configs = [(XttsAudioConfig, 'TTS.tts.models.xtts.XttsAudioConfig'),
            (XttsArgs, 'TTS.tts.models.xtts.XttsArgs'),
            (BaseDatasetConfig, 'TTS.config.shared_configs.BaseDatasetConfig')]
        with torch.serialization.safe_globals(configs):
            weights = torch.load(model, map_location='cpu', weights_only=True, mmap=True)
        prefix = 'hifigan_decoder.speaker_encoder.'
        self.model.load_state_dict({k[len(prefix):]:v for k,v in weights['model'].items() if k.startswith(prefix)})
        self.model.eval().to(self.device)

    def encode(self, audio:np.ndarray, digest:str='')->np.ndarray:
        path = self.cache / f'{self.model_sha256[:16]}-{digest}.npy' if digest else None
        if path and path.exists():
            vector = np.load(path, allow_pickle=False)
            if vector.shape == (512,) and np.isfinite(vector).all():
                return vector
        with self.torch.inference_mode():
            waveform = self.torch.as_tensor(audio, device=self.device)[None, None, :]
            vector = self.model(waveform, l2_norm=True).cpu().numpy()[0]
        if not np.isfinite(vector).all():
            raise ValueError('voice_review_invalid_model_output')
        if path:
            cache_vector(path, vector)
        return vector

def speaker_model(models:Path, cache:Path, device:str):
    onnx = next((models / 'quality-review').rglob('voxceleb_resnet34.onnx'), None)
    if onnx:
        return SpeakerEncoder(onnx, cache)
    checkpoint = next((models / 'tts' / 'models--coqui--XTTS-v2').rglob('model.pth'), None)
    if checkpoint is None:
        raise ValueError('review_missing_speaker')
    return XttsEncoder(checkpoint, cache, device)

def check_voice(sentences, rows, models, cache, device, progress):
    encoder = speaker_model(models, cache, device)
    vad = next((models / 'quality-review').rglob('silero_vad.onnx'), None)
    activity = SpeechActivity(vad) if vad else None
    groups = [os.path.normcase(sentence.voice) for sentence in sentences]
    profiles = {}
    for voice in set(groups):
        if voice and Path(voice).is_file():
            profiles[voice] = encoder.reference_profile(read_snapshot(Path(voice))[0])
    vectors, openings, eligible = [], [], []
    xtts = isinstance(encoder, XttsEncoder)
    width = 4 * SAMPLE_RATE
    for index, (sentence, row) in enumerate(zip(sentences, rows)):
        progress(index, len(rows), 'review_voice')
        usable = (2.5 <= row['duration'] <= 30 and not sentence.mixed_voices
            and not re.search(r'([a-zA-Z])\1{4,}', sentence.text))
        if usable:
            audio, digest = read_snapshot(sentence.path)
            if digest != row['sha256']:
                raise ValueError('voice_review_changed_files')
            usable = np.sqrt(np.mean(audio ** 2)) >= 1e-4
            if usable and activity:
                usable = activity.seconds(audio) >= max(1.5, row['duration'] / 2)
        eligible.append(bool(usable))
        if not usable:
            vectors.append(None)
            openings.append(None)
            row['cautions'].append('voice_ineligible')
            continue
        opening = encoder.encode(audio[:width], digest + '-opening')
        openings.append(opening)
        vectors.append(opening if xtts else encoder.encode(audio, digest))
    if not any(eligible):
        return
    zero = np.zeros_like(next(v for v in vectors if v is not None))
    embeddings = np.stack([v if v is not None else zero for v in vectors])
    totals = {}
    for group, opening in zip(groups, openings):
        if opening is not None:
            totals.setdefault(group, np.zeros_like(zero))
            totals[group] += opening
    centers = {group:normalized(total) for group, total in totals.items()}
    def reference(index):
        profile = profiles.get(groups[index])
        return float(np.clip(embeddings[index] @ profile, -1, 1)) if profile is not None else None
    neighbors = analyze_neighbors(embeddings, reference, groups, eligible)['sentences']
    for index, (sentence, row, result) in enumerate(zip(sentences, rows, neighbors)):
        if not eligible[index]:
            continue
        progress(index, len(rows), 'review_windows')
        center = centers[groups[index]]
        profile = profiles.get(groups[index])
        row['neighbor'] = result
        row['speaker_model'] = 'xtts' if xtts else 'wespeaker'
        row['opening_score'] = float(openings[index] @ center)
        row['reference_score'] = float(openings[index] @ profile) if profile is not None else None
        if profile is None:
            row['cautions'].append('no_reference')
        # XTTS opening thresholds are provisional. WeSpeaker uses its own
        # neighbor rules and a lower screening threshold for short segments.
        threshold = 0.69 if xtts else 0.50
        suspect = (result['candidate'] or row['opening_score'] < threshold
            or (row['reference_score'] is not None and row['reference_score'] < (0.61 if xtts else 0.50)))
        if not suspect:
            continue
        audio, digest = read_snapshot(sentence.path)
        if digest != row['sha256']:
            raise ValueError('voice_review_changed_files')
        whole = encoder.encode(audio, digest)
        row['whole_score'] = float(whole @ center)
        size = 2 * SAMPLE_RATE
        offsets = list(range(0, len(audio) - size, SAMPLE_RATE)) + [len(audio) - size]
        windows = []
        for offset in offsets:
            segment = audio[offset:offset + size]
            if np.sqrt(np.mean(segment ** 2)) < 1e-4 or (activity and activity.seconds(segment) < 1):
                continue
            score = encoder.encode(segment, f'{digest}-{offset}') @ center
            windows.append(dict(start=offset / SAMPLE_RATE, score=float(score)))
        row['windows'] = windows
        row['window_threshold'] = threshold
        if windows and max(w['score'] for w in windows) < threshold:
            row['reasons'].append('voice_sustained')
        elif any(w['score'] < threshold - 0.10 for w in windows):
            row['reasons'].append('voice_partial')
        elif result['candidate']:
            row['reasons'].append('voice_sustained')
