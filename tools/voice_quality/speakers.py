from pathlib import Path
import hashlib, io, math, tempfile
import numpy as np

SAMPLE_RATE = 16000

def read_snapshot(path:Path)->tuple[np.ndarray, str]:
    import soundfile as sf
    from scipy.signal import resample_poly
    raw = path.read_bytes()
    audio, rate = sf.read(io.BytesIO(raw), dtype='float32', always_2d=True)
    audio = audio.mean(axis=1)
    if rate != SAMPLE_RATE:
        divisor = math.gcd(rate, SAMPLE_RATE)
        audio = resample_poly(audio, SAMPLE_RATE // divisor, rate // divisor)
    if not len(audio) or not np.isfinite(audio).all():
        raise ValueError('voice_review_invalid_audio')
    return np.asarray(audio, dtype=np.float32), hashlib.sha256(raw).hexdigest()

def normalized(vector:np.ndarray)->np.ndarray:
    return vector / max(float(np.linalg.norm(vector)), 1e-12)

def cache_vector(path:Path, vector:np.ndarray)->None:
    # Separate temporary names allow independent analysis jobs to populate the same cache safely.
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name, suffix='.tmp', delete=False) as stream:
        temporary = Path(stream.name)
        np.save(stream, vector, allow_pickle=False)
    try:
        try:
            temporary.replace(path)
        except PermissionError:
            # Windows can reject replacing the destination while another writer publishes the same content hash.
            if not path.is_file():
                raise
    finally:
        temporary.unlink(missing_ok=True)

class SpeakerEncoder:
    def __init__(self, model:Path, cache:Path, threads:int=2)->None:
        import onnxruntime as ort
        import torch
        import torchaudio.compliance.kaldi as kaldi
        self.torch = torch
        self.kaldi = kaldi
        torch.set_num_threads(threads)
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.model = ort.InferenceSession(str(model), sess_options=options, providers=['CPUExecutionProvider'])
        self.model_sha256 = hashlib.sha256(model.read_bytes()).hexdigest()
        self.cache = cache
        cache.mkdir(parents=True, exist_ok=True)
        self.input = self.model.get_inputs()[0].name
        self.output = self.model.get_outputs()[0].name
        dimension = self.model.get_outputs()[0].shape[-1]
        if not isinstance(dimension, int):
            raise ValueError('voice_review_invalid_dimension')
        self.dimension = dimension

    def encode(self, audio:np.ndarray, digest:str='')->np.ndarray:
        path = self.cache / f'{self.model_sha256[:16]}-{digest}.npy' if digest else None
        if path is not None and path.exists():
            try:
                cached = np.load(path, allow_pickle=False)
                if cached.shape == (self.dimension,) and np.isfinite(cached).all():
                    return cached
            except (OSError, ValueError):
                pass
        if len(audio) < SAMPLE_RATE // 10 or float(np.sqrt(np.mean(audio ** 2))) < 1e-5:
            return np.zeros(self.dimension, dtype=np.float32)
        waveform = self.torch.from_numpy(audio.copy()).unsqueeze(0) * 32768
        features = self.kaldi.fbank(waveform, num_mel_bins=80, frame_length=25, frame_shift=10,
            dither=0.0, sample_frequency=SAMPLE_RATE, window_type='hamming', use_energy=False)
        features -= features.mean(dim=0)
        vector = self.model.run([self.output], {self.input: features.unsqueeze(0).numpy()})[0].reshape(-1)
        if vector.shape != (self.dimension,) or not np.isfinite(vector).all():
            raise ValueError('voice_review_invalid_model_output')
        vector = normalized(vector)
        if path is not None:
            cache_vector(path, vector)
        return vector

    def reference_profile(self, audio:np.ndarray)->np.ndarray:
        vectors = [self.encode(audio)]
        for start in range(0, max(0, len(audio) - 3 * SAMPLE_RATE + 1), 3 * SAMPLE_RATE):
            chunk = audio[start:start + 4 * SAMPLE_RATE]
            if float(np.sqrt(np.mean(chunk ** 2))) > 0.005:
                vectors.append(self.encode(chunk))
        profile = normalized(np.mean(vectors, axis=0))
        if float(np.linalg.norm(profile)) < 0.5:
            raise ValueError('voice_review_insufficient_reference')
        return profile

class SpeechActivity:
    def __init__(self, model:Path)->None:
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.model = ort.InferenceSession(str(model), sess_options=options, providers=['CPUExecutionProvider'])

    def seconds(self, audio:np.ndarray)->float:
        state = np.zeros((2, 1, 128), dtype=np.float32)
        context = np.zeros((1, 64), dtype=np.float32)
        speaking = 0.0
        for start in range(0, len(audio), 512):
            samples = audio[start:start + 512]
            chunk = np.zeros((1, 512), dtype=np.float32)
            chunk[0, :len(samples)] = samples
            features = np.concatenate((context, chunk), axis=1)
            probability, state = self.model.run(None, dict(input=features, state=state,
                sr=np.array(SAMPLE_RATE, dtype=np.int64)))
            if float(probability.reshape(-1)[0]) >= 0.5:
                speaking += len(samples) / SAMPLE_RATE
            context = features[:, -64:]
        return speaking
