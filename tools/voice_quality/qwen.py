"""Local audio.cpp Qwen-Audio-Jev pair verification with content-addressed inputs."""
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import hashlib, json, math, os, re, socket, sqlite3, subprocess, tempfile, time, urllib.error, urllib.request, uuid
import numpy as np
from .speakers import SAMPLE_RATE, SpeechActivity, read_snapshot

QUESTION = 'Are audio_0 and audio_1 spoken by the same person?'
OPTIONS = dict(decision_type='noul', question_id='q1',
    criteria=json.dumps({'true': 'Same speaker.', 'false': 'Different speakers.'}),
    audio_roles=json.dumps(['reference', 'comparison']))
PREPROCESSING = 'mono-16000-pcm16-v1'

def hash_file(path:Path)->str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1048576), b''):
            digest.update(chunk)
    return digest.hexdigest()

@dataclass(frozen=True)
class PreparedClip:
    source:str
    source_sha256:str
    wav:str
    wav_sha256:str
    duration:float
    speech_seconds:float|None
    eligible:bool
    cautions:tuple[str, ...]

def prepare_clip(path:Path, directory:Path, activity:SpeechActivity|None=None, text:str='', mixed_voices:bool=False, reference:bool=False, maximum_seconds:float=30.0)->PreparedClip:
    import soundfile as sf
    audio, digest = read_snapshot(path)
    if reference:
        audio = audio[:10 * SAMPLE_RATE]
    duration = len(audio) / SAMPLE_RATE
    cautions = []
    if duration < 2.5:
        cautions.append('very_short_speech')
    if duration > maximum_seconds:
        cautions.append('clip_exceeds_full_sentence_limit')
    if float(np.sqrt(np.mean(audio ** 2))) < 1e-4:
        cautions.append('silence_or_very_quiet_audio')
    if re.search(r'([a-z])\1{4,}', text, re.IGNORECASE):
        cautions.append('extended_vocalization_or_scream')
    if mixed_voices:
        cautions.append('declared_mixed_voices')
    speaking = activity.seconds(audio) if activity is not None else None
    if speaking is not None and speaking < max(1.5, duration * 0.5):
        cautions.append('limited_speech_or_silence')
    directory.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(f'{PREPROCESSING}:{digest}:{reference}'.encode()).hexdigest()
    wav = directory / f'{key}.wav'
    # Each input is a snapshot, so an editor changing the original cannot mix versions within a run.
    with tempfile.NamedTemporaryFile(dir=directory, suffix='.wav', delete=False) as stream:
        temporary = Path(stream.name)
    try:
        sf.write(temporary, audio, SAMPLE_RATE, format='WAV', subtype='PCM_16')
        if not wav.is_file() or hash_file(wav) != hash_file(temporary):
            temporary.replace(wav)
    finally:
        temporary.unlink(missing_ok=True)
    return PreparedClip(str(path.resolve()), digest, str(wav.resolve()), hash_file(wav), duration, speaking, not cautions, tuple(cautions))

class AudioWorker:
    def __init__(self, server:Path, model:Path, output:Path, backend:str, threads:int=2)->None:
        self.server_path = server.resolve()
        self.model_path = model.resolve()
        self.output = output.resolve()
        self.output.mkdir(parents=True, exist_ok=True)
        self.backend = backend
        self.threads = threads
        self.process:subprocess.Popen|None = None
        self.log:Any = None
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def start(self, family:str, task:str)->None:
        run = self.output / f'server-run-{uuid.uuid4().hex}'
        run.mkdir()
        with socket.socket() as probe:
            probe.bind(('127.0.0.1', 0))
            port = probe.getsockname()[1]
        self.url = f'http://127.0.0.1:{port}'
        config = dict(host='127.0.0.1', port=port, backend=self.backend, threads=self.threads, lazy_load=False,
            models=[dict(id='neighbor-review', family=family, path=str(self.model_path), task=task, mode='offline')])
        config_path = run / 'server.json'
        config_path.write_text(json.dumps(config, indent=2), encoding='utf-8')
        self.log = (run / 'server.log').open('w', encoding='utf-8')
        self.process = subprocess.Popen([str(self.server_path), '--config', str(config_path), '--no-ui'],
            cwd=self.server_path.parent, stdin=subprocess.DEVNULL, stdout=self.log, stderr=subprocess.STDOUT,
            creationflags=0x08000000 if os.name == 'nt' else 0)
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError('qwen_neighbor_server_exited')
            try:
                with self.opener.open(self.url + '/health', timeout=2) as response:
                    if response.status == 200:
                        return
            except (OSError, urllib.error.URLError):
                time.sleep(0.25)
        raise RuntimeError('qwen_neighbor_startup_timeout')

    def close(self)->None:
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=15)
        if self.log is not None:
            self.log.close()

class QwenPairs(AudioWorker):
    def __init__(self, server:Path, model:Path, output:Path, backend:str='vulkan', threads:int=8, timeout:float=180.0)->None:
        if backend not in ('cpu', 'vulkan') or threads < 1 or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError('qwen_neighbor_invalid_runtime')
        super().__init__(server, model, output, backend, threads)
        self.model_sha256 = hash_file(self.model_path)
        self.runtime_sha256 = hash_file(self.server_path)
        self.timeout = timeout
        self.fingerprint = hashlib.sha256(json.dumps(dict(model=self.model_sha256, runtime=self.runtime_sha256,
            backend=backend, threads=threads, question=QUESTION, options=OPTIONS, preprocessing=PREPROCESSING), sort_keys=True).encode()).hexdigest()
        self.connection:sqlite3.Connection|None = None
        self.history:list[dict[str, Any]] = []
        self.cache_hits = 0
        self.requests = 0

    def __enter__(self)->'QwenPairs':
        try:
            self.connection = sqlite3.connect(self.output / 'pair-cache.sqlite3', timeout=30)
            self.connection.execute('CREATE TABLE IF NOT EXISTS pairs (fingerprint TEXT, left_hash TEXT, right_hash TEXT, score REAL NOT NULL, seconds REAL NOT NULL, PRIMARY KEY(fingerprint,left_hash,right_hash))')
            self.start('qwen_audio_jev', 'cls')
            return self
        except BaseException:
            self.close()
            raise

    def compare(self, left:PreparedClip, right:PreparedClip)->float:
        if self.connection is None:
            raise RuntimeError('qwen_neighbor_not_started')
        # Direction remains part of the key: the classifier is not assumed to be symmetric.
        key = (self.fingerprint, left.wav_sha256, right.wav_sha256)
        cached = self.connection.execute('SELECT score,seconds FROM pairs WHERE fingerprint=? AND left_hash=? AND right_hash=?', key).fetchone()
        hit = cached is not None and math.isfinite(cached[0]) and 0 <= cached[0] <= 1
        if hit:
            score, elapsed = cached
            self.cache_hits += 1
        else:
            if hash_file(Path(left.wav)) != left.wav_sha256 or hash_file(Path(right.wav)) != right.wav_sha256:
                raise RuntimeError('qwen_neighbor_snapshot_changed')
            payload = dict(model='neighbor-review', request=dict(audio=left.wav, voice_ref=right.wav, text=QUESTION, options=OPTIONS))
            request = urllib.request.Request(self.url + '/v1/tasks/run', data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json'})
            started = time.monotonic()
            for attempt in range(3):
                try:
                    with self.opener.open(request, timeout=self.timeout) as response:
                        result = json.load(response)
                    score = float(result['custom_schema_output']['data']['answers']['q1']['noul'])
                    if not math.isfinite(score) or not 0 <= score <= 1:
                        raise ValueError('qwen_neighbor_invalid_probability')
                    break
                except urllib.error.HTTPError:
                    raise
                except (OSError, urllib.error.URLError):
                    if attempt == 2 or self.process is None or self.process.poll() is not None:
                        raise
                    time.sleep(1)
                except (KeyError, TypeError):
                    raise ValueError('qwen_neighbor_invalid_probability') from None
            elapsed = time.monotonic() - started
            self.requests += 1
            self.connection.execute('INSERT OR REPLACE INTO pairs VALUES (?,?,?,?,?)', (*key, score, elapsed))
            self.connection.commit()
        self.history.append(dict(left_source=left.source, right_source=right.source, left_sha256=left.source_sha256,
            right_sha256=right.source_sha256, left_wav_sha256=left.wav_sha256, right_wav_sha256=right.wav_sha256,
            score=float(score), cache_hit=hit, inference_seconds=float(elapsed)))
        return float(score)

    def close(self)->None:
        super().close()
        if self.connection is not None:
            self.connection.close()
            self.connection = None

    def __exit__(self, *error:Any)->None:
        self.close()

    def metadata(self)->dict[str, Any]:
        return dict(model_sha256=self.model_sha256, runtime_sha256=self.runtime_sha256, cache_fingerprint=self.fingerprint,
            backend=self.backend, requests=self.requests, cache_hits=self.cache_hits, question=QUESTION, preprocessing=PREPROCESSING)
