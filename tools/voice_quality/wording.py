"""Local Qwen3-ASR checks for the saved sentence audio."""
from difflib import SequenceMatcher
import io, json, re, sqlite3, urllib.request, uuid
import soundfile as sf
from scipy.signal import resample_poly
from .qwen import AudioWorker, hash_file
from .speakers import SAMPLE_RATE, read_snapshot

def words(text:str)->list[str]:
    text = re.sub(r'\[[^\]]+\]', ' ', text).casefold().replace('?', "'")
    text = re.sub(r'\b(mr|mrs|dr|prof)\b', lambda m: {
        'mr':'mister', 'mrs':'missus', 'dr':'doctor', 'prof':'professor'}[m[1]], text)
    text = re.sub(r"\b(d'you|c'mon|dunno)\b", lambda m: {
        "d'you":"do you", "c'mon":"come on", "dunno":"don't know"}[m[1]], text)
    text = re.sub(r"(\w+)'(ve|re|ll|m)\b", lambda m: m[1] + ' ' + {
        've':'have', 're':'are', 'll':'will', 'm':'am'}[m[2]], text)
    text = re.sub(r"\b(he|she|it|that|what|there|who)'s\b", r'\1 is', text)
    text = re.sub(r"(\w+)n't\b", r'\1 not', text)
    text = re.sub(r'\b(ca|wo|sha) not\b', lambda m: {
        'ca':'can', 'wo':'will', 'sha':'shall'}[m[1]] + ' not', text)
    return re.findall(r"[^\W_]+(?:'[^\W_]+)*", text)

def differences(text:str, heard:str)->list[tuple[str,str]]:
    expected, actual = words(text), words(heard)
    def joined(tokens):
        return ''.join(tokens).replace("'", '')
    if joined(expected) == joined(actual):
        return []
    changes = []
    for tag, i, j, a, b in SequenceMatcher(None, expected, actual, autojunk=False).get_opcodes():
        left, right = expected[i:j], actual[a:b]
        if tag != 'equal' and joined(left) != joined(right):
            changes.append((' '.join(left), ' '.join(right)))
    return changes

def wording_flags(text:str, transcribe)->dict:
    readings = [transcribe(1000)]
    changes = differences(text, readings[0])
    spaced = re.search(r'\b[A-Z](?:\s+[A-Z]){1,}\b', text)
    reasons = ['spaced_capitals'] if spaced else []
    if not changes:
        return dict(readings=readings, differences=[], reasons=reasons)
    readings.extend(transcribe(speed) for speed in (925, 1055))
    repeats = [differences(text, reading) for reading in readings[1:]]
    consistent = [pair for pair in changes if all(pair in check for check in repeats)]
    if consistent:
        reasons.append('wording_repeated')
    elif any(repeats):
        reasons.append('wording_uncertain')
    if not readings[0]:
        reasons.append('no_transcript')
    return dict(readings=readings, differences=changes, reasons=reasons)

class Transcriber(AudioWorker):
    def __enter__(self):
        self.fingerprint = ':'.join((hash_file(self.model_path), hash_file(self.server_path), self.backend, 'en-v1'))
        self.cache = sqlite3.connect(self.output / 'transcripts.sqlite3')
        try:
            self.cache.execute('CREATE TABLE IF NOT EXISTS transcripts (key TEXT PRIMARY KEY, text TEXT)')
            return self
        except BaseException:
            self.cache.close()
            raise

    def __exit__(self, *_):
        try:
            self.close()
        finally:
            self.cache.close()

    def transcribe(self, sentence, digest:str, speed:int)->str:
        key = f'{self.fingerprint}:{digest}:{speed}'
        cached = self.cache.execute('SELECT text FROM transcripts WHERE key=?', (key,)).fetchone()
        if cached:
            return cached[0]
        if self.process is None:
            self.start('qwen3_asr', 'asr')
        audio, actual = read_snapshot(sentence.path)
        if actual != digest:
            raise ValueError('voice_review_changed_files')
        if speed != 1000:
            audio = resample_poly(audio, 1000, speed)
        buffer = io.BytesIO()
        sf.write(buffer, audio, SAMPLE_RATE, format='WAV', subtype='PCM_16')
        boundary = uuid.uuid4().hex
        fields = {'model':'neighbor-review', 'language':'en'}
        body = b''.join(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode()
            for name, value in fields.items())
        body += f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="sentence.wav"\r\nContent-Type: audio/wav\r\n\r\n'.encode()
        body += buffer.getvalue() + f'\r\n--{boundary}--\r\n'.encode()
        request = urllib.request.Request(self.url + '/v1/audio/transcriptions', data=body,
            headers={'Content-Type':f'multipart/form-data; boundary={boundary}'})
        with self.opener.open(request, timeout=90) as response:
            heard = json.load(response)['text'].strip()
        if heard:
            self.cache.execute('INSERT OR REPLACE INTO transcripts VALUES (?,?)', (key, heard))
            self.cache.commit()
        return heard
