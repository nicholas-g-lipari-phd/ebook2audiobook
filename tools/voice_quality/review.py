"""Read-only review of the current sentence files."""
from contextlib import closing
from hashlib import md5
from pathlib import Path
import json, os, re, sqlite3, subprocess, time, uuid
import soundfile as sf
from ..check_audiobook_voice_changes import load_sentences, read_cues, timestamp, verify_export, write_reports
from .duration import duration_flags
from .qwen import hash_file
from .voice import check_voice
from .wording import Transcriber, wording_flags

def session_files(session, audiobook:str):
    if not audiobook:
        raise ValueError('error_no_audiobook_selected')
    selected = Path(audiobook).resolve()
    if selected.parent != Path(session['audiobooks_dir']).resolve() or not selected.is_file():
        raise ValueError('error_no_audiobook_selected')
    stem = selected.stem
    directory = Path(session['session_dir']).resolve()
    process = directory / md5(stem.encode()).hexdigest()
    if not process.is_dir():
        stem = re.sub(r'_part\d+$', '', stem)
        process = directory / md5(stem.encode()).hexdigest()
    if process.resolve().parent != directory:
        raise ValueError('review_missing_session')
    saved = list(process.glob('__saved_*.json')) or list(process.glob('__current_*.db'))
    if len(saved) != 1 or saved[0].resolve().parent != process.resolve():
        raise ValueError('review_missing_session')
    return saved[0], selected.parent, stem

def asr_runtime(installation:Path, device:str):
    models = installation / 'models' / 'tts' / 'audiocpp'
    model = next(models.rglob('qwen3-asr-0.6b-q8_0.gguf'), None)
    binaries = installation / 'lib' / 'classes' / 'tts_engines' / 'venvs' / 'audiocpp'
    servers = sorted(binaries.rglob('audiocpp_server.exe' if os.name == 'nt' else 'audiocpp_server'))
    if not model or not servers:
        raise ValueError('review_missing_asr')
    for backend in (device, 'cpu'):
        server = next((path for path in servers if backend in path.parent.name), None)
        if server:
            return server, model, backend
    return servers[0], model, 'cpu'

def check_wording(sentences, rows, installation, cache, device, progress):
    server, model, backend = asr_runtime(installation, device)
    with Transcriber(server, model, cache, backend) as worker:
        for index, (sentence, row) in enumerate(zip(sentences, rows)):
            progress(index, len(rows), 'review_wording')
            if row['duration'] > 30 or not row['duration']:
                row['cautions'].append('wording_ineligible')
                continue
            result = wording_flags(sentence.text, lambda speed: worker.transcribe(sentence, row['sha256'], speed))
            row['reasons'].extend(result.pop('reasons'))
            row.update(result)

def record_decision(cache:Path, row:dict, decision:str, held_out:bool)->None:
    if decision not in ('accepted', 'rejected'):
        raise ValueError('review_invalid_decision')
    if hash_file(Path(row['path'])) != row['sha256']:
        raise ValueError('voice_review_changed_files')
    with closing(sqlite3.connect(cache / 'listening.sqlite3')) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS decisions (block INTEGER, sentence INTEGER, sha256 TEXT,
            decision TEXT, held_out INTEGER, PRIMARY KEY(block,sentence,sha256))""")
        db.execute('INSERT OR REPLACE INTO decisions VALUES (?,?,?,?,?)',
            (row['block'], row['sentence'], row['sha256'], decision, held_out))

def decisions(cache:Path)->dict:
    path = cache / 'listening.sqlite3'
    if not path.exists():
        return {}
    with closing(sqlite3.connect(path)) as db:
        return {(b,i,digest):dict(decision=label, held_out=bool(held)) for b,i,digest,label,held
            in db.execute('SELECT block,sentence,sha256,decision,held_out FROM decisions')}

def save_listening_cases(cache:Path, rows:list[dict])->None:
    # Keep reserved versions out of the calibration manifest. A later edit
    # must earn its own listening label before it can enter either set.
    labels = decisions(cache)
    cases = {'calibration':[], 'evaluation':[]}
    for row in rows:
        key = row['block'], row['sentence'], row['sha256']
        label = labels.get(key)
        if not label:
            continue
        split = 'evaluation' if label['held_out'] else 'calibration'
        cases[split].append(dict(block=key[0], sentence=key[1], sha256=key[2],
            label='rejected_original' if label['decision'] == 'rejected' else 'accepted_control'))
    for split, items in cases.items():
        temporary = cache / f'{uuid.uuid4().hex}.tmp'
        temporary.write_text(json.dumps(items, indent=2), encoding='utf8')
        temporary.replace(cache / f'{split}-cases.json')

def evaluation_counts(rows:list[dict])->dict:
    evaluation = [row for row in rows if row.get('held_out')]
    return dict(rejected=sum(row['decision'] == 'rejected' for row in evaluation),
        detected=sum(row['decision'] == 'rejected' and row['candidate'] for row in evaluation),
        accepted=sum(row['decision'] == 'accepted' for row in evaluation),
        false_alarms=sum(row['decision'] == 'accepted' and row['candidate'] for row in evaluation))

def run_review(session, audiobook, installation:Path, extension:str, voice:bool, wording:bool, progress):
    saved, exports, stem = session_files(session, audiobook)
    cache = saved.parent / 'quality-review'
    cache.mkdir(exist_ok=True)
    if not cache.resolve().is_relative_to(saved.parent.resolve()):
        raise ValueError('review_missing_session')
    output = cache / uuid.uuid4().hex
    output.mkdir()
    timings = {}
    started = time.monotonic()
    original = hash_file(saved)
    sentences = load_sentences(saved, extension, spoken_only=True)
    rows = []
    for index, sentence in enumerate(sentences):
        progress(index, len(sentences), 'review_duration')
        path = sentence.path.resolve()
        if not path.is_relative_to(saved.parent.resolve()):
            raise ValueError('voice_review_invalid_block_id')
        rows.append(dict(block=sentence.block, sentence=sentence.sentence, path=str(path),
            text=sentence.text, duration=sf.info(path).duration, sha256=hash_file(path), reasons=[],
            cautions=[], mp3_start='', mp3_end='', export_verification='not_checked'))
    for index, reason in duration_flags([(row['text'],row['duration']) for row in rows]).items():
        rows[index]['reasons'].append(reason)
    timings['review_duration'] = time.monotonic() - started
    device = str(session.get('device') or 'cpu').lower()
    if device not in ('cuda', 'vulkan', 'metal', 'cpu'):
        device = 'cpu'
    if voice:
        started = time.monotonic()
        check_voice(sentences, rows, installation / 'models', cache / 'embeddings', device, progress)
        timings['review_voice'] = time.monotonic() - started
    if wording:
        started = time.monotonic()
        check_wording(sentences, rows, installation, cache, device, progress)
        timings['review_wording'] = time.monotonic() - started
    started = time.monotonic()
    cues = read_cues(exports, stem)
    labels = decisions(cache)
    for index, (sentence, row) in enumerate(zip(sentences, rows)):
        progress(index, len(rows), 'review_alignment')
        key = (sentence.block, sentence.sentence)
        row.update(labels.get((*key, row['sha256']), {}))
        row['candidate'] = bool(row['reasons'])
        cue = cues.get(key)
        if not cue or not row['candidate'] or row['duration'] > 30:
            continue
        try:
            verification = verify_export(sentence, row['sha256'], row['duration'], cue)
        except (OSError, subprocess.CalledProcessError):
            row['export_verification'] = 'export_unavailable'
            continue
        row['export_verification'] = verification['reason']
        if verification['verified']:
            start = cue['start'] + verification['shift']
            row.update(mp3_part=cue['part'], mp3_start=timestamp(start), mp3_end=timestamp(start + row['duration']))
    if original != hash_file(saved) or any(hash_file(Path(row['path'])) != row['sha256'] for row in rows):
        raise ValueError('voice_review_changed_files')
    timings['review_alignment'] = time.monotonic() - started
    summary = dict(total=len(rows), candidates=sum(row['candidate'] for row in rows), seconds=timings,
        skipped_voice=sum('voice_ineligible' in row['cautions'] for row in rows),
        skipped_wording=sum('wording_ineligible' in row['cautions'] for row in rows))
    summary['evaluation'] = evaluation_counts(rows)
    save_listening_cases(cache, rows)
    write_reports(output, rows, summary)
    return dict(cache=str(cache), session=session['id'], audiobook=audiobook,
        rows=rows, summary=summary, playlist=str(output / 'candidates.xspf'), report=str(output / 'results.json'))
