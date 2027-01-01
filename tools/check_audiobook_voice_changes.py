"""Read-only, local sentence-neighbor voice review for an existing E2A session."""
import argparse, csv, hashlib, json, os, re, sqlite3, subprocess, sys
import xml.etree.ElementTree as ET
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any
import numpy as np
if __package__:
    from .voice_quality.messages import message
    from .voice_quality.neighbors import NeighborSettings, analyze_neighbors
    from .voice_quality.speakers import SAMPLE_RATE, SpeakerEncoder, SpeechActivity, read_snapshot
else:
    from voice_quality.messages import message
    from voice_quality.neighbors import NeighborSettings, analyze_neighbors
    from voice_quality.speakers import SAMPLE_RATE, SpeakerEncoder, SpeechActivity, read_snapshot

@dataclass(frozen=True)
class Sentence:
    block:int
    sentence:int
    block_id:str
    text:str
    voice:str
    path:Path
    mixed_voices:bool = False

def expected_voices(text:str, block_voice:str, inline_voice:str|None)->tuple[set[str], str|None]:
    voices = set()
    last = 0
    for match in re.finditer(r'\[\s*(?P<close>/)?\s*voice(?:\s*:\s*(?P<value>.*?))?\s*\]', text, re.IGNORECASE | re.DOTALL):
        if re.search(r'\w', re.sub(r'\[[^\]]*\]', '', text[last:match.start()])):
            voices.add(inline_voice or block_voice)
        inline_voice = None if match['close'] else (match['value'] or '').strip()
        last = match.end()
    if re.search(r'\w', re.sub(r'\[[^\]]*\]', '', text[last:])):
        voices.add(inline_voice or block_voice)
    return voices or {inline_voice or block_voice}, inline_voice

def load_sentences(session:Path, extension:str, spoken_only:bool=False)->list[Sentence]:
    if session.suffix.lower() == '.db':
        with closing(sqlite3.connect(session.resolve().as_uri() + '?mode=ro', uri=True)) as connection:
            blocks = []
            for block_id, index, keep, voice in connection.execute('SELECT id, idx, keep, voice FROM blocks ORDER BY idx'):
                sentences = connection.execute('SELECT idx, text FROM sentences WHERE block_id=? ORDER BY idx', (block_id,)).fetchall()
                if sentences and [row[0] for row in sentences] != list(range(len(sentences))):
                    raise ValueError('voice_review_noncontiguous_sentences')
                blocks.append(dict(id=block_id, index=index, keep=keep, voice=voice,
                    sentences=[row[1] for row in sentences]))
            row = connection.execute('SELECT voice FROM stamp WHERE id=1').fetchone()
            default_voice = row[0] if row else ''
    else:
        data = json.loads(session.read_text(encoding='utf-8-sig'))
        blocks = [dict(block, index=index) for index, block in enumerate(data['blocks'])]
        default_voice = data.get('voice') or ''
    result = []
    inline_voice = None
    for block in blocks:
        if not block.get('keep', True):
            continue
        if spoken_only and not block.get('text', ' ').strip():
            continue
        block_id = str(block['id'])
        if PureWindowsPath(block_id).name != block_id or PurePosixPath(block_id).name != block_id or block_id in ('.', '..'):
            raise ValueError('voice_review_invalid_block_id')
        for index, text in enumerate(block.get('sentences', [])):
            if spoken_only and not any(c.isalnum() for c in text):
                continue
            path = session.parent / 'chapters' / 'sentences' / block_id / f'{index}.{extension}'
            if not path.is_file():
                if spoken_only and re.fullmatch(r'\[[^\]]+\]', text.strip()):
                    continue
                raise FileNotFoundError(path)
            voices, inline_voice = expected_voices(str(text), str(block.get('voice') or default_voice), inline_voice)
            mixed = len(voices) > 1
            voice = f'declared-mixed-{block_id}-{index}' if mixed else next(iter(voices))
            result.append(Sentence(block['index'], index, block_id, str(text), voice, path, mixed))
    if not result:
        raise ValueError('voice_review_no_sentences')
    return result

def parse_time(value:str)->float:
    result = 0.0
    for part in value.split(':'):
        result = result * 60 + float(part)
    return result

def timestamp(value:float)->str:
    milliseconds = round(max(0.0, value) * 1000)
    hours, milliseconds = divmod(milliseconds, 3600000)
    minutes, milliseconds = divmod(milliseconds, 60000)
    seconds, milliseconds = divmod(milliseconds, 1000)
    return f'{hours:02d}:{minutes:02d}:{seconds:02d}.{milliseconds:03d}'

def read_cues(directory:Path|None, stem:str|None=None)->dict[tuple[int, int], dict[str, Any]]:
    result = {}
    if directory is None:
        return result
    for subtitles in sorted(directory.glob('*.vtt')):
        if stem and not re.fullmatch(re.escape(stem) + r'(?:_part\d+)?', subtitles.stem):
            continue
        audio = next((subtitles.with_suffix(ext) for ext in ('.mp3', '.m4b', '.flac', '.wav') if subtitles.with_suffix(ext).is_file()), None)
        if audio is None:
            continue
        content = subtitles.read_text(encoding='utf-8-sig').replace('\r\n', '\n')
        for match in re.finditer(r'block (\d+) sentence (\d+)\n([\d:.]+) --> ([\d:.]+)', content):
            block, sentence, start, end = match.groups()
            key = int(block), int(sentence)
            if key in result:
                raise ValueError('voice_review_duplicate_cues')
            result[key] = dict(audio=str(audio.resolve()), part=audio.stem, start=parse_time(start), end=parse_time(end))
    return result

def verify_export(sentence:Sentence, expected_hash:str, duration:float, cue:dict[str, Any])->dict[str, Any]:
    from scipy.signal import correlate
    if abs(cue['end'] - cue['start'] - duration) > 0.025:
        return dict(verified=False, reason='sentence_duration_differs_from_export')
    source, digest = read_snapshot(sentence.path)
    if digest != expected_hash:
        return dict(verified=False, reason='sentence_changed_during_analysis')
    before = max(0.0, cue['start'] - 0.15)
    command = ['ffmpeg', '-nostdin', '-v', 'error', '-ss', str(before), '-i', cue['audio'],
        '-t', str(duration + 0.3), '-ac', '1', '-ar', str(SAMPLE_RATE), '-f', 'f32le', 'pipe:1']
    decoded = subprocess.run(command, check=True, capture_output=True)
    exported = np.frombuffer(decoded.stdout, dtype='<f4')
    if len(exported) < len(source) or np.sum(source ** 2) < 1e-8:
        return dict(verified=False, reason='insufficient_audio_for_alignment')
    dots = correlate(exported, source, mode='valid', method='fft')
    sums = np.concatenate(([0.0], np.cumsum(exported.astype(np.float64) ** 2)))
    energy = sums[len(source):] - sums[:-len(source)]
    scores = dots / np.sqrt(np.maximum(energy * float(np.sum(source.astype(np.float64) ** 2)), 1e-20))
    index = int(np.argmax(scores))
    shift = before + index / SAMPLE_RATE - cue['start']
    verified = float(scores[index]) >= 0.75 and abs(shift) <= 0.15
    return dict(verified=verified, reason='waveform_aligned' if verified else 'export_audio_differs_or_alignment_uncertain',
        correlation=float(scores[index]), shift=shift)

def write_reports(output:Path, rows:list[dict[str, Any]], summary:dict[str, Any])->None:
    (output / 'results.json').write_text(json.dumps(dict(summary=summary, sentences=rows), indent=2), encoding='utf-8')
    fields = ['block', 'sentence', 'duration', 'speech_seconds', 'previous_score', 'next_score', 'bridge_score',
        'reference_score', 'reference_checked', 'reference_check_reasons', 'trusted_context_index',
        'trusted_context_score', 'eligible', 'candidate', 'reasons', 'cautions', 'mp3_part', 'mp3_start',
        'mp3_end', 'export_verification', 'sha256', 'stale', 'path']
    for name, selected in (('all-sentences.csv', rows), ('candidates.csv', [row for row in rows if row['candidate']])):
        with (output / name).open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
            writer.writeheader()
            for row in selected:
                writer.writerow({key: '; '.join(value) if isinstance(value, list) else value for key, value in row.items() if key in fields})
    playlist = ET.Element('playlist', version='1', xmlns='http://xspf.org/ns/0/')
    ET.SubElement(playlist, 'title').text = message('voice_review_playlist_title')
    tracks = ET.SubElement(playlist, 'trackList')
    for row in rows:
        if not row['candidate'] or row.get('stale', False):
            continue
        track = ET.SubElement(tracks, 'track')
        ET.SubElement(track, 'location').text = Path(row['path']).resolve().as_uri()
        title = message('voice_review_track_title', block=row['block'], sentence=row['sentence'], reasons=', '.join(row['reasons']))
        if row.get('mp3_start'):
            title = f"{row['mp3_part']} | {row['mp3_start']} | {title}"
        ET.SubElement(track, 'title').text = title
        ET.SubElement(track, 'duration').text = str(round(row['duration'] * 1000))
    ET.indent(playlist)
    ET.ElementTree(playlist).write(output / 'candidates.xspf', encoding='utf-8', xml_declaration=True)

def main()->int:
    parser = argparse.ArgumentParser(description=message('voice_review_description'))
    parser.add_argument('--session', type=Path, required=True, help=message('voice_review_session_help'))
    parser.add_argument('--reference', type=Path, required=True, help=message('voice_review_reference_help'))
    parser.add_argument('--speaker-model', type=Path, required=True, help=message('voice_review_model_help'))
    parser.add_argument('--vad-model', type=Path, help=message('voice_review_vad_help'))
    parser.add_argument('--audiobooks', type=Path, help=message('voice_review_exports_help'))
    parser.add_argument('--output', type=Path, required=True, help=message('voice_review_output_help'))
    parser.add_argument('--audio-format', default='flac', help=message('voice_review_format_help'))
    parser.add_argument('--anchor-interval', type=int, default=50, help=message('voice_review_anchor_help'))
    parser.add_argument('--edge-threshold', type=float, default=0.60, help=message('voice_review_edge_help'))
    parser.add_argument('--bridge-threshold', type=float, default=0.80, help=message('voice_review_bridge_help'))
    parser.add_argument('--reference-threshold', type=float, default=0.50, help=message('voice_review_reference_threshold_help'))
    parser.add_argument('--threads', type=int, default=2, help=message('voice_review_threads_help'))
    parser.add_argument('--limit', type=int, help=message('voice_review_limit_help'))
    args = parser.parse_args()
    if not re.fullmatch(r'[a-zA-Z0-9]+', args.audio_format) or args.threads < 1 or (args.limit is not None and args.limit < 1):
        parser.error(message('voice_review_bad_arguments'))
    if args.anchor_interval < 1:
        parser.error(message('voice_review_invalid_interval'))
    if not all(0 <= value <= 1 for value in (args.edge_threshold, args.bridge_threshold, args.reference_threshold)):
        parser.error(message('voice_review_invalid_thresholds'))
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    sentences = load_sentences(args.session.resolve(), args.audio_format)
    if args.limit is not None:
        sentences = sentences[:args.limit]
    encoder = SpeakerEncoder(args.speaker_model.resolve(), output / 'embedding-cache', args.threads)
    reference_audio, reference_hash = read_snapshot(args.reference.resolve())
    profile = encoder.reference_profile(reference_audio)
    activity = SpeechActivity(args.vad_model.resolve()) if args.vad_model else None
    vectors = []
    metadata = []
    groups = [os.path.normcase(sentence.voice) for sentence in sentences]
    distinct_groups = set(groups)
    target_groups = distinct_groups if len(distinct_groups) == 1 else {
        group for group in distinct_groups if Path(group).resolve() == args.reference.resolve()}
    for index, sentence in enumerate(sentences, 1):
        audio, digest = read_snapshot(sentence.path)
        duration = len(audio) / SAMPLE_RATE
        speaking = activity.seconds(audio) if activity is not None else None
        extended = bool(re.search(r'([a-zA-Z])\1{4,}', sentence.text))
        eligible = duration >= 2.5 and float(np.sqrt(np.mean(audio ** 2))) >= 1e-4 and not extended and not sentence.mixed_voices
        if speaking is not None:
            eligible = eligible and speaking >= 1.5
        vectors.append(encoder.encode(audio, digest))
        metadata.append(dict(block=sentence.block, sentence=sentence.sentence, path=str(sentence.path.resolve()),
            duration=duration, speech_seconds=speaking, eligible=eligible, sha256=digest,
            extended_vocalization=extended, declared_mixed_voices=sentence.mixed_voices))
        if index % 100 == 0 or index == len(sentences):
            print(json.dumps(dict(phase='embedding', done=index, total=len(sentences))), flush=True)

    def reference_score(index:int)->float|None:
        if groups[index] not in target_groups:
            return None
        return float(np.clip(vectors[index] @ profile, -1.0, 1.0))

    settings = NeighborSettings(args.edge_threshold, args.bridge_threshold, args.reference_threshold, args.anchor_interval)
    result = analyze_neighbors(np.stack(vectors), reference_score, groups,
        [row['eligible'] for row in metadata], settings)
    cues = read_cues(args.audiobooks.resolve() if args.audiobooks else None)
    rows = []
    for index, (sentence, item) in enumerate(zip(sentences, result['sentences'])):
        row = dict(metadata[index])
        row.update(item)
        if sentence.mixed_voices:
            row['cautions'].append('declared_mixed_voices')
        row.update(mp3_part='', mp3_start='', mp3_end='', export_verification='not_requested')
        if row['candidate'] and cues:
            cue = cues.get((sentence.block, sentence.sentence))
            if cue is None:
                row['export_verification'] = 'sentence_cue_missing'
            else:
                verification = verify_export(sentence, row['sha256'], row['duration'], cue)
                row['export_verification'] = verification['reason']
                row['export_alignment'] = verification
                row['mp3_part'] = cue['part']
                if verification['verified']:
                    start = cue['start'] + verification['shift']
                    end = start + row['duration']
                    row.update(mp3_start=timestamp(start), mp3_end=timestamp(end),
                        playlist_source=cue['audio'], playlist_start=max(0.0, start - 0.5), playlist_end=cue['end'])
        rows.append(row)
    changed = [dict(block=row['block'], sentence=row['sentence']) for row in rows
        if hashlib.sha256(Path(row['path']).read_bytes()).hexdigest() != row['sha256']]
    changed_keys = {(row['block'], row['sentence']) for row in changed}
    for row in rows:
        row['stale'] = (row['block'], row['sentence']) in changed_keys
        if row['stale']:
            row.update(mp3_start='', mp3_end='', export_verification='source_changed_after_scoring')
            row['cautions'].append('source_changed_after_scoring')
    summary = {key: value for key, value in result.items() if key != 'sentences'}
    summary.update(total=len(sentences), algorithm_version='sentence-neighbors-v1', model_sha256=encoder.model_sha256, reference_sha256=reference_hash,
        changed_during_analysis=changed, pilot=args.limit is not None,
        classification='automated_candidates_requiring_listening_review',
        reference_profile='Full reference plus overlapping four-second reference chunks at three-second intervals')
    write_reports(output, rows, summary)
    print(json.dumps(dict(phase='complete', **summary)), flush=True)
    if changed:
        print(message('voice_review_changed_files'), file=sys.stderr)
        return 2
    return 0

if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(message('error_voice_review_failed', error=message(str(error))), file=sys.stderr)
        raise SystemExit(1)
