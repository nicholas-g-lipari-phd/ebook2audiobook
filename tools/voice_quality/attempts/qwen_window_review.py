"""Read-only, resumable sentence-window review after the whole-clip Qwen scan."""

import csv
import hashlib
import io
import json
import math
import re
import socket
import subprocess
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf
from scipy.signal import correlate, resample_poly

from probe_qwen_jev import MODEL, ROOT, SERVER, VOICE


BASE = Path(__file__).resolve().parent
OUT = BASE / 'qwen-windows'
OUT.mkdir(exist_ok=True)
(OUT / 'clips').mkdir(exist_ok=True)
SESSION = next((ROOT / 'tmp').glob('proc-SESSION_ID/*/__saved*.json'))
BOOK = ROOT / 'audiobooks/gui/host/web-SESSION_ID'
RATE = 16000
STRIDE = 1.0
CUTOFF = 0.5
MIN_SPEECH = 1.5


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def save_json(path, data):
    temporary = path.with_suffix(path.suffix + '.new')
    temporary.write_text(json.dumps(data, indent=2), encoding='utf-8')
    temporary.replace(path)


def progress(phase, **values):
    record = dict(phase=phase, updated_utc=utc_now(), **values)
    save_json(OUT / 'progress.json', record)
    print(json.dumps(record), flush=True)


def audio_snapshot(path):
    raw = path.read_bytes()
    audio, rate = sf.read(io.BytesIO(raw), dtype='float32', always_2d=True)
    audio = audio.mean(axis=1)
    if rate != RATE:
        divisor = math.gcd(rate, RATE)
        audio = resample_poly(audio, RATE // divisor, rate // divisor)
    assert len(audio) and np.isfinite(audio).all(), f'Invalid audio: {path}'
    return np.asarray(audio, dtype=np.float32), hashlib.sha256(raw).hexdigest()


def window_bounds(duration, size):
    if duration <= size:
        return [(0.0, duration)]
    starts = list(np.arange(0.0, duration - size + 0.00001, STRIDE))
    last = duration - size
    if last - starts[-1] > 0.001:
        starts.append(last)
    return [(round(float(start), 6), min(duration, float(start) + size)) for start in starts]


class SpeechActivity:
    def __init__(self):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.model = ort.InferenceSession(
            str(ROOT / 'models/quality-review/silero-vad/silero_vad.onnx'),
            sess_options=options, providers=['CPUExecutionProvider'])

    def measure(self, audio):
        state = np.zeros((2, 1, 128), dtype=np.float32)
        context = np.zeros((1, 64), dtype=np.float32)
        frames = []
        for start in range(0, len(audio), 512):
            chunk = np.zeros((1, 512), dtype=np.float32)
            samples = audio[start:start + 512]
            chunk[0, :len(samples)] = samples
            model_input = np.concatenate((context, chunk), axis=1)
            probability, state = self.model.run(None, dict(
                input=model_input, state=state, sr=np.array(RATE, dtype=np.int64)))
            frames.append((start / RATE, min(start + 512, len(audio)) / RATE,
                           float(probability.reshape(-1)[0])))
            context = model_input[:, -64:]
        return frames


def speech_seconds(frames, start, end):
    return sum(max(0.0, min(end, b) - max(start, a))
               for a, b, probability in frames if probability >= 0.5)


class QwenVerifier:
    def __init__(self):
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self.server = None
        self.log = None

    def __enter__(self):
        reference, self.reference_hash = audio_snapshot(VOICE)
        self.reference = OUT / 'sf-1-reference.wav'
        sf.write(self.reference, reference[:10 * RATE], RATE, subtype='PCM_16')
        self.comparison = OUT / 'comparison.wav'
        with socket.socket() as probe:
            probe.bind(('127.0.0.1', 0))
            self.port = probe.getsockname()[1]
        config = dict(host='127.0.0.1', port=self.port, backend='vulkan', threads=8,
                      lazy_load=False, models=[dict(id='window-review', family='qwen_audio_jev',
                      path=str(MODEL), task='cls', mode='offline')])
        path = OUT / 'server.json'
        save_json(path, config)
        self.log = (OUT / 'server.log').open('w', encoding='utf-8')
        self.server = subprocess.Popen([str(SERVER), '--config', str(path), '--no-ui'],
            cwd=SERVER.parent, stdin=subprocess.DEVNULL, stdout=self.log,
            stderr=subprocess.STDOUT, creationflags=0x08000000)
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            if self.server.poll() is not None:
                self.log.close()
                raise RuntimeError('The window-review Qwen server exited during startup')
            try:
                with self.opener.open(f'http://127.0.0.1:{self.port}/health', timeout=2) as response:
                    if response.status == 200:
                        return self
            except (OSError, urllib.error.URLError):
                time.sleep(0.25)
        self.server.terminate()
        self.server.wait(timeout=15)
        self.log.close()
        raise RuntimeError('The window-review Qwen server did not become ready')

    def compare(self, audio):
        sf.write(self.comparison, audio, RATE, subtype='PCM_16')
        payload = dict(model='window-review', request=dict(audio=str(self.reference),
            voice_ref=str(self.comparison), text='Are audio_0 and audio_1 spoken by the same person?',
            options=dict(decision_type='noul', question_id='q1',
                criteria=json.dumps({'true': 'Same speaker.', 'false': 'Different speakers.'}),
                audio_roles=json.dumps(['reference', 'comparison']))))
        request = urllib.request.Request(f'http://127.0.0.1:{self.port}/v1/tasks/run',
            data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json'})
        for attempt in range(3):
            try:
                with self.opener.open(request, timeout=180) as response:
                    result = json.load(response)
                probability = float(result['custom_schema_output']['data']['answers']['q1']['noul'])
                assert math.isfinite(probability) and 0 <= probability <= 1
                return probability
            except (OSError, urllib.error.URLError):
                if attempt == 2 or self.server.poll() is not None:
                    raise
                time.sleep(1)

    def __exit__(self, *error):
        if self.server is not None and self.server.poll() is None:
            self.server.terminate()
            self.server.wait(timeout=15)
        if self.log is not None:
            self.log.close()


def vocalization_hint(text):
    return bool(re.search(r'([a-zA-Z])\1{4,}', text))


def review_windows(audio, size, verifier, vad, vocalization=False):
    frames = vad.measure(audio)
    results = []
    for start, end in window_bounds(len(audio) / RATE, size):
        samples = audio[round(start * RATE):round(end * RATE)]
        probability = verifier.compare(samples)
        speaking = speech_seconds(frames, start, end)
        reasons = []
        if end - start < 2.5:
            reasons.append('very_short_window')
        if speaking < max(MIN_SPEECH, (end - start) * 0.5):
            reasons.append('limited_speech_or_silence')
        if vocalization:
            reasons.append('extended_vocalization_or_scream')
        results.append(dict(start=round(start, 6), end=round(end, 6), score=probability,
            speech_seconds=round(speaking, 4), reliable=not reasons, caution=reasons))
    return results


def pattern(windows):
    reliable = [w for w in windows if w['reliable']]
    low = [w for w in reliable if w['score'] < CUTOFF]
    if not reliable:
        return 'insufficient_reliable_speech'
    if not low:
        return 'no_window_below_cutoff'
    if len(low) / len(reliable) >= 0.8:
        return 'consistently_low_model_scores'
    return 'localized_low_model_scores'


def calibration_cases(blocks):
    cases = []
    for batch in ('repairs-round2', 'repairs-round3', 'repairs-round4', 'repairs-round5'):
        records = json.loads((BASE / batch / 'repair_results.json').read_text())
        for record in records:
            block, sentence = record['block'], record['sentence']
            original = BASE / batch / f'original-block-{block}-sentence-{sentence}.flac'
            current = SESSION.parent / 'chapters/sentences' / blocks[block]['id'] / f'{sentence}.flac'
            cases.extend([dict(block=block, sentence=sentence, label='user_rejected_original',
                               path=str(original)),
                          dict(block=block, sentence=sentence, label='repaired_unconfirmed',
                               path=str(current))])
    original_scores = json.loads((BASE / 'voice_results.json').read_text())
    ranked = sorted((r for r in original_scores if r['reference_cosine'] >= 0.4),
                    key=lambda r: r['reference_cosine'])
    accepted_indices = [13, 14, 15, 16, 17, 18, 19, 25, 26, 29, 31, 32, 33, 34]
    for index in accepted_indices:
        row = ranked[index]
        block, sentence = row['block'], row['sentence']
        path = SESSION.parent / 'chapters/sentences' / blocks[block]['id'] / f'{sentence}.flac'
        cases.append(dict(block=block, sentence=sentence, label='user_accepted_control', path=str(path)))
    block, sentence = 18, 196
    for label, path in [('scream_original', BASE / 'repairs/original-block-18-sentence-196.flac'),
                        ('scream_repaired', SESSION.parent / 'chapters/sentences' / blocks[block]['id'] / '196.flac')]:
        cases.append(dict(block=block, sentence=sentence, label=label, path=str(path)))
    return cases


def calibrate(blocks, verifier, vad):
    global CUTOFF
    cases = calibration_cases(blocks)
    summaries = []
    selected = None
    for size in (3.0, 4.5, 6.0):
        results = []
        progress('calibrating', window_seconds=size, cases=len(cases))
        for index, case in enumerate(cases, 1):
            audio, digest = audio_snapshot(Path(case['path']))
            cache = OUT / f"calibration-{size:g}-{case['label']}-{case['block']}-{case['sentence']}-{digest[:12]}-{verifier.reference_hash[:8]}.json"
            if cache.exists():
                result = json.loads(cache.read_text())
            else:
                whole = verifier.compare(audio)
                scream = case['label'].startswith('scream_')
                windows = review_windows(audio, size, verifier, vad, scream)
                result = dict(**case, sha256=digest, duration=len(audio) / RATE,
                              whole_clip_score=whole, windows=windows, pattern=pattern(windows))
                save_json(cache, result)
            results.append(result)
            if index % 5 == 0 or index == len(cases):
                progress('calibrating', window_seconds=size, done=index, total=len(cases))
        accepted = [r for r in results if r['label'] == 'user_accepted_control']
        rejected = [r for r in results if r['label'] == 'user_rejected_original']
        accepted_false_flags = sum(any(w['reliable'] and w['score'] < CUTOFF for w in r['windows']) for r in accepted)
        rejected_detections = sum(any(w['reliable'] and w['score'] < CUTOFF for w in r['windows']) for r in rejected)
        threshold_checks = []
        for cutoff in (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.975, 0.99):
            false_flags = sum(any(w['reliable'] and w['score'] < cutoff for w in r['windows']) for r in accepted)
            detections = sum(any(w['reliable'] and w['score'] < cutoff for w in r['windows']) for r in rejected)
            threshold_checks.append(dict(cutoff=cutoff, accepted_controls_flagged=false_flags,
                                         rejected_originals_detected=detections))
        eligible_thresholds = [item for item in threshold_checks if item['accepted_controls_flagged'] <= 1]
        best_threshold = min(eligible_thresholds or threshold_checks, key=lambda item:
            (-item['rejected_originals_detected'], item['accepted_controls_flagged'], item['cutoff']))
        summary = dict(window_seconds=size, accepted_controls=len(accepted),
                       accepted_controls_flagged=accepted_false_flags,
                       rejected_originals=len(rejected), rejected_originals_detected=rejected_detections,
                       threshold_checks=threshold_checks, screening_cutoff=best_threshold['cutoff'],
                       screening_accepted_controls_flagged=best_threshold['accepted_controls_flagged'],
                       screening_rejected_originals_detected=best_threshold['rejected_originals_detected'],
                       patterns={name: sum(r['pattern'] == name for r in rejected) for name in
                                 ('localized_low_model_scores', 'consistently_low_model_scores',
                                  'no_window_below_cutoff', 'insufficient_reliable_speech')})
        summaries.append(summary)
        save_json(OUT / f'calibration-{size:g}s.json', dict(summary=summary, cases=results))
        with (OUT / f'calibration-{size:g}s-patterns.csv').open('w', encoding='utf-8', newline='') as stream:
            fields = ['block', 'sentence', 'label', 'sha256', 'whole_clip_score', 'minimum_window_score',
                      'minimum_reliable_window_score', 'pattern']
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for result in results:
                eligible = [w['score'] for w in result['windows'] if w['reliable']]
                writer.writerow({key: result[key] for key in ('block', 'sentence', 'label', 'sha256', 'whole_clip_score', 'pattern')} |
                    dict(minimum_window_score=min(w['score'] for w in result['windows']),
                         minimum_reliable_window_score=min(eligible) if eligible else ''))
        # Accept at most one false flag among the fourteen accepted controls.
        # This is a small calibration set; the report retains every score and its limitations.
        if accepted_false_flags <= 1:
            selected = size
            break
    if selected is None:
        best = min(summaries, key=lambda s: (s['accepted_controls_flagged'], -s['rejected_originals_detected'], s['window_seconds']))
        selected = best['window_seconds']
    chosen = next(summary for summary in summaries if summary['window_seconds'] == selected)
    CUTOFF = chosen['screening_cutoff']
    selected_file = OUT / f'calibration-{selected:g}s.json'
    selected_data = json.loads(selected_file.read_text())
    for result in selected_data['cases']:
        result['pattern'] = pattern(result['windows'])
    selected_rejected = [result for result in selected_data['cases'] if result['label'] == 'user_rejected_original']
    chosen['patterns_at_screening_cutoff'] = {name: sum(result['pattern'] == name for result in selected_rejected)
        for name in ('localized_low_model_scores', 'consistently_low_model_scores',
                     'no_window_below_cutoff', 'insufficient_reliable_speech')}
    selected_data['summary'] = chosen
    save_json(selected_file, selected_data)
    with (OUT / 'calibration-selected-patterns.csv').open('w', encoding='utf-8', newline='') as stream:
        fields = ['block', 'sentence', 'label', 'whole_clip_score', 'minimum_window_score',
                  'minimum_reliable_window_score', 'pattern', 'screening_cutoff']
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for result in selected_data['cases']:
            eligible = [w['score'] for w in result['windows'] if w['reliable']]
            writer.writerow({key: result[key] for key in ('block', 'sentence', 'label', 'whole_clip_score', 'pattern')} |
                dict(minimum_window_score=min(w['score'] for w in result['windows']),
                     minimum_reliable_window_score=min(eligible) if eligible else '', screening_cutoff=CUTOFF))
    report = dict(selected_window_seconds=selected, stride_seconds=STRIDE, threshold=CUTOFF,
                  minimum_speech_seconds=MIN_SPEECH, reference_sha256=verifier.reference_hash,
                  summaries=summaries,
                  cutoff_selection='Maximize rejected-clip detections with at most one flagged accepted control; ties prefer fewer false flags and a lower cutoff.',
                  caution='Small listening-labelled sample. Scores are automated candidates, not confirmed errors.')
    save_json(OUT / 'calibration_summary.json', report)
    return selected


def stamp(seconds):
    milliseconds = round(max(0.0, seconds) * 1000)
    hours, milliseconds = divmod(milliseconds, 3600000)
    minutes, milliseconds = divmod(milliseconds, 60000)
    seconds, milliseconds = divmod(milliseconds, 1000)
    return f'{hours:02d}:{minutes:02d}:{seconds:02d}.{milliseconds:03d}'


def parse_stamp(text):
    hours, minutes, seconds = text.split(':')
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def current_cues():
    cues = {}
    for path in BOOK.glob('*.vtt'):
        for match in re.finditer(r'block (\d+) sentence (\d+)\n([\d:.]+) --> ([\d:.]+)',
                                 path.read_text(encoding='utf-8')):
            block, sentence, start, end = match.groups()
            cues[int(block), int(sentence)] = dict(mp3=str(path.with_suffix('.mp3')),
                part=int(re.search(r'_part(\d+)$', path.stem)[1]),
                start=parse_stamp(start), end=parse_stamp(end))
    assert len(cues) == 5695
    return cues


def merged_regions(windows):
    low = sorted((w for w in windows if w['score'] < CUTOFF), key=lambda w: w['start'])
    regions = []
    for window in low:
        # Keep speech and caution-only regions separate so silence cannot inherit a speech label.
        if regions and window['start'] <= regions[-1]['end'] and window['reliable'] == regions[-1]['reliable']:
            region = regions[-1]
            region['end'] = max(region['end'], window['end'])
            region['lowest_window_score'] = min(region['lowest_window_score'], window['score'])
            region['windows'].append(window)
        else:
            regions.append(dict(start=window['start'], end=window['end'],
                reliable=window['reliable'], lowest_window_score=window['score'], windows=[window]))
    return regions


def verify_mp3(record, cue):
    if abs((cue['end'] - cue['start']) - record['duration']) > 0.025:
        return dict(status='sentence_duration_differs_from_export', verified=False)
    source, digest = audio_snapshot(Path(record['path']))
    if digest != record['sha256']:
        return dict(status='sentence_changed_during_verification', verified=False)
    before = max(0.0, cue['start'] - 0.15)
    length = record['duration'] + 0.3
    command = ['ffmpeg', '-nostdin', '-v', 'error', '-ss', str(before), '-i', cue['mp3'],
               '-t', str(length), '-ac', '1', '-ar', str(RATE), '-f', 'f32le', 'pipe:1']
    run = subprocess.run(command, check=True, capture_output=True)
    exported = np.frombuffer(run.stdout, dtype='<f4')
    if len(exported) < len(source) or np.sum(source ** 2) < 1e-8:
        return dict(status='insufficient_audio_for_alignment', verified=False)
    dots = correlate(exported, source, mode='valid', method='fft')
    sums = np.concatenate(([0.0], np.cumsum(exported.astype(np.float64) ** 2)))
    energy = sums[len(source):] - sums[:-len(source)]
    scores = dots / np.sqrt(np.maximum(energy * float(np.sum(source.astype(np.float64) ** 2)), 1e-20))
    position = int(np.argmax(scores))
    similarity = float(scores[position])
    shift = before + position / RATE - cue['start']
    verified = similarity >= 0.75 and abs(shift) <= 0.15
    return dict(status='waveform_aligned' if verified else 'export_audio_differs_or_alignment_uncertain',
                verified=verified, correlation=similarity, offset_adjustment=shift)


def export_reports(records, whole_lookup):
    export_versions = {str(path): (path.stat().st_mtime_ns, path.stat().st_size)
                       for path in BOOK.iterdir() if path.suffix in ('.mp3', '.vtt')}
    cues = current_cues()
    regions = []
    changed = []
    playlist = ET.Element('playlist', version='1', xmlns='http://xspf.org/ns/0/')
    ET.SubElement(playlist, 'title').text = 'Qwen overlapping-window voice candidates with context'
    track_list = ET.SubElement(playlist, 'trackList')
    vlc = 'http://www.videolan.org/vlc/playlist/ns/0/'
    ET.register_namespace('vlc', vlc)
    mapping = {}
    for record in records:
        key = record['block'], record['sentence']
        old = whole_lookup[key]
        if record['sha256'] != old['sha256']:
            changed.append(dict(block=key[0], sentence=key[1], whole_scan_sha256=old['sha256'],
                current_sha256=record['sha256'], previous_whole_score=old['same_speaker_probability'],
                current_whole_score=record['whole_clip_score']))
        suspect = merged_regions(record['windows'])
        if not suspect:
            continue
        cue = cues[key]
        verification = verify_mp3(record, cue)
        mapping[f'{key[0]}:{key[1]}'] = verification
        for region in suspect:
            verified = verification['verified']
            shift = verification.get('offset_adjustment', 0.0) if verified else 0.0
            context_start = max(0.0, region['start'] - 0.75)
            context_end = min(record['duration'], region['end'] + 0.75)
            label = 'automated speech candidate' if region['reliable'] else 'caution: limited speech or vocalization'
            row = dict(block=key[0], sentence=key[1], mp3_part=cue['part'],
                sentence_start=stamp(region['start']), sentence_end=stamp(region['end']),
                current_mp3_start=stamp(cue['start'] + region['start'] + shift) if verified else '',
                current_mp3_end=stamp(cue['start'] + region['end'] + shift) if verified else '',
                whole_clip_score=record['whole_clip_score'], lowest_window_score=region['lowest_window_score'],
                classification=label, export_verification=verification['status'],
                export_correlation=verification.get('correlation', ''),
                changed_since_whole_scan=record['changed_since_whole_scan'],
                source_sha256=record['sha256'], source_path=record['path'],
                context_start=context_start, context_end=context_end,
                confirmed_current_listening_error=False)
            regions.append(row)
    regions.sort(key=lambda r: (r['classification'].startswith('caution'), r['lowest_window_score']))
    for index, row in enumerate(regions, 1):
        cue = cues[row['block'], row['sentence']]
        verification = mapping[f"{row['block']}:{row['sentence']}"]
        verified = verification['verified']
        shift = verification.get('offset_adjustment', 0.0) if verified else 0.0
        path = Path(cue['mp3']) if verified else Path(row['source_path'])
        offset = cue['start'] + shift if verified else 0.0
        track = ET.SubElement(track_list, 'track')
        ET.SubElement(track, 'location').text = path.resolve().as_uri()
        ET.SubElement(track, 'title').text = (
            f"{index:03d} - Block {row['block']} sentence {row['sentence']} "
            f"{row['sentence_start']}-{row['sentence_end']} - minimum {row['lowest_window_score']:.5f} "
            f"- {row['classification']}" + ('' if verified else ' - current sentence file; export unverified')
        )
        extension = ET.SubElement(track, 'extension', application='http://www.videolan.org/vlc/playlist/0')
        ET.SubElement(extension, f'{{{vlc}}}option').text = f"start-time={offset + row['context_start']:.3f}"
        ET.SubElement(extension, f'{{{vlc}}}option').text = f"stop-time={offset + row['context_end']:.3f}"
    ET.indent(playlist)
    ET.ElementTree(playlist).write(OUT / 'suspicious-regions.xspf', encoding='utf-8', xml_declaration=True)
    fields = ['block', 'sentence', 'mp3_part', 'sentence_start', 'sentence_end', 'current_mp3_start',
              'current_mp3_end', 'whole_clip_score', 'lowest_window_score', 'classification',
              'export_verification', 'export_correlation', 'changed_since_whole_scan',
              'source_sha256', 'source_path', 'context_start', 'context_end', 'confirmed_current_listening_error']
    with (OUT / 'suspicious-regions.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(regions)
    save_json(OUT / 'suspicious-regions.json', regions)
    save_json(OUT / 'changed-since-whole-scan.json', changed)
    with (OUT / 'changed-since-whole-scan.csv').open('w', encoding='utf-8', newline='') as stream:
        fields = ['block', 'sentence', 'whole_scan_sha256', 'current_sha256', 'previous_whole_score', 'current_whole_score']
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(changed)
    save_json(OUT / 'current_export_cues.json', {f'{b}:{s}': cue for (b, s), cue in cues.items()})
    save_json(OUT / 'mp3-alignment.json', mapping)
    with (OUT / 'all-window-scores.csv').open('w', encoding='utf-8', newline='') as stream:
        fields = ['block', 'sentence', 'sha256', 'window_start', 'window_end', 'score', 'speech_seconds', 'reliable', 'caution']
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for record in records:
            for window in record['windows']:
                writer.writerow(dict(block=record['block'], sentence=record['sentence'], sha256=record['sha256'],
                    window_start=window['start'], window_end=window['end'], score=window['score'],
                    speech_seconds=window['speech_seconds'], reliable=window['reliable'],
                    caution='; '.join(window['caution'])))
    save_json(OUT / 'summary.json', dict(completed_utc=utc_now(), clips=len(records),
        windows=sum(len(r['windows']) for r in records), regions=len(regions),
        speech_candidate_regions=sum(r['classification'] == 'automated speech candidate' for r in regions),
        cautious_regions=sum(r['classification'].startswith('caution') for r in regions),
        changed_since_whole_scan=len(changed), verified_candidate_clips=sum(v['verified'] for v in mapping.values()),
        unverified_candidate_clips=sum(not v['verified'] for v in mapping.values()),
        confirmed_current_listening_errors=0))
    save_json(OUT / 'export_versions.json', export_versions)
    for filename, version in export_versions.items():
        info = Path(filename).stat()
        if (info.st_mtime_ns, info.st_size) != version:
            raise RuntimeError('An MP3 or VTT changed during report verification; rerun to refresh the offsets.')


def main():
    # Preparing this script does not start a second inference job while the requested whole scan runs.
    while True:
        whole_path = BASE / 'qwen-jev/ranked_results.json'
        log_path = BASE / 'qwen_jev_scan.log'
        log_complete = False
        if log_path.exists():
            raw_log = log_path.read_bytes()
            encoding = 'utf-16' if raw_log.startswith((b'\xff\xfe', b'\xfe\xff')) else 'utf-8-sig'
            log_complete = raw_log.decode(encoding, errors='replace').rstrip().endswith('COMPLETE')
        if whole_path.exists() and log_complete:
            break
        progress('waiting_for_whole_clip_scan')
        time.sleep(30)
    time.sleep(2)
    blocks = json.loads(SESSION.read_text(encoding='utf-8'))['blocks']
    whole_rows = json.loads(whole_path.read_text(encoding='utf-8'))
    whole_lookup = {(r['block'], r['sentence']): r for r in whole_rows}
    assert len(whole_lookup) == 5695
    vad = SpeechActivity()
    with QwenVerifier() as verifier:
        whole_reference = BASE / 'qwen-jev/sf-1-reference.wav'
        same_reference = hashlib.sha256(whole_reference.read_bytes()).digest() == hashlib.sha256(verifier.reference.read_bytes()).digest()
        save_json(OUT / 'reference_version.json', dict(reference_sha256=verifier.reference_hash,
            matches_whole_scan_reference=same_reference))
        size = calibrate(blocks, verifier, vad)
        ordered = sorted(whole_rows, key=lambda r: r['same_speaker_probability'])
        records = {}
        started = time.monotonic()
        scored_windows = 0
        for index, old in enumerate(ordered, 1):
            block, sentence = old['block'], old['sentence']
            path = SESSION.parent / 'chapters/sentences' / blocks[block]['id'] / f'{sentence}.flac'
            audio, digest = audio_snapshot(path)
            cache = OUT / 'clips' / f'block-{block}-sentence-{sentence}-{digest[:16]}-{size:g}s-{verifier.reference_hash[:8]}.json'
            if cache.exists():
                record = json.loads(cache.read_text())
            else:
                changed = digest != old['sha256']
                whole_score = verifier.compare(audio) if changed or not same_reference or len(audio) > 20 * RATE else old['same_speaker_probability']
                windows = review_windows(audio, size, verifier, vad,
                    vocalization_hint(blocks[block]['sentences'][sentence]))
                record = dict(block=block, sentence=sentence, path=str(path), sha256=digest,
                    scored_utc=utc_now(), duration=len(audio) / RATE, whole_clip_score=whole_score,
                    whole_scan_score=old['same_speaker_probability'], changed_since_whole_scan=changed,
                    window_seconds=size, stride_seconds=STRIDE, windows=windows, pattern=pattern(windows))
                save_json(cache, record)
            records[block, sentence] = record
            scored_windows += len(record['windows'])
            if index % 25 == 0 or index == len(ordered):
                elapsed = time.monotonic() - started
                progress('window_scan', clips=index, total_clips=len(ordered), windows=scored_windows,
                    elapsed_seconds=round(elapsed), remaining_minutes=round(elapsed / index * (len(ordered) - index) / 60, 1))
        # Recheck versions after the scan; changed files are re-scored instead of silently reporting stale windows.
        while True:
            changed_keys = [key for key, record in records.items()
                            if hashlib.sha256(Path(record['path']).read_bytes()).hexdigest() != record['sha256']]
            if not changed_keys:
                break
            progress('rescoring_files_changed_during_window_scan', clips=len(changed_keys))
            latest_blocks = json.loads(SESSION.read_text(encoding='utf-8'))['blocks']
            for key in changed_keys:
                old = whole_lookup[key]
                record = records[key]
                audio, digest = audio_snapshot(Path(record['path']))
                windows = review_windows(audio, size, verifier, vad,
                    vocalization_hint(latest_blocks[key[0]]['sentences'][key[1]]))
                record = dict(record, sha256=digest, scored_utc=utc_now(), duration=len(audio) / RATE,
                    whole_clip_score=verifier.compare(audio), changed_since_whole_scan=digest != old['sha256'],
                    windows=windows, pattern=pattern(windows))
                records[key] = record
                save_json(OUT / 'clips' / f'block-{key[0]}-sentence-{key[1]}-{digest[:16]}-{size:g}s-{verifier.reference_hash[:8]}.json', record)
    progress('verifying_current_mp3_offsets')
    export_reports(list(records.values()), whole_lookup)
    changed_after_report = [dict(block=key[0], sentence=key[1], analyzed_sha256=record['sha256'],
                                current_sha256=hashlib.sha256(Path(record['path']).read_bytes()).hexdigest())
                            for key, record in records.items()
                            if hashlib.sha256(Path(record['path']).read_bytes()).hexdigest() != record['sha256']]
    save_json(OUT / 'changed-after-report.json', changed_after_report)
    if changed_after_report:
        raise RuntimeError('Sentence files changed during report verification; rerun to rescore those versions.')
    progress('complete', **json.loads((OUT / 'summary.json').read_text()))


if __name__ == '__main__':
    main()
