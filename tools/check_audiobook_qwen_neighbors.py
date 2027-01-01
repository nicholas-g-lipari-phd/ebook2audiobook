"""Read-only Qwen-Audio-Jev sentence-neighbor consistency review."""
import argparse, json, math, os, subprocess, sys
from dataclasses import asdict
from pathlib import Path
from typing import Any
from check_audiobook_voice_changes import Sentence, load_sentences, read_cues, timestamp, verify_export, write_reports
from voice_quality.messages import message
from voice_quality.neighbors import NeighborSettings, analyze_pairwise
from voice_quality.qwen import PreparedClip, QwenPairs, hash_file, prepare_clip
from voice_quality.speakers import SpeechActivity

def write_json(path:Path, value:Any)->None:
    temporary = path.with_suffix(path.suffix + '.new')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)

def settings_from_args(args:argparse.Namespace)->NeighborSettings:
    values = dict(edge_threshold=0.80, bridge_threshold=0.90, reference_threshold=0.80, anchor_interval=50)
    if args.settings:
        supplied = json.loads(args.settings.read_text(encoding='utf-8-sig'))
        if not isinstance(supplied, dict) or set(supplied) - set(values):
            raise ValueError('qwen_neighbor_bad_settings')
        values.update(supplied)
    for key in values:
        if getattr(args, key) is not None:
            values[key] = getattr(args, key)
    if any(isinstance(values[key], bool) or not isinstance(values[key], (int, float)) or not math.isfinite(values[key]) or not 0 <= values[key] <= 1 for key in ('edge_threshold', 'bridge_threshold', 'reference_threshold')):
        raise ValueError('voice_review_invalid_thresholds')
    if type(values['anchor_interval']) is not int or values['anchor_interval'] < 1:
        raise ValueError('voice_review_invalid_interval')
    return NeighborSettings(**values)

def matching_groups(sentences:list[Sentence], reference:Path)->set[str]:
    groups = {os.path.normcase(row.voice) for row in sentences if not row.mixed_voices}
    # Empty declarations mean one default voice; explicit other voices never borrow sf-1 as ground truth.
    return {group for group in groups if not group or Path(group).resolve() == reference.resolve()}

def finalize_rows(sentences:list[Sentence], clips:list[PreparedClip], result:dict[str, Any], exports:Path|None)->tuple[list[dict[str, Any]], list[dict[str, int]]]:
    versions = {str(path): (path.stat().st_mtime_ns, path.stat().st_size) for path in exports.iterdir() if path.suffix.lower() in ('.mp3', '.m4b', '.flac', '.wav', '.vtt')} if exports else {}
    cues = read_cues(exports)
    rows = []
    for sentence, clip, decision in zip(sentences, clips, result['sentences']):
        row = dict(block=sentence.block, sentence=sentence.sentence, path=clip.source, sha256=clip.source_sha256,
            duration=clip.duration, speech_seconds=clip.speech_seconds, mp3_part='', mp3_start='', mp3_end='', export_verification='not_requested')
        row.update(decision)
        row['cautions'] = sorted(set(row['cautions']) | set(clip.cautions))
        if row['candidate'] and exports:
            cue = cues.get((sentence.block, sentence.sentence))
            row['export_verification'] = 'sentence_cue_missing'
            if cue:
                verification = verify_export(sentence, row['sha256'], row['duration'], cue)
                row.update(export_verification=verification['reason'], export_alignment=verification, mp3_part=cue['part'])
                if verification['verified']:
                    start = cue['start'] + verification['shift']
                    row.update(mp3_start=timestamp(start), mp3_end=timestamp(start + row['duration']))
        rows.append(row)
    exports_changed = any(not Path(name).is_file() or (Path(name).stat().st_mtime_ns, Path(name).stat().st_size) != version for name, version in versions.items())
    changed = []
    for row in rows:
        row['stale'] = not Path(row['path']).is_file() or hash_file(Path(row['path'])) != row['sha256']
        if row['stale']:
            changed.append(dict(block=row['block'], sentence=row['sentence']))
            row['cautions'].append('source_changed_after_scoring')
        if exports_changed or row['stale']:
            row.update(mp3_start='', mp3_end='', export_verification='exports_changed_during_analysis' if exports_changed else 'source_changed_after_scoring')
    return rows, changed

def scan(sentences:list[Sentence], clips:list[PreparedClip], reference:PreparedClip, verifier:QwenPairs, settings:NeighborSettings, target_groups:set[str], output:Path, exports:Path|None, pilot:bool)->int:
    groups = [os.path.normcase(row.voice) for row in sentences]
    comparisons = 0

    def progress()->None:
        nonlocal comparisons
        comparisons += 1
        if comparisons % 50 == 0:
            record = dict(phase='comparing', comparisons=comparisons, requests=verifier.requests, cache_hits=verifier.cache_hits)
            write_json(output / 'progress.json', record)
            print(json.dumps(record), flush=True)

    def compare(left:int, right:int)->float|None:
        if not clips[left].eligible or not clips[right].eligible:
            return None
        score = verifier.compare(clips[left], clips[right])
        progress()
        return score

    def check_reference(index:int)->float|None:
        if groups[index] not in target_groups:
            return None
        score = verifier.compare(reference, clips[index])
        progress()
        return score

    result = analyze_pairwise(len(clips), compare, check_reference, groups, [clip.eligible for clip in clips], settings)
    rows, changed = finalize_rows(sentences, clips, result, exports)
    reference_changed = not Path(reference.source).is_file() or hash_file(Path(reference.source)) != reference.source_sha256
    if reference_changed:
        for row in rows:
            row['stale'] = True
            row['cautions'].append('reference_changed_after_scoring')
    summary = {key: value for key, value in result.items() if key != 'sentences'}
    summary.update(total=len(rows), eligible=sum(clip.eligible for clip in clips), algorithm_version='qwen-sentence-neighbors-v1',
        classification='automated_candidates_requiring_listening_review', pilot=pilot, changed_during_analysis=changed,
        reference_changed_during_analysis=reference_changed, reference_sha256=reference.source_sha256,
        score_type='qwen_jev_same_speaker_probability', reference_seconds=reference.duration, **verifier.metadata())
    write_reports(output, rows, summary)
    write_json(output / 'progress.json', dict(phase='complete', **summary))
    print(json.dumps(dict(phase='complete', **summary)), flush=True)
    if changed or reference_changed:
        print(message('voice_review_changed_files'), file=sys.stderr)
        return 2
    return 0

def calibrate(cases_path:Path, sentences:list[Sentence], reference:PreparedClip, verifier:QwenPairs, settings:NeighborSettings, activity:SpeechActivity|None, output:Path, maximum_seconds:float)->int:
    (output / 'recommended-settings.json').unlink(missing_ok=True)
    cases = json.loads(cases_path.read_text(encoding='utf-8-sig'))
    if not isinstance(cases, list) or not cases:
        raise ValueError('qwen_neighbor_bad_cases')
    indices = {(row.block, row.sentence): index for index, row in enumerate(sentences)}
    prepared:dict[tuple[str, str, bool], PreparedClip] = {}
    measured = []
    snapshots = [reference]
    for number, case in enumerate(cases, 1):
        if not isinstance(case, dict) or case.get('label') not in ('rejected_original', 'accepted_control', 'current_repair'):
            raise ValueError('qwen_neighbor_bad_cases')
        index = indices.get((case.get('block'), case.get('sentence')), -1)
        if index < 1 or index + 1 >= len(sentences):
            raise ValueError('qwen_neighbor_bad_cases')
        neighbors = sentences[index-1:index+2]
        if len({row.voice for row in neighbors}) != 1 or os.path.normcase(neighbors[1].voice) not in matching_groups(neighbors, Path(reference.source)):
            raise ValueError('qwen_neighbor_bad_cases')
        clips = []
        for local, sentence in enumerate(neighbors):
            path = Path(case['path']) if local == 1 and case.get('path') else sentence.path
            if not path.is_absolute():
                path = cases_path.parent / path
            key = str(path.resolve()), sentence.text, sentence.mixed_voices
            if key not in prepared:
                prepared[key] = prepare_clip(path, output / 'audio-cache', activity, sentence.text, sentence.mixed_voices, maximum_seconds=maximum_seconds)
            clips.append(prepared[key])
        if case.get('sha256') and clips[1].source_sha256 != case['sha256']:
            raise ValueError('qwen_neighbor_control_changed')
        snapshots.extend(clips)
        pairs = {(left, right): verifier.compare(clips[left], clips[right]) for left, right in ((0, 1), (1, 2), (0, 2)) if clips[left].eligible and clips[right].eligible}
        references = {index: verifier.compare(reference, clip) for index, clip in enumerate(clips) if clip.eligible}
        measured.append(dict(block=case['block'], sentence=case['sentence'], label=case['label'],
            clips=[asdict(clip) for clip in clips], pairs={f'{left}:{right}': score for (left, right), score in pairs.items()},
            references=references, eligible=[clip.eligible for clip in clips]))
        write_json(output / 'calibration-cases.json', measured)
        progress = dict(phase='calibrating', done=number, total=len(cases))
        write_json(output / 'progress.json', progress)
        print(json.dumps(progress), flush=True)
    grid = []
    # Jev scores often saturate near one, so the grid must also test that range.
    for edge in (0.50, 0.70, 0.80, 0.90, 0.95, 0.975, 0.99, 0.995, 0.999, 0.9999, 0.99999, 0.999999):
        for bridge in (0.80, 0.90, 0.95, 0.99, 0.995, 0.999, 0.9999, 0.99999, 0.999999):
            for cutoff in (0.50, 0.70, 0.80, 0.90, 0.95, 0.975, 0.99, 0.995, 0.999, 0.9999, 0.99999, 0.999999):
                selected = NeighborSettings(edge, bridge, cutoff, settings.anchor_interval)
                counts = dict(rejected_original=0, accepted_control=0, current_repair=0)
                for case in measured:
                    result = analyze_pairwise(3, lambda left, right: case['pairs'].get(f'{left}:{right}'),
                        lambda index: case['references'].get(index), eligible=case['eligible'], settings=selected)
                    counts[case['label']] += bool(result['sentences'][1]['candidate'])
                grid.append(dict(**asdict(selected), **counts))
    grid.sort(key=lambda row: (row['accepted_control'] > 1, -row['rejected_original'], row['accepted_control'], row['current_repair'], row['edge_threshold'], row['reference_threshold'], -row['bridge_threshold']))
    unique_snapshots = {(clip.source, clip.source_sha256): clip for clip in snapshots}
    stale = [asdict(clip) for clip in unique_snapshots.values() if not Path(clip.source).is_file() or hash_file(Path(clip.source)) != clip.source_sha256]
    selection = grid[0]
    recommended = {key: selection[key] for key in asdict(settings)}
    summary = dict(cases=len(measured), totals={label: sum(case['label'] == label for case in measured) for label in ('rejected_original', 'accepted_control', 'current_repair')},
        eligible={label: sum(case['label'] == label and case['eligible'][1] for case in measured) for label in ('rejected_original', 'accepted_control', 'current_repair')},
        selected=selection, changed_during_analysis=stale, independent_test_set=False, **verifier.metadata())
    if not summary['eligible']['accepted_control'] or not summary['eligible']['rejected_original']:
        raise ValueError('qwen_neighbor_bad_cases')
    write_json(output / 'threshold-grid.json', grid)
    write_json(output / 'calibration-summary.json', summary)
    if not stale and selection['accepted_control'] <= 1:
        write_json(output / 'recommended-settings.json', recommended)
    else:
        (output / 'recommended-settings.json').unlink(missing_ok=True)
    print(json.dumps(dict(phase='calibration_complete', **summary)), flush=True)
    write_json(output / 'progress.json', dict(phase='calibration_complete', **summary))
    return 2 if stale else 0

def main()->int:
    parser = argparse.ArgumentParser(description=message('qwen_neighbor_description'))
    parser.add_argument('--session', type=Path, required=True, help=message('voice_review_session_help'))
    parser.add_argument('--reference', type=Path, required=True, help=message('voice_review_reference_help'))
    parser.add_argument('--server', type=Path, required=True, help=message('qwen_neighbor_server_help'))
    parser.add_argument('--model', type=Path, required=True, help=message('qwen_neighbor_model_help'))
    parser.add_argument('--output', type=Path, required=True, help=message('voice_review_output_help'))
    parser.add_argument('--backend', choices=['cpu', 'vulkan'], default='vulkan', help=message('qwen_neighbor_backend_help'))
    parser.add_argument('--threads', type=int, default=8, help=message('voice_review_threads_help'))
    parser.add_argument('--timeout', type=float, default=180.0, help=message('qwen_neighbor_timeout_help'))
    parser.add_argument('--vad-model', type=Path, help=message('voice_review_vad_help'))
    parser.add_argument('--audiobooks', type=Path, help=message('voice_review_exports_help'))
    parser.add_argument('--audio-format', default='flac', help=message('voice_review_format_help'))
    parser.add_argument('--limit', type=int, help=message('voice_review_limit_help'))
    parser.add_argument('--settings', type=Path, help=message('qwen_neighbor_settings_help'))
    parser.add_argument('--calibration-cases', type=Path, help=message('qwen_neighbor_cases_help'))
    parser.add_argument('--maximum-seconds', type=float, default=30.0, help=message('qwen_neighbor_maximum_help'))
    for option, help_key in (('anchor-interval', 'voice_review_anchor_help'), ('edge-threshold', 'qwen_neighbor_edge_help'), ('bridge-threshold', 'qwen_neighbor_bridge_help'), ('reference-threshold', 'qwen_neighbor_reference_help')):
        parser.add_argument('--' + option, type=int if option == 'anchor-interval' else float, help=message(help_key))
    args = parser.parse_args()
    settings = settings_from_args(args)
    if args.threads < 1 or not math.isfinite(args.timeout) or args.timeout <= 0 or not math.isfinite(args.maximum_seconds) or args.maximum_seconds < 2.5 or (args.limit is not None and args.limit < 1) or not args.audio_format.isalnum() or (args.calibration_cases and args.limit):
        parser.error(message('qwen_neighbor_bad_arguments'))
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    sentences = load_sentences(args.session.resolve(), args.audio_format)
    if args.limit is not None:
        sentences = sentences[:args.limit]
    activity = SpeechActivity(args.vad_model.resolve()) if args.vad_model else None
    reference = prepare_clip(args.reference.resolve(), output / 'audio-cache', activity, reference=True, maximum_seconds=args.maximum_seconds)
    if not reference.eligible:
        raise ValueError('voice_review_insufficient_reference')
    target_groups = matching_groups(sentences, args.reference.resolve())
    clips = []
    if not args.calibration_cases:
        for index, sentence in enumerate(sentences, 1):
            clips.append(prepare_clip(sentence.path, output / 'audio-cache', activity, sentence.text, sentence.mixed_voices, maximum_seconds=args.maximum_seconds))
            if index % 100 == 0 or index == len(sentences):
                record = dict(phase='preparing', done=index, total=len(sentences))
                write_json(output / 'progress.json', record)
                print(json.dumps(record), flush=True)
        write_json(output / 'input-snapshots.json', dict(reference=asdict(reference), sentences=[dict(block=row.block, sentence=row.sentence, **asdict(clip)) for row, clip in zip(sentences, clips)]))
    with QwenPairs(args.server, args.model, output, args.backend, args.threads, args.timeout) as verifier:
        try:
            self_score = verifier.compare(reference, reference)
            if self_score < 0.5:
                raise RuntimeError('qwen_neighbor_self_test_failed')
            print(json.dumps(dict(phase='server_ready', self_comparison=self_score)), flush=True)
            if args.calibration_cases:
                return calibrate(args.calibration_cases.resolve(), sentences, reference, verifier, settings, activity, output, args.maximum_seconds)
            return scan(sentences, clips, reference, verifier, settings, target_groups, output, args.audiobooks.resolve() if args.audiobooks else None, args.limit is not None)
        except BaseException as error:
            write_json(output / 'progress.json', dict(phase='failed', error=type(error).__name__, detail=str(error)))
            raise
        finally:
            with (output / 'pair-scores.jsonl').open('w', encoding='utf-8') as stream:
                for row in verifier.history:
                    stream.write(json.dumps(row, allow_nan=False) + '\n')

if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        print(message('error_voice_review_failed', error=message(str(error))), file=sys.stderr)
        raise SystemExit(1)
