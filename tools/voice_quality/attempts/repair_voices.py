import csv
import hashlib
import json
import shutil
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import soundfile as sf
from gradio_client import Client

import check_voice as voice


ROOT = voice.ROOT
OUT = voice.OUT
SID = 'SESSION_ID'
AUDIOBOOKS = ROOT / f'audiobooks/gui/host/web-{SID}'
AUDIT = OUT / 'repairs'
AUDIT.mkdir(exist_ok=True)
with (OUT / 'voice_review_candidates.csv').open(encoding='utf-8') as stream:
    CANDIDATES = list(csv.DictReader(stream))
original = np.load(OUT / 'speaker_embeddings.npz')
REFERENCE = original['reference']
NARRATOR = voice.normalized(np.median(original['sentences'], axis=0))


def score(path):
    duration = sf.info(path).duration
    starts = [0] if duration <= 18 else [0, duration / 2 - 4, max(0, duration - 8)]
    vectors = [voice.embed(voice.load_audio(path, start, min(duration, 12) if duration <= 18 else 8))
               for start in starts]
    vector = voice.normalized(np.mean(vectors, axis=0))
    return dict(duration=round(duration, 3), reference_cosine=float(vector @ REFERENCE),
                narrator_cosine=float(vector @ NARRATOR),
                window_min_cosine=min(float(v @ REFERENCE) for v in vectors))


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def value(update):
    return update.get('value') if isinstance(update, dict) else update


def save_report(results):
    temporary = AUDIT / 'repair_results.new.json'
    temporary.write_text(json.dumps(results, indent=2), encoding='utf-8')
    temporary.replace(AUDIT / 'repair_results.json')


def main():
    client = Client('http://127.0.0.1:7860', download_files=False, verbose=False)
    client.predict(SID, api_name='/_refresh_interface')
    results = []
    existing = AUDIT / 'repair_results.json'
    completed = json.loads(existing.read_text()) if existing.exists() else []
    completed_by_key = {(r['block'], r['sentence']): r for r in completed}
    for rank, candidate in enumerate(CANDIDATES, 1):
        block = int(candidate['block'])
        sentence = int(candidate['sentence'])
        data = json.loads(voice.SESSION.read_text(encoding='utf-8'))
        current = data['blocks'][block]
        text = current['sentences'][sentence]
        assert Path(current['voice']).name == 'sf-1.wav'
        target = voice.SESSION.parent / 'chapters/sentences' / current['id'] / f'{sentence}.flac'
        manual = rank <= 7 or rank == 26
        backup = AUDIT / f'original-block-{block}-sentence-{sentence}.flac'
        if not backup.exists():
            shutil.copy2(target, backup)
        prior = completed_by_key.get((block, sentence))
        if prior and file_hash(target) == prior['sha256']:
            results.append(prior)
            continue
        before = score(target)
        record = dict(rank=rank, block=block, sentence=sentence,
                      original_reference_cosine=float(candidate['reference_cosine']),
                      editor='user' if manual else 'assistant', before=before, attempts=0)
        if not manual:
            part_rows = [r for r in voice.ROWS if r['part'] == candidate['part']]
            part_index = next(i for i, r in enumerate(part_rows)
                              if r['block'] == block and r['sentence'] == sentence)
            audiobook = AUDIOBOOKS / f"{candidate['part']}.mp3"
            opened = client.predict(SID, str(audiobook), json.dumps({'idx': part_index}),
                                    api_name='/_click_gr_audiobook_edit_btn')
            assert value(opened[0]) == text, f'Editor selected unexpected text at {block}/{sentence}'
            while True:
                record['attempts'] += 1
                preview = client.predict(SID, text, api_name='/_click_gr_audiobook_edit_sentence_btn')
                preview_value = value(preview[0])
                if isinstance(preview_value, dict):
                    preview_value = preview_value['path']
                assert preview_value, f'No preview for {block}/{sentence}'
                path = Path(preview_value)
                if not path.is_absolute():
                    path = ROOT / path
                preview_text = value(preview[1])
                if preview_text is not None:
                    assert preview_text == text, 'Synthesis changed sentence text'
                after = score(path)
                print(json.dumps(dict(block=block, sentence=sentence, attempt=record['attempts'], **after)), flush=True)
                if (after['reference_cosine'] >= 0.4
                        and after['window_min_cosine'] >= 0.4 and after['duration'] < 30):
                    accepted_hash = file_hash(path)
                    client.predict(SID, text, api_name='/_click_gr_audiobook_edit_save_btn')
                    assert file_hash(target) == accepted_hash, 'Saved sentence differs from accepted preview'
                    break
        record['after'] = score(target)
        record['sha256'] = file_hash(target)
        record['path'] = str(target)
        record['passes'] = (record['after']['reference_cosine'] >= 0.4
                            and record['after']['window_min_cosine'] >= 0.4
                            and record['after']['duration'] < 30)
        results.append(record)
        save_report(results)
        print(json.dumps({'completed': len(results), 'total': 26, 'manual': manual,
                          'block': block, 'sentence': sentence, 'passes': record['passes']}), flush=True)

    playlist = ET.Element('playlist', version='1', xmlns='http://xspf.org/ns/0/')
    ET.SubElement(playlist, 'title').text = 'Voice repairs in original WeSpeaker score order'
    tracks = ET.SubElement(playlist, 'trackList')
    for record in results:
        track = ET.SubElement(tracks, 'track')
        ET.SubElement(track, 'location').text = Path(record['path']).as_uri()
        ET.SubElement(track, 'title').text = (
            f"{record['rank']:02d} - Block {record['block']} sentence {record['sentence']} "
            f"- original score {record['original_reference_cosine']:.3f} - {record['editor']} edit"
        )
        ET.SubElement(track, 'duration').text = str(round(record['after']['duration'] * 1000))
    ET.indent(playlist)
    ET.ElementTree(playlist).write(OUT / 'voice-repairs-original-score.xspf', encoding='utf-8', xml_declaration=True)
    print('PLAYLIST CREATED', flush=True)
    print('COMPLETE: reviewed clips and playlist saved. MP3 export pending user action.', flush=True)


if __name__ == '__main__':
    main()
