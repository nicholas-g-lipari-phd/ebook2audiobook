import argparse
import csv
import json
import shutil
import time
import xml.etree.ElementTree as ET
from pathlib import Path

from gradio_client import Client

import repair_voices as repair


OUT = repair.OUT
ORIGINAL = json.loads((OUT / 'voice_results.json').read_text(encoding='utf-8'))
RANKED = sorted((r for r in ORIGINAL if r['reference_cosine'] >= 0.4),
                key=lambda r: r['reference_cosine'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repair-start', type=int, default=0)
    parser.add_argument('--repair-end', type=int, default=5)
    parser.add_argument('--repair-indices', default='')
    parser.add_argument('--review-start', type=int, default=5)
    parser.add_argument('--review-end', type=int, default=15)
    parser.add_argument('--batch', default='repairs-round2')
    parser.add_argument('--playlist', default='next-ten-cutoff-review.xspf')
    args = parser.parse_args()
    audit = OUT / args.batch
    audit.mkdir(exist_ok=True)
    selected = RANKED[args.repair_start:args.repair_end]
    if args.repair_indices:
        selected = [RANKED[int(index)] for index in args.repair_indices.split(',')]
    review = RANKED[args.review_start:args.review_end]
    client = Client('http://127.0.0.1:7860', download_files=False, verbose=False)
    client.predict({'id': repair.SID}, api_name='/_change_gr_restore_session')
    client.predict(repair.SID, api_name='/_refresh_interface')
    report = audit / 'repair_results.json'
    results = json.loads(report.read_text()) if report.exists() else []
    completed = {(r['block'], r['sentence']): r for r in results}
    for row in selected:
        block, sentence = row['block'], row['sentence']
        data = json.loads(repair.voice.SESSION.read_text(encoding='utf-8'))
        current = data['blocks'][block]
        text = current['sentences'][sentence]
        assert Path(current['voice']).name == 'sf-1.wav'
        target = repair.voice.SESSION.parent / 'chapters/sentences' / current['id'] / f'{sentence}.flac'
        previous = completed.get((block, sentence))
        if previous and repair.file_hash(target) == previous['sha256']:
            continue
        backup = audit / f'original-block-{block}-sentence-{sentence}.flac'
        if not backup.exists():
            shutil.copy2(target, backup)
        record = dict(block=block, sentence=sentence, original_score=row['reference_cosine'],
                      before=repair.score(target), attempts=0)
        part_rows = [r for r in repair.voice.ROWS if r['part'] == row['part']]
        index = next(i for i, r in enumerate(part_rows)
                     if r['block'] == block and r['sentence'] == sentence)
        audiobook = repair.AUDIOBOOKS / f"{row['part']}.mp3"
        opened = client.predict(repair.SID, str(audiobook), json.dumps({'idx': index}),
                                api_name='/_click_gr_audiobook_edit_btn')
        assert repair.value(opened[0]) == text, 'Editor selected unexpected sentence'
        while True:
            record['attempts'] += 1
            preview = client.predict(repair.SID, text, api_name='/_click_gr_audiobook_edit_sentence_btn')
            preview_value = repair.value(preview[0])
            if isinstance(preview_value, dict):
                preview_value = preview_value['path']
            assert preview_value, 'Synthesis did not produce a preview'
            path = Path(preview_value)
            if not path.is_absolute():
                path = repair.ROOT / path
            preview_text = repair.value(preview[1])
            assert preview_text is None or preview_text == text, 'Synthesis changed sentence text'
            after = repair.score(path)
            print(json.dumps(dict(block=block, sentence=sentence, attempt=record['attempts'], **after)), flush=True)
            if after['reference_cosine'] >= 0.6 and after['window_min_cosine'] >= 0.6 and after['duration'] < 30:
                accepted_hash = repair.file_hash(path)
                client.predict(repair.SID, text, api_name='/_click_gr_audiobook_edit_save_btn')
                assert repair.file_hash(target) == accepted_hash
                break
        record.update(after=repair.score(target), sha256=repair.file_hash(target), path=str(target))
        results.append(record)
        report.write_text(json.dumps(results, indent=2), encoding='utf-8')
        print(f'REPAIRED {len(results)}/{len(selected)}', flush=True)

    if not review:
        print(f'COMPLETE: {len(selected)} repaired sentences. MP3 export pending user action.', flush=True)
        return
    blocks = json.loads(repair.voice.SESSION.read_text(encoding='utf-8'))['blocks']
    playlist = ET.Element('playlist', version='1', xmlns='http://xspf.org/ns/0/')
    ET.SubElement(playlist, 'title').text = 'Next ten sentences in original WeSpeaker score order'
    tracks = ET.SubElement(playlist, 'trackList')
    for index, row in enumerate(review, 1):
        path = repair.voice.SESSION.parent / 'chapters/sentences' / blocks[row['block']]['id'] / f"{row['sentence']}.flac"
        assert path.is_file()
        track = ET.SubElement(tracks, 'track')
        ET.SubElement(track, 'location').text = path.resolve().as_uri()
        ET.SubElement(track, 'title').text = (
            f"{index:02d} - Block {row['block']} sentence {row['sentence']} "
            f"- original score {row['reference_cosine']:.5f}"
        )
        ET.SubElement(track, 'duration').text = str(round(row['duration'] * 1000))
    ET.indent(playlist)
    ET.ElementTree(playlist).write(OUT / args.playlist, encoding='utf-8', xml_declaration=True)
    (audit / 'next_ten.json').write_text(json.dumps(review, indent=2), encoding='utf-8')
    print('PLAYLIST CREATED', flush=True)
    print(f'COMPLETE: {len(selected)} repaired sentences and {len(review)}-track playlist. MP3 export pending user action.', flush=True)


if __name__ == '__main__':
    main()
