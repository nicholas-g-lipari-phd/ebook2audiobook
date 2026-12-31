import csv
import hashlib
import json
import re
import socket
import subprocess
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from probe_qwen_jev import MODEL, OUT, ROOT, SERVER, VOICE


def wav_copy(source, target, limit=None):
    with sf.SoundFile(source) as stream:
        audio = stream.read(frames=-1 if limit is None else round(limit * stream.samplerate),
                            dtype='float32', always_2d=True).mean(axis=1)
        rate = stream.samplerate
    if rate != 16000:
        divisor = int(np.gcd(rate, 16000))
        audio = resample_poly(audio, 16000 // divisor, rate // divisor)
    sf.write(target, audio, 16000, subtype='PCM_16')


def main():
    saved = next((ROOT / 'tmp').glob('proc-SESSION_ID/*/__saved*.json'))
    blocks = json.loads(saved.read_text(encoding='utf-8'))['blocks']
    rows = json.loads((OUT.parent / 'sentences.json').read_text(encoding='utf-8'))
    old_scores = json.loads((OUT.parent / 'voice_results.json').read_text(encoding='utf-8'))
    score_lookup = {(r['block'], r['sentence']): r['reference_cosine'] for r in old_scores}
    rows.sort(key=lambda r: score_lookup[r['block'], r['sentence']])
    cues = {}
    books = ROOT / 'audiobooks/gui/host/web-SESSION_ID'
    for path in books.glob('*.vtt'):
        for match in re.finditer(r'block (\d+) sentence (\d+)\n([\d:.]+) --> ([\d:.]+)',
                                 path.read_text(encoding='utf-8')):
            block, sentence, start, end = match.groups()
            cues[int(block), int(sentence)] = (path.stem, start, end)
    assert len(cues) == len(rows) == 5695
    reference = OUT / 'sf-1-reference.wav'
    wav_copy(VOICE, reference, 10)
    comparison = OUT / 'scan-comparison.wav'
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 0))
        port = probe.getsockname()[1]
    config = dict(host='127.0.0.1', port=port, backend='vulkan', threads=8, lazy_load=False,
                  models=[dict(id='voice-review', family='qwen_audio_jev', path=str(MODEL),
                               task='cls', mode='offline')])
    config_file = OUT / 'scan-server.json'
    config_file.write_text(json.dumps(config, indent=2))
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    records = []
    journal = OUT / 'sentence_results.jsonl'
    if journal.exists():
        for line in journal.read_text(encoding='utf-8').splitlines():
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                break
    existing = {(r['block'], r['sentence']): r for r in records}
    with (OUT / 'scan-server.log').open('w', encoding='utf-8') as log:
        server = subprocess.Popen([str(SERVER), '--config', str(config_file), '--no-ui'],
                                  cwd=SERVER.parent, stdin=subprocess.DEVNULL,
                                  stdout=log, stderr=subprocess.STDOUT, creationflags=0x08000000)
        try:
            deadline = time.monotonic() + 90
            while time.monotonic() < deadline:
                if server.poll() is not None:
                    raise RuntimeError(f'Qwen server exited with {server.returncode}')
                try:
                    with opener.open(f'http://127.0.0.1:{port}/health', timeout=2) as response:
                        if response.status == 200:
                            break
                except (OSError, urllib.error.URLError):
                    time.sleep(0.25)
            else:
                raise RuntimeError('Qwen startup timed out')

            def compare(source):
                wav_copy(source, comparison, 20)
                payload = dict(model='voice-review', request=dict(audio=str(reference),
                    voice_ref=str(comparison), text='Are audio_0 and audio_1 spoken by the same person?',
                    options=dict(decision_type='noul', question_id='q1',
                        criteria=json.dumps({'true': 'Same speaker.', 'false': 'Different speakers.'}),
                        audio_roles=json.dumps(['reference', 'comparison']))))
                request = urllib.request.Request(f'http://127.0.0.1:{port}/v1/tasks/run',
                    data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json'})
                with opener.open(request, timeout=180) as response:
                    result = json.load(response)
                return result['custom_schema_output']['data']['answers']['q1']['noul']

            severe = []
            for block, sentence in [(18, 136), (7, 77), (24, 26), (10, 223)]:
                source = OUT.parent / 'repairs' / f'original-block-{block}-sentence-{sentence}.flac'
                probability = compare(source)
                severe.append(dict(block=block, sentence=sentence, label='severe_original', probability=probability))
                print(json.dumps(severe[-1]), flush=True)
            (OUT / 'severe_controls.json').write_text(json.dumps(severe, indent=2))
            started = time.monotonic()
            processed = 0
            results = []
            with journal.open('a', encoding='utf-8') as output:
                for index, row in enumerate(rows, 1):
                    block, sentence = row['block'], row['sentence']
                    path = saved.parent / 'chapters/sentences' / blocks[block]['id'] / f'{sentence}.flac'
                    digest = hashlib.sha256(path.read_bytes()).hexdigest()
                    previous = existing.get((block, sentence))
                    if previous and previous['sha256'] == digest:
                        results.append(previous)
                    else:
                        probability = compare(path)
                        part, start, end = cues[block, sentence]
                        record = dict(block=block, sentence=sentence, part=part, start=start, end=end,
                                      duration=sf.info(path).duration, same_speaker_probability=probability,
                                      original_wespeaker_score=score_lookup[block, sentence],
                                      sha256=digest, path=str(path))
                        output.write(json.dumps(record) + '\n')
                        output.flush()
                        results.append(record)
                        processed += 1
                    if index % 100 == 0 or index == len(rows):
                        elapsed = time.monotonic() - started
                        remaining = (elapsed / max(processed, 1)) * (len(rows) - index) / 60
                        print(json.dumps(dict(done=index, total=len(rows), elapsed_seconds=round(elapsed),
                                              remaining_minutes=round(remaining, 1),
                                              below_half=sum(r['same_speaker_probability'] < 0.5 for r in results))), flush=True)
            results.sort(key=lambda r: r['same_speaker_probability'])
            (OUT / 'ranked_results.json').write_text(json.dumps(results, indent=2))
            with (OUT / 'ranked_results.csv').open('w', encoding='utf-8', newline='') as output:
                writer = csv.DictWriter(output, fieldnames=list(results[0]))
                writer.writeheader()
                writer.writerows(results)
            playlist = ET.Element('playlist', version='1', xmlns='http://xspf.org/ns/0/')
            ET.SubElement(playlist, 'title').text = 'Qwen-Audio-Jev-Tiny lowest scoring twenty sentences'
            tracks = ET.SubElement(playlist, 'trackList')
            for index, row in enumerate(results[:20], 1):
                track = ET.SubElement(tracks, 'track')
                ET.SubElement(track, 'location').text = Path(row['path']).as_uri()
                ET.SubElement(track, 'title').text = (
                    f"{index:02d} - Block {row['block']} sentence {row['sentence']} "
                    f"- Qwen score {row['same_speaker_probability']:.5f}"
                )
            ET.indent(playlist)
            ET.ElementTree(playlist).write(OUT / 'lowest-twenty.xspf', encoding='utf-8', xml_declaration=True)
            print('COMPLETE', flush=True)
        finally:
            server.terminate()
            server.wait(timeout=15)


if __name__ == '__main__':
    main()
