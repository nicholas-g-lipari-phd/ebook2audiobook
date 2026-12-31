import argparse
import json
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / 'qwen-jev'
OUT.mkdir(exist_ok=True)
SERVER = ROOT / 'lib/classes/tts_engines/venvs/audiocpp/windows-x64-vulkan-acpp/audiocpp_server.exe'
MODEL = ROOT / 'models/quality-review/qwen-audio-jev/qwen-audio-jev/qwen-audio-3.1-jev-tiny-q8_0.gguf'
VOICE = ROOT / 'voices/__sessions/voice-SESSION_ID/eng/sf-1.wav'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--backend', default='cpu', choices=['cpu', 'vulkan'])
    args = parser.parse_args()
    reference = OUT / 'sf-1-reference.wav'
    subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-y', '-i', str(VOICE),
                    '-t', '10', '-ac', '1', '-ar', '16000', str(reference)], check=True)
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 0))
        port = probe.getsockname()[1]
    config = dict(host='127.0.0.1', port=port, backend=args.backend, threads=8,
                  lazy_load=False, models=[dict(id='voice-review', family='qwen_audio_jev',
                  path=str(MODEL), task='cls', mode='offline')])
    config_file = OUT / 'server.json'
    config_file.write_text(json.dumps(config, indent=2))
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with (OUT / 'server.log').open('w', encoding='utf-8') as log:
        server = subprocess.Popen([str(SERVER), '--config', str(config_file), '--no-ui'],
                                  cwd=SERVER.parent, stdin=subprocess.DEVNULL,
                                  stdout=log, stderr=subprocess.STDOUT, creationflags=0x08000000)
        try:
            deadline = time.monotonic() + 90
            while time.monotonic() < deadline:
                if server.poll() is not None:
                    raise RuntimeError(f'Server exited {server.returncode}')
                try:
                    with opener.open(f'http://127.0.0.1:{port}/health', timeout=2) as response:
                        if response.status == 200:
                            break
                except (OSError, urllib.error.URLError):
                    time.sleep(0.25)
            else:
                raise RuntimeError('Server startup timed out')
            print('SERVER READY', flush=True)
            payload = dict(model='voice-review', request=dict(audio=str(reference), voice_ref=str(reference),
                text='Are audio_0 and audio_1 spoken by the same person?',
                options=dict(decision_type='noul', question_id='q1',
                    criteria=json.dumps({'true': 'Same speaker.', 'false': 'Different speakers.'}),
                    audio_roles=json.dumps(['reference', 'comparison']))))
            started = time.monotonic()
            request = urllib.request.Request(f'http://127.0.0.1:{port}/v1/tasks/run',
                data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json'})
            try:
                with opener.open(request, timeout=180) as response:
                    result = json.load(response)
            except urllib.error.HTTPError as error:
                print('HTTP ERROR', error.code, error.read().decode()[:2500], flush=True)
                raise
            elapsed = time.monotonic() - started
            (OUT / 'self_test.json').write_text(json.dumps(result, indent=2))
            print(json.dumps({'seconds': round(elapsed, 3), 'result': result})[:5000], flush=True)
            saved = next((ROOT / 'tmp').glob('proc-SESSION_ID/*/__saved*.json'))
            blocks = json.loads(saved.read_text(encoding='utf-8'))['blocks']
            cases = []
            for block, sentence in [(23, 2), (12, 91), (21, 184), (16, 263),
                                    (18, 136), (7, 77), (24, 26), (10, 223)]:
                batch = 'repairs-round2' if (block, sentence) in [(23, 2), (12, 91), (21, 184), (16, 263)] else 'repairs'
                bad = OUT.parent / batch / f'original-block-{block}-sentence-{sentence}.flac'
                current = saved.parent / 'chapters/sentences' / blocks[block]['id'] / f'{sentence}.flac'
                cases.extend([(block, sentence, 'previously_rejected', bad),
                              (block, sentence, 'replacement', current)])
            for block, sentence in [(26, 288), (14, 273), (11, 348), (24, 45)]:
                path = saved.parent / 'chapters/sentences' / blocks[block]['id'] / f'{sentence}.flac'
                cases.append((block, sentence, 'previously_accepted', path))
            results = []
            for block, sentence, label, source in cases:
                comparison = OUT / 'comparison.wav'
                subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-y', '-i', str(source),
                                '-ac', '1', '-ar', '16000', str(comparison)], check=True)
                payload['request']['voice_ref'] = str(comparison)
                started = time.monotonic()
                request = urllib.request.Request(f'http://127.0.0.1:{port}/v1/tasks/run',
                    data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json'})
                with opener.open(request, timeout=180) as response:
                    result = json.load(response)
                probability = result['custom_schema_output']['data']['answers']['q1']['noul']
                row = dict(block=block, sentence=sentence, label=label, probability=probability,
                           seconds=round(time.monotonic() - started, 3))
                results.append(row)
                print(json.dumps(row), flush=True)
            (OUT / f'calibration-{args.backend}.json').write_text(json.dumps(results, indent=2))
        finally:
            server.terminate()
            server.wait(timeout=15)


if __name__ == '__main__':
    main()
