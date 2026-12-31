import hashlib
import json
import shutil
import subprocess
import time
from pathlib import Path

from gradio_client import Client


ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
SID = 'SESSION_ID'
BOOK = ROOT / f'audiobooks/gui/host/web-{SID}'


def value(update):
    return update.get('value') if isinstance(update, dict) else update


def main():
    client = Client('http://127.0.0.1:7860', download_files=False, verbose=False)
    client.predict({'id': SID}, api_name='/_change_gr_restore_session')
    client.predict(SID, api_name='/_refresh_interface')
    part1 = BOOK / 'Example_Book_part1.mp3'
    started = time.time()
    print('ASSEMBLY STARTED', flush=True)
    client.predict(SID, str(part1), api_name='/_click_gr_audiobook_export_btn')
    entries = []
    for index in range(1, 9):
        audio = BOOK / f'Example_Book_part{index}.mp3'
        subtitles = audio.with_suffix('.vtt')
        assert audio.stat().st_mtime >= started
        assert subtitles.stat().st_mtime >= started
        probe = subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration',
                                '-of', 'json', str(audio)], check=True, capture_output=True, text=True)
        duration = float(json.loads(probe.stdout)['format']['duration'])
        assert duration > 0
        for source in (audio, subtitles):
            destination = ROOT / 'audiobooks' / source.name
            temporary = destination.with_suffix(destination.suffix + '.copying')
            shutil.copy2(source, temporary)
            assert hashlib.sha256(source.read_bytes()).digest() == hashlib.sha256(temporary.read_bytes()).digest()
            temporary.replace(destination)
        entries.append(dict(part=index, path=str(audio), duration=duration))
        print(f'COPIED part {index} MP3 and VTT', flush=True)

    # Re-open the assembled book through the normal interface and player events.
    client.predict(SID, api_name='/_refresh_interface')
    client.predict(SID, str(part1), api_name='/_change_gr_audiobook_list')
    player = client.predict(SID, api_name='/_update_gr_audiobook_player')
    refresh = client.predict(SID, api_name='/_refresh_interface')
    choices = [item['choices'] for item in refresh if isinstance(item, dict)
               and 'choices' in item and any('.mp3' in str(option) for option in item['choices'])]
    assert choices and len(choices[0]) == 8
    (OUT / 'assembly_restoration.json').write_text(json.dumps(dict(parts=entries,
        restored_choices=choices[0], player_output_types=[type(item).__name__ for item in player]), indent=2), encoding='utf-8')
    print('COMPLETE: eight MP3/VTT pairs copied, eight session choices restored, player reloaded', flush=True)


if __name__ == '__main__':
    main()
