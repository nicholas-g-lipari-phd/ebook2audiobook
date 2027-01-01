from pathlib import Path
import json, math, sqlite3, sys, unittest, tempfile
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from voice_quality.neighbors import NeighborSettings, analyze_neighbors
from voice_quality.speakers import cache_vector
from check_audiobook_voice_changes import expected_voices, load_sentences, write_reports

def vectors(angles:list[float])->np.ndarray:
    return np.array([[math.cos(math.radians(angle)), math.sin(math.radians(angle))] for angle in angles])

class VoiceNeighborTests(unittest.TestCase):
    def test_stable_voice_uses_sparse_reference_checks(self)->None:
        data = vectors([0.0] * 201)
        calls = []
        def reference(index:int)->float:
            calls.append(index)
            return 0.9
        result = analyze_neighbors(data, reference, settings=NeighborSettings(anchor_interval=50))
        self.assertEqual(result['candidates'], 0)
        self.assertEqual(calls, [0, 50, 100, 150, 200])

    def test_both_neighbors_and_bridge_identify_isolated_error(self)->None:
        data = vectors([0, 2, 90, -2, 0])
        result = analyze_neighbors(data, lambda index: float(data[index, 0]))
        flagged = [row['index'] for row in result['sentences'] if row['candidate']]
        self.assertEqual(flagged, [2])
        self.assertIn('both_neighbors_agree_on_another_voice', result['sentences'][2]['reasons'])
        self.assertGreater(result['sentences'][2]['bridge_score'], 0.99)

    def test_uniform_wrong_voice_is_caught_by_reference_anchors(self)->None:
        data = vectors([90] * 120)
        result = analyze_neighbors(data, lambda index: 0.1)
        self.assertEqual(result['candidates'], 120)
        self.assertTrue(all(row['previous_score'] is None or row['previous_score'] > 0.99 for row in result['sentences']))

    def test_wrong_run_recovers_at_both_boundaries(self)->None:
        data = vectors([0] * 5 + [90] * 8 + [0] * 5)
        result = analyze_neighbors(data, lambda index: float(data[index, 0]))
        self.assertEqual([row['index'] for row in result['sentences'] if row['candidate']], list(range(5, 13)))

    def test_gradual_drift_does_not_train_itself_into_the_baseline(self)->None:
        data = vectors(list(range(0, 91, 3)))
        settings = NeighborSettings(anchor_interval=10)
        result = analyze_neighbors(data, lambda index: float(data[index, 0]), settings=settings)
        flagged = [row['index'] for row in result['sentences'] if row['candidate']]
        self.assertEqual(flagged, list(range(21, 31)))
        self.assertTrue(all(row['next_score'] is None or row['next_score'] > 0.99 for row in result['sentences']))

    def test_low_reference_alone_does_not_flag_stable_context(self)->None:
        data = vectors([0] * 9)
        result = analyze_neighbors(data, lambda index: 0.4 if index == 3 else 0.9,
            settings=NeighborSettings(anchor_interval=3))
        self.assertEqual(result['candidates'], 0)
        self.assertIn('reference_only_mismatch_with_stable_context', result['sentences'][3]['cautions'])

    def test_intentional_voice_boundary_and_unreliable_speech(self)->None:
        data = vectors([0, 0, 90, 90, 90])
        result = analyze_neighbors(data, lambda index: 0.9 if index < 2 else None,
            groups=['first', 'first', 'second', 'second', 'second'])
        self.assertEqual(result['candidates'], 0)
        self.assertIsNone(result['sentences'][1]['next_score'])
        result = analyze_neighbors(vectors([0, 90, 0]), lambda index: 0.9, eligible=[True, False, True])
        self.assertEqual(result['candidates'], 0)
        self.assertIn('insufficient_reliable_speech', result['sentences'][1]['cautions'])

    def test_single_sentence_and_invalid_input(self)->None:
        result = analyze_neighbors(vectors([0]), lambda index: 0.9)
        self.assertEqual(result['reference_checks'], 1)
        self.assertEqual(result['candidates'], 0)
        with self.assertRaises(ValueError):
            analyze_neighbors(np.array([[float('nan'), 0]]), lambda index: 0.9)
        with self.assertRaises(ValueError):
            analyze_neighbors(vectors([0]), lambda index: float('nan'))

    def test_concurrent_cache_writers_keep_a_complete_vector(self)->None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'speaker.npy'
            value = np.array([1.0, 0.0], dtype=np.float32)
            with ThreadPoolExecutor(max_workers=4) as pool:
                list(pool.map(lambda index: cache_vector(path, value), range(30)))
            np.testing.assert_array_equal(np.load(path, allow_pickle=False), value)
            self.assertEqual(list(Path(directory).glob('*.tmp')), [])

    def test_inline_voice_state_and_intentional_mixture(self)->None:
        voices, active = expected_voices('First. [ voice : alternate.wav ] Second.', 'reference.wav', None)
        self.assertEqual(voices, {'reference.wav', 'alternate.wav'})
        self.assertEqual(active, 'alternate.wav')
        voices, active = expected_voices('Continued. [/ voice ] Back.', 'reference.wav', active)
        self.assertEqual(voices, {'reference.wav', 'alternate.wav'})
        self.assertIsNone(active)

    def test_playlist_keeps_verified_offsets_and_excludes_stale_candidates(self)->None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            row = dict(block=1, sentence=2, candidate=True, reasons=['automated_candidate'],
                path=str(root / 'sentence.flac'), playlist_source=str(root / 'part.mp3'),
                playlist_start=1.25, playlist_end=4.5, stale=False)
            stale = dict(row, sentence=3, stale=True)
            write_reports(root, [row, stale], dict(test=True))
            playlist = ET.parse(root / 'candidates.xspf')
            tracks = playlist.findall('.//{http://xspf.org/ns/0/}track')
            self.assertEqual(len(tracks), 1)
            self.assertEqual(tracks[0].find('{http://xspf.org/ns/0/}location').text, (root / 'part.mp3').as_uri())
            options = tracks[0].findall('.//{http://www.videolan.org/vlc/playlist/ns/0/}option')
            self.assertEqual([item.text for item in options], ['start-time=1.250', 'stop-time=4.500'])

    def test_saved_json_keeps_original_block_and_sentence_numbers(self)->None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            audio = root / 'chapters/sentences/kept'
            audio.mkdir(parents=True)
            for index in (0, 1):
                (audio / f'{index}.flac').touch()
            data = dict(voice='reference.wav', blocks=[dict(id='omitted', keep=False, sentences=['Skipped.']),
                dict(id='kept', keep=True, sentences=['[voice:alternate.wav] First.', 'Second. [/voice]'])])
            path = root / 'saved.json'
            path.write_text(json.dumps(data))
            rows = load_sentences(path, 'flac')
            self.assertEqual([(r.block, r.sentence) for r in rows], [(1, 0), (1, 1)])
            self.assertEqual([r.voice for r in rows], ['alternate.wav', 'alternate.wav'])

    def test_sqlite_reader_preserves_sparse_block_indices(self)->None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            audio = root / 'chapters/sentences/chapter'
            audio.mkdir(parents=True)
            (audio / '0.flac').touch()
            path = root / 'current.db'
            with closing(sqlite3.connect(path)) as connection:
                connection.executescript('CREATE TABLE blocks(id TEXT, idx INTEGER, keep INTEGER, voice TEXT); CREATE TABLE sentences(block_id TEXT, idx INTEGER, text TEXT); CREATE TABLE stamp(id INTEGER, voice TEXT);')
                connection.execute('INSERT INTO blocks VALUES (?, ?, ?, ?)', ('chapter', 7, 1, 'reference.wav'))
                connection.execute('INSERT INTO sentences VALUES (?, ?, ?)', ('chapter', 0, 'Test sentence.'))
                connection.execute('INSERT INTO stamp VALUES (?, ?)', (1, 'reference.wav'))
                connection.commit()
            rows = load_sentences(path, 'flac')
            self.assertEqual([(r.block, r.sentence) for r in rows], [(7, 0)])

if __name__ == '__main__':
    unittest.main()
