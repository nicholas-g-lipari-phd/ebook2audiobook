from pathlib import Path
from unittest.mock import Mock, patch
import io, json, sys, tempfile, unittest
import numpy as np
import soundfile as sf
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from voice_quality.neighbors import NeighborSettings, analyze_pairwise
from voice_quality.qwen import QwenPairs, prepare_clip
from check_audiobook_qwen_neighbors import finalize_rows, matching_groups, settings_from_args
from check_audiobook_voice_changes import Sentence
from argparse import Namespace

class Response(io.BytesIO):
    status = 200

class QwenNeighborTests(unittest.TestCase):
    def test_direct_probabilities_and_neighbor_bridge(self)->None:
        values = {(0, 1): 0.08, (1, 2): 0.12, (0, 2): 0.999}
        calls = []
        def compare(left:int, right:int)->float:
            calls.append((left, right))
            return values[(left, right)]
        result = analyze_pairwise(3, compare, lambda index: 0.99,
            settings=NeighborSettings(0.8, 0.9, 0.8))
        self.assertEqual([row['index'] for row in result['sentences'] if row['candidate']], [1])
        self.assertEqual(result['sentences'][1]['previous_score'], 0.08)
        self.assertEqual(result['sentences'][1]['next_score'], 0.12)
        self.assertEqual(result['sentences'][1]['bridge_score'], 0.999)
        self.assertEqual(len(calls), len(set(calls)))

    def test_stable_wrong_run_requires_reference_anchors(self)->None:
        result = analyze_pairwise(60, lambda left, right: 0.999, lambda index: 0.02)
        self.assertEqual(result['candidates'], 60)

    def test_probability_validation_and_unreliable_speech(self)->None:
        with self.assertRaises(ValueError):
            analyze_pairwise(2, lambda left, right: float('nan'), lambda index: 0.9)
        result = analyze_pairwise(3, lambda left, right: None, lambda index: 0.1, eligible=[False]*3)
        self.assertEqual(result['candidates'], 0)
        self.assertEqual(result['reference_checks'], 0)

    def test_explicit_other_voice_does_not_borrow_reference(self)->None:
        rows = [Sentence(0, 0, 'block', 'Test.', 'other.wav', Path('0.flac'))]
        self.assertEqual(matching_groups(rows, Path('reference.wav')), set())
        rows.append(Sentence(1, 0, 'default', 'Test.', '', Path('1.flac')))
        self.assertEqual(matching_groups(rows, Path('reference.wav')), {''})

    def test_invalid_threshold_profiles(self)->None:
        args = Namespace(settings=None, edge_threshold=float('nan'), bridge_threshold=None, reference_threshold=None, anchor_interval=None)
        with self.assertRaises(ValueError):
            settings_from_args(args)
        args.edge_threshold = None
        args.anchor_interval = 1.5
        with self.assertRaises(ValueError):
            settings_from_args(args)

    def test_stale_sentence_cannot_keep_export_claims(self)->None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'source.wav'
            sf.write(source, np.full(64000, 0.1, dtype=np.float32), 16000)
            clip = prepare_clip(source, root / 'audio')
            sentence = Sentence(0, 0, 'block', 'A test sentence.', '', source)
            result = analyze_pairwise(1, lambda left, right: 0.9, lambda index: 0.9)
            sf.write(source, np.full(64000, 0.2, dtype=np.float32), 16000)
            rows, changed = finalize_rows([sentence], [clip], result, None)
            self.assertTrue(rows[0]['stale'])
            self.assertEqual(changed, [dict(block=0, sentence=0)])
            self.assertEqual(rows[0]['mp3_start'], '')
            self.assertEqual(rows[0]['export_verification'], 'source_changed_after_scoring')

    def test_startup_failure_closes_resources(self)->None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            server, model = root / 'server', root / 'model'
            server.write_bytes(b'local-runtime')
            model.write_bytes(b'local-model')
            process = Mock()
            process.poll.return_value = 1
            with patch('voice_quality.qwen.subprocess.Popen', return_value=process):
                verifier = QwenPairs(server, model, root / 'results')
                with self.assertRaises(RuntimeError):
                    verifier.__enter__()
                self.assertIsNone(verifier.connection)
                self.assertTrue(verifier.log.closed)
                process.terminate.assert_not_called()
    def test_snapshot_gates_and_content_changes(self)->None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / 'source.wav'
            sf.write(path, np.full(64000, 0.1, dtype=np.float32), 16000)
            clip = prepare_clip(path, root / 'cache')
            self.assertTrue(clip.eligible)
            self.assertEqual(clip.duration, 4.0)
            self.assertFalse(prepare_clip(path, root / 'cache', mixed_voices=True).eligible)
            activity = Mock()
            activity.seconds.return_value = 1.0
            self.assertFalse(prepare_clip(path, root / 'cache', activity).eligible)
            sf.write(path, np.full(64000, 0.2, dtype=np.float32), 16000)
            changed = prepare_clip(path, root / 'cache')
            self.assertNotEqual(clip.source_sha256, changed.source_sha256)
            self.assertNotEqual(clip.wav_sha256, changed.wav_sha256)
            self.assertNotEqual(clip.wav, changed.wav)

    def test_pair_cache_keeps_direction_and_model_identity(self)->None:
        self.exercise_cache(False)

    def test_invalid_model_output_is_not_cached(self)->None:
        self.exercise_cache(True)

    def exercise_cache(self, invalid:bool)->None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            server, model = root / 'server', root / 'model'
            server.write_bytes(b'local-runtime')
            model.write_bytes(b'local-model')
            path = root / 'source.wav'
            sf.write(path, np.full(64000, 0.1, dtype=np.float32), 16000)
            left = prepare_clip(path, root / 'audio')
            sf.write(path, np.full(64000, 0.2, dtype=np.float32), 16000)
            right = prepare_clip(path, root / 'audio')
            responses = iter([float('nan')] if invalid else [0.91, 0.22, 0.93])
            def open_request(request:object, timeout:float)->Response:
                if isinstance(request, str):
                    return Response(b'{}')
                return Response(json.dumps(dict(custom_schema_output=dict(data=dict(answers=dict(q1=dict(noul=next(responses))))))).encode())
            process = Mock()
            process.poll.return_value = None
            with patch('voice_quality.qwen.subprocess.Popen', return_value=process):
                verifier = QwenPairs(server, model, root / 'results', backend='cpu')
                verifier.opener.open = open_request
                with verifier:
                    if invalid:
                        with self.assertRaises(ValueError):
                            verifier.compare(left, right)
                        self.assertEqual(verifier.connection.execute('SELECT COUNT(*) FROM pairs').fetchone()[0], 0)
                    else:
                        self.assertEqual(verifier.compare(left, right), 0.91)
                        self.assertEqual(verifier.compare(left, right), 0.91)
                        self.assertEqual(verifier.compare(right, left), 0.22)
                        self.assertEqual(verifier.requests, 2)
                        self.assertEqual(verifier.cache_hits, 1)
                process.terminate.assert_called_once()
                if not invalid:
                    resumed = QwenPairs(server, model, root / 'results', backend='cpu')
                    resumed.opener.open = open_request
                    with resumed:
                        self.assertEqual(resumed.compare(left, right), 0.91)
                        self.assertEqual(resumed.requests, 0)
                        self.assertEqual(resumed.cache_hits, 1)
                    model.write_bytes(b'new-model-version')
                    replacement = QwenPairs(server, model, root / 'results', backend='cpu')
                    replacement.opener.open = open_request
                    with replacement:
                        self.assertEqual(replacement.compare(left, right), 0.93)
                        self.assertEqual(replacement.requests, 1)
                        self.assertEqual(replacement.cache_hits, 0)

if __name__ == '__main__':
    unittest.main()
