import json, sys, tempfile, unittest
from hashlib import md5
from pathlib import Path
from unittest.mock import patch, Mock
import numpy as np
import soundfile as sf
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.voice_quality.duration import duration_flags, chapter_warnings
from tools.voice_quality.review import run_review, record_decision, session_files
from tools.voice_quality.wording import wording_flags, Transcriber
from tools.voice_quality.qwen import hash_file
from lib.quality_panel import choices, selected_row

class SyntheticSpeaker:
    def encode(self, audio, digest=''):
        vector = np.array([np.mean(audio > 0), np.mean(audio < 0)])
        return vector / np.linalg.norm(vector)

    def reference_profile(self, audio):
        return self.encode(audio)

class ReviewTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.exports = self.root / 'exports'
        self.exports.mkdir()
        self.process = self.root / md5(b'sample').hexdigest()
        self.clips = self.process / 'chapters' / 'sentences' / 'test'
        self.clips.mkdir(parents=True)
        self.session = dict(id='local', session_dir=str(self.root), audiobooks_dir=str(self.exports))
        self.book = self.exports / 'sample_part2.mp3'
        self.book.touch()
        self.text = 'The paper boat floated across the quiet pond.'
        self.saved = self.process / '__saved_sample.json'
        blocks = [dict(id='empty', keep=False), dict(id='test', keep=True, text=self.text, sentences=[self.text]*9)]
        self.saved.write_text(json.dumps(dict(blocks=blocks)), encoding='utf8')
        for index in range(9):
            data = np.ones(16000*8, dtype='float32') * 0.1
            if index == 3:
                data *= -1
            if index == 6:
                data[:64000] *= -1
            sf.write(self.clips / f'{index}.flac', data, 16000)
        for stem in ('sample_part1', 'unrelated'):
            (self.exports / f'{stem}.mp3').touch()
            (self.exports / f'{stem}.vtt').write_text('WEBVTT\n\nblock 1 sentence 3\n00:00:05.000 --> 00:00:13.000\nText\n',encoding='utf8')

    def run_check(self, voice=False, wording=False):
        return run_review(self.session, str(self.book), self.root, 'flac', voice, wording, lambda *args:None)

    def test_length_outliers(self):
        samples = [(self.text, 4.0)] * 20 + [(self.text, 660), (self.text, 0.3)]
        self.assertEqual(duration_flags(samples), {20:'too_long', 21:'too_short'})
        self.assertEqual(duration_flags([('[pause:10]', 10)]), {})
        sf.write(self.clips / '1.flac', np.ones(16000*32)*.1, 16000)
        self.assertEqual(chapter_warnings(self.clips, [self.text]*9, 'flac'), {1:'too_long'})
        result = self.run_check()
        self.assertEqual(result['rows'][1]['reasons'], ['too_long'])
        self.assertTrue(Path(result['playlist']).exists())

    def test_sustained_partial_and_family(self):
        with patch('tools.voice_quality.voice.speaker_model', return_value=SyntheticSpeaker()), \
            patch('tools.voice_quality.review.verify_export', return_value=dict(verified=True, reason='aligned', shift=0.02)):
            result = self.run_check(voice=True)
        self.assertEqual(result['rows'][3]['reasons'], ['voice_sustained'])
        self.assertEqual(result['rows'][6]['reasons'], ['voice_partial'])
        self.assertEqual(result['rows'][3]['mp3_start'], '00:00:05.020')
        self.assertEqual(result['rows'][6]['mp3_start'], '')
        self.assertEqual(len(choices(result, False)), 2)
        self.assertEqual(len(choices(result, True)), 9)
        self.assertEqual(result['summary']['total'], 9)
        self.assertIn('review_voice', result['summary']['seconds'])

    def test_wording_and_retries(self):
        self.assertEqual(wording_flags("We're ready[break]!",lambda speed:'We are ready.')['reasons'],[])
        self.assertIn('spaced_capitals', wording_flags('N O!',lambda speed:'No!')['reasons'])
        self.assertEqual(wording_flags('A blue boat.', lambda speed:'A red boat.')['reasons'],['wording_repeated'])
        self.assertEqual(wording_flags('A blue boat.', lambda speed:'A red boat.' if speed == 1000 else 'A blue boat.')['reasons'],[])
        worker = Mock()
        worker.transcribe.side_effect = lambda sentence, digest, speed: self.text if sentence.sentence != 4 else self.text.replace('pond', 'road')
        with patch('tools.voice_quality.review.asr_runtime', return_value=(None,None,'cpu')), \
            patch('tools.voice_quality.review.Transcriber') as engine:
            engine.return_value.__enter__.return_value = worker
            result = self.run_check(wording=True)
        self.assertEqual(worker.transcribe.call_count, 11)
        self.assertEqual(result['rows'][4]['reasons'], ['wording_repeated'])
        self.assertEqual(result['summary']['candidates'], 1)

    def test_versioned_listening(self):
        result = self.run_check()
        row = selected_row(result, 1, 'local', str(self.book))
        record_decision(Path(result['cache']), row, 'rejected', True)
        current = self.run_check()['rows'][1]
        self.assertTrue(current['held_out'])
        self.assertEqual(current['decision'], 'rejected')
        cache = Path(result['cache'])
        self.assertEqual(json.loads((cache / 'calibration-cases.json').read_text()), [])
        self.assertEqual(len(json.loads((cache / 'evaluation-cases.json').read_text())), 1)
        self.assertEqual(self.run_check()['summary']['evaluation']['rejected'], 1)
        sf.write(self.clips / '1.flac', np.ones(16000*4)*.1, 16000)
        with self.assertRaises(ValueError):
            selected_row(result, 1, 'local', str(self.book))
        self.assertNotIn('decision', self.run_check()['rows'][1])

    def test_other_session_rejected(self):
        with self.assertRaises(ValueError):
            session_files(self.session, str(self.saved))
        with self.assertRaises(ValueError):
            selected_row(self.run_check(), 0, 'other', str(self.book))

    def test_review_render_and_save(self):
        import gradio as gr
        from types import SimpleNamespace
        from lib.quality_panel import connect, panel

        review = self.run_check()
        row = review['rows'][3]
        source = Path(row['path'])
        before = source.read_bytes()
        self.session['status'] = 'ready'
        context = SimpleNamespace(get_session=lambda sid:self.session)
        def open_edit(sid, selected, cue, target):
            self.assertEqual(target['sentence'], 3)
            self.session['audiobook_edit_block_id'] = 'test'
            return None, dict(visible=True)
        def render_edit(sid, text, path):
            self.session['audiobook_edit_preview_text'] = text
            sf.write(path, np.ones(16000*4)*.2, 16000)
            return None, None, dict(interactive=True)
        def save_edit(sid, text, review):
            self.assertTrue(review)
            Path(self.session['audiobook_edit_preview']).replace(source)
            return [None, dict(visible=False)] + [None]*7 + [dict(visible=True)]
        with gr.Blocks(analytics_enabled=False) as app:
            controls = panel()
            connect(controls, gr.Textbox(), gr.Dropdown(), context, ('ready',), Mock(), Mock(),
                'flac', self.root, open_edit, render_edit, save_edit, gr.Button())
        callbacks = {fn.api_name:fn.fn for fn in app.fns.values()}
        args = (review, 3, 'local', str(self.book))
        preview = callbacks['render_take'](*args, None)[0]
        self.assertEqual(source.read_bytes(), before)
        self.assertIsNone(self.session['audiobook_edit_block_id'])
        callbacks['clear_take'](preview)
        self.assertFalse(Path(preview['path']).exists())
        preview = callbacks['render_take'](*args, None)[0]
        self.assertIsNotNone(callbacks['save_take'](review, 4, 'local', str(self.book), preview, True)[1])
        self.assertEqual(source.read_bytes(), before)
        saved = callbacks['save_take'](*args, preview, True)
        self.assertIsNone(saved[1])
        self.assertTrue(saved[6]['visible'])
        self.assertEqual(review['rows'][3]['sha256'], hash_file(source))
        self.assertEqual(review['rows'][3]['duration'], 4)
        self.assertEqual(review['rows'][3]['mp3_start'], '')
        self.assertIsNotNone(callbacks['save_take'](*args, preview, True)[1])
        self.assertIsNotNone(callbacks['render_take'](*args, None)[0])

    def test_transcript_cache(self):
        import io
        server = self.root / 'server'
        server.touch()
        sentence = Mock(path=self.clips / '1.flac')
        with Transcriber(server, server, self.root, 'cpu') as worker:
            worker.start = Mock()
            worker.url = 'http://127.0.0.1'
            worker.opener.open = Mock(return_value=io.BytesIO(b'{"text":"sample"}'))
            digest = hash_file(sentence.path)
            self.assertEqual(worker.transcribe(sentence, digest, 1000), 'sample')
            self.assertEqual(worker.transcribe(sentence, digest, 1000), 'sample')
            self.assertEqual(worker.opener.open.call_count, 1)
            self.assertIn(b'RIFF', worker.opener.open.call_args.args[0].data)

if __name__ == '__main__':
    unittest.main()
