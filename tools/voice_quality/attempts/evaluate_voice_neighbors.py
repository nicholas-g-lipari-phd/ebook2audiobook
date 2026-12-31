"""Private listening-control evaluation; never changes session audio."""
import json, re, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
WORKTREE = ROOT.parent / 'ebook2audiobook-voice-consistency-review'
sys.path.insert(0, str(WORKTREE / 'tools'))
from check_audiobook_voice_changes import load_sentences
from voice_quality.neighbors import NeighborSettings, analyze_neighbors
from voice_quality.speakers import SpeakerEncoder, SpeechActivity, read_snapshot, SAMPLE_RATE
BASE = ROOT / 'tmp/quality-review'
OUT = BASE / 'neighbor-controls'
OUT.mkdir(exist_ok=True)
session = next((ROOT / 'tmp').glob('proc-SESSION_ID/*/__saved*.json'))
sentences = load_sentences(session, 'flac')
indices = {(row.block, row.sentence): index for index, row in enumerate(sentences)}
encoder = SpeakerEncoder(ROOT / 'models/quality-review/wespeaker-voxceleb-resnet34/voxceleb_resnet34.onnx', OUT / 'cache')
vad = SpeechActivity(ROOT / 'models/quality-review/silero-vad/silero_vad.onnx')
reference = next((ROOT / 'voices/__sessions').glob('voice-SESSION_ID/eng/sf-1.wav'))
profile = encoder.reference_profile(read_snapshot(reference)[0])
cases = []
for name in ('repairs-round2', 'repairs-round3', 'repairs-round4', 'repairs-round5'):
    for row in json.loads((BASE / name / 'repair_results.json').read_text()):
        key = row['block'], row['sentence']
        cases.append(('rejected_original', key, BASE / name / f'original-block-{key[0]}-sentence-{key[1]}.flac'))
        cases.append(('current_repair', key, sentences[indices[key]].path))
ranked = sorted((r for r in json.loads((BASE / 'voice_results.json').read_text()) if r['reference_cosine'] >= 0.4), key=lambda r: r['reference_cosine'])
for index in (13,14,15,16,17,18,19,25,26,29,31,32,33,34):
    key = ranked[index]['block'], ranked[index]['sentence']
    cases.append(('accepted_control', key, sentences[indices[key]].path))
memo = {}
def measure(path, text):
    if str(path) not in memo:
        audio, digest = read_snapshot(path)
        eligible = len(audio) / SAMPLE_RATE >= 2.5 and vad.seconds(audio) >= 1.5 and not re.search(r'([a-zA-Z])\1{4,}', text)
        memo[str(path)] = (encoder.encode(audio, digest), bool(eligible))
    return memo[str(path)]
results = []
datasets = []
for number, (label, key, path) in enumerate(cases, 1):
    center = indices[key]
    local = sentences[center-1:center+2]
    measurements = [measure(path if i == 1 else sentence.path, sentence.text) for i, sentence in enumerate(local)]
    vectors = np.stack([item[0] for item in measurements])
    eligible = [item[1] for item in measurements]
    datasets.append((label, vectors, eligible))
    result = analyze_neighbors(vectors, lambda i: float(np.clip(vectors[i] @ profile, -1, 1)), eligible=eligible)
    results.append(dict(label=label, block=key[0], sentence=key[1], **result['sentences'][1]))
    print(json.dumps(dict(done=number, total=len(cases), label=label, candidate=results[-1]['candidate'])), flush=True)
summary = {label: dict(total=sum(r['label'] == label for r in results), flagged=sum(r['label'] == label and r['candidate'] for r in results), eligible=sum(r['label'] == label and r['eligible'] for r in results)) for label in ('rejected_original', 'current_repair', 'accepted_control')}
(OUT / 'results.json').write_text(json.dumps(dict(summary=summary, cases=results), indent=2))
print(json.dumps(summary), flush=True)
grid = []
for edge in (0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70):
    for bridge in (0.60, 0.65, 0.70, 0.75, 0.80, 0.85):
        for cutoff in (0.40, 0.45, 0.50, 0.55, 0.60):
            counts = dict(rejected_original=0, current_repair=0, accepted_control=0)
            for label, vectors, eligible in datasets:
                settings = NeighborSettings(edge, bridge, cutoff)
                result = analyze_neighbors(vectors, lambda i: float(np.clip(vectors[i] @ profile, -1, 1)), eligible=eligible, settings=settings)
                counts[label] += result['sentences'][1]['candidate']
            grid.append(dict(edge=edge, bridge=bridge, reference=cutoff, **counts))
grid.sort(key=lambda r: (r['accepted_control'] > 1, -r['rejected_original'], r['accepted_control'], r['current_repair'], r['edge'], r['reference'], -r['bridge']))
(OUT / 'threshold-grid.json').write_text(json.dumps(grid, indent=2))
print(json.dumps(dict(best=grid[:12])), flush=True)
