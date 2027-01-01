# Sentence-neighbor voice review

This standalone analysis tool compares consecutive saved sentences with local WeSpeaker embeddings. It checks each sentence against both immediate neighbors and compares those neighbors with each other. A fixed reference profile is consulted at intervals and around suspected changes. Reports identify automated listening candidates.

The [Qwen neighbor checker](QWEN_NEIGHBORS.md) uses direct audio-pair probabilities with the same decision rules and its own calibration, local worker and cache.

## Run

Use the installation's Python environment and existing local model files. The speaker model must be the WeSpeaker VoxCeleb ResNet34 ONNX export using 80-bin Kaldi filterbanks. The optional speech-activity model is Silero VAD ONNX. The application environment needs NumPy, PyTorch, TorchAudio, ONNX Runtime, SoundFile, and SciPy. Export verification also uses FFmpeg.

```powershell
python_env/Scripts/python.exe tools/check_audiobook_voice_changes.py `
  --session 'tmp/proc-SESSION/PROCESS/__saved_Example.json' `
  --reference 'voices/reference.wav' `
  --speaker-model 'models/quality-review/wespeaker-voxceleb-resnet34/voxceleb_resnet34.onnx' `
  --vad-model 'models/quality-review/silero-vad/silero_vad.onnx' `
  --audiobooks 'audiobooks/gui/host/web-SESSION' `
  --output 'tmp/voice-neighbor-review'
```

On Linux or macOS, use `python_env/bin/python` and the same script arguments. A pilot can add `--limit 200`. The `--session` input accepts the saved JSON or a SQLite session with sentence rows. Older session formats without sentence rows need their saved JSON. The internal sentence extension defaults to FLAC and can be selected with `--audio-format`.

## Decisions

For sentence `i`, the tool retains these independent measurements.

| Measurement | Comparison | Purpose |
|---|---|---|
| Previous | `i - 1` with `i` | Transition entering the sentence |
| Next | `i` with `i + 1` | Transition leaving the sentence |
| Bridge | `i - 1` with `i + 1` | Whether the neighbors agree with each other |
| Trusted context | `i` with the most recent reference-checked matching sentence | Departure from a previously verified local voice |
| Reference | Selected sentences with the fixed reference profile | Detect a consistently wrong run or gradual drift |

The default neighbor threshold is 0.60, bridge threshold 0.80, reference threshold 0.50, and anchor interval 50 eligible sentences. These are provisional review settings exposed as CLI options. They require calibration for the model, reference, language, and narration style being reviewed.

The first and last eligible sentences of each expected-voice group are checked against the reference. Periodic anchors use the same fixed reference profile. Suspect transitions trigger reference checks on both sides and their immediate context. A sentence that differs from both neighbors while those neighbors agree is an isolated candidate.

A failed reference anchor is checked against adjacent sentences. Two adjacent reference failures establish a drift seed. Reference checks then localize that seed between surrounding passing anchors. This can identify a sustained wrong voice even when successive sentences match each other. It also detects gradual change without continually teaching the baseline to follow the drift.

A low reference score in otherwise stable, reference-matching local context receives a caution. Relative transitions with ambiguous reference evidence also remain visible as cautions. The reference-check reasons and actual comparison counts are recorded, so the screening method can be audited.

Known changes of block voice split the comparison groups. Inline voice directives carry across sentences. A sentence declaring multiple voices is marked for caution because one sentence embedding cannot resolve its intentional voice mixture. With multiple expected voices, reference checks apply to the group matching the supplied reference path. Other groups retain relative comparisons and report unavailable reference evidence.

## Outputs

- `results.json` contains settings, version hashes, counts, raw neighbor and reference scores, decisions, and cautions.
- `all-sentences.csv` retains every sentence, including unflagged ones.
- `candidates.csv` contains the flagged sentences in reading order.
- `candidates.xspf` plays current sentence files directly with their short durations. Verified export offsets remain available in the reports.
- `embedding-cache` is keyed by model and source-audio content hashes. A changed sentence is encoded again.

Block and sentence numbers retain the application's zero-based numbering. MP3 timestamps are populated only after duration and waveform alignment checks. An export that differs from the current sentence keeps an explicit verification status and uses the current sentence file for listening. Files changed during analysis are marked stale, excluded from the playlist, and cause exit status 2. Re-running refreshes their content-hashed embeddings.

The tool reads existing audio and session data and writes analysis reports and its own cache in the selected output directory.

## Validation and limits

The regression suite exercises sparse anchors on stable speech, isolated errors with a neighbor bridge, a uniformly wrong voice, an incorrect run with recovery, gradual drift, a low reference score with stable neighbors, intentional voice boundaries, and unreliable speech.

On Windows, a local calibration used 21 listening-rejected originals, the current repaired versions of those same sentences, and 14 accepted controls. Each target was evaluated with its current immediate predecessor and successor; historical originals replaced only the center embedding in memory. All 56 target clips met the duration and speech-activity gates. A grid search selected neighbor 0.60, bridge 0.80, and reference 0.50 to maximize rejected-original detections while flagging at most one accepted control.

| Settings | Rejected originals flagged | Accepted controls flagged | Current repairs flagged |
|---|---:|---:|---:|
| Initial: neighbor 0.70, bridge 0.75, reference 0.60 | 18 / 21 | 12 / 14 | 2 / 21 |
| Selected: neighbor 0.60, bridge 0.80, reference 0.50 | 12 / 21 | 1 / 14 | 0 / 21 |

Nine rejected originals were missed by the selected settings. These are calibration results on a small, deliberately difficult sample, without an independent held-out test set. The repaired versions were selected using the same WeSpeaker family during earlier synthesis. Full-book context can make different decisions because trusted anchors and drift localization span more than three sentences. The aggregate comparison establishes useful provisional settings, rather than a general accuracy estimate. Private clip identities, embeddings, and scores remain in local runtime reports.

```powershell
python_env/Scripts/python.exe tools/workflow-testing/test_voice_neighbors.py
```

Speaker embeddings can vary with emotion, screaming, phonetic content, and short speech. The optional VAD excludes speech-poor segments from identity decisions, while their scores and cautions remain in the report. Extended vocalizations are also treated cautiously. A sentence embedding can still conceal a brief change inside that sentence. The separately archived overlapping-window experiment addresses that case.

The [archived experiment history](https://github.com/nicholas-g-lipari-phd/ebook2audiobook/blob/research/voice-consistency-review-20261231/tools/voice_quality/EXPERIMENTS.md) records why direct reference thresholds were insufficient and what the earlier Qwen and WeSpeaker checks measured. The historical `attempts` snapshots on that branch use placeholder session and book identifiers and retain their experimental setup assumptions. Current private sessions and generated results belong in the installation's ignored runtime directories.
