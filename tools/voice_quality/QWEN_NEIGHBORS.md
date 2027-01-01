# Qwen neighbor consistency

`check_audiobook_qwen_neighbors.py` runs Qwen-Audio-Jev directly on sentence audio pairs. It shares the neighbor decision rules with the WeSpeaker checker, while keeping its own probability thresholds and runtime cache. It reads existing session audio and writes review artifacts. Synthesis, sentence replacement and audiobook assembly remain separate operations.

## Comparisons

For each eligible sentence, the report retains the probability from its pair with the preceding sentence and its pair with the following sentence. The bridge compares those two neighbors. An isolated sentence becomes a candidate when both adjacent scores are low and the bridge is high. No average can hide one of those measurements.

Reference checks use the first ten seconds of the supplied voice recording at every 50th eligible sentence, group endpoints and suspicious changes. A trusted context comparison uses the most recent reference-passing sentence. Adjacent reference failures trigger checks between surrounding passing anchors to locate sustained drift. A low reference score alone, with matching neighbors, remains a caution. A uniformly wrong voice can therefore be detected even if its neighboring sentences agree with one another.

Qwen probabilities are classifier outputs, rather than calibrated estimates of audible correctness. They are not interchangeable with WeSpeaker cosine similarity. The provisional defaults are neighbor 0.80, bridge 0.90 and reference 0.80. Use listening-labelled controls to choose a profile for the selected model, runtime, voice and narration style.

The tool preserves chronological pair order. Its cache distinguishes `A, B` from `B, A`; model symmetry is not assumed. The fixed reference is consistently the first input in a reference check.

## Run

Use an existing audio.cpp executable supporting the `qwen_audio_jev` classification family and a local compatible GGUF. The tested model is Qwen-Audio-3.1-Jev-Tiny Q8_0. The Python environment needs the same audio-reading dependencies as the WeSpeaker tool; optional Silero VAD uses ONNX Runtime. FFmpeg is used only to verify optional current-export offsets.

```powershell
python_env/Scripts/python.exe tools/check_audiobook_qwen_neighbors.py `
  --session 'tmp/proc-SESSION/PROCESS/__saved_Example.json' `
  --reference 'voices/reference.wav' `
  --server 'lib/classes/tts_engines/venvs/audiocpp/windows-x64-vulkan-acpp/audiocpp_server.exe' `
  --model 'models/quality-review/qwen-audio-jev/qwen-audio-jev/qwen-audio-3.1-jev-tiny-q8_0.gguf' `
  --vad-model 'models/quality-review/silero-vad/silero_vad.onnx' `
  --audiobooks 'audiobooks/gui/host/web-SESSION' `
  --output 'tmp/qwen-neighbor-review' `
  --settings 'tmp/qwen-neighbor-calibration/recommended-settings.json'
```

Omit `--settings` to use provisional defaults. Add `--limit 100` for a pilot. `--backend cpu` supports a CPU-only worker. Linux and macOS use their corresponding existing server binary and Python executable. This standalone tool launches a dedicated hidden worker on a loopback port, self-checks the reference, and stops only its own worker on completion or failure. It does not restart the application's worker.

Each sentence is read in full. Clips shorter than 2.5 seconds, very quiet audio, declared mixed voices and extended vocalizations receive cautions. With VAD, speech must cover at least 1.5 seconds and half the clip. Clips exceeding `--maximum-seconds` (default 30) receive a caution instead of being silently truncated. Known voice changes split comparison groups; reference checks apply only to the supplied expected voice or an undeclared default voice. A neighboring pair containing an ineligible clip has no identity score.

## Calibrate

Create a private JSON list of listening-labelled sentence versions. Each entry names the zero-based block and sentence in the saved session, a label and an optional center-file override. The immediate neighbors always come from the current session.

```json
[
  {"block": 6, "sentence": 12, "label": "rejected_original", "path": "backups/rejected.flac"},
  {"block": 6, "sentence": 12, "label": "current_repair"},
  {"block": 7, "sentence": 25, "label": "accepted_control"}
]
```

Paths are relative to the manifest, unless absolute. An optional `sha256` pins the labelled version. Labels apply to the specified audio bytes; a current repair need not have been accepted by listening. Calibration requires both immediate neighbors in the reference voice group, and at least one eligible accepted and rejected example.

Run the same command with `--calibration-cases 'private-cases.json'` and its own output directory, omitting `--limit`. The tool measures all three pair scores and all three reference scores once per three-sentence case, then searches thresholds without additional model calls. Selection maximizes rejected-original detections while allowing at most one flagged accepted control. Ties prefer fewer accepted and repaired flags and then more conservative thresholds. `recommended-settings.json` records the selected settings. It is withheld if no profile meets the accepted-control limit or any source changed. The input model/runtime fingerprints and raw scores are retained for review. These calibration results are not a held-out accuracy estimate.

## Artifacts and resume

- `results.json`, `all-sentences.csv` and `candidates.csv` retain the separate scores, reference-check reasons, group decisions and cautions.
- `candidates.xspf` plays current sentence FLACs directly with sentence durations, so seeking stays within a short clip.
- MP3 part and timestamps are reported only after duration and waveform alignment succeed against current exports. An export mismatch does not redirect the playlist away from the current sentence.
- `input-snapshots.json` records the original and prepared-audio hashes. Sources changed during analysis are marked stale and excluded from the playlist; exit status is 2. A changed reference invalidates the run. Changed exports clear the affected offset claims.
- `pair-scores.jsonl` retains every pair requested by the decision engine, its direction, source hashes, cache-hit status and inference time.
- `pair-cache.sqlite3` persists completed results immediately. Its key includes the model and runtime hashes, backend, thread setting, question, response criteria, preprocessing version and ordered rendered-audio hashes. Re-running with the same output directory reuses matching scores. A changed sentence causes all affected pairs to be recomputed.
- Calibration adds `calibration-cases.json`, `threshold-grid.json`, `calibration-summary.json` and, when valid, `recommended-settings.json`.

The cache avoids repeating identical pair inference, but neighbor review still requires substantially more pairs than a single reference check per sentence. It does not reuse a score from the older reference-only or window experiments whose input preparation and request fingerprints differ. Output directories contain private audio snapshots and should stay under ignored runtime folders. Concurrent runs should use separate output directories.

## Validation

```powershell
python_env/Scripts/python.exe tools/workflow-testing/test_voice_neighbors.py
python_env/Scripts/python.exe tools/workflow-testing/test_qwen_neighbors.py
```

The suites cover direct non-embedding pair probabilities, neighbor bridges, wrong-voice runs, sparse anchors, gradual drift, intentional voice boundaries, low-speech cautions, invalid responses, ordered cache keys, model and audio changes, worker cleanup, and short-file playlists. The real-model calibration and pilot results are recorded below when available.

On Windows with Intel Arc 140T, Vulkan and the local Qwen-Audio-3.1-Jev-Tiny Q8_0 model, calibration evaluated 61 versions: 22 rejected originals, 17 accepted controls and 22 current repairs. The speech gates admitted all 22 rejected originals, 13 accepted controls and 21 repairs. Current immediate neighbors supplied the context for each version. Repair labels describe replacement versions; they do not imply fresh listening acceptance.

| Search | Neighbor threshold | Bridge threshold | Reference threshold | Rejected detected | Accepted flagged | Repairs flagged |
|---|---:|---:|---:|---:|---:|---:|
| Initial probability range | 0.99 | 0.99 | 0.95 | 4 / 22 | 1 / 13 | 0 / 21 |
| Expanded near-one range | 0.999 | 0.999999 | 0.975 | 11 / 22 | 1 / 13 | 1 / 21 |

The near-one search matters because many same-speaker scores and some known errors saturate near one. These thresholds are highly specific to this small selected sample and model. Eleven rejected originals were still missed. Calibration has no independent test set, and it cannot establish general accuracy or superiority to WeSpeaker. Full-book trusted context can produce different decisions from the three-sentence calibration cases.

The initial calibration required 279 unique model requests; repeating the final command reused all 346 requested comparisons from cache with zero new inference requests. No source changed during calibration. The normal CLI was also exercised on 100 current sentences with VAD and current-export metadata. With the selected profile, the pilot produced one automated candidate, 31 reference checks and no changed sources. Its playlist used a short sentence FLAC and its MP3 offset was waveform-verified. The 23 regression tests passed. No synthesis or MP3 export was invoked.
