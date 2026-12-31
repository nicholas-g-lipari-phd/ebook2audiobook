# Voice consistency experiments

These notes record the local experiments through December 31, 2026. The accompanying `attempts` directory preserves source snapshots. Session identifiers and private book names have been replaced by placeholders. The snapshots retain their original experimental directory assumptions and import behavior. They are historical material for review.

## Environment

Windows, Intel Core Ultra 7 255H, Intel Arc 140T integrated graphics, 64 GB RAM. The application used Qwen3-TTS 12Hz 1.7B Base Q8_0 v2 through audio.cpp 0.9.9 on Vulkan. Speech was English, with one expected reference voice. The review covered 5,695 sentence clips.

## Attempts and findings

| Attempt | Method | Observation |
|---|---|---|
| Reference transcription handoff | Compare a fresh Vulkan worker that transcribes its reference with a worker using a cached transcript | Synthesis failed with non-finite logits after transcription. A fresh worker using the cached transcript succeeded. CPU transcription followed by synthesis also succeeded. This isolated a reproducible runtime state issue, without proving its native cause. |
| Assembly stall | Inspect FFmpeg activity, input clip lengths, output size, and process wrapper | One assembly waited for hours near completion. The same inputs assembled quickly after restarting that process. FFmpeg diagnostics were discarded by the wrapper, so the cause remained unresolved. |
| Duration sanity check | Compare FLAC durations and VTT cues with text lengths | Two short passages produced approximately eleven minutes of audio each. Every other clip was under eighteen seconds. The anomalous files were accepted as valid audio by the conversion pipeline. |
| WeSpeaker whole clips | WeSpeaker VoxCeleb ResNet34 ONNX, Kaldi 80-bin filterbanks, cosine similarity to reference embeddings | Median reference similarity was about 0.799. A 0.40 screen selected 26 clips. Listening found further errors above that threshold. |
| Repeated synthesis and verification | Use the application's sentence editor, retain backups, score each take before saving | Identical text and reference could yield markedly different speaker scores. Some passages required many takes. An initial extra narrator-centroid condition was removed to restore the original reference cutoff. Later repair batches used a 0.60 target. |
| Listening beyond the initial cutoff | Review successive low-score batches | Accepted and rejected clips overlapped in score. Accepted examples occurred around 0.510, with rejected examples above 0.565. A scalar whole-clip cutoff was insufficient. |
| Qwen speaker verification | Qwen-Audio-3.1-Jev-Tiny Q8_0, Noul head, fixed speaker-comparison question | Self-comparison exceeded 0.999999. Several known rejected clips also scored highly. Of four severe historical examples, probabilities ranged from 0.019 to 0.996. This was treated as an independent opinion with known misses. |
| CPU and Vulkan comparison | Run the same Qwen control pairs on both backends | Decisions were similar on the tested pairs. Vulkan was faster, typically around 0.4 seconds per pair on this machine. These results do not establish general backend equivalence. |
| Whole-clip Qwen scan | Read current sentence files, retain hashes, write ranked scores and playlist | Completed all 5,695 clips. One was below the model's default 0.50 decision threshold. That count does not establish the number of audible errors. |
| Overlapping-window Qwen check | Start with 3-second windows, 1-second stride, retain every score and timestamp | Calibration used 21 rejected originals, their repaired versions, 14 accepted controls, and scream controls. A 0.80 screen detected 9 of the 21 rejected originals and flagged 1 of 14 accepted controls. The remaining 12 rejected examples were missed. Detected low-score patterns were localized. The full window scan was still running when this archive was captured. |
| Handoff failure | Wait for completion before starting window analysis | PowerShell wrote a UTF-16 log, while the waiting process read UTF-8. Encoding detection corrected the handoff. |
| Session and export recovery | Rebuild through the local editor API, copy MP3/VTT pairs, reload the browser session | Verified the eight part choices and seeking in the browser. Subsequent review tools kept MP3 export manual until explicitly requested. |

## Preserved source

- `check_voice.py` contains the initial WeSpeaker scan and reference-chunk embedding procedure.
- `repair_voices.py` and `repair_next_five.py` contain the editor-driven synthesis, verification, backup, and playlist procedures. The latter accumulated the reviewed repair batches. Their current snapshots keep MP3 export manual.
- `probe_qwen_jev.py` contains the Qwen self-test and control comparisons.
- `scan_qwen_jev.py` contains the current-file whole-clip scan, checkpoint journal, hashes, and ranking.
- `qwen_window_review.py` contains the read-only calibrated window pipeline, speech-activity precautions, changed-file checks, waveform alignment, region reports, and VLC context playlist.
- `assemble_restore.py` contains the explicitly requested export, verified copying, and session restoration procedure.
- `test_qwen_local.py` preserves the earlier backend and reference-transcription probe, with a generic test sentence.

Inline investigations also inspected SQLite block structure, EPUB split headings, VTT cue mappings, process CPU time, Windows standby events, and hardware-monitor CSV fields. Those procedures established the context for the experiments. Private source material, raw runtime logs, generated speech, embeddings, model weights, browser tokens, and session databases are kept in the local installation under its existing ignore rules.

## Limitations that motivate neighbor comparisons

Reference-recording similarity varies with phonetic content, delivery, and short or non-speech segments. Whole-clip scores can conceal a brief voice change. A detector based on successive sentences should retain both immediate-neighbor scores and the bridge between those neighbors. Periodic reference checks can detect a consistently wrong run or gradual drift that relative comparisons alone would accept. A failed reference check needs context, since accepted clips can also have low reference scores.

All detector output remains automated review evidence. Listening labels apply to the specific versions that were reviewed. A repaired or later-edited version requires a fresh check.

## Model sources

- [WeSpeaker pretrained models](https://github.com/wenet-e2e/wespeaker/blob/master/docs/pretrained.md)
- [Qwen-Audio-Jev](https://github.com/QwenAudio/Qwen-Audio-Jev)
- [audio.cpp Qwen-Audio-Jev runtime](https://github.com/0xShug0/audio.cpp/blob/main/docs/models/qwen_audio_jev.md)
- [Silero VAD](https://github.com/snakers4/silero-vad)

The archive redistributes no model weights. The Qwen Jev model's upstream weights use CC BY-NC-SA 4.0. Runtime/model compatibility and licensing remain tied to the selected local files.

## Additional preserved code

The archive also retains the two earlier local application fixes as zero-context source patches: `preserve-epub-drop-caps.patch` and `english-title-and-street-pauses.patch`. Their original local commit IDs and patch hashes are in the manifest. These historical patches preserve the earlier work without applying those unrelated application changes on this review branch. Reviewing or applying them requires their original base revisions; `git apply --unidiff-zero` supports this patch format.

`evaluate_voice_neighbors.py` preserves the local three-sentence calibration procedure and threshold grid search. Its session selectors use placeholders. It compares listening-rejected originals, current repairs, and accepted controls with current immediate neighbors. The selected settings and aggregate results are documented in the detector README. The private evaluation files and audio remain outside Git.
