# 0001: Every default component supports Python 3.12 to 3.15

Date: 2026-11-29. Status: accepted by the owner.

## Decision

nlp_ta supports Python 3.12, 3.13, 3.14 and 3.15 on Linux and Windows, and CI
requires all four. No stage may depend on a package that lacks Python 3.15
support. Where a planned component does not install on 3.15, it is replaced
now rather than allowed to fail in CI.

Five planned components fail that test, so the default stack changes as
follows.

| Capability | Planned (Nov 5) | Default now | Why the planned one was replaced |
| --- | --- | --- | --- |
| Speech-to-text | faster-whisper 1.2.1 | Whisper large-v3-turbo through transformers on torch | faster-whisper requires onnxruntime, and onnxruntime 1.32.0 publishes wheels for cp311 to cp314 only |
| Voice activity detection | Silero inside faster-whisper | silero-vad 6.3 on torch | Same onnxruntime dependency |
| Diarization | pyannote.audio 4.x with community-1 | SpeechBrain 1.1.2 ECAPA speaker embeddings, clustered with scikit-learn | pyannote.audio 4.0 and 4.1 require torchcodec, which publishes wheels for cp310 to cp314 only |
| Language ID | lingua 2.2.0 | GlotLID v4 (2,060 labels) on fasttext-turbo 0.1.1; py3langid 0.4.0 as fallback | lingua publishes wheels for cp312 to cp314 only, and building it needs a Rust toolchain |
| PII redaction | Presidio analyzer 2.2.366 | In-project recognizers: phonenumbers 9.0 for phone numbers, Luhn and IBAN mod 97 checks, email and IP patterns, plus GLiNER for names and addresses | Presidio declares `requires-python <3.15` and pins numpy below 2.5.0, and numpy has no cp315 wheels before 2.5.0 |
| Topics | BERTopic 0.17 | multilingual-e5 embeddings, scikit-learn HDBSCAN and class-based TF-IDF, written in-project | BERTopic requires hdbscan, which publishes wheels for cp311 to cp314 only |

Unchanged and verified on 3.15: torch 2.15.0, torchaudio 2.11.1,
transformers 5.22.2, sentence-transformers 6.3.0, GLiNER 0.2.30, wtpsplit
2.2.2 (sentence segmentation with SaT, on torch, without onnxruntime), KeyBERT
0.9.0, scikit-learn 1.9.1, PyAV 19.0.2, numpy 2.5.5, pydantic, FastAPI,
anthropic and ollama.

## Evidence

The dependency set in [`0001-stack.in`](0001-stack.in) was resolved with uv
for each Python version and platform:

```
uv pip compile docs/decisions/0001-stack.in --python-version 3.15 \
    --python-platform x86_64-pc-windows-msvc
```

It resolves to the same versions of every component above on 3.12, 3.13,
3.14 and 3.15, for both `x86_64-unknown-linux-gnu` and
`x86_64-pc-windows-msvc`. Each replaced component was checked the same way,
and the failure reasons in the table are uv's own explanations.

Four packages in the set have no wheels on any Python version: docopt,
mosestokenizer, toolwrapper and uctools, all pulled in by wtpsplit. Their
source archives contain no C, C++, Cython or Rust files, so they install
without a compiler.

Model licences were read from their Hugging Face cards: GlotLID is
Apache-2.0 plus notices, SpeechBrain ECAPA (spkrec-ecapa-voxceleb) Apache-2.0,
GLiNER multi PII v1 Apache-2.0. The other models keep the licences recorded in
the overhaul plan.

## Consequences

- **Speech-to-text is likely slower on CPU.** CTranslate2, which made
  faster-whisper fast, does publish cp315 wheels (4.9.1). A CTranslate2
  provider that does not go through faster-whisper is a Tune-phase option if
  measured speed requires it.
- **Diarization: reopened on 2026-11-29.** See the section below.
- **fasttext-turbo is young.** It is an MIT fork of fastText first released
  on 2026-11-05, with 3 GitHub stars when checked, and the GlotLID model card
  recommends it. It is pinned by hash in `uv.lock`, and py3langid (pure
  Python, BSD-3-Clause, 97 languages) is the fallback. The notices attached to
  GlotLID's licence are read before its weights are distributed.
- **GLiNER PII covers 6 languages.** The deterministic recognizers cover
  formatted identifiers in every language; names and addresses outside those
  6 use the general multilingual GLiNER model with PII labels.
- **GLiNER 0.2.30 caps transformers below 5.23**, so the lockfile holds
  transformers at 5.22.2.
- **Windows GPU:** the PyPI torch wheel for Windows is CPU-only. Which CUDA
  builds exist for cp315 on Windows was not checked.
- Each replaced component can return when it publishes Python 3.15 support
  and a measured comparison shows it is better.

## Diarization provider: reopened

On 2026-11-29 the owner set `diarization-error-rate` to 0.112 on VoxConverse
v0.3, scored strictly: no forgiveness collar, overlapping speech scored. That
is the published result for pyannote's 3.1 and community-1 pipelines on the
same protocol (model card of `pyannote/speaker-diarization-community-1`, read
2026-11-29: 11.2 for both). The threshold is fixed; the open question is which
provider can meet it on Python 3.15.

**SpeechBrain ECAPA plus clustering is not expected to meet it.** It assigns
one speaker per stretch of speech, so every overlapped second counts against
it under strict scoring, before any clustering error. It stays unmeasured, but
it cannot be the plan of record for this threshold.

**pyannote does not run on Python 3.15 today.** Checked on 2026-11-29 with
Python 3.15.2:

- pyannote.audio 4.1.1 requires torchcodec, and torchcodec 0.17.0 still
  publishes wheels for cp310 to cp314 only.
- pyannote.audio 3.4.0 resolves and installs with torch 2.15.0 and
  torchaudio 2.11.1, but fails on import: it calls
  `torchaudio.list_audio_backends()` and imports `torchaudio.AudioMetaData`,
  both removed when torchaudio moved its file I/O to torchcodec in 2.9.
  Shimming the first only exposes the second; patching an unmaintained
  release against an API it was not written for is not a supportable
  default. Older torchaudio releases pin torch versions without cp315 wheels.

**Options, for the owner before Build phase 3 (voice):**

| | Option | Python 3.15 | Effort and risk |
| --- | --- | --- | --- |
| A | Port the pyannote 3.1 inference pipeline into nlp_ta on plain torch: powerset segmentation (segmentation-3.0, MIT), WeSpeaker ResNet34 embeddings (CC-BY-4.0, attribution required), agglomerative clustering and overlap-aware reconstruction, loading the official checkpoints. A parity test runs real pyannote.audio on 3.14 and the port on the same audio and weights, and must agree before the port ships. | Yes | Largest: an inference-only port to maintain, though 3.1's clustering is simpler than community-1's VBx. Upstream fixes are not inherited. |
| B | Use pyannote.audio 4.x with community-1 as an optional extra on 3.12 to 3.14. On 3.15 the diarize stage reports `skipped` with a warning until torchcodec publishes cp315 wheels; a CI check reports when it does. | Not until torchcodec ships cp315 | Smallest and maintained upstream, but breaks this decision's rule that no stage depends on a package without 3.15 support, so it needs the owner to amend that rule. |
| C | Keep ECAPA plus clustering and add overlap detection. | Yes | Unlikely to reach 11.2% strict; the Evaluate gate would probably fail. |

Recommendation: A, because it keeps both the 3.15 rule and the threshold, and
the parity test makes the port's quality checkable rather than assumed. Both
pyannote models are gated on Hugging Face (accept the conditions once, then
use a token from `.env` to download); after that, runs and tests are offline.
