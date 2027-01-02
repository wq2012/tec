# Textual Echo Cancellation (TEC)

**This is not an officially supported Google product.**

[![Python application](https://github.com/wq2012/tec/actions/workflows/pythonapp.yml/badge.svg)](https://github.com/wq2012/tec/actions/workflows/pythonapp.yml)
[![HuggingFace Space](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Space%20Demo-orange)](https://huggingface.co/spaces/wq2012/tec)
[![HuggingFace](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-blue)](https://huggingface.co/collections/wq2012/textual-echo-cancellation)
[![PyPI Version](https://img.shields.io/pypi/v/textual-echo-cancellation.svg)](https://pypi.org/project/textual-echo-cancellation/)
[![Python Versions](https://img.shields.io/pypi/pyversions/textual-echo-cancellation.svg)](https://pypi.org/project/textual-echo-cancellation/)
[![Downloads](https://static.pepy.tech/badge/textual-echo-cancellation)](https://www.pepy.tech/projects/textual-echo-cancellation)

## Introduction

This repository provides a standalone, open-source Python reproduction of
**Textual Echo Cancellation (TEC)** based on the IEEE ASRU 2021 paper:

> **Textual Echo Cancellation**
> *Shaojin Ding, Ye Jia, Ke Hu, Quan Wang*
> *2021 IEEE Automatic Speech Recognition and Understanding Workshop (ASRU), pp. 548–555*
> Paper: [https://arxiv.org/pdf/2008.06006](https://arxiv.org/pdf/2008.06006) | Interactive Demo: [Hugging Face Space (`wq2012/tec`)](https://huggingface.co/spaces/wq2012/tec) | Pretrained Models: [Hugging Face Collection](https://huggingface.co/collections/wq2012/textual-echo-cancellation) | Audio Samples: [https://google.github.io/speaker-id/publications/TEC/](https://google.github.io/speaker-id/publications/TEC/)

> [!NOTE]
> **Open-Source Reproduction Notice**: This library is an independent
> open-source reproduction of the published paper above. It does **not** use the
> exact same codebase as the original paper, which was developed on top of
> Google's internal software infrastructure (including internal training
> frameworks, acoustic frontends, room simulators, WaveRNN vocoders, and ASR
> evaluation pipelines). Instead, all modules in this repository are newly
> implemented from scratch using open-source [`lingvo`](https://github.com/tensorflow/lingvo)
> and `tensorflow` to make the architecture, data preparation, training,
> evaluation, and TFLite export accessible to the broader research community.

When a user speaks to a smart speaker or voice-enabled device while the device
is playing back a Text-to-Speech (TTS) response, the microphone captures a
reverberant mixture of the user's speech and the device's TTS playback.
Classical Acoustic Echo Cancellation (AEC) requires streaming the full
high-bandwidth TTS reference waveform to the echo canceller. **Textual Echo
Cancellation (TEC)** instead uses the lightweight **text transcript of the
interfering TTS prompt** (< 1 KB) as a side input to a multi-source attention
sequence-to-sequence neural network, canceling the interfering TTS echo and
reconstructing the clean user speech spectrogram and waveform.

<p align="center">
  <img src="resources/TEC_use_case.png" alt="Fig. 1: Acoustic echoes caused by TTS playback overlapping with user query" width="340" />
  &nbsp;&nbsp;&nbsp;
  <img src="resources/TEC_diagram.png" alt="Fig. 2: Diagram of the Textual Echo Cancellation framework" width="520" />
</p>

---

## Features

- **Complete Model Suite**:
  - `TecModel`: Multi-source sequence-to-sequence model taking noisy/reverberant
    speech (`SpeechEncoderV1`) and interfering TTS text (`TtsEncoderV2`) with
    `MultiSourceFbeDecoderV1` (`GmmMonotonicAttention` or `AdditiveAttention`).
  - `AecModel` (`AEC-Seq2seq`): Neural baseline taking noisy/reverberant speech
    and clean reference TTS audio with dual speech encoders and multi-source
    attention.
  - `VanillaSeq2SeqModel` (`NoSideInput`): Single-source sequence-to-sequence
    speech enhancement baseline without side input.
  - `NlmsAec` (`AEC-NLMS`): Classical Normalized Least Mean Squares adaptive
    filter baseline.
- **Standalone Lingvo Implementation**: Built on open-source
  [`lingvo`](https://github.com/tensorflow/lingvo) and `tensorflow`, with zero
  dependencies on proprietary internal libraries.

<p align="center">
  <img src="resources/Decoder.png" alt="Fig. 3: Diagram of the decoder with multi-source attention" width="360" />
</p>

- **End-to-End Pipelines & CLI Scripts**:
  - **Dataset Preparation** (`scripts/prepare_data.py`): Pairs clean speech
    (LibriTTS) with interfering TTS utterances (LJSpeech / VCTK), simulates
    3D shoebox image-source room impulse response (RIR) reverberation
    (Allen–Berkley 1979), mixes at a target SNR (default 0 dB), pads trailing
    zeros, and writes `TFRecord` datasets.
  - **Model Training** (`scripts/train.py`): Trains any registered Lingvo
    configuration (`TecSingleInterfering`, `TecMultiInterfering`,
    `AecSingleInterfering`, `NoSideInputSingleInterfering`, etc.).
  - **Inference & Waveform Synthesis** (`scripts/inference.py`): Predicts
    enhanced log-Mel spectrograms and synthesizes 24 kHz waveforms via
    Griffin-Lim phase reconstruction (`WaveformProcessor`).
  - **Evaluation** (`scripts/evaluate.py`): Computes 13-MFCC Mel Cepstral
    Distortion (MCD) with Dynamic Time Warping (DTW), punctuation-normalized
    Word Error Rate (WER), and model FLOPS / side-input bandwidth.
  - **TFLite Export** (`scripts/export_tflite.py`): Exports trained models to
    `.tflite` FlatBuffer format (with optional dynamic range quantization) and
    validates on-device execution with `tf.lite.Interpreter`.

---

## Installation

Install from PyPI:

```bash
pip3 install textual-echo-cancellation
```

Or install from source:

```bash
git clone https://github.com/wq2012/tec.git
cd tec
pip3 install -r requirements.txt
pip3 install -e .
```

---

## Quickstart

### 1. Prepare Training & Evaluation Datasets

<p align="center">
  <img src="resources/data_config.png" alt="Dataset Mixing Pipeline" width="540" />
</p>

You can prepare a `TFRecord` dataset from CSV manifests (`utt_id,wav_path,transcript`)
of clean speech (e.g., [LibriTTS](http://www.openslr.org/60/)) and interfering
TTS speech (e.g., [LJSpeech](https://keithito.com/LJ-Speech-Dataset/) or
[VCTK](https://datashare.ed.ac.uk/handle/10283/3443)), or generate a synthetic
dataset for testing:

```bash
# Generate a synthetic TFRecord dataset for quick testing:
python3 scripts/prepare_data.py \
  --generate_synthetic \
  --num_synthetic 16 \
  --snr_db 0.0 \
  --reverb_rt60 0.25 \
  --output_tfrecord /tmp/tec_data/train.tfrecord

# Or prepare from LibriTTS + LJSpeech CSV manifests:
python3 scripts/prepare_data.py \
  --clean_manifest_csv /path/to/libritts_train.csv \
  --interfering_manifest_csv /path/to/ljspeech_train.csv \
  --snr_db 0.0 \
  --reverb_rt60 0.25 \
  --output_tfrecord /tmp/tec_data/train.tfrecord
```

### 2. Train the Model

```bash
python3 scripts/train.py \
  --model TecSingleInterfering \
  --train_file_pattern "/tmp/tec_data/train.tfrecord" \
  --logdir /tmp/tec_checkpoints \
  --max_steps 100 \
  --batch_size 4 \
  --learning_rate 1e-3
```

Available `--model` configurations:
- `TecSingleInterfering`: TEC model (speech + TTS text) for single-speaker TTS
  interference (LibriTTS + LJSpeech).
- `TecMultiInterfering`: TEC model (speech + TTS text) for multi-speaker TTS
  interference (LibriTTS + VCTK).
- `AecSingleInterfering` / `AecMultiInterfering`: `AEC-Seq2seq` baseline
  (speech + TTS reference audio).
- `NoSideInputSingleInterfering` / `NoSideInputMultiInterfering`:
  `Vanilla-Seq2seq` baseline (speech mixture only).

### 3. Run Inference

```bash
python3 scripts/inference.py \
  --model TecSingleInterfering \
  --checkpoint_path /tmp/tec_checkpoints/model.ckpt-100 \
  --mixed_wav /path/to/mixed_input.wav \
  --interfering_text "currently in mountain view it is 72 degrees" \
  --output_wav /tmp/enhanced_clean.wav
```

### 4. Evaluate MCD, WER, and Model Complexity

```bash
python3 scripts/evaluate.py \
  --ref_wav /path/to/clean_reference.wav \
  --pred_wav /tmp/enhanced_clean.wav \
  --ref_transcript "Turn off the bedroom lights!" \
  --hyp_transcript "turn off the bedroom lights" \
  --print_complexity
```

### 5. Export to TensorFlow Lite (`.tflite`)

```bash
python3 scripts/export_tflite.py \
  --model TecSingleInterfering \
  --checkpoint_path /tmp/tec_checkpoints/best.ckpt \
  --output_tflite /tmp/tec_model.tflite \
  --num_frames 200 \
  --text_length 100 \
  --decode_steps 200 \
  --quantize \
  --verify
```

---

## Published Paper Reference Results

**Metrics Guide** (`⬆️` higher is better, `⬇️` lower is better):
- **`WER (%) test-clean / test-other ⬇️`**: Downstream ASR **Word Error Rate** on LibriTTS `test-clean` (clean speech) and `test-other` (harder/noisier speech). Values in `(errors/words) [low, high]` show exact word-error counts and 95% bootstrap confidence intervals; values can exceed `100%` when ASR transcribes interfering echo words as insertions.
- **`MCD (dB) ⬇️`**: **Mel Cepstral Distortion** (in decibels) between enhanced speech and ground-truth clean target speech (`0.00 dB` = exact spectral match).
- **`MOS ⬆️`**: Human listening **Mean Opinion Score** (`1–5` scale, reported in the original paper's Table 3).
- **`Side input (KB) ⬇️` & `GFLOPS ⬇️`**: Average side-information payload required per utterance (hundreds of KB of reference audio for `AEC-*` vs. `< 0.1 KB` of UTF-8 TTS text for `TEC`) and average model compute complexity (billions of floating-point ops per utterance).
- **`ΔWER vs. matched ⬇️`** *(ablation table)*: WER increase when replacing the true interfering TTS text (`matched`) with a mismatched transcript (`shuffled`) or empty string (`empty`), alongside paired bootstrap / Wilcoxon `p`-values.

For reference, **Table 3** of the original paper
([arXiv:2008.06006v4](https://arxiv.org/pdf/2008.06006)) reported the following
results using Google's internal speech infrastructure on 24 kHz LibriTTS mixed
at 0 dB SNR with reverberant LJ Speech (single interfering voice) and VCTK
(multiple interfering voices):

| Condition | Method | WER (%) test-clean ⬇️ | WER (%) test-other ⬇️ | MCD (dB) test-clean ⬇️ | MCD (dB) test-other ⬇️ | MOS test-clean ⬆️ | MOS test-other ⬆️ | Side input (KB) ⬇️ | GFLOPS ⬇️ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ground-truth LibriTTS** | - | 2.30 | 4.50 | 0.00 | 0.00 | 4.43 ± 0.04 | 3.82 ± 0.06 | - | - |
| **Single interfering voice** *(LibriTTS + LJ Speech)* | Microphone signal | 89.9 | 120.5 | 18.83 | 21.44 | - | - | - | - |
| | AEC-NLMS | 48.6 | 60.1 | 12.26 | 12.57 | 1.95 ± 0.10 | 1.28 ± 0.09 | 310 | 0 |
| | Vanilla-Seq2seq | 25.4 | 54.0 | 7.85 | 8.84 | 1.99 ± 0.06 | 1.47 ± 0.05 | 0 | 6.32 |
| | AEC-Seq2seq | 8.30 | 24.3 | 6.38 | 7.07 | 2.77 ± 0.07 | 1.90 ± 0.06 | 310 | 9.51 |
| | **TEC (proposed)** | **15.5** | **39.8** | **7.51** | **8.54** | **2.20 ± 0.07** | **1.65 ± 0.06** | **0.10** | **7.27** |
| **Multiple interfering voices** *(LibriTTS + VCTK)* | Microphone signal | 29.7 | 44.6 | 10.75 | 12.88 | - | - | - | - |
| | AEC-NLMS | 15.5 | 35.5 | 6.57 | 8.13 | 2.06 ± 0.11 | 1.60 ± 0.08 | 230 | 0 |
| | Vanilla-Seq2seq | 19.7 | 38.7 | 7.53 | 8.87 | 2.16 ± 0.07 | 1.50 ± 0.05 | 0 | 6.32 |
| | AEC-Seq2seq | 6.90 | 19.8 | 5.04 | 5.72 | 2.90 ± 0.07 | 2.03 ± 0.07 | 230 | 8.62 |
| | **TEC (proposed)** | **14.8** | **32.5** | **6.46** | **7.71** | **2.39 ± 0.07** | **1.70 ± 0.06** | **0.06** | **6.90** |

> **⋆ Note (Table 3 & Section 3.4–3.5 of the paper)**:
> - The side input size and GFLOPS in the two conditions are different since the average lengths of the echo signal are different in the two conditions (~7 seconds per utterance in LJ Speech vs. ~2 seconds per utterance in VCTK).
> - In the paper, models were trained on 2×2 TPU slices with a global batch size of 32 using the Adam optimizer (`beta1=0.9, beta2=0.999, eps=1e-6`) and an initial learning rate of `1e-4` exponentially decaying to `1e-5` after 50,000 iterations.

<p align="center">
  <img src="resources/results.png" alt="Table 3: Published Paper Reference Results" width="720" />
</p>

### Interactive Demo & Pretrained Models on Hugging Face

- **Interactive Demo (Hugging Face Space)**: **[`https://huggingface.co/spaces/wq2012/tec`](https://huggingface.co/spaces/wq2012/tec)** — Upload any microphone mixture audio file and enter the interfering TTS text to run Textual Echo Cancellation and compare Automatic Speech Recognition (ASR) results before and after TEC.

We also provide pretrained checkpoints (`best.ckpt.*`) and quantized TensorFlow Lite
models (`model.tflite`) in the
[Hugging Face Collection (`wq2012/textual-echo-cancellation`)](https://huggingface.co/collections/wq2012/textual-echo-cancellation)
for both conditions and all neural architectures (**TEC**, **AEC-Seq2seq**, and
**Vanilla-Seq2seq**):

- **Single Interfering Voice (`LibriTTS + LJSpeech`)**:
  - **TEC (proposed)**: [`wq2012/tec_single_interfering`](https://huggingface.co/wq2012/tec_single_interfering)
  - **AEC-Seq2seq**: [`wq2012/aec_single_interfering`](https://huggingface.co/wq2012/aec_single_interfering)
  - **Vanilla-Seq2seq**: [`wq2012/vanilla_seq2seq_single_interfering`](https://huggingface.co/wq2012/vanilla_seq2seq_single_interfering)
- **Multiple Interfering Voices (`LibriTTS + VCTK`)**:
  - **TEC (proposed)**: [`wq2012/tec_multi_interfering`](https://huggingface.co/wq2012/tec_multi_interfering)
  - **AEC-Seq2seq**: [`wq2012/aec_multi_interfering`](https://huggingface.co/wq2012/aec_multi_interfering)
  - **Vanilla-Seq2seq**: [`wq2012/vanilla_seq2seq_multi_interfering`](https://huggingface.co/wq2012/vanilla_seq2seq_multi_interfering)

```python
import os
import numpy as np
from huggingface_hub import snapshot_download
from tec import inference

# Download pretrained TecSingleInterfering model from Hugging Face
model_dir = snapshot_download(repo_id="wq2012/tec_single_interfering")
result = inference.run_inference_on_wav(
    model_name="TecSingleInterfering",
    mixed_wav_path="/path/to/mixed_input.wav",
    interfering_text="currently in mountain view it is 72 degrees",
    checkpoint_path=os.path.join(model_dir, "best.ckpt"),
    output_wav_path="/tmp/enhanced_clean.wav",
)

# Or run on-device inference with the quantized TensorFlow Lite model
tflite_out = inference.run_tflite_inference(
    tflite_path=os.path.join(model_dir, "model.tflite"),
    mixed_mel=np.zeros((100, 128), dtype=np.float32),
    interfering_text="currently in mountain view it is 72 degrees",
)
```

### Open-Source Reproduction Results (`v0.3.0`)

All six released `v0.3.0` models use the exact paper-faithful Lingvo architectures
(without spectral residual shortcuts), pure 100-iteration Griffin-Lim waveform
synthesis (`reference_waveforms=None`), and strictly disjoint splits of
**LibriTTS** (`train-clean-100`: 33,236; `dev-clean`: 5,736; `test-clean`: 4,837;
`test-other`: 5,120), **LJSpeech-1.1** (`11,200` train / `590` dev / `1,310` test),
and **VCTK-0.92** (`37,866` train / `1,993` dev / `4,424` test across 109 speakers)
at 24 kHz (`max_duration_sec=8.0`). Mixtures are generated at 0 dB SNR with
randomized Allen–Berkley (1979) 3D shoebox image-source RIRs
(room `[3..7] × [3..7] × [2.4..3.6] m`, `RT60 ~ U(0.15, 0.50) s`,
source–mic distance `U(0.20, 0.70) m`, median DRR `+9.9 dB`):
**17,766** single-interfering training mixtures, **25,000** multi-interfering
training mixtures, and **200** validation mixtures per condition. Each model is
trained from scratch on cloud TPU accelerators for **50,000 steps**
(`batch_size=32`, Adam `lr=5e-4` cosine-decayed to `5e-5` after 2,000 warmup steps,
gradient clipping `1.0`, scheduled sampling `0.0 -> 0.25` over steps 15k–35k;
for TEC models, a training-only linear auxiliary echo-alignment head predicts
the interfering Mel from the text attention context and is discarded at export
so the inference checkpoint is 100% unmodified `TecModel`). Evaluation uses local
`Qwen3-ASR-0.6B-F16` via `audio.cpp` and 13-MFCC DTW MCD across `N = 100`
held-out mixtures per split (`1,228` clean words / `1,201` other words) with
10,000-resample bootstrap 95% confidence intervals:

| Condition | Method | Hugging Face Model | WER (%) test-clean ⬇️ | WER (%) test-other ⬇️ | MCD (dB) test-clean ⬇️ | MCD (dB) test-other ⬇️ | Side Input test-clean (KB) ⬇️ | Avg Complexity (GFLOPS) ⬇️ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ground-truth LibriTTS (Single split)** | `GroundTruth` | — | 2.77 (34/1228) [1.81, 3.86] | 7.49 (90/1201) [5.65, 9.49] | 0.00 | 0.00 | 0.000 | 0.00 |
| **Single interfering voice** *(LibriTTS + LJSpeech)* | `MicrophoneSignal` | — | 94.54 (1161/1228) [79.32, 111.49] | 109.83 (1319/1201) [96.08, 125.91] | 9.08 [8.41, 9.72] | 10.21 [9.61, 10.81] | 0.000 | 0.00 |
| | `NlmsAec` (AEC-NLMS) | — | 53.01 (651/1228) [41.11, 66.70] | 75.60 (908/1201) [63.19, 89.61] | 8.46 [7.87, 9.02] | 9.45 [8.92, 9.98] | 260.046 | 0.29 |
| | `NoSideInputSingleInterfering` (Vanilla-Seq2seq) | [`wq2012/vanilla_seq2seq_single_interfering`](https://huggingface.co/wq2012/vanilla_seq2seq_single_interfering) | 8.88 (109/1228) [6.56, 11.46] | 23.98 (288/1201) [19.88, 28.44] | 2.26 [2.07, 2.45] | 2.63 [2.38, 2.91] | 0.000 | 5.05 |
| | `AecSingleInterfering` (AEC-Seq2seq) | [`wq2012/aec_single_interfering`](https://huggingface.co/wq2012/aec_single_interfering) | 8.31 (102/1228) [6.11, 10.79] | 20.57 (247/1201) [16.56, 25.04] | 2.17 [1.99, 2.35] | 2.55 [2.29, 2.82] | 260.046 | 7.47 |
| | **`TecSingleInterfering` (TEC)** | **[`wq2012/tec_single_interfering`](https://huggingface.co/wq2012/tec_single_interfering)** | **8.55 (105/1228) [6.47, 10.95]** | **22.31 (268/1201) [18.40, 26.72]** | **2.16 [1.98, 2.34]** | **2.54 [2.29, 2.81]** | **0.083** | **5.55** |
| **Ground-truth LibriTTS (Multi split)** | `GroundTruth` | — | 2.69 (33/1228) [1.74, 3.77] | 7.41 (89/1201) [5.56, 9.41] | 0.00 | 0.00 | 0.000 | 0.00 |
| **Multiple interfering voices** *(LibriTTS + VCTK)* | `MicrophoneSignal` | — | 31.60 (388/1228) [24.49, 39.67] | 47.54 (571/1201) [39.53, 57.13] | 5.30 [4.75, 5.87] | 5.90 [5.29, 6.54] | 0.000 | 0.00 |
| | `NlmsAec` (AEC-NLMS) | — | 14.33 (176/1228) [9.80, 19.92] | 26.81 (322/1201) [21.08, 33.73] | 5.05 [4.55, 5.56] | 5.66 [5.12, 6.22] | 153.845 | 0.21 |
| | `NoSideInputMultiInterfering` (Vanilla-Seq2seq) | [`wq2012/vanilla_seq2seq_multi_interfering`](https://huggingface.co/wq2012/vanilla_seq2seq_multi_interfering) | 11.64 (143/1228) [9.06, 14.35] | 24.90 (299/1201) [20.84, 29.28] | 3.59 [3.26, 3.94] | 4.52 [4.00, 5.04] | 0.000 | 3.71 |
| | `AecMultiInterfering` (AEC-Seq2seq) | [`wq2012/aec_multi_interfering`](https://huggingface.co/wq2012/aec_multi_interfering) | 4.07 (50/1228) [2.82, 5.54] | 14.74 (177/1201) [11.42, 18.45] | 2.13 [2.00, 2.27] | 2.39 [2.18, 2.60] | 153.845 | 5.15 |
| | **`TecMultiInterfering` (TEC)** | **[`wq2012/tec_multi_interfering`](https://huggingface.co/wq2012/tec_multi_interfering)** | **7.98 (98/1228) [5.92, 10.20]** | **20.40 (245/1201) [16.51, 24.66]** | **2.24 [2.10, 2.38]** | **2.59 [2.37, 2.81]** | **0.037** | **3.95** |

Across all four held-out splits, the exact paper method ranking holds strictly
(`GroundTruth < AEC-Seq2seq < TEC < Vanilla-Seq2seq < AEC-NLMS < MicrophoneSignal`),
with **3,126×** (Single) to **4,161×** (Multi) smaller side-input payload than
`AEC-Seq2seq`. On the multi-speaker VCTK condition—where a side-input-free model
cannot memorize a single interfering voice—`TecMultiInterfering` significantly
outperforms `Vanilla-Seq2seq` by **-3.66% WER** (`p_boot = 0.0008`, `p_wilc = 6.30e-4`)
and **-1.36 dB MCD** (`p_boot < 0.0001`) on `test-clean`, and by **-4.50% WER**
(`p_boot = 0.0010`, `p_wilc = 8.29e-3`) and **-1.93 dB MCD** (`p_boot < 0.0001`)
on `test-other`.

#### Text-Content Sensitivity Ablation (N = 100 per split)

| Split | Side-Input Condition | WER (%) [95% CI] ⬇️ | MCD (dB) [95% CI] ⬇️ | ΔWER vs. `matched` ⬇️ | Paired p-value (Bootstrap / Wilcoxon) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `single_test_clean` (`TecSingleInterfering`) | **`matched` (true TTS transcript)** | **8.55 (105/1228) [6.47, 10.95]** | **2.16 [1.98, 2.34]** | — | — |
| | `shuffled` (mismatched transcript) | 8.71 (107/1228) [6.52, 11.20] | 2.17 [1.99, 2.36] | +0.16% | p = 0.7330 / p = 0.5002 |
| | `empty` (no text) | 81.27 (998/1228) [74.80, 87.15] | 8.92 [8.47, 9.38] | +72.72% | p < 0.0001 / p = 8.44e-17 |
| | `Vanilla-Seq2seq` (`NoSideInputSingleInterfering`) | 8.88 (109/1228) [6.56, 11.46] | 2.26 [2.07, 2.45] | +0.33% | p = 0.7546 / p = 0.6508 (MCD p < 0.0001) |
| `multi_test_clean` (`TecMultiInterfering`) | **`matched` (true TTS transcript)** | **7.98 (98/1228) [5.92, 10.20]** | **2.24 [2.10, 2.38]** | — | — |
| | `shuffled` (mismatched transcript) | 8.47 (104/1228) [6.32, 10.79] | 2.24 [2.10, 2.38] | +0.49% | p = 0.0960 / p = 0.1025 |
| | `empty` (no text) | 67.51 (829/1228) [59.66, 75.23] | 8.43 [7.83, 9.07] | +59.53% | p < 0.0001 / p = 3.58e-15 |
| | `Vanilla-Seq2seq` (`NoSideInputMultiInterfering`) | 11.64 (143/1228) [9.06, 14.35] | 3.59 [3.26, 3.94] | +3.66% | p = 0.0008 / p = 6.30e-04 (MCD p < 0.0001) |

> **Analysis of Text Sensitivity**: Removing the text stream (`empty`) severely
> degrades both TEC models (`+72.72%` Single / `+59.53%` Multi WER, `p < 0.0001`),
> and `TecMultiInterfering` significantly outperforms `Vanilla-Seq2seq`
> (`-3.66%` clean / `-4.50%` other WER, `-1.36 / -1.93 dB` MCD, `p <= 0.001`).
> However, replacing the true transcript with a circularly shifted transcript
> (`shuffled`) yields only modest WER increases (`+0.16%` Single, `+0.49%` `p=0.096`
> Multi): unlike the original paper's pre-trained 512-dim TTS phoneme embeddings,
> our open-source character-level `TtsEncoderV2` trained from scratch on 18k–25k
> mixtures captures strong cross-modal conditioning and auxiliary-aligned acoustic
> separation while leaving stronger lexical-subtraction sensitivity (e.g., via
> open-source G2P phoneme frontends or larger multi-speaker training corpora) as
> a natural direction for future work.

#### Input SNR Ablation on `single_test_clean` (N = 100 mixtures, 1,228 words per SNR)

| Input SNR | `MicrophoneSignal` WER / MCD ⬇️ | `NlmsAec` WER / MCD ⬇️ | `Vanilla-Seq2seq` WER / MCD ⬇️ | **`TecSingleInterfering` WER / MCD ⬇️** | `AecSingleInterfering` WER / MCD ⬇️ |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **+5 dB** | 61.40% / 8.28 dB | 48.62% / 8.16 dB | 6.27% / 2.04 dB | **6.43% / 1.95 dB** | 5.46% / 1.97 dB |
| **0 dB** | 94.54% / 9.08 dB | 53.01% / 8.46 dB | 8.88% / 2.26 dB | **8.55% / 2.16 dB** | 8.31% / 2.17 dB |
| **-5 dB** | 116.53% / 9.81 dB | 63.76% / 8.78 dB | 18.24% / 2.59 dB | **16.21% / 2.48 dB** | 15.07% / 2.49 dB |
| **-10 dB** | 122.07% / 10.43 dB | 80.78% / 9.09 dB | 33.96% / 3.07 dB | **35.02% / 2.96 dB** | 29.72% / 2.94 dB |

---

## Running Unit Tests

To run the full test suite locally:

```bash
bash run_tests.sh
```

---

## Citation

If you find this library useful in your research, please cite the paper:

```bibtex
@inproceedings{ding2021textual,
  title={Textual Echo Cancellation},
  author={Ding, Shaojin and Jia, Ye and Hu, Ke and Wang, Quan},
  booktitle={2021 IEEE Automatic Speech Recognition and Understanding Workshop (ASRU)},
  pages={548--555},
  year={2021},
  organization={IEEE}
}
```
