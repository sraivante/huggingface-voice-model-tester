# Hugging Face Voice Model Tester

A Gradio application for testing **speech-to-text (ASR)** and **text-to-speech (TTS)** models from Hugging Face. Use models already on disk, or optionally download a new one from a Hugging Face URL — with a pre-flight compatibility check, live progress, abort, and delete controls.

---

## Features

- **Optional download** from a Hugging Face URL (e.g. `https://huggingface.co/distil-whisper/distil-small.en`) or repo ID (`distil-whisper/distil-small.en`).
- **Pre-flight compatibility check** — before downloading any bytes, the app queries the Hub for the file list and refuses repos that the standard `transformers` pipeline can't load (CoreML, GGML/GGUF, NeMo, ONNX-only, no `config.json`).
- **Size preview** — total bytes and file count are shown before download begins.
- **Live progress bar** — bytes-on-disk updated continuously while downloading.
- **Abort button** — runs the download in a child process, so Abort actually kills network I/O (not just the spinner).
- **Delete button** — removes the selected model (local `models/` folder or HF cache) and clears the dropdown.
- **Dropdown auto-labels** each model with its detected task:
  - `(ASR)` / `(TTS)` for compatible models
  - `(CoreML – not supported)` / `(GGML – not supported)` / `(NeMo – not supported)` / `(incompatible)` otherwise.
- **Wrong-tab guard** — if you try to use an ASR model on the TTS tab (or vice versa) you get a clear message, not a cryptic traceback.
- **Performance metrics:**
  - **ASR:** inference time, audio duration, real-time factor (RTF).
  - **TTS:** inference time, output audio duration, characters/sec.
- **Page-load indicator** — dropdown renders empty with a "Loading models..." line until the local scan finishes.
- **Selection cleared** on page load, refresh, delete, and abort, so you always pick a model explicitly before transcribing or synthesizing.
- **Bundled ffmpeg** (via `imageio-ffmpeg`) — no system install required for decoding `.webm`/`.m4a`/`.mp3`/etc.
- **Windows-friendly** — downloads land in a flat local folder (no symlinks → no Developer-Mode / admin requirement).
- **SSL via OS trust store** (via `truststore` + `pip-system-certs`) — works behind corporate proxies that re-sign TLS.
- GPU used automatically when `torch.cuda.is_available()`; otherwise CPU.

---

## Project layout

```
HUGFACE_VOICE/
├── app.py              # Gradio UI + orchestration (download/abort/delete, ASR/TTS)
├── model_manager.py    # HF URL parsing, compatibility check, async download, delete
├── inference.py        # ASR/TTS pipeline wrappers (librosa-decoded audio)
├── models/             # Locally downloaded models (auto-created)
├── requirements.txt    # Python dependencies
├── README.md           # This file
└── index.html          # Responsive HTML version of the docs
```

---

## Requirements

- **Python 3.10+** (3.11–3.13 verified)
- Windows, macOS, or Linux
- ~0.3–5 GB of free disk per model
- Optional: NVIDIA GPU with CUDA build of PyTorch for faster inference

---

## Installation

1. Open a terminal in the project folder:

   ```powershell
   cd E:\A_FP_AI\VOICE_LLM\HUGFACE_VOICE
   ```

2. (Recommended) Create and activate a virtual environment:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   On macOS/Linux:

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```

3. Install dependencies:

   ```powershell
   pip install -r requirements.txt
   ```

   > For GPU support, install a CUDA-enabled build of PyTorch *before* this step. See [pytorch.org/get-started](https://pytorch.org/get-started/locally/).

---

## Run the application

```powershell
python app.py
```

You will see:

```
Running on local URL:  http://127.0.0.1:7860
```

Open that URL in your browser. Stop the app with `Ctrl+C`.

---

## How to use the UI

### Page load

When the page first opens:
- The dropdown is **empty**, with *"Loading models..."* shown beneath it.
- After a moment, the dropdown is populated and the line becomes `"N models available."` (or a hint to download one if none exist).
- **No model is pre-selected** — you have to click and pick.

### 1. (Optional) Download a model

1. Expand **"Download a model from Hugging Face (optional)"**.
2. Paste a URL or repo ID:
   ```
   https://huggingface.co/distil-whisper/distil-small.en
   distil-whisper/distil-small.en
   ```
3. Click **Download**.

The status box updates in stages:
- *Checking compatibility with Hugging Face Hub...*
- If incompatible: `DOWNLOAD CANCELLED — <reason>` (no bytes are pulled).
- If compatible: `Model: … | Compatible: <ASR/TTS> | Pipeline tag: … | Files: N | Total size: X.X MB | Starting download...`

A progress bar above the buttons shows live bytes-on-disk. The newly-downloaded model is selected automatically when the download completes.

Click **Abort** any time to terminate the download (the worker process is killed and partial files are left in `models/<org>--<model>/` for you to clean up via Delete).

### 2. Pick a model

Choose from the dropdown. Each label shows the detected task:

| Suffix | Meaning |
| --- | --- |
| `(ASR)` | Speech-to-Text model — use it from the ASR tab |
| `(TTS)` | Text-to-Speech model — use it from the TTS tab |
| `(CoreML – not supported)` | Apple Silicon weights — won't load |
| `(GGML – not supported)` | llama.cpp/whisper.cpp weights — won't load |
| `(NeMo – not supported)` | NVIDIA NeMo bundle — won't load |
| `(incompatible)` | No PyTorch / safetensors weights |
| *(no suffix)* | Task not auto-detected; try running and check the result |

Use **Refresh** to re-scan models, **Delete model** to remove the current selection. After delete, the dropdown is cleared.

### 3a. Speech-to-Text (ASR)

1. Open the **Speech-to-Text (ASR)** tab.
2. Upload an audio file or record from your microphone.
3. Click **Transcribe**.
4. Transcript appears in the text box; performance metrics below.

Recommended models: `distil-whisper/distil-small.en`, `openai/whisper-tiny.en`, `openai/whisper-base`.

### 3b. Text-to-Speech (TTS)

1. Open the **Text-to-Speech (TTS)** tab.
2. Enter the text you want spoken.
3. Click **Synthesize**.
4. Play the generated audio; metrics shown below.

| Model | Notes |
| --- | --- |
| `facebook/mms-tts-eng` | Fast, ~277 MB, works out of the box. |
| `microsoft/speecht5_tts` | Default speaker embeddings handled automatically. |
| `suno/bark-small` | Higher quality but slow on CPU. |

---

## Where models are stored

Models downloaded by this app are placed in the project's `models/` folder:

```
HUGFACE_VOICE\models\<org>--<repo>\
```

Files are downloaded as plain copies — **no symlinks**, so Windows users do not need Developer Mode or Administrator privileges.

Models already in your Hugging Face cache (`%USERPROFILE%\.cache\huggingface\hub` on Windows / `~/.cache/huggingface/hub` elsewhere) are also listed in the dropdown.

---

## Compatibility checker

Before downloading, the app calls `HfApi().model_info(repo_id, files_metadata=True)` and looks at:

| Signal | What it tells us |
| --- | --- |
| `pipeline_tag` | Whether the model is `automatic-speech-recognition` or `text-to-speech` |
| `*.safetensors` / `pytorch_model*.bin` / `model.bin` | Has PyTorch / safetensors weights |
| `config.json` | Has a transformers-style config |
| `*.mlpackage`, `*.mlmodelc` | CoreML format → not supported |
| `*.gguf`, `ggml-*.bin` | GGML/GGUF format → not supported |
| `*.nemo` | NVIDIA NeMo bundle → not supported |
| `*.onnx` (only) | ONNX-only → not supported |

A repo is **compatible** when it has standard PyTorch/safetensors weights and a `config.json` with a recognised pipeline tag.

---

## Troubleshooting

| Symptom | Cause / fix |
| --- | --- |
| `SSLCertVerificationError` | Behind a corporate proxy. `truststore` and `pip-system-certs` (installed by `requirements.txt`) route TLS through the OS trust store; restart the app after install. |
| `[WinError 1314] A required privilege is not held` | Symlink error in the HF cache. The app already bypasses this by downloading to `models/` instead — make sure you're on the latest `model_manager.py`. |
| `Make sure to provide either input_features or encoder_outputs` | You're using an ASR model in the TTS tab (or vice versa). Check the dropdown suffix and pick the matching tab. |
| `This model can't be used here: CoreML / GGML / NeMo...` | The repo isn't transformers-compatible. Delete it and try one of the recommended models. |
| `Could not fetch model info` | URL/repo ID typo, or no network. Gated models require `huggingface-cli login`. |
| First inference is very slow | Weights are being loaded into memory; subsequent calls reuse the cached pipeline. |
| Out-of-memory on GPU | Pick a smaller model or run on CPU. |
| Microphone not detected | Allow microphone access in your browser. |

---

## License

The application code in this folder has no embedded license; downloaded Hugging Face models retain their own licenses — review them on the model's Hugging Face page before any redistribution or commercial use.
