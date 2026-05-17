try:
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

import os
import time

try:
    import imageio_ffmpeg
    _ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    _ffmpeg_dir = os.path.dirname(_ffmpeg_exe)
    os.environ["PATH"] = _ffmpeg_dir + os.pathsep + os.environ.get("PATH", "")
    os.environ.setdefault("FFMPEG_BINARY", _ffmpeg_exe)
    os.environ.setdefault("IMAGEIO_FFMPEG_EXE", _ffmpeg_exe)
except Exception:
    pass

import gradio as gr

from inference import run_asr, run_tts
from model_manager import (
    abort_download,
    check_compatibility,
    delete_model,
    detect_task,
    download_model,
    format_size,
    get_dir_size,
    get_model_size,
    incompatible_message,
    list_local_models,
    start_download,
)


def _choices():
    return list_local_models()


def _initial_value(choices):
    return choices[0][1] if choices else None


def refresh_models():
    choices = _choices()
    return gr.update(choices=choices, value=_initial_value(choices))


def do_download(url, progress=gr.Progress()):
    if not url or not url.strip():
        yield "Enter a Hugging Face URL or repo ID (e.g. distil-whisper/distil-small.en).", gr.update()
        return

    # Pre-flight: check compatibility before pulling any bytes.
    progress(0, desc="Checking compatibility...")
    yield "Checking compatibility with Hugging Face Hub...", gr.update()
    try:
        info = check_compatibility(url)
    except Exception as e:
        yield f"Could not fetch model info: {e}", gr.update()
        return

    repo_id = info["repo_id"]
    total_size = info["total_bytes"]
    n_files = info["n_files"]
    size_str = format_size(total_size) if total_size else "unknown size"
    tag_str = info["pipeline_tag"] or "none"

    if info["status"] == "incompatible":
        yield (
            f"Model: {repo_id}\n"
            f"Pipeline tag: {tag_str}\n"
            f"Size: {size_str} | Files: {n_files}\n\n"
            f"DOWNLOAD CANCELLED — {info['reason']}\n"
            "Try a transformers-compatible model "
            "(e.g. distil-whisper/distil-small.en, openai/whisper-tiny.en, "
            "microsoft/speecht5_tts, facebook/mms-tts-eng).",
            gr.update(),
        )
        return

    yield (
        f"Model: {repo_id}\n"
        f"Compatible: {info['reason']}\n"
        f"Pipeline tag: {tag_str}\n"
        f"Files: {n_files} | Total size: {size_str}\n"
        f"Starting download...",
        gr.update(),
    )

    # Spawn the download in a child process
    repo_id, target_dir, proc, queue = start_download(url)

    # Poll for progress while the worker runs
    while proc.is_alive():
        current = get_dir_size(target_dir)
        if total_size > 0:
            frac = min(current / total_size, 1.0)
            progress(frac, desc=f"{format_size(current)} / {size_str}  ({frac * 100:.0f}%)")
        else:
            progress(0, desc=f"{format_size(current)} downloaded")
        yield (
            f"Model: {repo_id}\nProgress: {format_size(current)} / {size_str}",
            gr.update(),
        )
        time.sleep(0.5)

    proc.join()

    # Drain the result queue
    try:
        status, payload = queue.get_nowait() if not queue.empty() else ("abort", "Download aborted.")
    except Exception:
        status, payload = "abort", "Download aborted."

    if status == "ok":
        progress(1.0, desc="Done")
        choices = _choices()
        on_disk = get_dir_size(target_dir)
        yield (
            f"Downloaded {repo_id}\nLocal size: {format_size(on_disk)}\nLocation: {target_dir}",
            gr.update(choices=choices, value=target_dir),
        )
    elif status == "abort":
        yield (
            f"Download aborted.\nPartial files at: {target_dir}\nUse the Delete button to remove them.",
            gr.update(choices=_choices(), value=None),
        )
    else:
        yield f"Download failed: {payload}", gr.update()


def do_abort():
    if abort_download():
        return "Abort requested — download stopped."
    return "No download in progress."


def do_delete(model_value):
    if not model_value:
        yield "Select a model to delete first.", gr.update()
        return
    # Clear the dropdown selection immediately so the user sees the deletion in progress.
    yield "Deleting...", gr.update(value=None)
    ok, msg = delete_model(model_value)
    # Refresh choices and keep selection blank.
    yield msg, gr.update(choices=_choices(), value=None)


def initial_load(progress=gr.Progress()):
    """Populate the dropdown after the page has rendered. Selection stays blank."""
    progress(0, desc="Scanning local models...")
    choices = _choices()
    progress(1.0, desc="Ready")
    status = f"{len(choices)} model{'s' if len(choices) != 1 else ''} available." if choices else (
        "No local models yet — use the download section above to fetch one."
    )
    return gr.update(choices=choices, value=None), status


def do_asr(model_value, audio_input):
    if not model_value:
        return "", "Pick a model first."
    if audio_input is None:
        return "", "Provide an audio file or recording."
    task = detect_task(model_value)
    if task == "tts":
        return "", "This is a Text-to-Speech model. Switch to the TTS tab and enter text instead."
    if task.startswith("incompatible"):
        return "", (
            f"This model can't be used here: {incompatible_message(task)}. "
            "Delete it and try a transformers-compatible model "
            "(e.g. distil-whisper/distil-small.en, openai/whisper-tiny.en)."
        )
    try:
        text, elapsed = run_asr(model_value, audio_input)
        if isinstance(audio_input, tuple):
            in_sr, arr = audio_input
            duration = len(arr) / in_sr if in_sr else 0.0
        else:
            duration = 0.0
            try:
                import librosa
                y, sr = librosa.load(audio_input, sr=None)
                duration = len(y) / sr
            except Exception:
                pass
        if duration > 0:
            rtf = elapsed / duration
            metrics = f"Inference: {elapsed:.2f}s | Audio: {duration:.2f}s | RTF: {rtf:.3f}"
        else:
            metrics = f"Inference: {elapsed:.2f}s"
        return text, metrics
    except Exception as e:
        return "", f"Error: {e}"


def do_tts(model_value, text):
    if not model_value:
        return None, "Pick a model first."
    if not text or not text.strip():
        return None, "Enter some text to synthesize."
    task = detect_task(model_value)
    if task == "asr":
        return None, "This is a Speech-to-Text (ASR) model. Switch to the ASR tab and provide audio instead."
    if task.startswith("incompatible"):
        return None, (
            f"This model can't be used here: {incompatible_message(task)}. "
            "Delete it and try a transformers-compatible model "
            "(e.g. microsoft/speecht5_tts, facebook/mms-tts-eng, suno/bark-small)."
        )
    try:
        (sr, audio), elapsed = run_tts(model_value, text)
        duration = len(audio) / sr if sr else 0.0
        cps = len(text) / elapsed if elapsed > 0 else 0.0
        metrics = (
            f"Inference: {elapsed:.2f}s | Output audio: {duration:.2f}s | "
            f"Chars: {len(text)} | Chars/s: {cps:.1f}"
        )
        return (sr, audio), metrics
    except Exception as e:
        return None, f"Error: {e}"


def build_ui():
    with gr.Blocks(title="Hugging Face Voice Model Tester") as demo:
        gr.Markdown(
            "# Hugging Face Voice Model Tester\n"
            "Test speech-to-text (ASR) and text-to-speech (TTS) models from Hugging Face. "
            "Use locally cached models, or optionally download a new one by URL."
        )

        with gr.Accordion("Download a model from Hugging Face (optional)", open=False):
            url_box = gr.Textbox(
                label="Model URL or repo ID",
                placeholder="https://huggingface.co/distil-whisper/distil-small.en   or   distil-whisper/distil-small.en",
            )
            with gr.Row():
                download_btn = gr.Button("Download", variant="primary", scale=2)
                abort_btn = gr.Button("Abort", variant="stop", scale=1)
            download_status = gr.Textbox(label="Status", interactive=False, lines=4)

        with gr.Row():
            model_dd = gr.Dropdown(
                label="Select a model",
                choices=[],
                value=None,
                interactive=True,
                scale=4,
            )
            refresh_btn = gr.Button("Refresh", scale=1)
            delete_btn = gr.Button("Delete model", variant="stop", scale=1)
        load_status = gr.Markdown("Loading models...")

        with gr.Tabs():
            with gr.Tab("Speech-to-Text (ASR)"):
                gr.Markdown("Pick an ASR model (e.g. `distil-whisper/distil-small.en`), then provide audio.")
                audio_in = gr.Audio(
                    label="Audio input",
                    type="numpy",
                    sources=["upload", "microphone"],
                )
                asr_btn = gr.Button("Transcribe", variant="primary")
                asr_text = gr.Textbox(label="Transcription", lines=4)
                asr_metrics = gr.Textbox(label="Performance", interactive=False)

            with gr.Tab("Text-to-Speech (TTS)"):
                gr.Markdown(
                    "Pick a TTS model (e.g. `microsoft/speecht5_tts`, `facebook/mms-tts-eng`, `suno/bark-small`), "
                    "then enter text."
                )
                text_in = gr.Textbox(
                    label="Text",
                    lines=4,
                    placeholder="Hello, this is a test of the text-to-speech system.",
                )
                tts_btn = gr.Button("Synthesize", variant="primary")
                audio_out = gr.Audio(label="Output audio", type="numpy")
                tts_metrics = gr.Textbox(label="Performance", interactive=False)

        download_event = download_btn.click(
            do_download, inputs=url_box, outputs=[download_status, model_dd]
        )
        abort_btn.click(do_abort, outputs=download_status, cancels=[download_event])

        refresh_btn.click(initial_load, outputs=[model_dd, load_status])
        delete_btn.click(do_delete, inputs=model_dd, outputs=[download_status, model_dd])

        asr_btn.click(do_asr, inputs=[model_dd, audio_in], outputs=[asr_text, asr_metrics])
        tts_btn.click(do_tts, inputs=[model_dd, text_in], outputs=[audio_out, tts_metrics])

        # Populate the dropdown after the page renders (shows Gradio's loading indicator).
        demo.load(initial_load, outputs=[model_dd, load_status])

    return demo


if __name__ == "__main__":
    build_ui().launch()
