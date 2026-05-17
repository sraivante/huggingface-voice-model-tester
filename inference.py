import time

import torch
from transformers import pipeline

_pipeline_cache: dict[tuple[str, str], object] = {}


def _device() -> int:
    return 0 if torch.cuda.is_available() else -1


def _load(repo_id: str, task: str):
    key = (repo_id, task)
    pipe = _pipeline_cache.get(key)
    if pipe is None:
        pipe = pipeline(task, model=repo_id, device=_device())
        _pipeline_cache[key] = pipe
    return pipe


def run_asr(repo_id: str, audio_input) -> tuple[str, float]:
    """Transcribe audio. `audio_input` is either a filepath str or a (sample_rate, ndarray) tuple
    (the latter is what gr.Audio(type="numpy") emits)."""
    import sys
    import numpy as np
    import librosa

    pipe = _load(repo_id, "automatic-speech-recognition")
    target_sr = int(getattr(pipe.feature_extractor, "sampling_rate", 16000))

    if isinstance(audio_input, tuple):
        in_sr, audio = audio_input
        audio = np.asarray(audio)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if np.issubdtype(audio.dtype, np.integer):
            max_val = float(np.iinfo(audio.dtype).max)
            audio = audio.astype(np.float32) / max_val
        else:
            audio = audio.astype(np.float32)
        if in_sr != target_sr:
            audio = librosa.resample(audio, orig_sr=in_sr, target_sr=target_sr)
    else:
        audio, _ = librosa.load(audio_input, sr=target_sr, mono=True)
        audio = audio.astype(np.float32)

    print(
        f"[ASR] samples={audio.size} dtype={audio.dtype} "
        f"duration={audio.size / target_sr:.2f}s peak={float(np.abs(audio).max()) if audio.size else 0:.3f}",
        file=sys.stderr,
        flush=True,
    )
    if audio.size == 0:
        raise RuntimeError("Audio is empty after decoding — the file may be in a format that couldn't be read.")

    start = time.perf_counter()
    result = pipe({"raw": audio, "sampling_rate": target_sr})
    elapsed = time.perf_counter() - start
    text = result["text"] if isinstance(result, dict) and "text" in result else str(result)
    return text, elapsed


def run_tts(repo_id: str, text: str) -> tuple[tuple[int, "object"], float]:
    """Synthesize speech. Returns ((sampling_rate, audio_ndarray), elapsed_seconds)."""
    pipe = _load(repo_id, "text-to-speech")

    forward_params = {}
    # SpeechT5 requires speaker embeddings — load defaults on demand
    if "speecht5" in repo_id.lower():
        from datasets import load_dataset
        embeddings_dataset = load_dataset("Matthijs/cmu-arctic-xvectors", split="validation")
        speaker_embeddings = torch.tensor(embeddings_dataset[7306]["xvector"]).unsqueeze(0)
        forward_params["speaker_embeddings"] = speaker_embeddings

    start = time.perf_counter()
    result = pipe(text, forward_params=forward_params) if forward_params else pipe(text)
    elapsed = time.perf_counter() - start

    audio = result["audio"]
    sr = int(result["sampling_rate"])
    if hasattr(audio, "squeeze"):
        audio = audio.squeeze()
    return (sr, audio), elapsed
