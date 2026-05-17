import json
import multiprocessing as mp
import os
import shutil
from pathlib import Path
from urllib.parse import urlparse

from huggingface_hub import HfApi, snapshot_download, scan_cache_dir, try_to_load_from_cache


ASR_MODEL_TYPES = {
    "whisper", "wav2vec2", "wav2vec2_conformer", "wav2vec2_bert",
    "hubert", "sew", "sew_d", "unispeech", "unispeech_sat",
    "mctct", "speech_to_text", "speech_to_text_2", "data2vec_audio",
}

TTS_MODEL_TYPES = {
    "speecht5", "bark", "vits", "fastspeech2_conformer",
    "musicgen", "musicgen_melody", "mms_tts",
}

# Local download target — avoids Windows symlink requirements in the HF cache layout.
MODELS_DIR = (Path(__file__).resolve().parent / "models")
MODELS_DIR.mkdir(exist_ok=True)


def parse_hf_url(url_or_repo_id: str) -> str:
    """Convert a Hugging Face URL or bare repo ID to a 'org/model' repo ID."""
    s = url_or_repo_id.strip().rstrip("/")
    if s.startswith("http://") or s.startswith("https://"):
        parsed = urlparse(s)
        parts = [p for p in parsed.path.split("/") if p]
        if len(parts) >= 2:
            return f"{parts[0]}/{parts[1]}"
        raise ValueError(f"Cannot parse repo ID from URL: {url_or_repo_id}")
    if "/" not in s:
        raise ValueError(f"Expected 'org/model' format, got: {url_or_repo_id}")
    return s


def _repo_to_dirname(repo_id: str) -> str:
    return repo_id.replace("/", "--")


def _dirname_to_repo(dirname: str) -> str:
    return dirname.replace("--", "/", 1)


def download_model(url_or_repo_id: str) -> tuple[str, str]:
    """Download a model into the local models/ folder (no symlinks).

    Returns (repo_id, local_path).
    """
    repo_id = parse_hf_url(url_or_repo_id)
    target_dir = MODELS_DIR / _repo_to_dirname(repo_id)
    local_path = snapshot_download(
        repo_id=repo_id,
        local_dir=str(target_dir),
    )
    return repo_id, local_path


def list_local_models() -> list[tuple[str, str]]:
    """Return [(label, value)] tuples for the dropdown.

    Label is the repo ID (e.g. 'distil-whisper/distil-small.en').
    Value is either a filesystem path (preferred, for models downloaded by this app)
    or the repo ID (for models found only in the HF cache — transformers will resolve it).
    """
    seen: dict[str, str] = {}

    # Models downloaded by this app — pass their path directly to transformers.
    if MODELS_DIR.exists():
        for d in MODELS_DIR.iterdir():
            if d.is_dir() and any(d.iterdir()):
                repo_id = _dirname_to_repo(d.name)
                seen[repo_id] = str(d.resolve())

    # Models already in the user's HF cache — let transformers find them by repo ID.
    try:
        info = scan_cache_dir()
        for repo in info.repos:
            if repo.repo_type == "model" and repo.repo_id not in seen:
                # Only list it if at least one snapshot is present and non-empty.
                try:
                    revs = list(repo.revisions)
                    if revs and any(any(r.snapshot_path.iterdir()) for r in revs if r.snapshot_path.exists()):
                        seen[repo.repo_id] = repo.repo_id
                except Exception:
                    seen[repo.repo_id] = repo.repo_id
    except Exception:
        pass

    suffixes = {
        "asr": "(ASR)",
        "tts": "(TTS)",
        "incompatible:coreml": "(CoreML – not supported)",
        "incompatible:ggml":   "(GGML – not supported)",
        "incompatible:nemo":   "(NeMo – not supported)",
        "incompatible":        "(incompatible)",
    }
    annotated = []
    for repo_id, value in sorted(seen.items(), key=lambda kv: kv[0]):
        task = detect_task(value)
        suffix = suffixes.get(task, "")
        label = f"{repo_id}  {suffix}".strip() if suffix else repo_id
        annotated.append((label, value))
    return annotated


def _load_config(model_path_or_id: str) -> dict | None:
    candidates = []
    p = Path(model_path_or_id)
    if p.is_dir():
        candidates.append(p / "config.json")
    try:
        cached = try_to_load_from_cache(repo_id=model_path_or_id, filename="config.json")
        if cached:
            candidates.append(Path(cached))
    except Exception:
        pass
    for cp in candidates:
        try:
            if cp.exists():
                with open(cp, "r", encoding="utf-8") as f:
                    return json.load(f)
        except Exception:
            continue
    return None


def detect_task(model_path_or_id: str) -> str:
    """Return one of:
      - 'asr', 'tts'                                 (standard transformers models)
      - 'incompatible:coreml' / ':ggml' / ':nemo'    (non-transformers formats)
      - 'incompatible'                               (no recognizable PyTorch weights)
      - 'unknown'                                    (no clue)
    """
    p = Path(model_path_or_id)
    if p.is_dir():
        has_pytorch = (
            any(p.glob("*.safetensors"))
            or any(p.glob("pytorch_model*.bin"))
            or any(p.glob("model.bin"))
            or (p / "pytorch_model.bin").exists()
            or any(p.rglob("model-*.safetensors"))
        )
        has_coreml = bool(list(p.rglob("*.mlpackage")) + list(p.rglob("*.mlmodelc")))
        has_ggml = bool(list(p.glob("*.gguf")) + list(p.glob("ggml-*.bin")))
        has_nemo = bool(list(p.glob("*.nemo")))

        if not has_pytorch:
            if has_coreml:
                return "incompatible:coreml"
            if has_ggml:
                return "incompatible:ggml"
            if has_nemo:
                return "incompatible:nemo"
            # No weights of any known kind — also incompatible.
            if not any(p.glob("config.json")):
                return "incompatible"

    cfg = _load_config(model_path_or_id)
    if not cfg:
        return "unknown"
    model_type = str(cfg.get("model_type", "")).lower()
    if model_type in ASR_MODEL_TYPES:
        return "asr"
    if model_type in TTS_MODEL_TYPES:
        return "tts"
    for arch in cfg.get("architectures", []) or []:
        a = str(arch)
        if "TextToSpeech" in a or "ForTTS" in a or "Bark" in a or "Vits" in a:
            return "tts"
        if (
            "Whisper" in a
            or "Wav2Vec" in a
            or "Hubert" in a
            or "SpeechToText" in a
            or "ForCTC" in a
        ):
            return "asr"
    return "unknown"


INCOMPATIBLE_REASONS = {
    "incompatible:coreml": "CoreML (Apple Silicon) — not supported by transformers",
    "incompatible:ggml":   "GGML / GGUF (llama.cpp / whisper.cpp) — not supported by transformers",
    "incompatible:nemo":   "NVIDIA NeMo (.nemo) — needs the nemo_toolkit, not transformers",
    "incompatible":        "No PyTorch / safetensors weights found",
}


def incompatible_message(task: str) -> str:
    return INCOMPATIBLE_REASONS.get(task, "Incompatible model format")


# --------------------------------------------------------------------------- #
# Download size, asynchronous download with abort, and delete                  #
# --------------------------------------------------------------------------- #

def get_model_size(url_or_repo_id: str) -> tuple[str, int, int]:
    """Return (repo_id, total_bytes, num_files) by querying HF Hub."""
    repo_id = parse_hf_url(url_or_repo_id)
    info = HfApi().model_info(repo_id, files_metadata=True)
    siblings = info.siblings or []
    total = sum((s.size or 0) for s in siblings)
    return repo_id, total, len(siblings)


# Pipeline tags from HF that this app can drive end-to-end.
SUPPORTED_PIPELINE_TAGS = {"automatic-speech-recognition", "text-to-speech", "text-to-audio"}


def check_compatibility(url_or_repo_id: str) -> dict:
    """Inspect a remote HF repo BEFORE downloading. Returns a dict describing whether the
    model can be driven by the standard transformers pipeline used in this app.

    Keys: repo_id, status ('compatible'|'incompatible'), task ('asr'|'tts'|None),
          reason (str), pipeline_tag, total_bytes, n_files,
          has_pytorch / has_coreml / has_ggml / has_nemo / has_onnx / has_config (bool).
    """
    repo_id = parse_hf_url(url_or_repo_id)
    info = HfApi().model_info(repo_id, files_metadata=True)
    siblings = info.siblings or []
    filenames = [s.rfilename for s in siblings]
    total_bytes = sum((s.size or 0) for s in siblings)

    def _any(pred):
        return any(pred(f) for f in filenames)

    has_pytorch = _any(
        lambda f: (
            f.endswith(".safetensors")
            or f.startswith("pytorch_model")
            or f in ("model.bin", "model.safetensors")
            or (f.startswith("model-") and f.endswith(".safetensors"))
        )
    )
    has_coreml = _any(lambda f: ".mlpackage" in f or ".mlmodelc" in f)
    has_ggml = _any(lambda f: f.endswith(".gguf") or f.startswith("ggml-"))
    has_nemo = _any(lambda f: f.endswith(".nemo"))
    has_onnx = _any(lambda f: f.endswith(".onnx"))
    has_config = "config.json" in filenames

    pipeline_tag = (getattr(info, "pipeline_tag", None) or "").strip()

    result = {
        "repo_id": repo_id,
        "pipeline_tag": pipeline_tag,
        "total_bytes": total_bytes,
        "n_files": len(siblings),
        "has_pytorch": has_pytorch,
        "has_coreml": has_coreml,
        "has_ggml": has_ggml,
        "has_nemo": has_nemo,
        "has_onnx": has_onnx,
        "has_config": has_config,
        "status": "incompatible",
        "task": None,
        "reason": "",
    }

    if pipeline_tag == "automatic-speech-recognition":
        task = "asr"
    elif pipeline_tag in {"text-to-speech", "text-to-audio"}:
        task = "tts"
    else:
        task = None

    if not has_pytorch or not has_config:
        bad = []
        if has_coreml:
            bad.append("CoreML (Apple Silicon)")
        if has_ggml:
            bad.append("GGML / GGUF (llama.cpp / whisper.cpp)")
        if has_nemo:
            bad.append("NVIDIA NeMo")
        if has_onnx and not has_pytorch:
            bad.append("ONNX-only")
        if not bad:
            bad.append("no PyTorch / safetensors weights")
        if not has_config:
            bad.append("no config.json")
        result["reason"] = (
            "This repo can't be loaded by the transformers pipeline: " + ", ".join(bad) + "."
        )
        return result

    if pipeline_tag and pipeline_tag not in SUPPORTED_PIPELINE_TAGS:
        result["reason"] = (
            f"Pipeline tag '{pipeline_tag}' is not Speech-to-Text or Text-to-Speech — "
            "this app only supports those tasks."
        )
        return result

    result["status"] = "compatible"
    result["task"] = task
    if task == "asr":
        result["reason"] = "Speech-to-Text (ASR) model"
    elif task == "tts":
        result["reason"] = "Text-to-Speech (TTS) model"
    else:
        result["reason"] = (
            f"PyTorch weights present (pipeline_tag='{pipeline_tag or 'none'}') — "
            "task will be auto-detected from config.json after download."
        )
    return result


def get_dir_size(path) -> int:
    p = Path(path)
    if not p.exists():
        return 0
    total = 0
    for f in p.rglob("*"):
        try:
            if f.is_file():
                total += f.stat().st_size
        except OSError:
            pass
    return total


def _download_worker(repo_id: str, target_dir: str, result_q) -> None:
    """Run in a child process. Re-injects truststore/ffmpeg before downloading."""
    try:
        try:
            import truststore
            truststore.inject_into_ssl()
        except Exception:
            pass
        try:
            import imageio_ffmpeg
            ff = imageio_ffmpeg.get_ffmpeg_exe()
            os.environ["PATH"] = os.path.dirname(ff) + os.pathsep + os.environ.get("PATH", "")
        except Exception:
            pass
        from huggingface_hub import snapshot_download as _sd
        path = _sd(repo_id=repo_id, local_dir=target_dir)
        result_q.put(("ok", path))
    except Exception as e:
        result_q.put(("err", f"{type(e).__name__}: {e}"))


_download_state: dict = {"process": None, "queue": None, "target_dir": None, "repo_id": None}


def start_download(url_or_repo_id: str) -> tuple[str, str, "mp.Process", "mp.Queue"]:
    """Spawn a child process to download the model. Returns (repo_id, target_dir, process, queue)."""
    abort_download()  # ensure no previous one is still running
    repo_id = parse_hf_url(url_or_repo_id)
    target_dir = MODELS_DIR / _repo_to_dirname(repo_id)
    target_dir.mkdir(parents=True, exist_ok=True)
    target_dir_str = str(target_dir)
    q: mp.Queue = mp.Queue()
    proc = mp.Process(target=_download_worker, args=(repo_id, target_dir_str, q), daemon=True)
    proc.start()
    _download_state.update(process=proc, queue=q, target_dir=target_dir_str, repo_id=repo_id)
    return repo_id, target_dir_str, proc, q


def abort_download() -> bool:
    """Kill the in-flight download process, if any. Returns True if something was killed."""
    p = _download_state.get("process")
    if p is not None and p.is_alive():
        p.terminate()
        p.join(timeout=5)
        if p.is_alive():
            try:
                p.kill()
            except Exception:
                pass
            p.join(timeout=2)
        return True
    return False


def delete_model(value: str) -> tuple[bool, str]:
    """Delete a model. `value` is either a local filesystem path (under models/)
    or a repo_id (in the HF cache)."""
    if not value:
        return False, "Nothing selected."

    # Local path under our models/ folder
    try:
        p = Path(value).resolve()
        if p.exists() and p.is_dir() and MODELS_DIR.resolve() in p.parents:
            shutil.rmtree(p, ignore_errors=False)
            return True, f"Deleted local folder: {p}"
    except Exception as e:
        return False, f"Delete failed: {e}"

    # Otherwise treat as repo_id in the HF cache
    try:
        info = scan_cache_dir()
        for repo in info.repos:
            if repo.repo_id == value and repo.repo_type == "model":
                hashes = [r.commit_hash for r in repo.revisions]
                if hashes:
                    info.delete_revisions(*hashes).execute()
                    return True, f"Deleted from HF cache: {value}"
                return False, f"No revisions to delete for {value}"
    except Exception as e:
        return False, f"Delete failed: {e}"

    return False, f"Could not locate model: {value}"


def format_size(num_bytes: float) -> str:
    """Human-readable byte size."""
    units = ["B", "KB", "MB", "GB", "TB"]
    n = float(num_bytes)
    i = 0
    while n >= 1024 and i < len(units) - 1:
        n /= 1024.0
        i += 1
    return f"{n:.1f} {units[i]}"
