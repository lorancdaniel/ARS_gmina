#!/usr/bin/env python3
from __future__ import annotations

import os
import re
import inspect
import platform
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, List, Optional, Sequence, Tuple

MAC_DEFAULT_MODEL = "mlx-community/parakeet-tdt-0.6b-v3"
LINUX_DEFAULT_MODEL = "large-v3-turbo"
DEFAULT_MODEL = MAC_DEFAULT_MODEL if platform.system().lower() == "darwin" else LINUX_DEFAULT_MODEL
UNSUPPORTED_STT_MODELS = {
    "mlx-community/vibevoice-realtime-0.5b-4bit": (
        "Model `mlx-community/VibeVoice-Realtime-0.5B-4bit` nie jest modelem STT "
        "(to `vibevoice_streaming` do generacji mowy). "
        "Uzyj `mlx-community/VibeVoice-ASR-5bit` albo `mlx-community/parakeet-tdt-0.6b-v3`."
    )
}
LANGUAGE_ALIASES = {
    "polish": "pl",
    "polski": "pl",
    "english": "en",
    "german": "de",
    "deutsch": "de",
    "french": "fr",
    "spanish": "es",
    "italian": "it",
    "portuguese": "pt",
    "ukrainian": "uk",
    "russian": "ru",
    "czech": "cs",
    "slovak": "sk",
}

NO_SPACE_BEFORE = set(".,!?;:%)]}>/\\|@#$&*-+=~`'\"，。！？；：、】）》」』")
NO_SPACE_AFTER = set("([{<")
SENTENCE_END = set(".!?。！？")


@dataclass
class Cue:
    start: float
    end: float
    text: str


@dataclass
class TokenSpan:
    text: str
    start_time: float
    end_time: float


@dataclass
class TranscriptionMetrics:
    token_count: int = 0
    elapsed_sec: float = 0.0
    tokens_per_sec: float = 0.0


@dataclass
class TranscriptionOutput:
    text: str
    language: str
    cues: List[Cue]
    metrics: TranscriptionMetrics = field(default_factory=TranscriptionMetrics)


ProgressCallback = Callable[[int, int], None]
StatusCallback = Callable[[int, int, int, float, float], None]


def _is_cjk(ch: str) -> bool:
    code = ord(ch)
    return (
        0x4E00 <= code <= 0x9FFF
        or 0x3400 <= code <= 0x4DBF
        or 0x3040 <= code <= 0x30FF
        or 0xAC00 <= code <= 0xD7AF
    )


def _append_token(text: str, token: str) -> str:
    token = token.strip()
    if not token:
        return text
    if not text:
        return token

    prev = text[-1]
    curr = token[0]
    needs_space = True

    if curr in NO_SPACE_BEFORE or prev in NO_SPACE_AFTER:
        needs_space = False
    if _is_cjk(prev) or _is_cjk(curr):
        needs_space = False

    return f"{text} {token}" if needs_space else f"{text}{token}"


def _tokens_to_text(tokens: Sequence[str]) -> str:
    out = ""
    for token in tokens:
        out = _append_token(out, token)
    return out.strip()


def _merge_text_parts(parts: Sequence[str]) -> str:
    out = ""
    for part in parts:
        clean = str(part or "").strip()
        if not clean:
            continue
        out = _append_token(out, clean)
    return out.strip()


def build_cues(
    items: Iterable[TokenSpan],
    max_chars: int,
    max_seconds: float,
    max_gap: float,
    min_chars_for_punct_split: int = 16,
) -> List[Cue]:
    cues: List[Cue] = []
    tokens: List[str] = []
    start: Optional[float] = None
    prev_end: Optional[float] = None

    for item in items:
        token = str(getattr(item, "text", "")).strip()
        if not token:
            continue

        item_start = float(getattr(item, "start_time"))
        item_end = float(getattr(item, "end_time"))
        if start is None:
            start = item_start

        gap = 0.0 if prev_end is None else max(0.0, item_start - prev_end)
        candidate_tokens = tokens + [token]
        candidate_text = _tokens_to_text(candidate_tokens)
        candidate_duration = item_end - start

        if tokens and (gap >= max_gap or len(candidate_text) > max_chars or candidate_duration > max_seconds):
            cue_text = _tokens_to_text(tokens)
            if cue_text:
                cues.append(Cue(start=start, end=max(prev_end or start, start + 0.05), text=cue_text))
            tokens = [token]
            start = item_start
        else:
            tokens = candidate_tokens

        prev_end = item_end
        current_text = _tokens_to_text(tokens)
        if tokens and token[-1] in SENTENCE_END and len(current_text) >= min_chars_for_punct_split:
            cues.append(Cue(start=start, end=item_end, text=current_text))
            tokens = []
            start = None

    if tokens and start is not None and prev_end is not None:
        cue_text = _tokens_to_text(tokens)
        if cue_text:
            cues.append(Cue(start=start, end=prev_end, text=cue_text))

    return cues


def format_srt_time(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000.0)))
    hours, rem = divmod(ms_total, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def write_srt(path: Path, cues: Sequence[Cue]) -> None:
    lines: List[str] = []
    for idx, cue in enumerate(cues, start=1):
        lines.append(str(idx))
        lines.append(f"{format_srt_time(cue.start)} --> {format_srt_time(cue.end)}")
        lines.append(cue.text.strip())
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def pick_device(force_cpu: bool) -> Tuple[str, str]:
    if force_cpu:
        return "cpu", "float32"
    system = platform.system().lower()
    if system == "darwin":
        return "mlx", "float16"

    try:
        import torch

        if torch.cuda.is_available():
            return "cuda", "float16"
    except Exception:
        pass
    return "cpu", "float32"


def _is_qwen3_asr_family(model_id: str) -> bool:
    return "qwen3-asr" in (model_id or "").strip().lower()


def _is_mlx_community_qwen3_asr(model_id: str) -> bool:
    cleaned = (model_id or "").strip().lower()
    return cleaned.startswith("mlx-community/qwen3-asr-")


def _is_coreml_variant(model_id: str) -> bool:
    return "coreml" in (model_id or "").strip().lower()


def _unsupported_stt_reason(model_id: str) -> Optional[str]:
    clean = (model_id or "").strip().lower()
    return UNSUPPORTED_STT_MODELS.get(clean)


def _normalize_language_hint(language: Optional[str]) -> Optional[str]:
    clean = (language or "").strip().lower()
    if not clean:
        return None
    if len(clean) == 2 and clean.isalpha():
        return clean
    return LANGUAGE_ALIASES.get(clean, clean)


def _pseudo_token_spans_from_text(text: str) -> List[TokenSpan]:
    clean = (text or "").strip()
    if not clean:
        return []

    tokens = [item for item in re.findall(r"\S+", clean) if item]
    if len(tokens) <= 1:
        tokens = [item for item in re.findall(r"\w+|[^\w\s]", clean, flags=re.UNICODE) if item.strip()]
    if not tokens:
        tokens = [clean]

    total_duration = max(1.0, min(7_200.0, len(clean) / 11.0))
    token_step = total_duration / max(1, len(tokens))
    cursor = 0.0
    out: List[TokenSpan] = []
    for token in tokens:
        end = cursor + token_step
        out.append(TokenSpan(text=token, start_time=cursor, end_time=end))
        cursor = end
    return out


class AsrService:
    def __init__(
        self,
        model_id: str = DEFAULT_MODEL,
        force_cpu: bool = False,
        chunk_seconds: float = 40.0,
        overlap_seconds: float = 8.0,
    ) -> None:
        self.model_id = model_id
        self.force_cpu = force_cpu
        self.chunk_seconds = float(chunk_seconds)
        self.overlap_seconds = float(overlap_seconds)
        self.device, self.dtype = pick_device(force_cpu)
        self._model = None
        self._backend = "auto"
        self._lock = threading.Lock()

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def ensure_loaded(self):
        if self._model is not None:
            return self._model

        with self._lock:
            if self._model is not None:
                return self._model

            if self.force_cpu:
                os.environ["MLX_USE_GPU"] = "0"

            unsupported_reason = _unsupported_stt_reason(self.model_id)
            if unsupported_reason:
                raise ValueError(unsupported_reason)

            model_id_lower = (self.model_id or "").strip().lower()

            if self.device != "mlx" and model_id_lower.startswith("mlx-community/"):
                raise ValueError(
                    "Model MLX nie jest obslugiwany na tym systemie. "
                    "Na Linux + NVIDIA wybierz model CUDA/faster-whisper "
                    "(np. `large-v3-turbo`, `large-v3`, `distil-large-v3`)."
                )

            if _is_qwen3_asr_family(self.model_id) and not _is_mlx_community_qwen3_asr(self.model_id):
                if _is_coreml_variant(self.model_id):
                    raise ValueError(
                        "Model CoreML nie jest obslugiwany przez ten backend STT. "
                        "Uzyj modelu MLX (np. mlx-community/Qwen3-ASR-1.7B-8bit) "
                        "albo modelu Qwen3-ASR w formacie transformers."
                    )
                from qwen_asr import Qwen3ASRModel

                self._model = Qwen3ASRModel.from_pretrained(
                    self.model_id,
                    trust_remote_code=True,
                )
                self._backend = "qwen_asr"
                return self._model

            if self.device == "mlx":
                from mlx_audio.stt import load as load_stt_model

                self._model = load_stt_model(self.model_id)
                self._backend = "mlx_audio"
                return self._model

            from faster_whisper import WhisperModel

            whisper_device = "cuda" if self.device == "cuda" else "cpu"
            compute_type = "float16" if whisper_device == "cuda" else "int8"
            self._model = WhisperModel(self.model_id, device=whisper_device, compute_type=compute_type)
            self._backend = "faster_whisper"
        return self._model

    def _result_to_tokens(self, result) -> List[TokenSpan]:
        out: List[TokenSpan] = []

        if hasattr(result, "sentences") and result.sentences:
            for sentence in result.sentences:
                for token in getattr(sentence, "tokens", []) or []:
                    start_time = float(getattr(token, "start", 0.0))
                    end_time = float(getattr(token, "end", start_time + float(getattr(token, "duration", 0.0))))
                    out.append(
                        TokenSpan(
                            text=str(getattr(token, "text", "")),
                            start_time=start_time,
                            end_time=end_time,
                        )
                    )
            return out

        if hasattr(result, "segments") and result.segments:
            for segment in result.segments:
                out.append(
                    TokenSpan(
                        text=str(segment.get("text", "")),
                        start_time=float(segment.get("start", 0.0)),
                        end_time=float(segment.get("end", 0.0)),
                    )
                )
        return out

    def _count_tokens(self, result, text: str) -> int:
        count = 0
        if hasattr(result, "sentences") and result.sentences:
            for sentence in result.sentences:
                count += len(getattr(sentence, "tokens", []) or [])
        if count > 0:
            return int(count)
        return max(1, len((text or "").split())) if text else 0

    def _count_result_tokens(self, result, text: str) -> int:
        generation_tokens = int(getattr(result, "generation_tokens", 0) or 0)
        if generation_tokens > 0:
            return generation_tokens

        total_tokens = int(getattr(result, "total_tokens", 0) or 0)
        prompt_tokens = int(getattr(result, "prompt_tokens", 0) or 0)
        if total_tokens > 0 and total_tokens > prompt_tokens:
            return total_tokens - prompt_tokens

        tokens_attr = getattr(result, "tokens", None)
        if isinstance(tokens_attr, list) and tokens_attr:
            return len(tokens_attr)

        return self._count_tokens(result, text)

    def _offset_tokens(self, tokens: Sequence[TokenSpan], offset_sec: float) -> List[TokenSpan]:
        if not tokens:
            return []
        offset = float(offset_sec)
        out: List[TokenSpan] = []
        for token in tokens:
            start_time = max(0.0, float(token.start_time) + offset)
            end_time = max(start_time, float(token.end_time) + offset)
            out.append(TokenSpan(text=token.text, start_time=start_time, end_time=end_time))
        return out

    def _scaled_pseudo_tokens(self, text: str, offset_sec: float, duration_sec: float) -> List[TokenSpan]:
        base = _pseudo_token_spans_from_text(text)
        if not base:
            return []
        base_end = max(1e-6, float(base[-1].end_time))
        target_duration = max(0.05, float(duration_sec))
        scale = target_duration / base_end
        out: List[TokenSpan] = []
        for token in base:
            start_time = float(offset_sec) + float(token.start_time) * scale
            end_time = float(offset_sec) + float(token.end_time) * scale
            out.append(TokenSpan(text=token.text, start_time=max(0.0, start_time), end_time=max(start_time, end_time)))
        return out

    def _count_text_tokens(self, text: str) -> int:
        clean = str(text or "")
        if not clean.strip():
            return 0
        items = [item for item in re.findall(r"\S+", clean) if item]
        return len(items) if items else 1

    def _extract_stream_text(self, stream_item: Any) -> str:
        if stream_item is None:
            return ""
        if isinstance(stream_item, str):
            return stream_item
        value = getattr(stream_item, "text", "")
        return str(value or "")

    def _extract_stream_progress(self, stream_item: Any, chunk_duration_sec: float) -> Optional[float]:
        if stream_item is None:
            return None

        raw_progress = getattr(stream_item, "progress", None)
        if raw_progress is not None:
            try:
                return max(0.0, min(1.0, float(raw_progress)))
            except Exception:
                pass

        raw_end = getattr(stream_item, "end_time", None)
        if raw_end is not None:
            try:
                duration = max(1e-6, float(chunk_duration_sec))
                return max(0.0, min(1.0, float(raw_end) / duration))
            except Exception:
                pass
        return None

    def _call_mlx_stream_chunk(
        self,
        model: Any,
        chunk_audio: Any,
        language: Optional[str],
        chunk_duration_sec: float,
    ) -> Optional[Iterable[Any]]:
        stream_fn = getattr(model, "stream_transcribe", None)
        if not callable(stream_fn):
            return None

        kwargs: dict = {}
        try:
            params = inspect.signature(stream_fn).parameters
        except Exception:
            params = {}

        if "verbose" in params:
            kwargs["verbose"] = False

        clean_language = (language or "").strip()
        if clean_language and "language" in params:
            kwargs["language"] = clean_language

        if "context" in params:
            kwargs["context"] = ""

        if "chunk_duration" in params:
            kwargs["chunk_duration"] = max(8.0, min(30.0, float(chunk_duration_sec)))

        if "min_chunk_duration" in params:
            kwargs["min_chunk_duration"] = 1.0

        return stream_fn(chunk_audio, **kwargs)

    def _emit_decode_status(
        self,
        progress_callback: Optional[ProgressCallback],
        status_callback: Optional[StatusCallback],
        done: int,
        total: int,
        token_count: int,
        started_at: float,
    ) -> None:
        safe_total = max(1, int(total))
        safe_done = max(0, min(int(done), safe_total))
        if progress_callback:
            progress_callback(safe_done, safe_total)
        if status_callback:
            elapsed_sec = max(1e-9, time.perf_counter() - started_at)
            safe_tokens = max(0, int(token_count))
            tps = (safe_tokens / elapsed_sec) if safe_tokens > 0 else 0.0
            status_callback(safe_done, safe_total, safe_tokens, elapsed_sec, tps)

    def _mlx_model_sample_rate(self, model: Any) -> int:
        preprocessor = getattr(model, "preprocessor_config", None)
        sample_rate = getattr(preprocessor, "sample_rate", None)
        if sample_rate is not None:
            return int(sample_rate)
        sample_rate = getattr(model, "sample_rate", None)
        if sample_rate is not None:
            return int(sample_rate)
        if "vibevoice" in self.model_id.lower():
            return 24_000
        return 16_000

    def _call_mlx_generate_chunk(self, model: Any, chunk_audio: Any, language: Optional[str]) -> Any:
        kwargs: dict = {}
        try:
            params = inspect.signature(model.generate).parameters
        except Exception:
            params = {}

        if "verbose" in params:
            kwargs["verbose"] = False

        clean_language = (language or "").strip()
        if clean_language and "language" in params:
            kwargs["language"] = clean_language

        if "context" in params:
            kwargs["context"] = ""

        return model.generate(chunk_audio, **kwargs)

    def _build_output(
        self,
        *,
        transcript: str,
        language_name: str,
        token_spans: List[TokenSpan],
        token_count: int,
        started_at: float,
        want_srt: bool,
        max_chars: int,
        max_seconds: float,
        max_gap: float,
    ) -> TranscriptionOutput:
        elapsed_sec = max(1e-9, time.perf_counter() - started_at)
        safe_token_count = max(0, int(token_count))
        if safe_token_count == 0 and transcript:
            safe_token_count = len([item for item in re.findall(r"\S+", transcript) if item])
        metrics = TranscriptionMetrics(
            token_count=safe_token_count,
            elapsed_sec=elapsed_sec,
            tokens_per_sec=(safe_token_count / elapsed_sec) if safe_token_count > 0 else 0.0,
        )

        cues: List[Cue] = []
        if want_srt:
            if token_spans:
                cues = build_cues(
                    items=token_spans,
                    max_chars=max(8, max_chars),
                    max_seconds=max(1.0, max_seconds),
                    max_gap=max(0.1, max_gap),
                )
            if not cues and transcript:
                cues = [Cue(start=0.0, end=max(1.0, min(12.0, len(transcript) / 12.0)), text=transcript)]

        return TranscriptionOutput(
            text=transcript.strip(),
            language=(language_name or "en").strip() or "en",
            cues=cues,
            metrics=metrics,
        )

    def transcribe_file(
        self,
        audio_path: Path,
        language: Optional[str] = None,
        want_srt: bool = True,
        max_chars: int = 42,
        max_seconds: float = 4.0,
        max_gap: float = 0.9,
        chunk_seconds: Optional[float] = None,
        progress_callback: Optional[ProgressCallback] = None,
        status_callback: Optional[StatusCallback] = None,
    ) -> TranscriptionOutput:
        model = self.ensure_loaded()

        if self._backend == "qwen_asr":
            return self._transcribe_file_qwen(
                model=model,
                audio_path=audio_path,
                language=language,
                want_srt=want_srt,
                max_chars=max_chars,
                max_seconds=max_seconds,
                max_gap=max_gap,
                chunk_seconds=chunk_seconds,
                progress_callback=progress_callback,
                status_callback=status_callback,
            )

        if self._backend == "faster_whisper":
            return self._transcribe_file_faster_whisper(
                model=model,
                audio_path=audio_path,
                language=language,
                want_srt=want_srt,
                max_chars=max_chars,
                max_seconds=max_seconds,
                max_gap=max_gap,
                progress_callback=progress_callback,
                status_callback=status_callback,
            )

        return self._transcribe_file_mlx(
            model=model,
            audio_path=audio_path,
            language=language,
            want_srt=want_srt,
            max_chars=max_chars,
            max_seconds=max_seconds,
            max_gap=max_gap,
            chunk_seconds=chunk_seconds,
            progress_callback=progress_callback,
            status_callback=status_callback,
        )

    def _transcribe_file_mlx(
        self,
        *,
        model: Any,
        audio_path: Path,
        language: Optional[str],
        want_srt: bool,
        max_chars: int,
        max_seconds: float,
        max_gap: float,
        chunk_seconds: Optional[float],
        progress_callback: Optional[ProgressCallback],
        status_callback: Optional[StatusCallback],
    ) -> TranscriptionOutput:
        from mlx_audio.stt.utils import load_audio
        import mlx.core as mx

        started_at = time.perf_counter()
        self._emit_decode_status(progress_callback, status_callback, 0, 1000, 0, started_at)

        sample_rate = self._mlx_model_sample_rate(model)
        audio_data = load_audio(str(audio_path), sr=sample_rate)
        total_samples = int(len(audio_data))
        if total_samples <= 0:
            raise ValueError("Audio file is empty or unreadable.")

        effective_chunk = float(chunk_seconds if chunk_seconds is not None else self.chunk_seconds)
        effective_chunk = max(8.0, effective_chunk)
        model_name = self.model_id.lower()
        if "vibevoice" in model_name:
            effective_chunk = min(effective_chunk, 16.0)
        if _is_mlx_community_qwen3_asr(self.model_id):
            effective_chunk = min(effective_chunk, 22.0)
        chunk_samples = max(1, int(round(effective_chunk * sample_rate)))
        min_chunk_samples = max(320, int(round(sample_rate * 0.50)))

        text_parts: List[str] = []
        token_spans: List[TokenSpan] = []
        running_tokens = 0

        for start in range(0, total_samples, chunk_samples):
            end = min(start + chunk_samples, total_samples)
            chunk_audio = audio_data[start:end]
            if len(chunk_audio) < min_chunk_samples:
                pad = min_chunk_samples - len(chunk_audio)
                chunk_audio = mx.pad(chunk_audio, (0, pad))

            offset_sec = float(start) / float(sample_rate)
            chunk_duration_sec = max(0.05, float(end - start) / float(sample_rate))
            chunk_text = ""
            chunk_tokens: List[TokenSpan] = []
            stream_fragments: List[str] = []
            stream_generation_tokens = 0

            stream_iter = self._call_mlx_stream_chunk(model, chunk_audio, language, chunk_duration_sec)
            if stream_iter is not None:
                stream_started_at = time.perf_counter()
                stream_progress = 0.0
                stream_token_budget = max(8, int(round(chunk_duration_sec * 2.5)))
                try:
                    for stream_item in stream_iter:
                        piece = self._extract_stream_text(stream_item)
                        if piece:
                            stream_fragments.append(piece)
                            inc = max(1, self._count_text_tokens(piece))
                            stream_generation_tokens += inc
                            running_tokens += inc

                        rel_progress = self._extract_stream_progress(stream_item, chunk_duration_sec)
                        if rel_progress is None:
                            elapsed_in_chunk = max(0.0, time.perf_counter() - stream_started_at)
                            rel_time = min(0.95, elapsed_in_chunk / max(1.0, chunk_duration_sec))
                            rel_tokens = min(0.98, stream_generation_tokens / float(stream_token_budget))
                            rel_progress = max(rel_time, rel_tokens)

                        stream_progress = max(stream_progress, rel_progress)
                        done_now = start + int(float(end - start) * stream_progress)
                        self._emit_decode_status(
                            progress_callback=progress_callback,
                            status_callback=status_callback,
                            done=done_now,
                            total=total_samples,
                            token_count=running_tokens,
                            started_at=started_at,
                        )
                except Exception:
                    if not stream_fragments and stream_generation_tokens <= 0:
                        stream_iter = None
                    else:
                        raise

                chunk_text = "".join(stream_fragments).strip()
                if chunk_text and stream_generation_tokens <= 0:
                    backfill_tokens = self._count_text_tokens(chunk_text)
                    stream_generation_tokens += backfill_tokens
                    running_tokens += backfill_tokens

                if chunk_text:
                    text_parts.append(chunk_text)
                    token_spans.extend(self._scaled_pseudo_tokens(chunk_text, offset_sec, chunk_duration_sec))

            if stream_iter is None:
                chunk_result = self._call_mlx_generate_chunk(model, chunk_audio, language)
                chunk_text = str(getattr(chunk_result, "text", "") or "").strip()
                if chunk_text:
                    text_parts.append(chunk_text)

                chunk_tokens = self._result_to_tokens(chunk_result)
                if chunk_tokens:
                    token_spans.extend(self._offset_tokens(chunk_tokens, offset_sec))
                elif chunk_text:
                    token_spans.extend(self._scaled_pseudo_tokens(chunk_text, offset_sec, chunk_duration_sec))

                running_tokens += self._count_result_tokens(chunk_result, chunk_text)

            self._emit_decode_status(
                progress_callback=progress_callback,
                status_callback=status_callback,
                done=end,
                total=total_samples,
                token_count=running_tokens,
                started_at=started_at,
            )
            mx.clear_cache()

        transcript = _merge_text_parts(text_parts)
        self._emit_decode_status(
            progress_callback=progress_callback,
            status_callback=status_callback,
            done=total_samples,
            total=total_samples,
            token_count=running_tokens,
            started_at=started_at,
        )

        return self._build_output(
            transcript=transcript,
            language_name=(language or "").strip() or "en",
            token_spans=token_spans,
            token_count=running_tokens,
            started_at=started_at,
            want_srt=want_srt,
            max_chars=max_chars,
            max_seconds=max_seconds,
            max_gap=max_gap,
        )

    def _transcribe_file_faster_whisper(
        self,
        *,
        model: Any,
        audio_path: Path,
        language: Optional[str],
        want_srt: bool,
        max_chars: int,
        max_seconds: float,
        max_gap: float,
        progress_callback: Optional[ProgressCallback],
        status_callback: Optional[StatusCallback],
    ) -> TranscriptionOutput:
        started_at = time.perf_counter()
        self._emit_decode_status(progress_callback, status_callback, 0, 1000, 0, started_at)

        language_hint = _normalize_language_hint(language)
        segments_iter, info = model.transcribe(
            str(audio_path),
            language=language_hint,
            task="transcribe",
            beam_size=1,
            best_of=1,
            condition_on_previous_text=False,
            word_timestamps=True,
            vad_filter=True,
        )

        total_seconds = float(getattr(info, "duration", 0.0) or 0.0)
        total_ms = max(1, int(round(total_seconds * 1000.0)))

        text_parts: List[str] = []
        token_spans: List[TokenSpan] = []
        running_tokens = 0
        last_end_sec = 0.0

        for segment in segments_iter:
            seg_text = str(getattr(segment, "text", "") or "").strip()
            seg_start = max(0.0, float(getattr(segment, "start", 0.0) or 0.0))
            seg_end = max(seg_start, float(getattr(segment, "end", seg_start) or seg_start))
            last_end_sec = max(last_end_sec, seg_end)

            if seg_text:
                text_parts.append(seg_text)

            seg_words = list(getattr(segment, "words", None) or [])
            if seg_words:
                for word in seg_words:
                    word_text = str(getattr(word, "word", "") or "").strip()
                    if not word_text:
                        continue
                    word_start = max(seg_start, float(getattr(word, "start", seg_start) or seg_start))
                    word_end = max(word_start, float(getattr(word, "end", word_start) or word_start))
                    token_spans.append(TokenSpan(text=word_text, start_time=word_start, end_time=word_end))
                running_tokens += len([w for w in seg_words if str(getattr(w, "word", "") or "").strip()])
            elif seg_text:
                token_spans.extend(self._scaled_pseudo_tokens(seg_text, seg_start, max(0.05, seg_end - seg_start)))
                running_tokens += self._count_text_tokens(seg_text)

            done_ms = int(round(seg_end * 1000.0))
            self._emit_decode_status(
                progress_callback=progress_callback,
                status_callback=status_callback,
                done=max(0, done_ms),
                total=total_ms,
                token_count=running_tokens,
                started_at=started_at,
            )

        transcript = _merge_text_parts(text_parts)
        if running_tokens <= 0 and transcript:
            running_tokens = self._count_text_tokens(transcript)

        final_total_ms = max(total_ms, int(round(last_end_sec * 1000.0)))
        self._emit_decode_status(
            progress_callback=progress_callback,
            status_callback=status_callback,
            done=final_total_ms,
            total=final_total_ms,
            token_count=running_tokens,
            started_at=started_at,
        )

        detected_language = str(getattr(info, "language", "") or "").strip()
        language_name = detected_language or language_hint or "en"
        return self._build_output(
            transcript=transcript,
            language_name=language_name,
            token_spans=token_spans,
            token_count=running_tokens,
            started_at=started_at,
            want_srt=want_srt,
            max_chars=max_chars,
            max_seconds=max_seconds,
            max_gap=max_gap,
        )

    def _transcribe_file_qwen(
        self,
        model,
        audio_path: Path,
        language: Optional[str],
        want_srt: bool,
        max_chars: int,
        max_seconds: float,
        max_gap: float,
        chunk_seconds: Optional[float],
        progress_callback: Optional[ProgressCallback],
        status_callback: Optional[StatusCallback],
    ) -> TranscriptionOutput:
        from qwen_asr.inference.utils import SAMPLE_RATE, normalize_audio_input, split_audio_into_chunks

        started_at = time.perf_counter()
        self._emit_decode_status(progress_callback, status_callback, 0, 1000, 0, started_at)

        wav = normalize_audio_input(str(audio_path))
        effective_chunk = float(chunk_seconds if chunk_seconds is not None else self.chunk_seconds)
        effective_chunk = max(10.0, effective_chunk)
        chunks = split_audio_into_chunks(wav=wav, sr=SAMPLE_RATE, max_chunk_sec=effective_chunk)
        total_chunks = max(1, len(chunks))

        requested_language = (language or "").strip() or None
        current_language = requested_language
        detected_language = None
        running_tokens = 0
        text_parts: List[str] = []
        token_spans: List[TokenSpan] = []

        for idx, (chunk_wav, offset_sec) in enumerate(chunks, start=1):
            try:
                outputs = model.transcribe(
                    audio=(chunk_wav, SAMPLE_RATE),
                    context="",
                    language=current_language,
                    return_time_stamps=False,
                )
            except Exception:
                if not current_language:
                    raise
                current_language = None
                outputs = model.transcribe(
                    audio=(chunk_wav, SAMPLE_RATE),
                    context="",
                    language=None,
                    return_time_stamps=False,
                )

            first = outputs[0] if outputs else None
            chunk_text = str(getattr(first, "text", "") or "").strip()
            if chunk_text:
                text_parts.append(chunk_text)

            if not detected_language:
                detected_language = str(getattr(first, "language", "") or "").strip() or None

            chunk_duration_sec = max(0.05, float(len(chunk_wav)) / float(SAMPLE_RATE))
            if chunk_text:
                token_spans.extend(self._scaled_pseudo_tokens(chunk_text, float(offset_sec), chunk_duration_sec))

            running_tokens += len([token for token in re.findall(r"\S+", chunk_text) if token])
            self._emit_decode_status(
                progress_callback=progress_callback,
                status_callback=status_callback,
                done=idx,
                total=total_chunks,
                token_count=running_tokens,
                started_at=started_at,
            )

        transcript = _merge_text_parts(text_parts)
        self._emit_decode_status(
            progress_callback=progress_callback,
            status_callback=status_callback,
            done=total_chunks,
            total=total_chunks,
            token_count=running_tokens,
            started_at=started_at,
        )

        language_name = detected_language or requested_language or "en"
        return self._build_output(
            transcript=transcript,
            language_name=language_name,
            token_spans=token_spans,
            token_count=running_tokens,
            started_at=started_at,
            want_srt=want_srt,
            max_chars=max_chars,
            max_seconds=max_seconds,
            max_gap=max_gap,
        )
