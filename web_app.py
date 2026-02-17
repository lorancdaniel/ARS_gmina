#!/usr/bin/env python3
from __future__ import annotations

import argparse
import platform
import queue
import re
import threading
import time
import uuid
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional
from xml.sax.saxutils import escape as xml_escape

from flask import Flask, Response, jsonify, render_template_string, request, send_from_directory
from werkzeug.utils import secure_filename

from asr_core import AsrService, DEFAULT_MODEL, write_srt

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "web_data"
UPLOAD_ROOT = DATA_DIR / "uploads"
OUTPUT_ROOT = DATA_DIR / "outputs"
for root in (UPLOAD_ROOT, OUTPUT_ROOT):
    root.mkdir(parents=True, exist_ok=True)


@dataclass
class FileTask:
    id: str
    original_name: str
    stored_name: str
    stored_path: str
    status: str = "queued"
    progress: int = 0
    message: str = "W kolejce"
    output_txt: Optional[str] = None
    output_srt: Optional[str] = None
    output_docx: Optional[str] = None
    output_rtf: Optional[str] = None
    error: Optional[str] = None
    token_count: Optional[int] = None
    elapsed_sec: Optional[float] = None
    tokens_per_sec: Optional[float] = None


@dataclass
class BatchTask:
    id: str
    created_at: str
    language: Optional[str]
    model_id: str
    status: str = "queued"
    progress: int = 0
    message: str = "W kolejce"
    files: List[FileTask] = field(default_factory=list)
    completed: int = 0
    failed: int = 0
    canceled: int = 0
    cancel_requested: bool = False
    cancel_requested_at: Optional[str] = None


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024 * 1024  # 2 GB
DEFAULT_CHUNK_SECONDS = 40.0
DEFAULT_WEB_MODEL = DEFAULT_MODEL
FORCE_CPU_MODE = False
IS_DARWIN = platform.system().lower() == "darwin"
LEGACY_VIBEVOICE_MODEL = "mlx-community/VibeVoice-ASR-5bit"
REALTIME_VIBEVOICE_MODEL = "mlx-community/VibeVoice-Realtime-0.5B-4bit"
if IS_DARWIN:
    KNOWN_MODELS = [
        DEFAULT_MODEL,
        LEGACY_VIBEVOICE_MODEL,
        REALTIME_VIBEVOICE_MODEL,
        "FluidInference/qwen3-asr-0.6b-coreml",
        "AleksanderObuchowski/Qwen3-ASR-0.6B-med-pl-lora-decoder-only",
        "mlx-community/Qwen3-ASR-1.7B-8bit",
    ]
else:
    KNOWN_MODELS = [
        DEFAULT_MODEL,
        "large-v3",
        "distil-large-v3",
        "medium",
        "small",
    ]

MAX_LOG_LINES = 1000
CONSOLE_STATUS_INTERVAL_BUSY_SEC = 2.0
CONSOLE_STATUS_INTERVAL_IDLE_SEC = 15.0
jobs: Dict[str, BatchTask] = {}
queued_order: List[str] = []
running_job_id: Optional[str] = None
worker_busy: bool = False
worker_current_job: Optional[str] = None
worker_current_file: Optional[str] = None
worker_stage: str = "idle"
worker_current_model: Optional[str] = None
worker_last_tps: float = 0.0
worker_last_tokens: int = 0
worker_last_elapsed_sec: float = 0.0
server_logs: List[dict] = []
log_counter: int = 0
state_lock = threading.RLock()
job_queue: "queue.Queue[str]" = queue.Queue()
asr_services: Dict[str, AsrService] = {}
asr_services_lock = threading.Lock()


def _refresh_counts(job: BatchTask) -> None:
    job.completed = sum(1 for f in job.files if f.status == "done")
    job.failed = sum(1 for f in job.files if f.status == "error")
    job.canceled = sum(1 for f in job.files if f.status == "canceled")


def _refresh_progress(job: BatchTask) -> None:
    total = max(1, len(job.files))
    done_or_failed = sum(1 for f in job.files if f.status in {"done", "error", "canceled"})
    running_fraction = 0.0
    for item in job.files:
        if item.status == "running":
            running_fraction = max(0.0, min(1.0, item.progress / 100.0))
            break
    value = int(((done_or_failed + running_fraction) / total) * 100)
    job.progress = max(0, min(100, value))


def _normalize_model_id(raw: Optional[str]) -> str:
    cleaned = (raw or "").strip()
    return cleaned or DEFAULT_WEB_MODEL


def _stt_model_compat_error(model_id: str) -> Optional[str]:
    clean = _normalize_model_id(model_id).lower()
    if not IS_DARWIN and clean.startswith("mlx-community/"):
        return (
            "Model MLX nie jest obslugiwany na Linux + NVIDIA. "
            "Wybierz model CUDA/faster-whisper (np. `large-v3-turbo`, `large-v3`, `distil-large-v3`)."
        )
    if clean == REALTIME_VIBEVOICE_MODEL.lower():
        return (
            "Model `mlx-community/VibeVoice-Realtime-0.5B-4bit` nie jest modelem STT "
            "(to wariant `vibevoice_streaming` do generacji mowy), dlatego nie zadziala "
            "w tej aplikacji transkrypcji. Uzyj `mlx-community/VibeVoice-ASR-5bit` "
            "albo `mlx-community/parakeet-tdt-0.6b-v3`."
        )
    return None


def _resolve_stt_model(model_id: str) -> tuple[str, Optional[str]]:
    clean = _normalize_model_id(model_id)
    if not IS_DARWIN and clean.lower().startswith("mlx-community/"):
        return (
            DEFAULT_WEB_MODEL,
            (
                f"Wybrany model `{clean}` jest modelem MLX (macOS). "
                f"Na Linux automatycznie przelaczono na `{DEFAULT_WEB_MODEL}`."
            ),
        )
    if clean.lower() == REALTIME_VIBEVOICE_MODEL.lower():
        fallback_model = LEGACY_VIBEVOICE_MODEL if IS_DARWIN else DEFAULT_WEB_MODEL
        return (
            fallback_model,
            (
                "Wybrany model `mlx-community/VibeVoice-Realtime-0.5B-4bit` "
                "nie obsluguje STT w tej aplikacji, automatycznie przelaczono na "
                f"`{fallback_model}`."
            ),
        )
    return clean, None


def _available_models() -> List[str]:
    values: List[str] = []
    for item in [DEFAULT_WEB_MODEL, *KNOWN_MODELS]:
        model_id = _normalize_model_id(item)
        if model_id and model_id not in values:
            values.append(model_id)
    with asr_services_lock:
        for model_id in asr_services.keys():
            clean = _normalize_model_id(model_id)
            if clean and clean not in values:
                values.append(clean)
    return values


def _get_asr_service(model_id: str) -> AsrService:
    key = _normalize_model_id(model_id)
    with asr_services_lock:
        service = asr_services.get(key)
        if service is None:
            service = AsrService(
                model_id=key,
                force_cpu=FORCE_CPU_MODE,
                chunk_seconds=DEFAULT_CHUNK_SECONDS,
            )
            asr_services[key] = service
        return service


def _loaded_models() -> List[str]:
    with asr_services_lock:
        return sorted([mid for mid, service in asr_services.items() if service.loaded])


def _queue_position(job_id: str, status: str) -> Optional[int]:
    if status == "running" and running_job_id == job_id:
        return 0
    if status == "queued":
        try:
            return queued_order.index(job_id) + 1
        except ValueError:
            return None
    return None


def _file_to_dict(job_id: str, item: FileTask) -> dict:
    return {
        "id": item.id,
        "name": item.original_name,
        "status": item.status,
        "progress": item.progress,
        "message": item.message,
        "error": item.error,
        "token_count": item.token_count,
        "elapsed_sec": item.elapsed_sec,
        "tokens_per_sec": item.tokens_per_sec,
        "download_txt": f"/download/{job_id}/{item.output_txt}" if item.output_txt else None,
        "download_srt": f"/download/{job_id}/{item.output_srt}" if item.output_srt else None,
        "download_docx": f"/download/{job_id}/{item.output_docx}" if item.output_docx else None,
        "download_rtf": f"/download/{job_id}/{item.output_rtf}" if item.output_rtf else None,
    }


def _job_to_dict(job: BatchTask) -> dict:
    current_file = None
    for item in job.files:
        if item.status == "running":
            current_file = item.original_name
            break
    can_cancel = (job.status in {"queued", "running"}) and (not job.cancel_requested)
    return {
        "id": job.id,
        "created_at": job.created_at,
        "language": job.language,
        "model_id": job.model_id,
        "status": job.status,
        "progress": job.progress,
        "message": job.message,
        "completed": job.completed,
        "failed": job.failed,
        "canceled": job.canceled,
        "cancel_requested": job.cancel_requested,
        "cancel_requested_at": job.cancel_requested_at,
        "can_cancel": can_cancel,
        "total": len(job.files),
        "current_file": current_file,
        "queue_position": _queue_position(job.id, job.status),
        "files": [_file_to_dict(job.id, f) for f in job.files],
    }


def _allowed_filename(filename: str) -> bool:
    return bool(filename and filename.strip())


def _append_log(
    message: str,
    *,
    level: str = "INFO",
    job_id: Optional[str] = None,
    file_name: Optional[str] = None,
) -> None:
    global log_counter
    entry = None
    with state_lock:
        log_counter += 1
        entry = {
            "id": log_counter,
            "time": datetime.now(timezone.utc).isoformat(),
            "level": level,
            "job_id": job_id,
            "file_name": file_name,
            "message": message,
        }
        server_logs.append(entry)
        if len(server_logs) > MAX_LOG_LINES:
            del server_logs[0 : len(server_logs) - MAX_LOG_LINES]

    if entry:
        tags = []
        if job_id:
            tags.append(f"job={job_id}")
        if file_name:
            tags.append(f"file={file_name}")
        scope = f" {' '.join(tags)}" if tags else ""
        print(f"[{entry['time']}] {level}{scope} | {message}", flush=True)


def _logs_tail(limit: int = 250) -> List[dict]:
    max_items = max(10, min(1000, int(limit)))
    with state_lock:
        return list(server_logs[-max_items:])


def _set_worker_perf(*, tokens: int = 0, elapsed_sec: float = 0.0, tps: float = 0.0) -> None:
    global worker_last_tokens, worker_last_elapsed_sec, worker_last_tps
    worker_last_tokens = max(0, int(tokens))
    worker_last_elapsed_sec = max(0.0, float(elapsed_sec))
    worker_last_tps = max(0.0, float(tps))
    _print_console_status_once("perf")


def _set_worker_state(
    *,
    busy: bool,
    job_id: Optional[str],
    file_name: Optional[str],
    stage: str,
    model_id: Optional[str] = None,
) -> None:
    global worker_busy, worker_current_job, worker_current_file, worker_stage, worker_current_model
    worker_busy = busy
    worker_current_job = job_id
    worker_current_file = file_name
    worker_stage = stage
    worker_current_model = model_id
    _print_console_status_once("state")


def _worker_state_payload() -> dict:
    return {
        "busy": worker_busy,
        "free": not worker_busy,
        "current_job_id": worker_current_job,
        "current_file": worker_current_file,
        "current_model": worker_current_model,
        "stage": worker_stage,
        "queued_jobs": len(queued_order),
        "last_tps": worker_last_tps,
        "last_tokens": worker_last_tokens,
        "last_elapsed_sec": worker_last_elapsed_sec,
    }


def _print_console_status_once(reason: str) -> None:
    with state_lock:
        running_job = jobs.get(worker_current_job) if worker_current_job else None
        queue_len = len(queued_order)
        busy = bool(worker_busy)
        stage = worker_stage or "idle"
        job_id = worker_current_job or "-"
        file_name = worker_current_file or "-"
        model_id = worker_current_model or "-"
        progress = running_job.progress if running_job else 0
        message = (running_job.message if running_job else "idle").strip()
        tps = float(worker_last_tps)
        tokens = int(worker_last_tokens)
        elapsed = float(worker_last_elapsed_sec)

    tps_label = f"{tps:.2f}"
    print(
        (
            f"[{datetime.now(timezone.utc).isoformat()}] STATUS({reason}) "
            f"worker={'BUSY' if busy else 'IDLE'} stage={stage} "
            f"queue={queue_len} job={job_id} file={file_name} "
            f"model={model_id} progress={progress}% "
            f"tok/s={tps_label} tokens={tokens} elapsed={elapsed:.2f}s "
            f"msg={message}"
        ),
        flush=True,
    )


def _console_status_loop() -> None:
    while True:
        with state_lock:
            running_job = jobs.get(worker_current_job) if worker_current_job else None
            queue_len = len(queued_order)
            busy = bool(worker_busy)
            stage = worker_stage or "idle"
            job_id = worker_current_job or "-"
            file_name = worker_current_file or "-"
            model_id = worker_current_model or "-"
            progress = running_job.progress if running_job else 0
            message = (running_job.message if running_job else "idle").strip()
            tps = float(worker_last_tps)
            tokens = int(worker_last_tokens)
            elapsed = float(worker_last_elapsed_sec)

        tps_label = f"{tps:.2f}"
        print(
            (
                f"[{datetime.now(timezone.utc).isoformat()}] STATUS "
                f"worker={'BUSY' if busy else 'IDLE'} stage={stage} "
                f"queue={queue_len} job={job_id} file={file_name} "
                f"model={model_id} progress={progress}% "
                f"tok/s={tps_label} tokens={tokens} elapsed={elapsed:.2f}s "
                f"msg={message}"
            ),
            flush=True,
        )

        sleep_for = CONSOLE_STATUS_INTERVAL_BUSY_SEC if (busy or queue_len > 0) else CONSOLE_STATUS_INTERVAL_IDLE_SEC
        time.sleep(sleep_for)


class JobCanceled(Exception):
    pass


def _mark_file_canceled_locked(file_task: FileTask, *, message: str = "Anulowano") -> None:
    file_task.status = "canceled"
    file_task.progress = 100
    file_task.message = message
    file_task.error = None


def _mark_remaining_files_canceled_locked(job: BatchTask, *, include_running: bool, message: str) -> None:
    for item in job.files:
        if item.status == "queued":
            _mark_file_canceled_locked(item, message=message)
        elif include_running and item.status == "running":
            _mark_file_canceled_locked(item, message=message)


def _timestamp_label(seconds: float) -> str:
    total_cs = max(0, int(round(float(seconds) * 100.0)))
    hours, rem = divmod(total_cs, 360_000)
    minutes, rem = divmod(rem, 6_000)
    secs, cs = divmod(rem, 100)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{cs:02d}"


@dataclass
class TimestampSegment:
    start: float
    end: float
    text: str


def _normalize_whitespace(text: str) -> str:
    value = (text or "").replace("\r", "\n")
    value = re.sub(r"\s+", " ", value)
    value = re.sub(r"\s+([,.;:!?])", r"\1", value)
    value = re.sub(r"([(\[{])\s+", r"\1", value)
    value = re.sub(r"\s+([)\]}])", r"\1", value)
    return value.strip()


def _split_sentences(text: str) -> List[str]:
    clean = _normalize_whitespace(text)
    if not clean:
        return []
    parts = [s.strip() for s in re.split(r"(?<=[.!?])\s+", clean) if s.strip()]
    if not parts:
        return [clean]
    return parts


def _format_txt_output(text: str) -> str:
    sentences = _split_sentences(text)
    if not sentences:
        return ""
    return "\n".join(sentences).strip()


def _tighten_segment_gaps(segments: List[TimestampSegment], *, target_gap: float = 0.25) -> None:
    if not segments:
        return
    for idx in range(1, len(segments)):
        prev = segments[idx - 1]
        curr = segments[idx]
        gap = curr.start - prev.end
        if gap <= target_gap:
            continue
        shift = gap - target_gap
        new_start = max(prev.end + 0.05, curr.start - shift)
        if new_start < (curr.end - 0.08):
            curr.start = new_start


def _build_timestamp_segments(cues: list, transcript: str) -> List[TimestampSegment]:
    cue_items: List[tuple] = []
    for cue in cues or []:
        text = _normalize_whitespace(str(getattr(cue, "text", "") or ""))
        start = float(getattr(cue, "start", 0.0))
        end = float(getattr(cue, "end", start))
        if end < start:
            end = start
        cue_items.append((start, end, text))

    transcript_sentences = _split_sentences(transcript)
    if not cue_items:
        clean = " ".join(transcript_sentences).strip()
        if not clean:
            return []
        est_duration = max(2.0, min(30.0, len(clean.split()) * 0.42))
        return [TimestampSegment(start=0.0, end=est_duration, text=clean)]

    buckets: List[dict] = []
    curr_start, curr_end, curr_text = cue_items[0]
    curr_end = max(curr_end, curr_start + 0.05)
    curr_texts = [curr_text] if curr_text else []
    prev_end = curr_end

    for start, end, text in cue_items[1:]:
        end = max(end, start + 0.05)
        gap = max(0.0, start - prev_end)
        proposed_end = max(curr_end, end)
        duration = proposed_end - curr_start

        # Krótsze bloki czasowe dla czytelniejszego DOCX/RTF.
        should_split = gap > 0.85 or duration > 3.10 or (duration >= 2.10 and gap >= 0.20)
        if should_split:
            buckets.append(
                {
                    "start": curr_start,
                    "end": curr_end,
                    "text": _normalize_whitespace(" ".join(curr_texts)),
                }
            )
            curr_start, curr_end = start, end
            curr_texts = [text] if text else []
        else:
            curr_end = proposed_end
            if text:
                curr_texts.append(text)
        prev_end = end

    buckets.append(
        {
            "start": curr_start,
            "end": curr_end,
            "text": _normalize_whitespace(" ".join(curr_texts)),
        }
    )

    transcript_words = _normalize_whitespace(transcript).split()
    segments: List[TimestampSegment] = []

    if transcript_sentences:
        sentence_word_counts = [max(1, len(sentence.split())) for sentence in transcript_sentences]
        durations = [max(0.05, float(b["end"]) - float(b["start"])) for b in buckets]
        remaining_duration = max(1e-6, sum(durations))
        sentence_idx = 0
        used_words = 0

        for idx, bucket in enumerate(buckets):
            remaining_sentences = len(transcript_sentences) - sentence_idx
            if remaining_sentences <= 0:
                break

            if idx == len(buckets) - 1:
                take_sentences = remaining_sentences
            else:
                remaining_buckets = len(buckets) - idx
                remaining_words = max(1, sum(sentence_word_counts[sentence_idx:]) - used_words)
                fraction = durations[idx] / remaining_duration
                target_words = max(1, int(round(remaining_words * fraction)))

                leave_for_future = min(max(0, remaining_sentences - 1), max(0, remaining_buckets - 1))
                max_take = max(1, remaining_sentences - leave_for_future)

                words_acc = 0
                take_sentences = 0
                while take_sentences < max_take and words_acc < target_words:
                    words_acc += sentence_word_counts[sentence_idx + take_sentences]
                    take_sentences += 1
                if take_sentences <= 0:
                    take_sentences = 1

            sentence_slice = transcript_sentences[sentence_idx : sentence_idx + take_sentences]
            text = _normalize_whitespace(" ".join(sentence_slice))
            if text:
                segments.append(
                    TimestampSegment(
                        start=float(bucket["start"]),
                        end=float(bucket["end"]),
                        text=text,
                    )
                )
            sentence_idx += take_sentences
            used_words += sum(sentence_word_counts[sentence_idx - take_sentences : sentence_idx])
            remaining_duration = max(1e-6, remaining_duration - durations[idx])
    elif transcript_words:
        clean_text = _normalize_whitespace(" ".join(transcript_words))
        if buckets:
            segments.append(
                TimestampSegment(
                    start=float(buckets[0]["start"]),
                    end=float(buckets[-1]["end"]),
                    text=clean_text,
                )
            )
    else:
        for bucket in buckets:
            text = _normalize_whitespace(str(bucket["text"]))
            if not text:
                continue
            segments.append(
                TimestampSegment(
                    start=float(bucket["start"]),
                    end=float(bucket["end"]),
                    text=text,
                )
            )

    _tighten_segment_gaps(segments, target_gap=0.25)
    return segments


def _segments_to_timestamped_lines(segments: List[TimestampSegment]) -> List[str]:
    lines: List[str] = []
    for segment in segments:
        lines.append(f"[{_timestamp_label(segment.start)} - {_timestamp_label(segment.end)}] {segment.text}")
    return lines


def _timestamped_lines(cues: list, fallback_text: str) -> List[str]:
    segments = _build_timestamp_segments(cues, fallback_text)
    if segments:
        return _segments_to_timestamped_lines(segments)
    clean = _normalize_whitespace(fallback_text)
    return [clean] if clean else []


def _escape_rtf_text(value: str) -> str:
    out: List[str] = []
    for ch in value:
        if ch == "\\":
            out.append("\\\\")
        elif ch == "{":
            out.append("\\{")
        elif ch == "}":
            out.append("\\}")
        elif ch == "\n":
            out.append("\\line ")
        else:
            code = ord(ch)
            if code < 32 or code > 126:
                out.append(f"\\u{code}?")
            else:
                out.append(ch)
    return "".join(out)


def _write_rtf(path: Path, lines: List[str]) -> None:
    content: List[str] = [
        "{\\rtf1\\ansi\\deff0",
        "{\\fonttbl{\\f0 Arial;}}",
        "\\fs22",
    ]
    source_lines = lines if lines else [""]
    for line in source_lines:
        content.append(_escape_rtf_text(line) + "\\par")
    content.append("}")
    path.write_text("\n".join(content) + "\n", encoding="utf-8")


def _write_docx(path: Path, lines: List[str]) -> None:
    content_types_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/word/document.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        "</Types>"
    )
    rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
        'Target="word/document.xml"/>'
        "</Relationships>"
    )
    source_lines = lines if lines else [""]
    paragraphs = "".join(
        f'<w:p><w:r><w:t xml:space="preserve">{xml_escape(line)}</w:t></w:r></w:p>'
        for line in source_lines
    )
    document_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{paragraphs}"
        '<w:sectPr><w:pgSz w:w="11906" w:h="16838"/>'
        '<w:pgMar w:top="1440" w:right="1440" w:bottom="1440" w:left="1440" '
        'w:header="708" w:footer="708" w:gutter="0"/></w:sectPr>'
        "</w:body></w:document>"
    )
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", content_types_xml)
        archive.writestr("_rels/.rels", rels_xml)
        archive.writestr("word/document.xml", document_xml)


def _worker_loop() -> None:
    global running_job_id

    while True:
        job_id = job_queue.get()
        try:
            job_model = DEFAULT_WEB_MODEL
            with state_lock:
                if job_id in queued_order:
                    queued_order.remove(job_id)
                job = jobs.get(job_id)
                if job is None:
                    _append_log("Pomijam nieistniejace zadanie.", level="WARN", job_id=job_id)
                    continue
                if job.status in {"done", "error", "canceled"}:
                    _append_log(
                        f"Pomijam zadanie ze statusem={job.status}.",
                        level="WARN",
                        job_id=job_id,
                    )
                    continue
                if job.cancel_requested:
                    _mark_remaining_files_canceled_locked(job, include_running=True, message="Anulowano")
                    _refresh_counts(job)
                    _refresh_progress(job)
                    job.status = "canceled"
                    job.progress = 100
                    job.message = "Anulowano przed startem."
                    if not job.cancel_requested_at:
                        job.cancel_requested_at = datetime.now(timezone.utc).isoformat()
                    _append_log("Zadanie anulowane przed startem workera.", level="WARN", job_id=job_id)
                    continue
                running_job_id = job_id
                job_model = _normalize_model_id(job.model_id)
                resolved_model, fallback_notice = _resolve_stt_model(job_model)
                if fallback_notice:
                    job_model = resolved_model
                    job.model_id = resolved_model
                    _append_log(fallback_notice, level="WARN", job_id=job_id)
                job.status = "running"
                job.message = "Ladowanie modelu..."
                _refresh_progress(job)
                _set_worker_state(
                    busy=True,
                    job_id=job_id,
                    file_name=None,
                    stage="loading_model",
                    model_id=job_model,
                )
                _set_worker_perf(tokens=0, elapsed_sec=0.0, tps=0.0)
            _append_log(
                f"Start zadania: {len(job.files)} plik(ow), jezyk={job.language or 'auto'}, model={job_model}",
                job_id=job_id,
            )

            try:
                compat_error = _stt_model_compat_error(job_model)
                if compat_error:
                    raise ValueError(compat_error)
                service = _get_asr_service(job_model)
                service.ensure_loaded()
                _append_log("Model gotowy do inferencji.", job_id=job_id)
            except Exception as exc:
                with state_lock:
                    job.status = "error"
                    job.progress = 100
                    job.message = f"Blad ladowania modelu: {exc}"
                    _set_worker_state(
                        busy=True,
                        job_id=job_id,
                        file_name=None,
                        stage="error",
                        model_id=job_model,
                    )
                    for file_task in job.files:
                        if file_task.status == "queued":
                            file_task.status = "error"
                            file_task.progress = 100
                            file_task.error = str(exc)
                            file_task.message = "Blad ladowania modelu"
                    _refresh_counts(job)
                _append_log(f"Blad ladowania modelu: {exc}", level="ERROR", job_id=job_id)
                continue

            with state_lock:
                if job.cancel_requested:
                    _mark_remaining_files_canceled_locked(job, include_running=True, message="Anulowano")
                    _refresh_counts(job)
                    _refresh_progress(job)
                    job.status = "canceled"
                    job.progress = 100
                    job.message = "Anulowano po ladowaniu modelu."
                    _set_worker_state(
                        busy=True,
                        job_id=job_id,
                        file_name=None,
                        stage="canceling",
                        model_id=job_model,
                    )
                    _append_log("Anulowano zadanie po zaladowaniu modelu.", level="WARN", job_id=job_id)
                    continue

            total_files = len(job.files)
            out_dir = OUTPUT_ROOT / job.id
            out_dir.mkdir(parents=True, exist_ok=True)
            canceled_by_user = False

            for index, file_task in enumerate(job.files, start=1):
                with state_lock:
                    if job.cancel_requested:
                        canceled_by_user = True
                        break
                    if file_task.status in {"done", "error", "canceled"}:
                        continue
                    file_task.status = "running"
                    file_task.progress = 35
                    file_task.message = f"Transkrypcja ({index}/{total_files})"
                    job.message = f"Przetwarzanie {index}/{total_files}: {file_task.original_name}"
                    _refresh_progress(job)
                    _set_worker_state(
                        busy=True,
                        job_id=job_id,
                        file_name=file_task.original_name,
                        stage="transcribing",
                        model_id=job_model,
                    )
                _append_log(
                    f"Start pliku {index}/{total_files}: {file_task.original_name}",
                    job_id=job_id,
                    file_name=file_task.original_name,
                )

                try:
                    decode_started_at = time.monotonic()
                    last_progress_event = {"ts": decode_started_at}
                    progress_keepalive_stop = threading.Event()

                    def _apply_decode_update(
                        done_units: int,
                        total_units: int,
                        *,
                        tokens: Optional[int] = None,
                        elapsed_sec: Optional[float] = None,
                        tps: Optional[float] = None,
                    ) -> None:
                        safe_total = max(1, int(total_units))
                        safe_done = max(0, min(int(done_units), safe_total))
                        pct = int((safe_done / safe_total) * 100)
                        with state_lock:
                            if job.cancel_requested:
                                raise JobCanceled("Anulowano przez uzytkownika")
                            if file_task.status != "running":
                                return

                            frac = safe_done / safe_total
                            file_task.progress = min(85, max(file_task.progress, 35 + int(frac * 50)))

                            if tokens is not None:
                                file_task.token_count = max(file_task.token_count or 0, int(tokens))
                            if elapsed_sec is not None and elapsed_sec > 0:
                                file_task.elapsed_sec = round(float(elapsed_sec), 3)
                            if tps is not None:
                                file_task.tokens_per_sec = round(max(0.0, float(tps)), 3)

                            perf_tokens = int(file_task.token_count or 0)
                            perf_elapsed = float(file_task.elapsed_sec or 0.0)
                            perf_tps = float(file_task.tokens_per_sec or 0.0)
                            _set_worker_perf(tokens=perf_tokens, elapsed_sec=perf_elapsed, tps=perf_tps)

                            file_task.message = (
                                f"Transkrypcja ({index}/{total_files}) "
                                f"- dekoder {pct}% ({perf_tps:.2f} tok/s)"
                            )
                            _refresh_progress(job)

                    def _progress_keepalive() -> None:
                        while not progress_keepalive_stop.wait(6.0):
                            now = time.monotonic()
                            with state_lock:
                                if job.cancel_requested or file_task.status != "running":
                                    return
                                # Some models do not expose chunk callbacks; keep UI alive.
                                silent_for_sec = now - float(last_progress_event["ts"])
                                if silent_for_sec < 10.0:
                                    continue
                                elapsed_sec = max(0, int(now - decode_started_at))
                                pseudo = min(95, 35 + int(elapsed_sec / 15))
                                if pseudo <= file_task.progress:
                                    continue
                                file_task.progress = pseudo
                                perf_tps = float(file_task.tokens_per_sec or 0.0)
                                file_task.message = (
                                    f"Transkrypcja ({index}/{total_files}) "
                                    f"- dekoder pracuje ({elapsed_sec}s"
                                    f", {perf_tps:.2f} tok/s)"
                                )
                                _refresh_progress(job)

                    def _on_chunk_progress(done_chunks: int, total_chunks: int) -> None:
                        last_progress_event["ts"] = time.monotonic()
                        _apply_decode_update(done_chunks, total_chunks)

                    def _on_decode_status(
                        done_units: int,
                        total_units: int,
                        token_count: int,
                        elapsed_sec: float,
                        tps: float,
                    ) -> None:
                        last_progress_event["ts"] = time.monotonic()
                        _apply_decode_update(
                            done_units,
                            total_units,
                            tokens=token_count,
                            elapsed_sec=elapsed_sec,
                            tps=tps,
                        )

                    progress_keepalive_thread = threading.Thread(target=_progress_keepalive, daemon=True)
                    progress_keepalive_thread.start()
                    try:
                        result = service.transcribe_file(
                            audio_path=Path(file_task.stored_path),
                            language=job.language,
                            want_srt=True,
                            chunk_seconds=DEFAULT_CHUNK_SECONDS,
                            progress_callback=_on_chunk_progress,
                            status_callback=_on_decode_status,
                        )
                    finally:
                        progress_keepalive_stop.set()
                        progress_keepalive_thread.join(timeout=0.2)
                    metrics = result.metrics

                    with state_lock:
                        if job.cancel_requested:
                            raise JobCanceled("Anulowano przez uzytkownika")
                        file_task.token_count = int(metrics.token_count)
                        file_task.elapsed_sec = round(float(metrics.elapsed_sec), 3)
                        file_task.tokens_per_sec = round(float(metrics.tokens_per_sec), 3)
                        _set_worker_perf(
                            tokens=file_task.token_count,
                            elapsed_sec=file_task.elapsed_sec,
                            tps=file_task.tokens_per_sec,
                        )
                        file_task.progress = 88
                        file_task.message = f"Zapis wynikow... ({float(file_task.tokens_per_sec or 0.0):.2f} tok/s)"
                        _refresh_progress(job)
                        _set_worker_state(
                            busy=True,
                            job_id=job_id,
                            file_name=file_task.original_name,
                            stage="writing",
                            model_id=job_model,
                        )
                    _append_log(
                        f"Transkrypcja gotowa: {metrics.token_count} tok / {metrics.elapsed_sec:.2f}s ({metrics.tokens_per_sec:.2f} tok/s)",
                        job_id=job_id,
                        file_name=file_task.original_name,
                    )

                    stem = Path(file_task.stored_name).stem
                    txt_name = f"{stem}.txt"
                    srt_name = f"{stem}.srt"
                    docx_name = f"{stem}.docx"
                    rtf_name = f"{stem}.rtf"
                    txt_path = out_dir / txt_name
                    srt_path = out_dir / srt_name
                    docx_path = out_dir / docx_name
                    rtf_path = out_dir / rtf_name
                    with state_lock:
                        if job.cancel_requested:
                            raise JobCanceled("Anulowano przez uzytkownika")
                    formatted_txt = _format_txt_output(result.text)
                    txt_path.write_text(formatted_txt + ("\n" if formatted_txt else ""), encoding="utf-8")
                    write_srt(srt_path, result.cues)
                    timestamped_lines = _timestamped_lines(result.cues, formatted_txt or result.text)
                    _write_docx(docx_path, timestamped_lines)
                    _write_rtf(rtf_path, timestamped_lines)

                    with state_lock:
                        if job.cancel_requested:
                            raise JobCanceled("Anulowano przez uzytkownika")
                        file_task.output_txt = txt_name
                        file_task.output_srt = srt_name
                        file_task.output_docx = docx_name
                        file_task.output_rtf = rtf_name
                        file_task.status = "done"
                        file_task.progress = 100
                        file_task.message = "Gotowe"
                        _refresh_counts(job)
                        _refresh_progress(job)
                    _append_log(
                        f"Zapisano wyniki: {txt_name}, {srt_name}, {docx_name}, {rtf_name}",
                        job_id=job_id,
                        file_name=file_task.original_name,
                    )

                except JobCanceled:
                    canceled_by_user = True
                    with state_lock:
                        _mark_file_canceled_locked(file_task, message="Anulowano")
                        _refresh_counts(job)
                        _refresh_progress(job)
                        _set_worker_state(
                            busy=True,
                            job_id=job_id,
                            file_name=file_task.original_name,
                            stage="canceling",
                            model_id=job_model,
                        )
                    _append_log(
                        "Przerwano aktualny plik na zyczenie uzytkownika.",
                        level="WARN",
                        job_id=job_id,
                        file_name=file_task.original_name,
                    )
                    break
                except Exception as exc:
                    with state_lock:
                        if job.cancel_requested:
                            canceled_by_user = True
                            _mark_file_canceled_locked(file_task, message="Anulowano")
                            _refresh_counts(job)
                            _refresh_progress(job)
                            _set_worker_state(
                                busy=True,
                                job_id=job_id,
                                file_name=file_task.original_name,
                                stage="canceling",
                                model_id=job_model,
                            )
                        else:
                            file_task.status = "error"
                            file_task.progress = 100
                            file_task.message = "Blad"
                            file_task.error = f"{type(exc).__name__}: {exc}"
                            _refresh_counts(job)
                            _refresh_progress(job)
                    if canceled_by_user:
                        _append_log(
                            "Anulowanie wymusilo przerwanie aktualnego pliku.",
                            level="WARN",
                            job_id=job_id,
                            file_name=file_task.original_name,
                        )
                        break
                    _append_log(
                        f"Blad pliku: {type(exc).__name__}: {exc}",
                        level="ERROR",
                        job_id=job_id,
                        file_name=file_task.original_name,
                    )

            with state_lock:
                _refresh_counts(job)
                has_unfinished = any(item.status in {"queued", "running"} for item in job.files)
                should_mark_canceled = (job.cancel_requested or canceled_by_user) and (
                    has_unfinished or job.canceled > 0
                )
                if should_mark_canceled:
                    _mark_remaining_files_canceled_locked(job, include_running=True, message="Anulowano")
                    _refresh_counts(job)
                    _refresh_progress(job)
                    job.status = "canceled"
                    job.message = "Anulowano przez uzytkownika."
                    job.progress = 100
                    log_level = "WARN"
                elif job.failed == len(job.files):
                    job.status = "error"
                    job.message = "Wszystkie pliki zakonczone bledem."
                    log_level = "WARN"
                elif job.failed > 0:
                    job.status = "done"
                    job.message = f"Zakonczono z bledami ({job.failed}/{len(job.files)})."
                    log_level = "WARN"
                else:
                    job.status = "done"
                    job.message = "Zakonczono."
                    log_level = "INFO"
                job.progress = 100
            _append_log(job.message, level=log_level, job_id=job_id)

        finally:
            with state_lock:
                if running_job_id == job_id:
                    running_job_id = None
                _set_worker_state(
                    busy=False,
                    job_id=None,
                    file_name=None,
                    stage="idle",
                    model_id=None,
                )
            job_queue.task_done()


@app.get("/")
def index() -> str:
    return render_template_string(
        INDEX_HTML,
        default_model=DEFAULT_WEB_MODEL,
        available_models=_available_models(),
    )


@app.get("/api/health")
def health() -> Response:
    loaded_models = _loaded_models()
    return jsonify(
        {
            "status": "ok",
            "service_loaded": bool(loaded_models),
            "loaded_models": loaded_models,
            "default_model": DEFAULT_WEB_MODEL,
            "running_job_id": running_job_id,
            "worker": _worker_state_payload(),
        }
    )


@app.get("/api/models")
def api_models() -> Response:
    return jsonify(
        {
            "default_model": DEFAULT_WEB_MODEL,
            "models": _available_models(),
            "loaded_models": _loaded_models(),
        }
    )


@app.get("/api/jobs")
def api_jobs() -> Response:
    with state_lock:
        ordered = sorted(jobs.values(), key=lambda job: job.created_at, reverse=True)
        payload = [_job_to_dict(job) for job in ordered[:50]]
        return jsonify(
            {
                "jobs": payload,
                "running_job_id": running_job_id,
                "worker": _worker_state_payload(),
                "logs": _logs_tail(220),
            }
        )


@app.get("/api/logs")
def api_logs() -> Response:
    limit_raw = request.args.get("limit", "220")
    try:
        limit = int(limit_raw)
    except ValueError:
        limit = 220
    return jsonify({"logs": _logs_tail(limit)})


@app.get("/api/jobs/<job_id>")
def api_job(job_id: str) -> Response:
    with state_lock:
        job = jobs.get(job_id)
        if job is None:
            return jsonify({"error": "Job not found"}), 404
        return jsonify(_job_to_dict(job))


@app.post("/api/jobs/<job_id>/cancel")
def api_cancel_job(job_id: str) -> Response:
    with state_lock:
        job = jobs.get(job_id)
        if job is None:
            return jsonify({"error": "Job not found"}), 404

        if job.status in {"done", "error", "canceled"}:
            return jsonify(_job_to_dict(job)), 200

        if job.cancel_requested:
            return jsonify(_job_to_dict(job)), 202

        job.cancel_requested = True
        job.cancel_requested_at = datetime.now(timezone.utc).isoformat()

        if job.status == "queued":
            if job_id in queued_order:
                queued_order.remove(job_id)
            _mark_remaining_files_canceled_locked(job, include_running=True, message="Anulowano")
            _refresh_counts(job)
            _refresh_progress(job)
            job.status = "canceled"
            job.message = "Anulowano przed uruchomieniem."
            job.progress = 100
            _append_log("Anulowano zadanie w kolejce.", level="WARN", job_id=job_id)
            return jsonify(_job_to_dict(job)), 200

        # Running job: worker przerwie aktywny plik przy kolejnym callbacku.
        for item in job.files:
            if item.status == "queued":
                _mark_file_canceled_locked(item, message="Anulowano")
            elif item.status == "running":
                item.message = "Anulowanie..."
        _refresh_counts(job)
        _refresh_progress(job)
        job.message = "Anulowanie w toku..."
        if running_job_id == job_id:
            _set_worker_state(
                busy=True,
                job_id=job_id,
                file_name=worker_current_file,
                stage="canceling",
                model_id=job.model_id,
            )
        _append_log("Przyjeto zlecenie anulowania dzialajacego zadania.", level="WARN", job_id=job_id)
        return jsonify(_job_to_dict(job)), 202


@app.post("/api/jobs")
def api_submit_job() -> Response:
    uploads = [f for f in request.files.getlist("files") if f and _allowed_filename(f.filename)]
    if not uploads:
        return jsonify({"error": "No files uploaded. Use form field `files`. "}), 400

    language = (request.form.get("language") or "").strip() or None
    model_id = _normalize_model_id(request.form.get("model"))
    available_models = _available_models()
    if model_id not in available_models:
        return (
            jsonify(
                {
                    "error": f"Model `{model_id}` nie jest na liscie dostepnych modeli.",
                    "available_models": available_models,
                }
            ),
            400,
        )
    resolved_model_id, fallback_notice = _resolve_stt_model(model_id)
    compat_error = _stt_model_compat_error(resolved_model_id)
    if compat_error:
        return jsonify({"error": compat_error}), 400
    job_id = uuid.uuid4().hex[:12]
    upload_dir = UPLOAD_ROOT / job_id
    output_dir = OUTPUT_ROOT / job_id
    upload_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    file_tasks: List[FileTask] = []
    for index, file_storage in enumerate(uploads, start=1):
        original_name = Path(file_storage.filename).name
        safe = secure_filename(original_name)
        if not safe:
            safe = f"audio_{index}"
        ext = Path(safe).suffix
        stem = Path(safe).stem or f"audio_{index}"
        stored_name = f"{index:03d}_{stem}{ext}"
        stored_path = upload_dir / stored_name
        file_storage.save(stored_path)
        file_tasks.append(
            FileTask(
                id=uuid.uuid4().hex[:8],
                original_name=original_name,
                stored_name=stored_name,
                stored_path=str(stored_path),
            )
        )

    job = BatchTask(
        id=job_id,
        created_at=datetime.now(timezone.utc).isoformat(),
        language=language,
        model_id=resolved_model_id,
        files=file_tasks,
    )
    _refresh_counts(job)
    _refresh_progress(job)

    with state_lock:
        jobs[job_id] = job
        queued_order.append(job_id)
    job_queue.put(job_id)
    _append_log(
        (
            f"Dodano zadanie do kolejki: {len(file_tasks)} plik(ow), "
            f"jezyk={language or 'auto'}, model={resolved_model_id}"
            f"{f' (fallback z {model_id})' if fallback_notice else ''}"
        ),
        job_id=job_id,
    )
    if fallback_notice:
        _append_log(fallback_notice, level="WARN", job_id=job_id)

    with state_lock:
        return jsonify(_job_to_dict(job)), 201


@app.get("/download/<job_id>/<path:filename>")
def download_output(job_id: str, filename: str) -> Response:
    output_dir = OUTPUT_ROOT / job_id
    if not output_dir.exists():
        return jsonify({"error": "Job output not found"}), 404
    return send_from_directory(output_dir, filename, as_attachment=True)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Local STT web UI (queue + progress)")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8787, help="Bind port (default: 8787)")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"ASR model id/path (default: {DEFAULT_MODEL})")
    parser.add_argument(
        "--chunk-seconds",
        type=float,
        default=DEFAULT_CHUNK_SECONDS,
        help=f"Chunk duration in seconds for decoding (default: {DEFAULT_CHUNK_SECONDS})",
    )
    parser.add_argument("--force-cpu", action="store_true", help="Force CPU mode")
    return parser.parse_args()


def main() -> int:
    global DEFAULT_CHUNK_SECONDS, DEFAULT_WEB_MODEL, FORCE_CPU_MODE
    args = _parse_args()
    DEFAULT_CHUNK_SECONDS = max(10.0, float(args.chunk_seconds))
    DEFAULT_WEB_MODEL = _normalize_model_id(args.model)
    FORCE_CPU_MODE = bool(args.force_cpu)
    default_service = _get_asr_service(DEFAULT_WEB_MODEL)

    worker = threading.Thread(target=_worker_loop, name="asr-worker", daemon=True)
    worker.start()
    status_reporter = threading.Thread(target=_console_status_loop, name="console-status", daemon=True)
    status_reporter.start()
    _append_log(
        (
            f"Serwer uruchomiony. Host={args.host}:{args.port}, "
            f"default_model={DEFAULT_WEB_MODEL}, device={default_service.device}, dtype={default_service.dtype}"
        ),
        level="INFO",
    )

    print(f"Web UI: http://{args.host}:{args.port}")
    print(
        f"ASR default model: {DEFAULT_WEB_MODEL} "
        f"({default_service.device}, {default_service.dtype})"
    )
    app.run(host=args.host, port=args.port, debug=False, use_reloader=False, threaded=True)
    return 0


INDEX_HTML = r"""
<!doctype html>
<html lang="pl">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Audio -> Napisy (Local STT)</title>
  <style>
    :root {
      --bg-a: #0e1f26;
      --bg-b: #0d2e3d;
      --panel: rgba(248, 252, 255, 0.9);
      --ink: #112432;
      --muted: #4b6270;
      --line: #d8e5ec;
      --ok: #0d9f6e;
      --err: #c43b3b;
      --run: #ff9f1a;
      --queued: #2c76be;
      --shadow: 0 20px 60px rgba(3, 21, 31, 0.25);
    }

    * { box-sizing: border-box; }
    body {
      margin: 0;
      min-height: 100vh;
      font-family: "Avenir Next", "Segoe UI", sans-serif;
      color: var(--ink);
      background:
        radial-gradient(1200px 700px at 12% -5%, #2f90b9 0%, rgba(47, 144, 185, 0) 60%),
        radial-gradient(1000px 600px at 95% 0%, #4a7c59 0%, rgba(74, 124, 89, 0) 55%),
        linear-gradient(135deg, var(--bg-a), var(--bg-b));
      padding: 32px 20px;
    }

    .shell {
      max-width: 1080px;
      margin: 0 auto;
      display: grid;
      gap: 18px;
    }

    .card {
      background: var(--panel);
      border: 1px solid rgba(255, 255, 255, 0.5);
      border-radius: 18px;
      box-shadow: var(--shadow);
      overflow: hidden;
      animation: rise 0.35s ease-out;
    }

    @keyframes rise {
      from { transform: translateY(10px); opacity: 0; }
      to { transform: translateY(0); opacity: 1; }
    }

    .head {
      padding: 22px 22px 14px 22px;
      border-bottom: 1px solid var(--line);
      display: grid;
      gap: 6px;
    }

    h1 {
      margin: 0;
      font-size: clamp(24px, 3vw, 32px);
      letter-spacing: 0.2px;
    }

    .muted {
      color: var(--muted);
      margin: 0;
    }

    form {
      padding: 18px 22px 22px 22px;
      display: grid;
      gap: 14px;
    }

    .row {
      display: grid;
      gap: 12px;
      grid-template-columns: 1fr;
    }

    @media (min-width: 860px) {
      .row {
        grid-template-columns: 1.3fr 1fr 1.3fr auto;
        align-items: end;
      }
    }

    label {
      font-size: 13px;
      font-weight: 650;
      color: #244255;
      display: grid;
      gap: 8px;
    }

    input[type="text"],
    select,
    input[type="file"] {
      width: 100%;
      border: 1px solid #bfd5e0;
      border-radius: 12px;
      padding: 11px 12px;
      font-size: 14px;
      background: #ffffff;
    }

    button {
      border: 0;
      border-radius: 12px;
      padding: 12px 18px;
      font-size: 14px;
      font-weight: 700;
      color: #fff;
      background: linear-gradient(110deg, #0f7692, #0b9472);
      cursor: pointer;
      transition: transform .12s ease, filter .2s ease;
    }

    button:hover { filter: brightness(1.06); transform: translateY(-1px); }
    button:disabled { opacity: 0.5; cursor: not-allowed; transform: none; }

    #submitStatus {
      min-height: 20px;
      margin: 0;
      font-size: 13px;
      color: #315265;
    }

    .worker {
      margin-top: 4px;
      border: 1px dashed #b7d5e6;
      border-radius: 12px;
      padding: 10px 12px;
      background: #f4fbff;
      font-size: 13px;
      color: #234557;
      transition: background .2s ease, border-color .2s ease;
    }

    .worker.busy {
      background: #fff8ee;
      border-color: #ffd7a8;
      color: #694716;
    }

    .worker.free {
      background: #edfbf2;
      border-color: #bfe6cb;
      color: #1f5d38;
    }

    .log-wrap {
      padding: 14px;
    }

    .log-console {
      width: 100%;
      min-height: 210px;
      max-height: 360px;
      overflow: auto;
      border: 1px solid #244150;
      border-radius: 12px;
      background: #0c1d27;
      color: #d6eaf8;
      padding: 12px;
      font-size: 12px;
      line-height: 1.45;
      white-space: pre-wrap;
      font-family: "SF Mono", Menlo, Monaco, "Cascadia Mono", "Roboto Mono", monospace;
    }

    .jobs {
      display: grid;
      gap: 14px;
      padding: 14px;
    }

    .job {
      border: 1px solid var(--line);
      border-radius: 14px;
      background: #fff;
      overflow: hidden;
    }

    .job-top {
      padding: 14px;
      display: grid;
      gap: 10px;
      border-bottom: 1px solid #e4eef3;
    }

    .job-title {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 10px;
      font-size: 14px;
    }

    .pill {
      border-radius: 999px;
      padding: 4px 10px;
      font-size: 12px;
      font-weight: 700;
      color: #fff;
    }

    .pill.queued { background: var(--queued); }
    .pill.running { background: var(--run); }
    .pill.done { background: var(--ok); }
    .pill.error { background: var(--err); }
    .pill.canceled { background: #5f6e79; }

    .job-actions {
      display: flex;
      align-items: center;
      gap: 8px;
    }

    .cancel-btn {
      padding: 8px 12px;
      border-radius: 10px;
      font-size: 12px;
      font-weight: 700;
      background: linear-gradient(110deg, #b23a3a, #d24949);
    }

    .bar {
      width: 100%;
      height: 10px;
      border-radius: 999px;
      background: #e8f0f4;
      overflow: hidden;
    }

    .bar > div {
      height: 100%;
      width: 0%;
      background: linear-gradient(90deg, #1380a0, #1cae71);
      transition: width .35s ease;
    }

    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
    }

    th, td {
      text-align: left;
      padding: 10px 12px;
      border-bottom: 1px solid #edf3f6;
      vertical-align: top;
    }

    th {
      font-size: 11px;
      text-transform: uppercase;
      letter-spacing: .5px;
      color: #557081;
      background: #f7fbfd;
    }

    .links a {
      color: #0d6f93;
      text-decoration: none;
      margin-right: 8px;
      font-weight: 600;
    }

    .links a:hover { text-decoration: underline; }
  </style>
</head>
<body>
  <main class="shell">
    <section class="card">
      <div class="head">
        <h1>Audio -> Napisy (Local STT)</h1>
        <p class="muted">Wrzucasz wiele plikow audio. System kolejkowuje zadania i pokazuje postep przetwarzania.</p>
      </div>
      <form id="uploadForm">
        <div class="row">
          <label>
            Pliki audio
            <input id="filesInput" type="file" name="files" multiple required />
          </label>
          <label>
            Jezyk (opcjonalnie)
            <input id="languageInput" type="text" name="language" placeholder="np. Polish" />
          </label>
          <label>
            Model
            <select id="modelSelect" name="model" required>
              {% for model in available_models %}
              <option value="{{ model }}" {% if model == default_model %}selected{% endif %}>{{ model }}</option>
              {% endfor %}
            </select>
          </label>
          <button id="submitBtn" type="submit">Dodaj do kolejki</button>
        </div>
        <p id="submitStatus"></p>
        <div id="workerPanel" class="worker">
          <strong>Worker:</strong>
          <span id="workerInfo">Ladowanie stanu...</span>
        </div>
      </form>
    </section>

    <section class="card">
      <div class="head">
        <h2 style="margin:0;font-size:20px;">Zadania</h2>
        <p class="muted" style="margin:0;">Odswiezanie co 1.5 sekundy</p>
      </div>
      <div id="jobs" class="jobs"></div>
    </section>

    <section class="card">
      <div class="head">
        <h2 style="margin:0;font-size:20px;">Logi serwera</h2>
        <p class="muted" style="margin:0;">Biezace zdarzenia workera i inferencji (w tym tokeny/s)</p>
      </div>
      <div class="log-wrap">
        <pre id="serverLogs" class="log-console">Ladowanie logow...</pre>
      </div>
    </section>
  </main>

  <script>
    const jobsEl = document.getElementById('jobs');
    const submitStatusEl = document.getElementById('submitStatus');
    const uploadFormEl = document.getElementById('uploadForm');
    const submitBtnEl = document.getElementById('submitBtn');
    const filesInputEl = document.getElementById('filesInput');
    const languageInputEl = document.getElementById('languageInput');
    const modelSelectEl = document.getElementById('modelSelect');
    const workerPanelEl = document.getElementById('workerPanel');
    const workerInfoEl = document.getElementById('workerInfo');
    const serverLogsEl = document.getElementById('serverLogs');

    function escapeHtml(v) {
      return String(v ?? '')
        .replaceAll('&', '&amp;')
        .replaceAll('<', '&lt;')
        .replaceAll('>', '&gt;')
        .replaceAll('"', '&quot;')
        .replaceAll("'", '&#39;');
    }

    function formatDate(iso) {
      if (!iso) return '';
      const d = new Date(iso);
      if (Number.isNaN(d.getTime())) return iso;
      return d.toLocaleString();
    }

    function pillClass(status) {
      if (status === 'queued') return 'queued';
      if (status === 'running') return 'running';
      if (status === 'done') return 'done';
      if (status === 'canceled') return 'canceled';
      return 'error';
    }

    function fileRow(file) {
      const links = [];
      if (file.download_txt) links.push(`<a href="${file.download_txt}">TXT</a>`);
      if (file.download_srt) links.push(`<a href="${file.download_srt}">SRT</a>`);
      if (file.download_docx) links.push(`<a href="${file.download_docx}">DOCX</a>`);
      if (file.download_rtf) links.push(`<a href="${file.download_rtf}">RTF</a>`);
      const hasPerf = file.tokens_per_sec !== null && file.tokens_per_sec !== undefined;
      const perfTps = Number(file.tokens_per_sec || 0);
      const perf = hasPerf
        ? `<br><span style="color:#3e6174">tokeny: ${file.token_count || 0}, czas: ${(file.elapsed_sec || 0).toFixed(2)}s, predkosc: ${perfTps.toFixed(2)} tok/s</span>`
        : '';
      return `
        <tr>
          <td>${escapeHtml(file.name)}</td>
          <td>${escapeHtml(file.status)} (${file.progress}%)</td>
          <td>${escapeHtml(file.message || '')}${perf}${file.error ? `<br><span style="color:#b43d3d">${escapeHtml(file.error)}</span>` : ''}</td>
          <td class="links">${links.join(' ')}</td>
        </tr>
      `;
    }

    function stageLabel(stage) {
      if (stage === 'idle') return 'bezczynny';
      if (stage === 'loading_model') return 'ladowanie modelu';
      if (stage === 'transcribing') return 'transkrypcja';
      if (stage === 'writing') return 'zapis plikow';
      if (stage === 'canceling') return 'anulowanie';
      if (stage === 'error') return 'blad';
      return stage || '-';
    }

    function renderWorker(worker) {
      if (!worker) {
        workerPanelEl.classList.remove('busy', 'free');
        workerInfoEl.textContent = 'Brak danych o workerze.';
        return;
      }

      const state = worker.free ? 'WOLNY' : 'ZAJETY';
      const stage = stageLabel(worker.stage);
      const job = worker.current_job_id || '-';
      const file = worker.current_file || '-';
      const model = worker.current_model || '-';
      const queue = Number.isFinite(worker.queued_jobs) ? worker.queued_jobs : 0;
      const tps = Number(worker.last_tps || 0);
      const tokens = Number(worker.last_tokens || 0);
      const elapsed = Number(worker.last_elapsed_sec || 0);
      const perf = `${tps.toFixed(2)} tok/s (${tokens} tok / ${elapsed.toFixed(2)}s)`;

      workerPanelEl.classList.toggle('busy', !worker.free);
      workerPanelEl.classList.toggle('free', !!worker.free);
      workerInfoEl.innerHTML = `
        ${state} | etap: ${escapeHtml(stage)} | kolejka: ${queue}
        <br>zadanie: ${escapeHtml(job)} | plik: ${escapeHtml(file)} | model: ${escapeHtml(model)}
        <br>ostatni pomiar: ${escapeHtml(perf)}
      `;
    }

    function renderLogs(logs) {
      if (!Array.isArray(logs) || logs.length === 0) {
        serverLogsEl.textContent = 'Brak logow.';
        return;
      }

      const nearBottom = (serverLogsEl.scrollHeight - serverLogsEl.scrollTop - serverLogsEl.clientHeight) < 40;
      const lines = logs.map((entry) => {
        const rawTime = entry.time || '';
        const date = new Date(rawTime);
        const t = Number.isNaN(date.getTime()) ? rawTime : date.toLocaleTimeString();
        const lvl = entry.level || 'INFO';
        const job = entry.job_id ? ` job=${entry.job_id}` : '';
        const file = entry.file_name ? ` file=${entry.file_name}` : '';
        return `[${t}] ${lvl}${job}${file} | ${entry.message || ''}`;
      });
      serverLogsEl.textContent = lines.join('\n');

      if (nearBottom) {
        serverLogsEl.scrollTop = serverLogsEl.scrollHeight;
      }
    }

    function renderJobs(items) {
      if (!items.length) {
        jobsEl.innerHTML = '<p class="muted">Brak zadan.</p>';
        return;
      }

      jobsEl.innerHTML = items.map(job => {
        const queueInfo = job.queue_position === 0
          ? 'Aktualnie przetwarzane'
          : (job.queue_position ? `Pozycja w kolejce: ${job.queue_position}` : 'Poza kolejka');
        const currentFile = job.current_file ? ` | aktualny plik: ${escapeHtml(job.current_file)}` : '';
        const canceledCount = Number(job.canceled || 0);
        const processed = Number(job.completed || 0) + Number(job.failed || 0) + canceledCount;
        const cancelButton = job.can_cancel
          ? `<button class="cancel-btn" data-job-id="${escapeHtml(job.id)}">Anuluj</button>`
          : (
              job.status === 'running' && job.cancel_requested
                ? '<button class="cancel-btn" disabled>Anulowanie...</button>'
                : ''
            );
        const extraStats = [];
        if (Number(job.failed || 0) > 0) extraStats.push(`bledy: ${job.failed}`);
        if (canceledCount > 0) extraStats.push(`anulowane: ${canceledCount}`);
        const extraText = extraStats.length ? ` | ${extraStats.join(', ')}` : '';

        return `
          <article class="job">
            <div class="job-top">
              <div class="job-title">
                <div>
                  <strong>Zadanie ${escapeHtml(job.id)}</strong>
                  <div class="muted" style="font-size:12px;margin-top:2px;">
                    ${escapeHtml(queueInfo)} | ${escapeHtml(formatDate(job.created_at))}
                  </div>
                </div>
                <div class="job-actions">
                  ${cancelButton}
                  <span class="pill ${pillClass(job.status)}">${escapeHtml(job.status)}</span>
                </div>
              </div>
              <div class="bar"><div style="width:${job.progress}%"></div></div>
              <div class="muted" style="font-size:12px;">
                ${escapeHtml(job.message)}${currentFile}
                | Model: ${escapeHtml(job.model_id || '-')}
                | Postep: ${job.progress}%
                | Pliki: ${processed}/${job.total}${escapeHtml(extraText)}
              </div>
            </div>
            <div style="overflow:auto;">
              <table>
                <thead>
                  <tr>
                    <th>Plik</th>
                    <th>Status</th>
                    <th>Informacja</th>
                    <th>Wyniki</th>
                  </tr>
                </thead>
                <tbody>
                  ${job.files.map(fileRow).join('')}
                </tbody>
              </table>
            </div>
          </article>
        `;
      }).join('');
    }

    async function fetchJobs() {
      try {
        const res = await fetch('/api/jobs', { cache: 'no-store' });
        if (!res.ok) return;
        const data = await res.json();
        renderJobs(data.jobs || []);
        renderWorker(data.worker);
        renderLogs(data.logs || []);
      } catch (_) {
      }
    }

    async function cancelJob(jobId, buttonEl) {
      if (!jobId) return;
      buttonEl.disabled = true;
      submitStatusEl.textContent = `Anulowanie zadania ${jobId}...`;
      try {
        const res = await fetch(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, { method: 'POST' });
        const data = await res.json();
        if (!res.ok) {
          submitStatusEl.textContent = `Blad anulowania: ${data.error || 'nieznany blad'}`;
          buttonEl.disabled = false;
          return;
        }
        submitStatusEl.textContent = `Zgloszono anulowanie zadania ${jobId}.`;
        await fetchJobs();
      } catch (err) {
        submitStatusEl.textContent = `Blad sieci: ${err}`;
        buttonEl.disabled = false;
      }
    }

    jobsEl.addEventListener('click', async (ev) => {
      const btn = ev.target.closest('.cancel-btn');
      if (!btn || btn.disabled) return;
      const jobId = btn.dataset.jobId || '';
      await cancelJob(jobId, btn);
    });

    uploadFormEl.addEventListener('submit', async (ev) => {
      ev.preventDefault();
      if (!filesInputEl.files || filesInputEl.files.length === 0) {
        submitStatusEl.textContent = 'Wybierz przynajmniej jeden plik audio.';
        return;
      }

      const body = new FormData();
      for (const file of filesInputEl.files) {
        body.append('files', file);
      }
      if (languageInputEl.value.trim()) {
        body.append('language', languageInputEl.value.trim());
      }
      if (modelSelectEl && modelSelectEl.value.trim()) {
        body.append('model', modelSelectEl.value.trim());
      }

      submitBtnEl.disabled = true;
      submitStatusEl.textContent = 'Dodawanie zadania do kolejki...';
      try {
        const res = await fetch('/api/jobs', { method: 'POST', body });
        const data = await res.json();
        if (!res.ok) {
          submitStatusEl.textContent = `Blad: ${data.error || 'nieznany blad'}`;
        } else {
          submitStatusEl.textContent = `Dodano zadanie ${data.id || data.job_id || ''}.`;
          uploadFormEl.reset();
          await fetchJobs();
        }
      } catch (err) {
        submitStatusEl.textContent = `Blad sieci: ${err}`;
      } finally {
        submitBtnEl.disabled = false;
      }
    });

    fetchJobs();
    setInterval(fetchJobs, 1500);
  </script>
</body>
</html>
"""


if __name__ == "__main__":
    raise SystemExit(main())
