from __future__ import annotations

import base64
import json
from datetime import datetime
from io import BytesIO
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from src.audio_features import (
    DEFAULT_SAMPLE_RATE,
    extract_features_from_bytes,
    extract_features_from_signal,
    load_audio_from_bytes,
)

try:
    from audiorecorder import audiorecorder
except ImportError:  # pragma: no cover - optional UI dependency
    audiorecorder = None

MODEL_PATH = Path("models/emotion_model.pkl")
SEGMENT_SECONDS = 5.0
SEGMENT_HOP_SECONDS = 5.0

EMOTION_COLORS = {
    "neutral": "#7dd3fc",
    "calm": "#86efac",
    "happy": "#fde047",
    "sad": "#60a5fa",
    "angry": "#f87171",
    "fearful": "#c084fc",
    "disgust": "#34d399",
    "surprised": "#fb923c",
}

if "show_segments" not in st.session_state:
    st.session_state.show_segments = False


@st.cache_resource
def load_model_bundle(model_path: str = str(MODEL_PATH)):
    path = Path(model_path)
    if not path.exists():
        return None
    return joblib.load(path)


def predict_emotion(audio_bytes: bytes, bundle: dict, file_name: str | None = None) -> tuple[str, int]:
    features = extract_features_from_bytes(
        audio_bytes,
        file_name=file_name,
        sample_rate=bundle.get("sample_rate", 22050),
        mfcc_count=bundle.get("mfcc_count", 40),
    )
    model = bundle["model"]
    prediction = int(model.predict([features])[0])
    label_name = bundle["label_names"].get(prediction, str(prediction))
    return label_name, prediction


def predict_audio_segments(audio_bytes: bytes, file_name: str, bundle: dict) -> dict:
    sample_rate = bundle.get("sample_rate", DEFAULT_SAMPLE_RATE)
    y, sr = load_audio_from_bytes(audio_bytes, file_name=file_name, sample_rate=sample_rate)

    segment_length = max(int(SEGMENT_SECONDS * sr), sr // 2)
    hop_length = max(int(SEGMENT_HOP_SECONDS * sr), segment_length)

    model = bundle["model"]
    segment_rows: list[dict] = []

    for segment_index, start_sample in enumerate(range(0, len(y), hop_length), start=1):
        end_sample = min(start_sample + segment_length, len(y))
        if end_sample <= start_sample:
            continue

        segment_wave = y[start_sample:end_sample]
        if len(segment_wave) < max(512, sr // 10):
            continue

        features = extract_features_from_signal(
            segment_wave,
            sr,
            mfcc_count=bundle.get("mfcc_count", 40),
        )

        predicted_id = int(model.predict([features])[0])
        predicted_name = bundle["label_names"].get(predicted_id, str(predicted_id))

        segment_rows.append(
            {
                "segment": segment_index,
                "start": start_sample / sr,
                "end": end_sample / sr,
                "emotion_id": predicted_id,
                "emotion": predicted_name,
                "wave": segment_wave,
            }
        )

    if not segment_rows:
        features = extract_features_from_bytes(
            audio_bytes,
            file_name=file_name,
            sample_rate=sample_rate,
            mfcc_count=bundle.get("mfcc_count", 40),
        )
        predicted_id = int(model.predict([features])[0])
        predicted_name = bundle["label_names"].get(predicted_id, str(predicted_id))
        segment_rows.append(
            {
                "segment": 1,
                "start": 0.0,
                "end": len(y) / sr,
                "emotion_id": predicted_id,
                "emotion": predicted_name,
                "wave": y,
            }
        )

    emotions_seen: list[str] = []
    for row in segment_rows:
        if row["emotion"] not in emotions_seen:
            emotions_seen.append(row["emotion"])
        if len(emotions_seen) == 2:
            break

    return {
        "sample_rate": sr,
        "duration": len(y) / sr,
        "segments": segment_rows,
        "summary_emotions": emotions_seen[:2],
        "wave": y,
    }


def merge_consecutive_segments(segments: list[dict]) -> list[dict]:
    merged_segments: list[dict] = []

    for segment in segments:
        if not merged_segments:
            merged_segments.append(
                {
                    "start_segment": int(segment["segment"]),
                    "end_segment": int(segment["segment"]),
                    "start": float(segment["start"]),
                    "end": float(segment["end"]),
                    "emotion": segment["emotion"],
                }
            )
            continue

        last_segment = merged_segments[-1]
        if segment["emotion"] == last_segment["emotion"] and float(segment["start"]) <= float(last_segment["end"]) + 1e-6:
            last_segment["end_segment"] = int(segment["segment"])
            last_segment["end"] = float(segment["end"])
        else:
            merged_segments.append(
                {
                    "start_segment": int(segment["segment"]),
                    "end_segment": int(segment["segment"]),
                    "start": float(segment["start"]),
                    "end": float(segment["end"]),
                    "emotion": segment["emotion"],
                }
            )

    return merged_segments


def downsample_waveform(audio_wave: np.ndarray, target_points: int = 1400) -> list[float]:
        if len(audio_wave) == 0:
                return []

        target_points = max(200, min(target_points, len(audio_wave)))
        original_axis = np.linspace(0.0, 1.0, num=len(audio_wave), endpoint=True)
        target_axis = np.linspace(0.0, 1.0, num=target_points, endpoint=True)
        downsampled = np.interp(target_axis, original_axis, audio_wave)
        max_abs = float(np.max(np.abs(downsampled))) if len(downsampled) else 0.0
        if max_abs > 0:
                downsampled = downsampled / max_abs
        return downsampled.astype(float).tolist()


def build_seekable_waveform_html(
        audio_wave: np.ndarray,
        sample_rate: int,
        segments: list[dict],
        audio_bytes: bytes,
        audio_mime: str,
        audio_name: str,
) -> str:
    audio_duration = len(audio_wave) / sample_rate if sample_rate else 0.0
    waveform_json = json.dumps(downsample_waveform(audio_wave), separators=(",", ":"))
    merged_segments = merge_consecutive_segments(segments)
    segments_payload = json.dumps(
        [
            {
                "start": float(segment["start"]),
                "end": float(segment["end"]),
                "emotion": segment["emotion"],
                "label": segment["emotion"],
                "color": EMOTION_COLORS.get(segment["emotion"], "#38bdf8"),
            }
            for segment in merged_segments
        ],
        separators=(",", ":"),
    )
    audio_b64 = base64.b64encode(audio_bytes).decode("ascii")
    audio_src = f"data:{audio_mime};base64,{audio_b64}"

    return f"""
<div style="font-family: system-ui, sans-serif; color: #e5e7eb; background: linear-gradient(180deg, #0f172a 0%, #111827 100%); border: 1px solid #334155; border-radius: 18px; padding: 16px; box-shadow: 0 20px 60px rgba(15, 23, 42, 0.35);">
    <div style="display:flex; align-items:flex-start; justify-content:space-between; gap:12px; margin-bottom:14px; flex-wrap: wrap;">
        <div>
            <div style="font-size: 1rem; font-weight: 700; letter-spacing: 0.01em;">Seekable waveform</div>
            <div style="font-size: 0.85rem; color: #94a3b8; margin-top: 4px;">Left click to seek, left-drag to zoom a range, middle click to reset.</div>
        </div>
        <div style="text-align:right; min-width: 240px;">
            <div style="font-size: 0.8rem; color: #cbd5e1; font-weight: 600;">{audio_name}</div>
            <div style="font-size: 0.78rem; color: #94a3b8; margin-top: 4px;">Duration: {audio_duration:.2f}s</div>
        </div>
    </div>
    <div style="display:flex; gap:8px; flex-wrap: wrap; margin-bottom: 12px; font-size: 0.78rem; color:#cbd5e1;">
        <div style="padding:6px 10px; border-radius:999px; background:#1e293b; border:1px solid #334155;">Left click: play from point</div>
        <div style="padding:6px 10px; border-radius:999px; background:#1e293b; border:1px solid #334155;">Drag: zoom into selection</div>
        <div style="padding:6px 10px; border-radius:999px; background:#1e293b; border:1px solid #334155;">Middle click: reset view</div>
    </div>
    <audio id="emotion-audio" controls style="width:100%; margin-bottom:12px;" src="{audio_src}"></audio>
    <canvas id="waveform-canvas" style="width:100%; height:300px; display:block; background: linear-gradient(180deg, #111827 0%, #0b1220 100%); border-radius: 12px; cursor: crosshair;"></canvas>
    <div id="wave-status" style="margin-top:10px; font-size: 0.85rem; color: #cbd5e1;">Ready to play</div>
</div>
<script>
(() => {{
    const waveform = {waveform_json};
    const segments = {segments_payload};
    const sampleRate = {sample_rate};
    const audio = document.getElementById('emotion-audio');
    const canvas = document.getElementById('waveform-canvas');
    const ctx = canvas.getContext('2d');
    const status = document.getElementById('wave-status');
    const dpr = window.devicePixelRatio || 1;
    const audioDuration = {audio_duration};

    let viewStart = 0;
    let viewEnd = audioDuration;
    let dragStartX = null;
    let dragCurrentX = null;
    let isDragging = false;

    function clamp(value, min, max) {{
        return Math.min(max, Math.max(min, value));
    }}

    function setFullView() {{
        viewStart = 0;
        viewEnd = audioDuration || 1;
        audio.currentTime = 0;
        status.textContent = 'View reset to full waveform';
        draw();
    }}

    function toTime(clientX) {{
        const rect = canvas.getBoundingClientRect();
        const ratio = clamp((clientX - rect.left) / rect.width, 0, 1);
        return viewStart + ratio * Math.max(0.001, viewEnd - viewStart);
    }}

    function timeToX(time) {{
        if (viewEnd <= viewStart) return 0;
        return ((time - viewStart) / (viewEnd - viewStart)) * canvas.width;
    }}

    function drawGrid(width, height) {{
        const gridCount = 6;
        ctx.strokeStyle = 'rgba(148, 163, 184, 0.12)';
        ctx.lineWidth = 1;
        ctx.setLineDash([6 * dpr, 8 * dpr]);
        for (let i = 0; i <= gridCount; i++) {{
            const x = (i / gridCount) * width;
            ctx.beginPath();
            ctx.moveTo(x, 0);
            ctx.lineTo(x, height);
            ctx.stroke();
        }}
        ctx.setLineDash([]);
    }}

    function resizeCanvas() {{
        const rect = canvas.getBoundingClientRect();
        canvas.width = Math.max(1, Math.floor(rect.width * dpr));
        canvas.height = Math.max(1, Math.floor(rect.height * dpr));
        draw();
    }}

    function draw() {{
        const width = canvas.width;
        const height = canvas.height;
        ctx.clearRect(0, 0, width, height);

        drawGrid(width, height);

        const midY = height / 2;
        const maxAmplitude = 0.42 * height;
        const startIndex = audioDuration > 0 ? Math.max(0, Math.floor((viewStart / audioDuration) * waveform.length)) : 0;
        const endIndex = audioDuration > 0 ? Math.min(waveform.length, Math.ceil((viewEnd / audioDuration) * waveform.length)) : waveform.length;
        const visibleWave = waveform.slice(startIndex, endIndex);
        const visibleLength = Math.max(1, visibleWave.length);
        const barWidth = visibleLength > 0 ? width / visibleLength : width;

        segments.forEach((segment) => {{
            const clippedStart = Math.max(segment.start, viewStart);
            const clippedEnd = Math.min(segment.end, viewEnd);
            if (clippedEnd <= clippedStart) return;
            const x0 = audioDuration > 0 ? ((clippedStart - viewStart) / Math.max(0.001, viewEnd - viewStart)) * width : 0;
            const x1 = audioDuration > 0 ? ((clippedEnd - viewStart) / Math.max(0.001, viewEnd - viewStart)) * width : width;
            ctx.fillStyle = segment.color + '33';
            ctx.fillRect(x0, 0, Math.max(1, x1 - x0), height);
            ctx.fillStyle = segment.color;
            ctx.font = `${{Math.max(11, Math.floor(height * 0.07))}}px system-ui`;
            ctx.textAlign = 'center';
            ctx.fillText(segment.label, (x0 + x1) / 2, 18 * dpr);
        }});

        ctx.beginPath();
        ctx.strokeStyle = '#38bdf8';
        ctx.lineWidth = Math.max(1, 1.5 * dpr);

        for (let i = 0; i < visibleWave.length; i++) {{
            const x = i * barWidth;
            const y = visibleWave[i] * maxAmplitude;
            if (i === 0) ctx.moveTo(x, midY - y);
            else ctx.lineTo(x, midY - y);
        }}
        ctx.stroke();

        if (audioDuration) {{
            const playheadX = timeToX(audio.currentTime);
            ctx.strokeStyle = '#f87171';
            ctx.lineWidth = Math.max(1.5, 2 * dpr);
            ctx.beginPath();
            ctx.moveTo(playheadX, 0);
            ctx.lineTo(playheadX, height);
            ctx.stroke();
        }}

        if (isDragging && dragStartX !== null && dragCurrentX !== null) {{
            const left = Math.min(dragStartX, dragCurrentX);
            const right = Math.max(dragStartX, dragCurrentX);
            ctx.fillStyle = 'rgba(56, 189, 248, 0.18)';
            ctx.fillRect(left, 0, Math.max(1, right - left), height);
            ctx.strokeStyle = 'rgba(56, 189, 248, 0.9)';
            ctx.lineWidth = 2 * dpr;
            ctx.strokeRect(left, 0, Math.max(1, right - left), height);
        }}

        const tickCount = 5;
        ctx.fillStyle = '#cbd5e1';
        ctx.font = `${{Math.max(10, Math.floor(11 * dpr))}}px system-ui`;
        ctx.textAlign = 'center';
        for (let i = 0; i <= tickCount; i++) {{
            const tickTime = viewStart + (i / tickCount) * Math.max(0.001, viewEnd - viewStart);
            const x = (i / tickCount) * width;
            ctx.fillText(tickTime.toFixed(0) + 's', x, height - 8 * dpr);
        }}
    }}

    canvas.addEventListener('mousedown', (event) => {{
        if (event.button === 1) {{
            event.preventDefault();
            setFullView();
            return;
        }}

        if (event.button !== 0) return;
        isDragging = true;
        dragStartX = event.clientX - canvas.getBoundingClientRect().left;
        dragCurrentX = dragStartX;
        draw();
    }});

    canvas.addEventListener('mousemove', (event) => {{
        if (!isDragging) return;
        dragCurrentX = event.clientX - canvas.getBoundingClientRect().left;
        draw();
    }});

    canvas.addEventListener('mouseup', (event) => {{
        if (event.button !== 0 || dragStartX === null) return;
        const delta = Math.abs((dragCurrentX ?? dragStartX) - dragStartX);
        const rect = canvas.getBoundingClientRect();
        const selectionThreshold = Math.max(6, rect.width * 0.01);

        if (delta > selectionThreshold) {{
            const startTime = clamp(toTime(rect.left + Math.min(dragStartX, dragCurrentX ?? dragStartX)), 0, audioDuration);
            const endTime = clamp(toTime(rect.left + Math.max(dragStartX, dragCurrentX ?? dragStartX)), 0, audioDuration);
            if (endTime - startTime > 0.25) {{
                viewStart = startTime;
                viewEnd = endTime;
                audio.currentTime = startTime;
                status.textContent = `Zoomed to ${{startTime.toFixed(2)}}s - ${{endTime.toFixed(2)}}s`;
            }} else {{
                audio.currentTime = startTime;
                audio.play();
                status.textContent = `Seeking to ${{audio.currentTime.toFixed(2)}}s`;
            }}
        }} else {{
            const seekTime = clamp(toTime(event.clientX), 0, audioDuration);
            audio.currentTime = seekTime;
            audio.play();
            status.textContent = `Seeking to ${{audio.currentTime.toFixed(2)}}s`;
        }}

        isDragging = false;
        dragStartX = null;
        dragCurrentX = null;
        draw();
    }});

    canvas.addEventListener('mouseleave', () => {{
        if (isDragging) {{
            isDragging = false;
            dragStartX = null;
            dragCurrentX = null;
            draw();
        }}
    }});

    canvas.addEventListener('contextmenu', (event) => event.preventDefault());
    canvas.addEventListener('auxclick', (event) => {{
        if (event.button === 1) {{
            event.preventDefault();
            setFullView();
        }}
    }});

    audio.addEventListener('timeupdate', () => {{
        status.textContent = `Playing ${{audio.currentTime.toFixed(2)}}s / ${{audio.duration ? audio.duration.toFixed(2) : '0.00'}}s`;
        draw();
    }});

    audio.addEventListener('ended', () => {{
        status.textContent = 'Playback finished';
        draw();
    }});

    audio.addEventListener('loadedmetadata', draw);
    window.addEventListener('resize', resizeCanvas);
    resizeCanvas();
}})();
</script>
"""


st.set_page_config(page_title="Emotion Radar", page_icon=":microphone:", layout="wide")
st.title("Emotion Radar")
st.write(
    "Upload WAV, MP3, FLAC, OGG, M4A, AAC, or WEBM audio, or record from the browser. "
    "The app splits the file into segments, predicts emotion for each segment, and draws a waveform with emotion bands."
)

bundle = load_model_bundle()
if bundle is None:
    st.warning("Train a model first and save it to models/emotion_model.pkl.")
    st.stop()

if "history" not in st.session_state:
    st.session_state.history = []

top_left, top_right = st.columns([1, 1])

with top_left:
    st.subheader("Input")
    uploaded = st.file_uploader("Upload an audio file", type=["wav", "mp3", "m4a", "flac", "ogg", "aac", "webm"])
    recorded = None
    if audiorecorder is not None:
        st.caption("Or record audio in the browser.")
        recorded = audiorecorder()
    else:
        st.info("Install streamlit-audiorecorder to enable live recording.")

    audio_bytes = None
    audio_name = None
    audio_mime = "audio/wav"
    if recorded:
        audio_buffer = BytesIO()
        recorded.export(audio_buffer, format="wav")
        audio_bytes = audio_buffer.getvalue()
        audio_name = "recording.wav"
        audio_mime = "audio/wav"
    elif uploaded is not None:
        audio_bytes = uploaded.read()
        audio_name = uploaded.name
        audio_mime = uploaded.type or "audio/wav"

    segment_result = None
    if audio_bytes is not None:
        if st.button("Analyze emotion segments", type="primary"):
            segment_result = predict_audio_segments(audio_bytes, audio_name or "audio.wav", bundle)
            timestamp = datetime.now().isoformat(timespec="seconds")
            summary_emotions = segment_result["summary_emotions"]
            st.session_state.history.insert(
                0,
                {
                    "timestamp": timestamp,
                    "file_name": audio_name or "audio.wav",
                    "emotion": " -> ".join(summary_emotions) if summary_emotions else "unknown",
                    "segment_count": len(segment_result["segments"]),
                },
            )
            st.success(
                f"Predicted segments for {audio_name or 'audio.wav'}: "
                f"{' -> '.join(summary_emotions) if summary_emotions else 'unknown'}"
            )

with top_right:
    st.subheader("Segment View")
    if audio_bytes is not None:
        if segment_result is None:
            segment_result = predict_audio_segments(audio_bytes, audio_name or "audio.wav", bundle)

        components.html(
            build_seekable_waveform_html(
                segment_result["wave"],
                segment_result["sample_rate"],
                segment_result["segments"],
                audio_bytes,
                audio_mime,
                audio_name or "audio.wav",
            ),
            height=700,
            scrolling=False,
        )

        if st.button(
            "Hide segments" if st.session_state.show_segments else "Show segments",
            key="toggle_segments_button",
        ):
            st.session_state.show_segments = not st.session_state.show_segments
            st.rerun()

        if st.session_state.show_segments:
            merged_segments = merge_consecutive_segments(segment_result["segments"])
            segment_table = pd.DataFrame(
                [
                    {
                        "segment_block": f"{row['start_segment']}-{row['end_segment']} {row['emotion']}",
                        "start_s": round(row["start"], 2),
                        "end_s": round(row["end"], 2),
                    }
                    for row in merged_segments
                ]
            )
            st.dataframe(segment_table, use_container_width=True, hide_index=True)
    else:
        st.info("Upload or record an audio file to see the waveform and segment emotions.")

st.divider()

st.subheader("File History")
history_left, history_right = st.columns([1, 4])
with history_left:
    if st.button("Clear history"):
        st.session_state.history = []
        st.rerun()

with history_right:
    history_df = pd.DataFrame(st.session_state.history)
    if history_df.empty:
        st.info("Analyzed files will appear here with the filename and the first one or two detected emotions.")
    else:
        display_df = history_df[["timestamp", "file_name", "emotion", "segment_count"]]
        st.dataframe(display_df, use_container_width=True, hide_index=True)
