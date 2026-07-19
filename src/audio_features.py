from __future__ import annotations

from contextlib import suppress
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Tuple

import librosa
import numpy as np

EMOTION_LABELS = {
    1: "neutral",
    2: "calm",
    3: "happy",
    4: "sad",
    5: "angry",
    6: "fearful",
    7: "disgust",
    8: "surprised",
}

DEFAULT_SAMPLE_RATE = 22050
DEFAULT_MFCC_COUNT = 40
SUPPORTED_AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac", ".webm"}


@dataclass(frozen=True)
class AudioExample:
    path: Path
    features: np.ndarray
    label_id: int
    label_name: str


def extract_features_from_signal(
    y: np.ndarray,
    sr: int,
    mfcc_count: int = DEFAULT_MFCC_COUNT,
) -> np.ndarray:
    """Convert a mono waveform into a fixed-length feature vector."""

    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=mfcc_count)
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)

    mfcc_summary = np.mean(mfccs, axis=1)
    chroma_summary = np.mean(chroma, axis=1)

    return np.hstack([mfcc_summary, chroma_summary]).astype(np.float32)


def load_audio_from_bytes(
    audio_bytes: bytes,
    file_name: str | Path | None = None,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> tuple[np.ndarray, int]:
    """Load arbitrary audio bytes, including mp3 and other compressed formats."""

    suffix = Path(file_name).suffix.lower() if file_name else ".wav"
    if suffix not in SUPPORTED_AUDIO_EXTENSIONS:
        suffix = ".wav"

    temp_path = None
    try:
        with NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
            temp_file.write(audio_bytes)
            temp_path = temp_file.name

        y, sr = librosa.load(temp_path, sr=sample_rate, mono=True)
        return y, sr
    finally:
        if temp_path is not None:
            with suppress(FileNotFoundError):
                Path(temp_path).unlink()


def parse_ravdess_label(file_path: str | Path) -> Tuple[int, str]:
    """Extract the RAVDESS emotion label from a filename.

    RAVDESS filenames follow the pattern:
    modality-channel-emotion-intensity-statement-repetition-actor.ext

    The third block encodes the emotion.
    """

    stem = Path(file_path).stem
    parts = stem.split("-")
    if len(parts) < 3:
        raise ValueError(f"Invalid RAVDESS filename: {file_path}")

    try:
        emotion_id = int(parts[2])
    except ValueError as exc:
        raise ValueError(f"Invalid emotion code in filename: {file_path}") from exc

    if emotion_id not in EMOTION_LABELS:
        raise ValueError(f"Unsupported RAVDESS emotion code {emotion_id} in {file_path}")

    return emotion_id, EMOTION_LABELS[emotion_id]


def extract_features_from_path(
    audio_path: str | Path,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    mfcc_count: int = DEFAULT_MFCC_COUNT,
) -> np.ndarray:
    """Convert an audio file into a fixed-length feature vector."""

    y, sr = librosa.load(str(audio_path), sr=sample_rate, mono=True)
    return extract_features_from_signal(y, sr, mfcc_count=mfcc_count)


def extract_features_from_bytes(
    audio_bytes: bytes,
    file_name: str | Path | None = None,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    mfcc_count: int = DEFAULT_MFCC_COUNT,
) -> np.ndarray:
    """Convert in-memory audio bytes into a fixed-length feature vector."""

    y, sr = load_audio_from_bytes(audio_bytes, file_name=file_name, sample_rate=sample_rate)
    return extract_features_from_signal(y, sr, mfcc_count=mfcc_count)


def build_dataset(
    dataset_root: str | Path,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    mfcc_count: int = DEFAULT_MFCC_COUNT,
) -> list[AudioExample]:
    """Walk a RAVDESS directory and build feature vectors for each WAV file."""

    root = Path(dataset_root)
    examples: list[AudioExample] = []

    for audio_path in sorted(root.rglob("*.wav")):
        try:
            label_id, label_name = parse_ravdess_label(audio_path)
            features = extract_features_from_path(
                audio_path,
                sample_rate=sample_rate,
                mfcc_count=mfcc_count,
            )
        except ValueError:
            continue

        examples.append(
            AudioExample(
                path=audio_path,
                features=features,
                label_id=label_id,
                label_name=label_name,
            )
        )

    return examples
