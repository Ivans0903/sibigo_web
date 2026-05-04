from __future__ import annotations

import json
import logging
import os
import pickle
import threading
import time
import warnings
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

# ============================================================
# SIBIGO LOCALHOST FLASK CAMERA PIPELINE V2
# ------------------------------------------------------------
# KONTRAK AKTIF:
# - Flask tetap digunakan.
# - Python/OpenCV memegang kamera.
# - Browser hanya UI + preview + gamifikasi.
# - Preview kamera dikirim via /video_feed dalam bentuk MJPEG.
# - Skeleton digambar di backend Python.
# - Tidak ada getUserMedia di browser.
# - Tidak ada MediaPipe browser.
# - Tidak ada upload JPEG frames dari browser.
# - Tidak ada WebSocket.
# - Tidak ada MediaRecorder.
# - Tidak ada video_base64.
# ============================================================


# ============================================================
# ADAPTIVE ACCELERATOR CONFIG
# ============================================================
# SIBIGO_ACCELERATOR:
# - "auto" : pakai GPU TensorFlow jika tersedia, fallback CPU jika tidak.
# - "cpu"  : paksa CPU-only.
# - "gpu"  : coba pakai GPU; jika tidak tersedia, fallback CPU dengan warning.
#
# Catatan penting:
# - TensorFlow/Keras bisa memakai CUDA jika build TensorFlow + driver CUDA cocok.
# - MediaPipe Python Holistic umumnya tetap CPU pada instalasi pip biasa.
# - Jadi akselerasi GPU paling aman dipakai untuk Keras, sementara capture
#   dibuat async agar tetap bisa mengumpulkan frame kamera 30 FPS.
# ============================================================

def _env_bool(name: str, default: str = "0") -> bool:
    return os.getenv(name, default).strip().lower() in ("1", "true", "yes", "on")


#PERFORMA4
SIBIGO_ACCELERATOR = os.getenv("SIBIGO_ACCELERATOR", "auto").strip().lower()
if SIBIGO_ACCELERATOR not in ("auto", "cpu", "gpu"):
    SIBIGO_ACCELERATOR = "auto"

FORCE_CPU = (
    SIBIGO_ACCELERATOR == "cpu"
    or _env_bool("FORCE_CPU", "0")
)

if FORCE_CPU:
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

os.environ.setdefault("GLOG_minloglevel", "3")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = os.getenv("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")

# MediaPipe Python pip biasanya tidak otomatis memakai CUDA.
# Biarkan default disabled agar stabil lintas Ubuntu/Mac/Intel.
# Kalau Anda punya custom MediaPipe GPU build, baru set MEDIAPIPE_DISABLE_GPU=0.
os.environ.setdefault("MEDIAPIPE_DISABLE_GPU", os.getenv("MEDIAPIPE_DISABLE_GPU", "1"))

# oneDNN boleh aktif di CPU modern, tetapi tetap bisa dimatikan via env.
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", os.getenv("TF_ENABLE_ONEDNN_OPTS", "1"))

CPU_COUNT = max(1, os.cpu_count() or 1)
INFERENCE_CPU_THREADS = int(
    os.getenv("INFERENCE_CPU_THREADS", str(max(1, CPU_COUNT - 1)))
)
INFERENCE_CPU_THREADS = max(1, min(INFERENCE_CPU_THREADS, CPU_COUNT))

for _env_name in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_env_name] = str(INFERENCE_CPU_THREADS)


# ============================================================
# IMPORTS
# ============================================================

import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
from flask import Flask, Response, jsonify, request, send_from_directory

try:
    from flask_cors import CORS
except Exception:
    CORS = None


# ============================================================
# TENSORFLOW DEVICE CONFIG
# ============================================================

TF_GPU_AVAILABLE = False
TF_GPU_NAMES: List[str] = []
DEVICE_NAME = "cpu"

try:
    physical_gpus = tf.config.list_physical_devices("GPU")

    if FORCE_CPU:
        try:
            tf.config.set_visible_devices([], "GPU")
        except Exception:
            pass

        TF_GPU_AVAILABLE = False
        TF_GPU_NAMES = []
        DEVICE_NAME = "cpu"

    elif physical_gpus:
        for gpu in physical_gpus:
            try:
                tf.config.experimental.set_memory_growth(gpu, True)
            except Exception:
                pass

        TF_GPU_AVAILABLE = True
        TF_GPU_NAMES = [str(gpu.name) for gpu in physical_gpus]
        DEVICE_NAME = "cuda"

    else:
        TF_GPU_AVAILABLE = False
        TF_GPU_NAMES = []
        DEVICE_NAME = "cpu"

except Exception:
    TF_GPU_AVAILABLE = False
    TF_GPU_NAMES = []
    DEVICE_NAME = "cpu"

try:
    if hasattr(cv2, "utils") and hasattr(cv2.utils, "logging"):
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_SILENT)
    elif hasattr(cv2, "setLogLevel"):
        # OpenCV fallback for older/newer builds.
        cv2.setLogLevel(0)
except Exception:
    pass

try:
    tf.config.threading.set_intra_op_parallelism_threads(INFERENCE_CPU_THREADS)
    tf.config.threading.set_inter_op_parallelism_threads(
        max(1, min(INFERENCE_CPU_THREADS // 2, 4))
    )
except Exception:
    pass

logging.getLogger().setLevel(logging.ERROR)
logging.getLogger("absl").setLevel(logging.ERROR)
logging.getLogger("mediapipe").setLevel(logging.ERROR)

warnings.filterwarnings(
    "ignore",
    message=r"SymbolDatabase\.GetPrototype\(\) is deprecated\..*",
    category=UserWarning,
)


# ============================================================
# GLOBAL CONTRACT CONSTANTS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = Path(os.getenv("STATIC_DIR", str(BASE_DIR))).resolve()

CAMERA_INDEX = int(os.getenv("CAMERA_INDEX", "0"))

FRAME_WIDTH = int(os.getenv("FRAME_WIDTH", "1280"))
FRAME_HEIGHT = int(os.getenv("FRAME_HEIGHT", "720"))
FRAME_ASPECT = FRAME_WIDTH / FRAME_HEIGHT

CAMERA_REQUEST_FPS = float(os.getenv("CAMERA_REQUEST_FPS", "30"))

# ============================================================
# ADAPTIVE PERFORMANCE PROFILE
# ============================================================
# GPU / CUDA tersedia:
# - preview tetap 720p
# - MediaPipe input boleh 640x360
# - capture strategy default: camera_frames_105
#
# CPU-only:
# - preview tetap 720p
# - MediaPipe input default 512x288 agar lebih ringan
# - capture strategy default: live_landmarks
# ============================================================
#PERFORMA5

if TF_GPU_AVAILABLE:
    DEFAULT_INFERENCE_WIDTH = "640"
    DEFAULT_INFERENCE_HEIGHT = "360"
    DEFAULT_PREVIEW_FPS = "15"
    DEFAULT_CAPTURE_STRATEGY = "camera_frames_105"
else:
    DEFAULT_INFERENCE_WIDTH = "512"
    DEFAULT_INFERENCE_HEIGHT = "288"
    DEFAULT_PREVIEW_FPS = "12"
    DEFAULT_CAPTURE_STRATEGY = "live_landmarks"

INFERENCE_WIDTH = int(os.getenv("INFERENCE_WIDTH", DEFAULT_INFERENCE_WIDTH))
INFERENCE_HEIGHT = int(os.getenv("INFERENCE_HEIGHT", DEFAULT_INFERENCE_HEIGHT))

CAPTURE_STRATEGY = os.getenv(
    "CAPTURE_STRATEGY",
    DEFAULT_CAPTURE_STRATEGY,
).strip().lower()

if CAPTURE_STRATEGY not in ("auto", "live_landmarks", "camera_frames_105"):
    CAPTURE_STRATEGY = DEFAULT_CAPTURE_STRATEGY

if CAPTURE_STRATEGY == "auto":
    CAPTURE_STRATEGY = DEFAULT_CAPTURE_STRATEGY

RATIO_TOLERANCE = float(os.getenv("SIBIGO_RATIO_TOLERANCE", "0.035"))

SEQUENCE_LENGTH = int(os.getenv("SEQUENCE_LENGTH", "105"))
FEATURE_DIM = int(os.getenv("FEATURE_DIM", "264"))

# ============================================================
# TEMPORAL / WINDOW CONFIG
# ============================================================
TARGET_FPS = float(os.getenv("TARGET_FPS", "30.0"))
SLIDING_STRIDE = int(os.getenv("SLIDING_STRIDE", "15"))
SLIDING_STRIDE = max(1, SLIDING_STRIDE)

HAND_MOTION_WEIGHT = float(os.getenv("HAND_MOTION_WEIGHT", "0.80"))
LIPS_MOTION_WEIGHT = float(os.getenv("LIPS_MOTION_WEIGHT", "0.10"))
POSE_MOTION_WEIGHT = float(os.getenv("POSE_MOTION_WEIGHT", "0.10"))
HAND_PRESENCE_TIEBREAK_WEIGHT = float(
    os.getenv("HAND_PRESENCE_TIEBREAK_WEIGHT", "0.05")
)

# ============================================================
# TEMPORAL SMOOTHING CONFIG
# ============================================================
# Notebook training memakai rescue sequence:
# - fill all gaps per segment
# - EMA smoothing per segment (alpha default 0.70)
# - resample ke 30 FPS
# - crop/pad ke 105 frame
# ============================================================
ENABLE_EMA_SMOOTHING = (
    os.getenv("ENABLE_EMA_SMOOTHING", "1").strip().lower()
    in ("1", "true", "yes", "on")
)
FILL_ALL_GAPS = (
    os.getenv("FILL_ALL_GAPS", "1").strip().lower()
    in ("1", "true", "yes", "on")
)
RESAMPLE_TO_TARGET_FPS = (
    os.getenv("RESAMPLE_TO_TARGET_FPS", "1").strip().lower()
    in ("1", "true", "yes", "on")
)

SMOOTH_ALPHA = float(os.getenv("SMOOTH_ALPHA", "0.70"))
SMOOTH_ALPHA = max(0.0, min(SMOOTH_ALPHA, 1.0))

RECORD_DURATION_MS = int(os.getenv("RECORD_DURATION_MS", "3500"))
RECORD_DURATION_SEC = RECORD_DURATION_MS / 1000.0

# Durasi rekam per task type:
# - static (abjad): lebih pendek agar fokus ke pose inti, kurangi drift transisi.
# - dynamic (angka/benda): tetap lebih panjang untuk menangkap gerak penuh.
STATIC_RECORD_DURATION_MS = int(
    os.getenv("STATIC_RECORD_DURATION_MS", str(RECORD_DURATION_MS))
)
DYNAMIC_RECORD_DURATION_MS = int(
    os.getenv("DYNAMIC_RECORD_DURATION_MS", str(RECORD_DURATION_MS))
)

STABLE_HAND_FRAMES = int(os.getenv("STABLE_HAND_FRAMES", "10"))

# ============================================================
# PREVIEW CONFIG
# ============================================================
# Web tetap jernih 720p, tetapi MJPEG tidak perlu 24/30 fps.
# 12-15 fps sudah cukup untuk preview dan lebih ringan untuk CPU.
# ============================================================
PREVIEW_FPS = float(os.getenv("PREVIEW_FPS", DEFAULT_PREVIEW_FPS))
PREVIEW_JPEG_QUALITY = int(os.getenv("PREVIEW_JPEG_QUALITY", "82"))

MAX_RAW_FRAMES_PER_ROUND = int(os.getenv("MAX_RAW_FRAMES_PER_ROUND", "220"))

# Prediksi tetap boleh jalan walau CPU hanya dapat sedikit frame.
MIN_RAW_FRAMES_FOR_PREDICT = int(os.getenv("MIN_RAW_FRAMES_FOR_PREDICT", "30"))

# Target frame mentah untuk mode camera_frames_105.
# 3.5 detik x 30 FPS = 105 frame.
RECORD_TARGET_RAW_FRAMES = int(os.getenv("RECORD_TARGET_RAW_FRAMES", str(SEQUENCE_LENGTH)))
RECORD_TARGET_RAW_FRAMES = max(30, min(RECORD_TARGET_RAW_FRAMES, SEQUENCE_LENGTH))

# Buffer kamera async.
CAMERA_FRAME_BUFFER_SECONDS = float(os.getenv("CAMERA_FRAME_BUFFER_SECONDS", "6.0"))
CAMERA_FRAME_BUFFER_MAX = int(
    os.getenv(
        "CAMERA_FRAME_BUFFER_MAX",
        str(max(180, int(CAMERA_REQUEST_FPS * CAMERA_FRAME_BUFFER_SECONDS))),
    )
)

CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.80"))
MARGIN_THRESHOLD = float(os.getenv("MARGIN_THRESHOLD", "0.25"))
TARGET_MATCH_CONFIDENCE_THRESHOLD = float(
    os.getenv("TARGET_MATCH_CONFIDENCE_THRESHOLD", "0.90")
)

# Threshold per task type:
# - static (abjad) biasanya butuh confidence/margin lebih ketat.
# - dynamic (angka, benda) sedikit lebih longgar karena variasi temporal lebih tinggi.
CONFIDENCE_THRESHOLD_STATIC = float(
    os.getenv("CONFIDENCE_THRESHOLD_STATIC", "0.90")
)
CONFIDENCE_THRESHOLD_DYNAMIC = float(
    os.getenv("CONFIDENCE_THRESHOLD_DYNAMIC", "0.75")
)
MARGIN_THRESHOLD_STATIC = float(
    os.getenv("MARGIN_THRESHOLD_STATIC", str(MARGIN_THRESHOLD))
)
MARGIN_THRESHOLD_DYNAMIC = float(
    os.getenv("MARGIN_THRESHOLD_DYNAMIC", str(MARGIN_THRESHOLD))
)
HAND_PRESENCE_THRESHOLD = float(os.getenv("HAND_PRESENCE_THRESHOLD", "0.85"))
REQUIRE_SHOULDERS_FOR_ACCEPTANCE = (
    os.getenv("REQUIRE_SHOULDERS_FOR_ACCEPTANCE", "0").strip().lower()
    in ("1", "true", "yes", "on")
)

# ============================================================
# SHOULDER VISIBILITY THRESHOLD
# ============================================================
# Dipakai untuk memastikan shoulder scale benar-benar berasal dari bahu valid,
# bukan fallback 1.0. Untuk awal debugging pakai 0.50.
# Kalau ingin lebih ketat, naikkan ke 0.70.
SHOULDER_VISIBILITY_THRESHOLD = float(
    os.getenv("SHOULDER_VISIBILITY_THRESHOLD", "0.40")
)
# ============================================================
# ============================================================
# MASTER MEMORY SWITCHES
# ============================================================
# PERSONAL_MEMORY_ENABLED:
# - membaca personal_memory/*.npz
# - jika 0, personal memory benar-benar mati dan tidak scan file
#
# PROCESSED_MEMORY_ENABLED:
# - membaca processed/<mode>/features/*.npy
# - jika 0, processed memory benar-benar mati dan tidak scan/cache
#
# CALIBRATION_FEATURE_ENABLED:
# - menampilkan tombol kalibrasi
# - mengizinkan simpan sample baru
# - jika 0, tombol hilang dan endpoint kalibrasi mati
# ============================================================

#PERFORMA2 
PERSONAL_MEMORY_ENABLED = (
    os.getenv("PERSONAL_MEMORY_ENABLED", "1").strip().lower()
    in ("1", "true", "yes", "on")
)

#PERFORMA3
PROCESSED_MEMORY_ENABLED = (
    os.getenv("PROCESSED_MEMORY_ENABLED", "1").strip().lower()
    in ("1", "true", "yes", "on")
)

# ============================================================
# PROCESSED MEMORY ACCEPTANCE SWITCH
# ============================================================
# PROCESSED_MEMORY_ENABLED:
# - boleh membaca processed dataset memory.
#
# USE_PROCESSED_MEMORY_FOR_ACCEPTANCE:
# - jika 1, processed memory boleh membuat jawaban accepted.
# - jika 0, processed memory hanya diagnostic, tidak ikut menentukan benar/salah.
#
# Untuk debug personal_memory murni, set default ini ke 0.
# ============================================================

USE_PROCESSED_MEMORY_FOR_ACCEPTANCE = (
    os.getenv("USE_PROCESSED_MEMORY_FOR_ACCEPTANCE", "0").strip().lower()
    in ("1", "true", "yes", "on")
)

#PERFORMA1
CALIBRATION_FEATURE_ENABLED = (
    os.getenv("CALIBRATION_FEATURE_ENABLED", "1").strip().lower()
    in ("1", "true", "yes", "on")
)

PERSONAL_MEMORY_DIR = Path(
    os.getenv("PERSONAL_MEMORY_DIR", str(BASE_DIR / "personal_memory"))
).resolve()

PERSONAL_MEMORY_MIN_PROTOTYPES = int(
    os.getenv("PERSONAL_MEMORY_MIN_PROTOTYPES", "1")
)

# Untuk dynamic gesture, 0.20 terlalu ketat.
# Kita pakai default 0.38, tetapi nanti tetap dicegah oleh nearest-class check.
PERSONAL_MEMORY_MAX_DISTANCE_STATIC = float(
    os.getenv("PERSONAL_MEMORY_MAX_DISTANCE_STATIC", "0.28")
)
PERSONAL_MEMORY_MAX_DISTANCE_DYNAMIC = float(
    os.getenv("PERSONAL_MEMORY_MAX_DISTANCE_DYNAMIC", "0.38")
)

# ============================================================
# BACKWARD-COMPATIBILITY ALIAS
# ============================================================
# Jangan hapus alias ini.
# Beberapa blok lama mungkin masih membaca PERSONAL_MEMORY_MAX_DISTANCE.
# Alias ini mencegah NameError saat proses transisi patch.
# Logic utama tetap memakai static/dynamic threshold.
# ============================================================
PERSONAL_MEMORY_MAX_DISTANCE = float(
    os.getenv(
        "PERSONAL_MEMORY_MAX_DISTANCE",
        str(PERSONAL_MEMORY_MAX_DISTANCE_DYNAMIC),
    )
)

PERSONAL_MEMORY_CONFIDENCE_FLOOR = float(
    os.getenv("PERSONAL_MEMORY_CONFIDENCE_FLOOR", "0.60")
)

PERSONAL_MEMORY_READ_MAX_FILES = max(
    50,
    int(os.getenv("PERSONAL_MEMORY_READ_MAX_FILES", "500")),
)

PERSONAL_MEMORY_MAX_FILES_PER_CLASS = max(
    20,
    int(os.getenv("PERSONAL_MEMORY_MAX_FILES_PER_CLASS", "300")),
)

# ============================================================
# PERSONAL MEMORY QUALITY GATE
# ============================================================
# Personal memory adalah "guru" untuk sistem.
# Jadi sample yang masuk harus lebih bersih daripada sample prediksi biasa.
#
# Catatan:
# - Minimal frame tetap 40 sesuai kebutuhan Anda.
# - Hand presence dinaikkan dari 0.40 ke 0.80 agar gesture tidak kepotong.
# - Shoulder ratio dinaikkan dari 0.0 ke 0.30 agar sample dengan tubuh/pose
#   terlalu buruk tidak masuk memory.
# - Jika kamera/dataset Anda sering gagal baca bahu, boleh turunkan ke 0.20.
# ============================================================

PERSONAL_MEMORY_MIN_RAW_FRAMES = int(
    os.getenv("PERSONAL_MEMORY_MIN_RAW_FRAMES", "40")
)

PERSONAL_MEMORY_MIN_HAND_PRESENCE = float(
    os.getenv("PERSONAL_MEMORY_MIN_HAND_PRESENCE", "0.80")
)

PERSONAL_MEMORY_MIN_SHOULDER_RATIO = float(
    os.getenv("PERSONAL_MEMORY_MIN_SHOULDER_RATIO", "0.30")
)

PERSONAL_MEMORY_REJECT_EMPTY_HANDS = (
    os.getenv("PERSONAL_MEMORY_REJECT_EMPTY_HANDS", "1").strip().lower()
    in ("1", "true", "yes", "on")
)


# Alias lama agar fungsi lama tidak error jika masih mereferensikan nama ini.
PROCESSED_CALIBRATION_ENABLED = PROCESSED_MEMORY_ENABLED

PROCESSED_CALIBRATION_MAX_DISTANCE = float(
    os.getenv("PROCESSED_CALIBRATION_MAX_DISTANCE", "0.22")
)

PROCESSED_CALIBRATION_MARGIN_TOLERANCE = float(
    os.getenv("PROCESSED_CALIBRATION_MARGIN_TOLERANCE", "0.025")
)

PROCESSED_CALIBRATION_MAX_SAMPLES_PER_CLASS = int(
    os.getenv("PROCESSED_CALIBRATION_MAX_SAMPLES_PER_CLASS", "24")
)

MP_DET_CONF = float(os.getenv("MP_DET_CONF", "0.60"))
MP_TRK_CONF = float(os.getenv("MP_TRK_CONF", "0.60"))
# [LITE MODEL] Pakai complexity 0 (Lite) agar CPU enteng saat proses 720p.
MP_MODEL_COMPLEXITY = 0

EPS = 1e-8


def _load_runtime_inference_profiles() -> Dict[str, Any]:
    path = BASE_DIR / "model" / "runtime_inference_profiles.json"
    obj = _read_json_any(path) if path.exists() else None
    if isinstance(obj, dict):
        profiles = obj.get("profiles")
        if isinstance(profiles, dict):
            return profiles
    return {}


# ============================================================
# FEATURE ORDER
# ============================================================
# Final feature order:
# right hand: 21 landmarks x 3 = 63
# left hand : 21 landmarks x 3 = 63
# lips      : 40 landmarks x 3 = 120
# upper pose: 6 landmarks x 3 = 18
# total     : 264

N_HAND_LM = 21
N_LIPS_LM = 40
N_POSE_LM = 6

HAND_VEC = N_HAND_LM * 3
HANDS_VEC = HAND_VEC * 2
LIPS_VEC = N_LIPS_LM * 3
POSE_VEC = N_POSE_LM * 3

RIGHT_HAND_SLICE = slice(0, 63)
LEFT_HAND_SLICE = slice(63, 126)
LIPS_SLICE = slice(126, 246)
POSE_SLICE = slice(246, 264)

LIPS_40_IDS = (
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375,
    291, 185, 40, 39, 37, 0, 267, 269, 270, 409,
    78, 95, 88, 178, 87, 14, 317, 402, 318, 324,
    308, 191, 80, 81, 82, 13, 312, 311, 310, 415,
)

UPPER_POSE_IDS = (11, 12, 13, 14, 15, 16)


# ============================================================
# MODEL REGISTRY
# ============================================================

MODEL_REGISTRY: Dict[str, str] = {
    "abjad": "model/abjad_best.keras",
    "angka": "model/angka_best.keras",
    "benda": "model/benda_best.keras",
}

_registry_env = os.getenv("MODEL_REGISTRY_JSON", "").strip()
if _registry_env:
    loaded_registry = json.loads(_registry_env)
    if isinstance(loaded_registry, dict) and loaded_registry:
        MODEL_REGISTRY = {
            str(k).strip().lower(): str(v).strip()
            for k, v in loaded_registry.items()
            if str(k).strip() and str(v).strip()
        }

DISPLAY_NAME_HINTS = {
    "abjad": "Abjad SIBI",
    "angka": "Angka SIBI",
    "benda": "Benda SIBI",
}

TASK_TYPE_HINTS = {
    "abjad": "static",
    "angka": "dynamic",
    "benda": "dynamic",
}

# ============================================================
# LABEL CONTRACT
# ============================================================
# Tidak boleh ada fallback label default.
# labels.json dari training wajib ada untuk setiap model.
#
# Alasan:
# - Model hanya mengeluarkan index kelas.
# - Index kelas harus dipetakan ke label sesuai urutan training.
# - Urutan asumsi manual seperti A-Z atau angka 1-100 bisa berbeda
#   dari LabelEncoder / class order saat training.
# ============================================================
DEFAULT_LABELS: Dict[str, List[str]] = {}


# ============================================================
# MODEL BUNDLE
# ============================================================

@dataclass
class ModelBundle:
    key: str
    display_name: str
    model_path: Path
    labels_path: Path
    scaler_path: Path
    feature_order_path: Path
    normalization_config_path: Path
    actions: List[str]
    model: Any
    scaler: Any
    feature_order: Dict[str, Any]
    normalization_config: Dict[str, Any]
    sequence_length: int
    input_dim: int
    num_classes: int

    def public_metadata(self) -> Dict[str, Any]:
        return {
            "key": self.key,
            "display_name": self.display_name,
            "actions": self.actions,
            "labels_source": "labels.json",
            "labels_path": str(self.labels_path),
            "sequence_length": self.sequence_length,
            "input_dim": self.input_dim,
            "num_classes": self.num_classes,
            "frame_width": FRAME_WIDTH,
            "frame_height": FRAME_HEIGHT,
            "duration_ms": RECORD_DURATION_MS,
            "transport": "backend_camera_mjpeg_preview",
            "backend": "flask_opencv_mediapipe_keras_cpu",
            # Artifact contract yang sudah divalidasi saat load model.
            "artifacts": {
                "model": str(self.model_path),
                "labels": str(self.labels_path),
                "scaler": str(self.scaler_path),
                "feature_order": str(self.feature_order_path),
                "normalization_config": str(self.normalization_config_path),
            },
            "artifact_contract_validated": True,
            "feature_order_contract": {
                "right_hand": [0, 63],
                "left_hand": [63, 126],
                "lips": [126, 246],
                "upper_pose": [246, 264],
                "feature_dim": FEATURE_DIM,
            },
        }


def _candidate_model_paths(path_spec: str, model_key: str) -> List[Path]:
    raw = Path(path_spec)
    candidates: List[Path] = []

    if raw.is_absolute():
        candidates.append(raw)
    else:
        candidates.extend(
            [
                BASE_DIR / raw,
                Path.cwd() / raw,
                BASE_DIR / "artifacts" / model_key / f"{model_key}_best.keras",
                BASE_DIR / "model" / f"{model_key}_best.keras",
                BASE_DIR / f"{model_key}_best.keras",
            ]
        )

    out: List[Path] = []
    seen = set()

    for p in candidates:
        key = str(p)
        if key not in seen:
            out.append(p)
            seen.add(key)

    return out


def _resolve_existing_model_path(path_spec: str, model_key: str) -> Path:
    for p in _candidate_model_paths(path_spec, model_key):
        if p.exists() and p.is_file():
            return p.resolve()

    checked = " | ".join(str(p) for p in _candidate_model_paths(path_spec, model_key))
    raise FileNotFoundError(
        f"Model untuk '{model_key}' tidak ditemukan. Dicek: {checked}"
    )


def _read_json_any(path: Path) -> Any:
    if not path.exists():
        return None

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


RUNTIME_INFERENCE_PROFILES: Dict[str, Any] = _load_runtime_inference_profiles()


def _read_json_required(path: Path, model_key: str, artifact_name: str) -> Dict[str, Any]:
    """
    Baca artifact JSON wajib.

    Untuk kontrak deployment, file seperti feature_order.json dan
    normalization_config.json tidak boleh optional. Jika tidak ada,
    backend harus gagal start agar tidak menjalankan model dengan
    preprocessing yang tidak bisa diverifikasi.
    """
    if not path.exists() or not path.is_file():
        raise RuntimeError(
            f"{artifact_name} untuk model '{model_key}' wajib ada: {path}. "
            "Backend tidak boleh start tanpa kontrak preprocessing yang valid."
        )

    obj = _read_json_any(path)

    if not isinstance(obj, dict):
        raise RuntimeError(
            f"{artifact_name} untuk model '{model_key}' harus berupa JSON object/dict: {path}"
        )

    return obj


def _resolve_artifact(model_path: Path, model_key: str, names: Sequence[str]) -> Path:
    candidates: List[Path] = []

    for name in names:
        candidates.append(model_path.with_name(name))
        candidates.append(BASE_DIR / "artifacts" / model_key / name)
        candidates.append(BASE_DIR / "model" / name)

    stem = model_path.stem
    base_stem = stem[:-5] if stem.endswith("_best") else stem

    for suffix in names:
        candidates.append(model_path.with_name(f"{base_stem}_{suffix}"))
        candidates.append(model_path.with_name(f"{model_key}_{suffix}"))
        candidates.append(BASE_DIR / "artifacts" / model_key / f"{model_key}_{suffix}")

    seen = set()
    unique: List[Path] = []

    for p in candidates:
        key = str(p)
        if key not in seen:
            unique.append(p)
            seen.add(key)

    for p in unique:
        if p.exists() and p.is_file():
            return p.resolve()

    return model_path.with_name(names[0])


EXPECTED_FEATURE_SLICES: Dict[str, Tuple[int, int]] = {
    "right_hand": (0, 63),
    "left_hand": (63, 126),
    "lips": (126, 246),
    "upper_pose": (246, 264),
}

FEATURE_SLICE_ALIASES: Dict[str, Tuple[str, ...]] = {
    "right_hand": (
        "right_hand",
        "right_hand_slice",
        "right",
        "right_hand_landmarks",
        "RIGHT_HAND_SLICE",
    ),
    "left_hand": (
        "left_hand",
        "left_hand_slice",
        "left",
        "left_hand_landmarks",
        "LEFT_HAND_SLICE",
    ),
    "lips": (
        "lips",
        "lips_slice",
        "mouth",
        "mouth_lips",
        "LIPS_SLICE",
    ),
    "upper_pose": (
        "upper_pose",
        "pose",
        "pose_slice",
        "upper_pose_slice",
        "UPPER_POSE_SLICE",
        "POSE_SLICE",
    ),
}


def _parse_slice_pair(value: Any) -> Optional[Tuple[int, int]]:
    """
    Terima beberapa format umum:
    - [0, 63]
    - {"start": 0, "end": 63}
    - {"slice": [0, 63]}
    - "0:63"
    """
    try:
        if isinstance(value, (list, tuple)) and len(value) == 2:
            return int(value[0]), int(value[1])

        if isinstance(value, dict):
            if "start" in value and "end" in value:
                return int(value["start"]), int(value["end"])

            if "from" in value and "to" in value:
                return int(value["from"]), int(value["to"])

            if "slice" in value:
                return _parse_slice_pair(value["slice"])

            if "range" in value:
                return _parse_slice_pair(value["range"])

        if isinstance(value, str) and ":" in value:
            left, right = value.split(":", 1)
            return int(left.strip()), int(right.strip())
    except Exception:
        return None

    return None


def _find_feature_slice(feature_order: Dict[str, Any], canonical_name: str) -> Optional[Tuple[int, int]]:
    """
    Cari slice fitur dari feature_order.json dengan beberapa kemungkinan struktur.
    Dibuat fleksibel agar bisa membaca format artifact lama maupun baru.
    """
    aliases = FEATURE_SLICE_ALIASES[canonical_name]

    # Format langsung:
    # {"right_hand": [0, 63], ...}
    for key in aliases:
        if key in feature_order:
            parsed = _parse_slice_pair(feature_order[key])
            if parsed is not None:
                return parsed

    # Format nested:
    # {"slices": {"right_hand": [0, 63], ...}}
    for parent_key in ("slices", "feature_slices", "feature_order", "segments"):
        nested = feature_order.get(parent_key)

        if isinstance(nested, dict):
            for key in aliases:
                if key in nested:
                    parsed = _parse_slice_pair(nested[key])
                    if parsed is not None:
                        return parsed

    return None


def _validate_feature_order_required(
    feature_order_path: Path,
    model_key: str,
    input_dim: int,
) -> Dict[str, Any]:
    feature_order = _read_json_required(
        feature_order_path,
        model_key,
        "feature_order.json",
    )

    if input_dim != FEATURE_DIM:
        raise RuntimeError(
            f"Input dim model '{model_key}' tidak sesuai FEATURE_DIM: "
            f"model={input_dim}, expected={FEATURE_DIM}"
        )

    # Validasi total dim jika field tersedia.
    for key in ("feature_dim", "input_dim", "total_dim", "num_features"):
        if key in feature_order:
            actual_dim = int(feature_order[key])
            if actual_dim != FEATURE_DIM:
                raise RuntimeError(
                    f"feature_order.json model '{model_key}' memiliki {key}={actual_dim}, "
                    f"expected={FEATURE_DIM}. File: {feature_order_path}"
                )

    # Validasi slice wajib.
    for canonical_name, expected_pair in EXPECTED_FEATURE_SLICES.items():
        actual_pair = _find_feature_slice(feature_order, canonical_name)

        if actual_pair is None:
            raise RuntimeError(
                f"feature_order.json model '{model_key}' tidak memiliki slice '{canonical_name}'. "
                f"Expected {canonical_name}={list(expected_pair)}. File: {feature_order_path}"
            )

        if tuple(actual_pair) != tuple(expected_pair):
            raise RuntimeError(
                f"feature_order.json model '{model_key}' salah untuk '{canonical_name}': "
                f"actual={list(actual_pair)}, expected={list(expected_pair)}. "
                f"File: {feature_order_path}"
            )

    return feature_order


def _norm_text(x: Any) -> str:
    return str(x or "").strip().lower().replace("-", "_").replace(" ", "_")


def _get_any_key(obj: Dict[str, Any], keys: Sequence[str], default: Any = None) -> Any:
    for key in keys:
        if key in obj:
            return obj[key]
    return default


def _validate_normalization_config_required(
    normalization_config_path: Path,
    model_key: str,
) -> Dict[str, Any]:
    """
    Validasi kontrak normalisasi agar webdeploy tidak menjalankan model
    dengan preprocessing yang berbeda dari training.
    """
    cfg = _read_json_required(
        normalization_config_path,
        model_key,
        "normalization_config.json",
    )

    # Field ini fleksibel. Jika artifact lama belum punya field tertentu,
    # kita beri error yang jelas agar artifact training diperbarui.
    feature_dim = _get_any_key(cfg, ("feature_dim", "input_dim", "num_features"), None)
    sequence_length = _get_any_key(cfg, ("sequence_length", "seq_len", "frames"), None)

    if feature_dim is not None and int(feature_dim) != FEATURE_DIM:
        raise RuntimeError(
            f"normalization_config.json model '{model_key}' feature_dim={feature_dim}, "
            f"expected={FEATURE_DIM}. File: {normalization_config_path}"
        )

    if sequence_length is not None and int(sequence_length) != SEQUENCE_LENGTH:
        raise RuntimeError(
            f"normalization_config.json model '{model_key}' sequence_length={sequence_length}, "
            f"expected={SEQUENCE_LENGTH}. File: {normalization_config_path}"
        )

    right_hand_origin = _norm_text(
        _get_any_key(cfg, ("right_hand_origin", "right_hand_reference", "right_hand_center"), "")
    )
    left_hand_origin = _norm_text(
        _get_any_key(cfg, ("left_hand_origin", "left_hand_reference", "left_hand_center"), "")
    )
    lips_origin = _norm_text(
        _get_any_key(cfg, ("lips_origin", "mouth_origin", "lips_reference", "mouth_reference"), "")
    )
    pose_origin = _norm_text(
        _get_any_key(cfg, ("pose_origin", "body_origin", "pose_reference", "body_reference"), "")
    )
    scale_method = _norm_text(
        _get_any_key(cfg, ("scale_method", "body_scale", "scale_reference", "normalization_scale"), "")
    )

    # Kontrak minimal yang harus cocok dengan api.py.
    # Jika file Anda memakai nama lain, ubah artifact normalization_config.json,
    # bukan melemahkan validasi backend.
    expected = {
        "right_hand_origin": ("wrist", "right_wrist", "landmark_0", "wrist_0"),
        "left_hand_origin": ("wrist", "left_wrist", "landmark_0", "wrist_0"),
        "lips_origin": ("mouth_center", "lips_center", "mean_lips", "valid_lips_center"),
        "pose_origin": ("mid_shoulder", "shoulder_center", "mid_shoulders"),
        "scale_method": (
            "shoulder_distance",
            "per_frame_shoulder_distance",
            "shoulder_width",
            "left_right_shoulder_distance",
        ),
    }

    checks = {
        "right_hand_origin": right_hand_origin,
        "left_hand_origin": left_hand_origin,
        "lips_origin": lips_origin,
        "pose_origin": pose_origin,
        "scale_method": scale_method,
    }

    for key, actual in checks.items():
        if not actual:
            raise RuntimeError(
                f"normalization_config.json model '{model_key}' belum memiliki field '{key}'. "
                f"File: {normalization_config_path}"
            )

        if actual not in expected[key]:
            raise RuntimeError(
                f"normalization_config.json model '{model_key}' tidak sesuai untuk '{key}': "
                f"actual='{actual}', expected one of={list(expected[key])}. "
                f"File: {normalization_config_path}"
            )

    return cfg


def _infer_model_shape(model: Any) -> Tuple[int, int, int]:
    input_shape = model.input_shape[0] if isinstance(model.input_shape, list) else model.input_shape
    output_shape = model.output_shape[0] if isinstance(model.output_shape, list) else model.output_shape

    if not isinstance(input_shape, tuple) or len(input_shape) < 3:
        raise RuntimeError(f"Input shape model tidak valid: {input_shape}")

    if not isinstance(output_shape, tuple) or output_shape[-1] is None:
        raise RuntimeError(f"Output shape model tidak valid: {output_shape}")

    seq_len = int(input_shape[-2] or SEQUENCE_LENGTH)
    input_dim = int(input_shape[-1] or FEATURE_DIM)
    num_classes = int(output_shape[-1])

    return seq_len, input_dim, num_classes


def _load_actions_required(model_key: str, labels_path: Path, num_classes: int) -> List[str]:
    """
    Load label/actions wajib dari labels.json training artifact.

    Kontrak keras:
    - labels.json wajib ada.
    - Tidak boleh fallback DEFAULT_LABELS.
    - Tidak boleh fallback Class_0.
    - Jumlah label harus sama dengan output model.
    - Urutan label harus berasal dari training artifact.
    """
    if not labels_path.exists() or not labels_path.is_file():
        raise RuntimeError(
            f"labels.json untuk model '{model_key}' wajib ada: {labels_path}. "
            "Backend tidak boleh membuat label default karena urutan index kelas "
            "harus sama persis dengan training."
        )

    obj = _read_json_any(labels_path)
    actions: List[str] = []

    if isinstance(obj, list):
        actions = [str(x).strip() for x in obj]

    elif isinstance(obj, dict):
        # Format umum:
        # {"labels": [...]}
        # {"actions": [...]}
        # {"classes": [...]}
        for key in ("labels", "actions", "classes"):
            arr = obj.get(key)
            if isinstance(arr, list) and arr:
                actions = [str(x).strip() for x in arr]
                break

        # Format alternatif:
        # {"id_to_label": {"0": "A", "1": "B", ...}}
        # Wajib urut berdasarkan index 0..num_classes-1.
        if not actions:
            id_to_label = obj.get("id_to_label")

            if isinstance(id_to_label, dict) and id_to_label:
                missing = [
                    str(i)
                    for i in range(num_classes)
                    if str(i) not in id_to_label
                ]

                if missing:
                    raise RuntimeError(
                        f"labels.json model '{model_key}' memiliki id_to_label tidak lengkap. "
                        f"Missing index={missing}. File: {labels_path}"
                    )

                actions = [
                    str(id_to_label[str(i)]).strip()
                    for i in range(num_classes)
                ]

        # Format alternatif:
        # {"label_to_id": {"A": 0, "B": 1, ...}}
        # Dibalik menjadi id_to_label berdasarkan value index.
        if not actions:
            label_to_id = obj.get("label_to_id")

            if isinstance(label_to_id, dict) and label_to_id:
                pairs = []

                for label, idx in label_to_id.items():
                    try:
                        pairs.append((int(idx), str(label).strip()))
                    except Exception:
                        raise RuntimeError(
                            f"labels.json model '{model_key}' memiliki label_to_id invalid: "
                            f"{label!r}: {idx!r}. File: {labels_path}"
                        )

                pairs = sorted(pairs, key=lambda x: x[0])

                expected_idxs = list(range(num_classes))
                actual_idxs = [idx for idx, _ in pairs]

                if actual_idxs != expected_idxs:
                    raise RuntimeError(
                        f"labels.json model '{model_key}' memiliki label_to_id index tidak berurutan. "
                        f"actual={actual_idxs}, expected={expected_idxs}. File: {labels_path}"
                    )

                actions = [label for _, label in pairs]

    else:
        raise RuntimeError(
            f"labels.json untuk model '{model_key}' formatnya tidak valid. "
            f"Harus list atau object/dict. File: {labels_path}"
        )

    # Bersihkan label kosong.
    if not actions:
        raise RuntimeError(
            f"labels.json untuk model '{model_key}' tidak berisi label/actions. "
            f"File: {labels_path}"
        )

    empty_idxs = [i for i, label in enumerate(actions) if not str(label).strip()]
    if empty_idxs:
        raise RuntimeError(
            f"labels.json model '{model_key}' memiliki label kosong pada index={empty_idxs}. "
            f"File: {labels_path}"
        )

    if len(actions) != num_classes:
        raise RuntimeError(
            f"Jumlah label model '{model_key}' tidak sesuai: "
            f"labels={len(actions)}, output_model={num_classes}. "
            f"File: {labels_path}"
        )

    # Cegah duplikat label, karena evaluasi target vs prediksi bisa kacau.
    seen = set()
    duplicates = []

    for label in actions:
        key = str(label).strip().lower()
        if key in seen:
            duplicates.append(label)
        seen.add(key)

    if duplicates:
        raise RuntimeError(
            f"labels.json model '{model_key}' memiliki label duplikat: {duplicates}. "
            f"File: {labels_path}"
        )

    return actions


def _load_scaler_required(scaler_path: Path, model_key: str) -> Any:
    if not scaler_path.exists():
        raise RuntimeError(
            f"scaler.pkl untuk model '{model_key}' wajib ada: {scaler_path}. "
            "Tanpa scaler, distribusi input live tidak sama dengan training."
        )

    with open(scaler_path, "rb") as f:
        return pickle.load(f)


def load_bundle(model_key: str, path_spec: str) -> ModelBundle:
    model_path = _resolve_existing_model_path(path_spec, model_key)

    labels_path = _resolve_artifact(
        model_path,
        model_key,
        ("labels.json",),
    )

    scaler_path = _resolve_artifact(
        model_path,
        model_key,
        ("scaler.pkl",),
    )
    feature_order_path = _resolve_artifact(
        model_path,
        model_key,
        ("feature_order.json",),
    )
    normalization_config_path = _resolve_artifact(
        model_path,
        model_key,
        ("normalization_config.json",),
    )

    model = tf.keras.models.load_model(str(model_path), compile=False)

    seq_len, input_dim, num_classes = _infer_model_shape(model)

    if seq_len != SEQUENCE_LENGTH or input_dim != FEATURE_DIM:
        raise RuntimeError(
            f"Model '{model_key}' tidak sesuai kontrak. "
            f"Dapat input=({seq_len}, {input_dim}), "
            f"expected=({SEQUENCE_LENGTH}, {FEATURE_DIM})."
        )

    actions = _load_actions_required(model_key, labels_path, num_classes)
    scaler = _load_scaler_required(scaler_path, model_key)

    # ========================================================
    # PREPROCESSING ARTIFACT CONTRACT VALIDATION
    # ========================================================
    # Wajib gagal keras jika artifact tidak ada atau tidak cocok.
    # Shape 105x264 saja tidak cukup untuk menjamin input model benar.
    # ========================================================
    feature_order = _validate_feature_order_required(
        feature_order_path=feature_order_path,
        model_key=model_key,
        input_dim=input_dim,
    )
    normalization_config = _validate_normalization_config_required(
        normalization_config_path=normalization_config_path,
        model_key=model_key,
    )

    return ModelBundle(
        key=model_key,
        display_name=DISPLAY_NAME_HINTS.get(model_key, model_key.title()),
        model_path=model_path,
        labels_path=labels_path,
        scaler_path=scaler_path,
        feature_order_path=feature_order_path,
        normalization_config_path=normalization_config_path,
        actions=actions,
        model=model,
        scaler=scaler,
        feature_order=feature_order,
        normalization_config=normalization_config,
        sequence_length=seq_len,
        input_dim=input_dim,
        num_classes=num_classes,
    )


def load_all_models() -> Dict[str, ModelBundle]:
    bundles: Dict[str, ModelBundle] = {}

    print("Loading SIBIGO Flask Camera Pipeline V2 models...")

    for key, path_spec in MODEL_REGISTRY.items():
        key = str(key).strip().lower()

        try:
            bundle = load_bundle(key, path_spec)
            bundles[key] = bundle

            print(
                f"OK [{key}] "
                f"seq={bundle.sequence_length} "
                f"input={bundle.input_dim} "
                f"classes={bundle.num_classes} "
                f"labels=loaded_from_artifact "
                f"scaler=loaded "
                f"feature_order=validated "
                f"normalization=validated"
            )

        except Exception as exc:
            print(f"FAILED [{key}] {exc}")

    if not bundles:
        raise RuntimeError(
            "Tidak ada model yang berhasil dimuat. "
            "Pastikan .keras, labels.json, scaler.pkl, "
            "feature_order.json, dan normalization_config.json tersedia."
        )

    return bundles


BUNDLES = load_all_models()


def task_type_for_mode(mode: str) -> str:
    return TASK_TYPE_HINTS.get(str(mode or "").strip().lower(), "dynamic")


# ============================================================
# LOW-LEVEL FEATURE HELPERS
# ============================================================

def _vector_present(vec: np.ndarray, eps: float = EPS) -> bool:
    return bool(vec is not None and np.any(np.abs(vec) > eps))


def _safe_landmarks_to_np(landmarks, expected_points: int) -> np.ndarray:
    expected_len = expected_points * 3

    if landmarks is None or not hasattr(landmarks, "landmark"):
        return np.zeros((expected_len,), dtype=np.float32)

    out = np.zeros((expected_points, 3), dtype=np.float32)

    for i, lm in enumerate(landmarks.landmark[:expected_points]):
        out[i] = [
            float(getattr(lm, "x", 0.0)),
            float(getattr(lm, "y", 0.0)),
            float(getattr(lm, "z", 0.0)),
        ]

    return out.reshape(-1)


def _selected_landmarks_to_np(landmarks, selected_ids: Sequence[int]) -> np.ndarray:
    out = np.zeros((len(selected_ids), 3), dtype=np.float32)

    if landmarks is None or not hasattr(landmarks, "landmark"):
        return out.reshape(-1)

    lm_list = landmarks.landmark

    for out_i, idx in enumerate(selected_ids):
        if 0 <= idx < len(lm_list):
            lm = lm_list[idx]
            out[out_i] = [
                float(getattr(lm, "x", 0.0)),
                float(getattr(lm, "y", 0.0)),
                float(getattr(lm, "z", 0.0)),
            ]

    return out.reshape(-1)


def extract_holistic_raw_264(results_holistic) -> np.ndarray:
    rh = _safe_landmarks_to_np(
        getattr(results_holistic, "right_hand_landmarks", None),
        N_HAND_LM,
    )

    lh = _safe_landmarks_to_np(
        getattr(results_holistic, "left_hand_landmarks", None),
        N_HAND_LM,
    )

    lips = _selected_landmarks_to_np(
        getattr(results_holistic, "face_landmarks", None),
        LIPS_40_IDS,
    )

    pose = _selected_landmarks_to_np(
        getattr(results_holistic, "pose_landmarks", None),
        UPPER_POSE_IDS,
    )

    return np.concatenate([rh, lh, lips, pose], axis=0).astype(np.float32)


def extract_hands_fallback_126(results_hands) -> np.ndarray:
    rh = np.zeros((HAND_VEC,), dtype=np.float32)
    lh = np.zeros((HAND_VEC,), dtype=np.float32)

    hand_lms = getattr(results_hands, "multi_hand_landmarks", None)
    hand_lr = getattr(results_hands, "multi_handedness", None)

    if not hand_lms:
        return np.concatenate([rh, lh], axis=0).astype(np.float32)

    for idx, lms in enumerate(hand_lms[:2]):
        label = None

        if hand_lr and idx < len(hand_lr):
            try:
                label = hand_lr[idx].classification[0].label
            except Exception:
                label = None

        vec = _safe_landmarks_to_np(lms, N_HAND_LM)

        if label == "Right":
            rh = vec
        elif label == "Left":
            lh = vec
        elif not _vector_present(rh):
            rh = vec
        elif not _vector_present(lh):
            lh = vec

    return np.concatenate([rh, lh], axis=0).astype(np.float32)


def merge_hybrid_raw_264(results_holistic, results_hands=None) -> np.ndarray:
    base = extract_holistic_raw_264(results_holistic)

    if results_hands is None:
        return base.astype(np.float32)

    fallback = extract_hands_fallback_126(results_hands)

    if not _vector_present(base[RIGHT_HAND_SLICE]) and _vector_present(fallback[RIGHT_HAND_SLICE]):
        base[RIGHT_HAND_SLICE] = fallback[RIGHT_HAND_SLICE]

    if not _vector_present(base[LEFT_HAND_SLICE]) and _vector_present(fallback[LEFT_HAND_SLICE]):
        base[LEFT_HAND_SLICE] = fallback[LEFT_HAND_SLICE]

    return base.astype(np.float32)


def _reshape_points(vec: np.ndarray, n_points: int) -> np.ndarray:
    return np.asarray(vec, dtype=np.float32).reshape(n_points, 3)


def _compute_shoulder_scale(pose_vec: np.ndarray) -> Tuple[float, bool]:
    pose = _reshape_points(pose_vec, N_POSE_LM)

    left_shoulder = pose[0]
    right_shoulder = pose[1]

    if not (_vector_present(left_shoulder) and _vector_present(right_shoulder)):
        return 1.0, False

    dist = float(np.linalg.norm(left_shoulder[:2] - right_shoulder[:2]))

    if dist < EPS:
        return 1.0, False

    return dist, True


def shoulder_validity_ratio_from_raw_frames(raw_frames: List[np.ndarray]) -> Tuple[float, List[float]]:
    """
    Hitung rasio frame yang punya bahu kiri dan kanan valid.

    Penting:
    - Dihitung dari raw_frames SEBELUM fill_missing_landmarks().
    - Jangan hitung dari frame hasil interpolation, karena bahu yang hilang
      bisa tampak valid setelah diisi.
    - Fallback scale 1.0 dari _compute_shoulder_scale(..., False)
      tidak boleh dianggap valid.
    """
    if not raw_frames:
        return 0.0, []

    valid_scales: List[float] = []
    valid_count = 0

    for frame in raw_frames:
        frame = np.asarray(frame, dtype=np.float32).reshape(FEATURE_DIM)
        scale, is_valid = _compute_shoulder_scale(frame[POSE_SLICE])

        if is_valid and scale > EPS:
            valid_count += 1
            valid_scales.append(float(scale))

    ratio = valid_count / max(len(raw_frames), 1)

    return float(ratio), valid_scales


def _valid_points(points: np.ndarray) -> np.ndarray:
    """
    Ambil hanya titik landmark yang benar-benar terdeteksi.

    Titik nol dianggap missing karena di pipeline ini landmark yang tidak ada
    direpresentasikan sebagai 0.0. Ini penting agar center lips/pose tidak
    tertarik ke (0, 0, 0) saat sebagian landmark hilang.
    """
    points = np.asarray(points, dtype=np.float32)

    if points.ndim != 2 or points.shape[-1] != 3:
        return np.zeros((0, 3), dtype=np.float32)

    mask = np.any(np.abs(points) > EPS, axis=1)
    return points[mask]


def _center_of_valid_points(points: np.ndarray) -> np.ndarray:
    """
    Center dari titik valid saja.
    Jika tidak ada titik valid, kembalikan nol.
    """
    valid = _valid_points(points)

    if len(valid) == 0:
        return np.zeros((3,), dtype=np.float32)

    return np.mean(valid, axis=0).astype(np.float32)


def normalize_feature_vector_264(
    raw_vec: np.ndarray,
    forced_scale: Optional[float] = None,
) -> np.ndarray:
    """
    Normalisasi fitur 264 dimensi agar kontrak training dan inference sama.

    Urutan fitur:
    - right hand : 0:63
    - left hand  : 63:126
    - lips       : 126:246
    - upper pose : 246:264

    Kontrak normalisasi:
    - right hand relatif terhadap wrist kanan, yaitu landmark tangan index 0.
    - left hand relatif terhadap wrist kiri, yaitu landmark tangan index 0.
    - lips relatif terhadap rata-rata 40 titik bibir, sama seperti notebook.
    - pose relatif terhadap mid-shoulder jika bahu valid.
    - skala default memakai shoulder distance per frame.
    - forced_scale hanya untuk eksperimen, bukan jalur utama.
    """
    raw_vec = np.asarray(raw_vec, dtype=np.float32).reshape(FEATURE_DIM)

    rh_vec = raw_vec[RIGHT_HAND_SLICE].copy()
    lh_vec = raw_vec[LEFT_HAND_SLICE].copy()
    lips_vec = raw_vec[LIPS_SLICE].copy()
    pose_vec = raw_vec[POSE_SLICE].copy()

    rh = _reshape_points(rh_vec, N_HAND_LM)
    lh = _reshape_points(lh_vec, N_HAND_LM)
    lips = _reshape_points(lips_vec, N_LIPS_LM)
    pose = _reshape_points(pose_vec, N_POSE_LM)

    # ========================================================
    # Scale harus sama dengan training.
    # Default: scale per frame dari jarak bahu.
    # Jangan paksa semua frame memakai skala median satu ronde,
    # karena itu mengubah distribusi temporal dibanding training.
    # ========================================================
    if forced_scale is not None:
        scale = float(forced_scale)
        scale_valid = True
    else:
        scale, scale_valid = _compute_shoulder_scale(pose_vec)

    scale = max(float(scale), EPS)

    # Right hand: relatif terhadap wrist kanan.
    if _vector_present(rh_vec):
        wrist = rh[0].copy()
        rh = (rh - wrist) / scale
    else:
        rh = np.zeros_like(rh)

    # Left hand: relatif terhadap wrist kiri.
    if _vector_present(lh_vec):
        wrist = lh[0].copy()
        lh = (lh - wrist) / scale
    else:
        lh = np.zeros_like(lh)

    # Notebook training memakai mean semua 40 titik lips.
    if _vector_present(lips_vec):
        # [FIX] Filter titik nol agar tidak menarik center ke origin.
        mouth_center = _center_of_valid_points(lips)
        lips = (lips - mouth_center) / scale
    else:
        lips = np.zeros_like(lips)

    # Pose: relatif terhadap mid-shoulder jika bahu valid.
    if _vector_present(pose_vec):
        left_shoulder = pose[0]
        right_shoulder = pose[1]

        if _vector_present(left_shoulder) and _vector_present(right_shoulder):
            pose_center = (left_shoulder + right_shoulder) / 2.0
        else:
            pose_center = _center_of_valid_points(pose)

        pose = (pose - pose_center) / scale
    else:
        pose = np.zeros_like(pose)

    out = np.concatenate(
        [
            rh.reshape(-1),
            lh.reshape(-1),
            lips.reshape(-1),
            pose.reshape(-1),
        ],
        axis=0,
    )

    return np.nan_to_num(
        out,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    ).astype(np.float32)


# ============================================================
# STABLE HAND DETECTION
# ============================================================

def hand_box_from_raw_264(raw_vec: np.ndarray) -> Optional[Dict[str, float]]:
    raw_vec = np.asarray(raw_vec, dtype=np.float32).reshape(FEATURE_DIM)

    points: List[np.ndarray] = []

    for seg_slice in (RIGHT_HAND_SLICE, LEFT_HAND_SLICE):
        seg = raw_vec[seg_slice]

        if not _vector_present(seg):
            continue

        pts = seg.reshape(-1, 3)

        valid = pts[np.any(np.abs(pts) > EPS, axis=1)]

        if len(valid):
            points.append(valid)

    if not points:
        return None

    pts_all = np.concatenate(points, axis=0)

    xs = pts_all[:, 0]
    ys = pts_all[:, 1]

    min_x = float(np.clip(np.min(xs), 0.0, 1.0))
    min_y = float(np.clip(np.min(ys), 0.0, 1.0))
    max_x = float(np.clip(np.max(xs), 0.0, 1.0))
    max_y = float(np.clip(np.max(ys), 0.0, 1.0))

    width = max(0.0, max_x - min_x)
    height = max(0.0, max_y - min_y)
    area = width * height

    return {
        "min_x": min_x,
        "min_y": min_y,
        "max_x": max_x,
        "max_y": max_y,
        "width": width,
        "height": height,
        "area": area,
        "center_x": (min_x + max_x) / 2.0,
        "center_y": (min_y + max_y) / 2.0,
    }


def is_hand_box_stable(
    prev_box: Optional[Dict[str, float]],
    curr_box: Optional[Dict[str, float]],
) -> bool:
    if curr_box is None:
        return False

    area = float(curr_box["area"])

    if area < 0.010:
        return False

    if area > 0.85:
        return False

    if prev_box is None:
        return True

    center_delta = float(
        np.hypot(
            curr_box["center_x"] - prev_box["center_x"],
            curr_box["center_y"] - prev_box["center_y"],
        )
    )

    area_delta_ratio = abs(area - float(prev_box["area"])) / max(float(prev_box["area"]), EPS)

    return center_delta <= 0.055 and area_delta_ratio <= 0.45


# ============================================================
# SEQUENCE BUILDER 105x264
# ============================================================

def hand_presence_ratio(seq: np.ndarray) -> float:
    if seq.size == 0:
        return 0.0

    right = np.any(np.abs(seq[:, RIGHT_HAND_SLICE]) > EPS, axis=1)
    left = np.any(np.abs(seq[:, LEFT_HAND_SLICE]) > EPS, axis=1)

    return float(np.mean(np.logical_or(right, left)))


def _segment_valid(seg: np.ndarray) -> np.ndarray:
    return np.any(np.abs(seg) > EPS, axis=1)


def interpolate_segment_all_gaps(seq: np.ndarray, seg_slice: slice) -> np.ndarray:
    out = np.asarray(seq, dtype=np.float32).copy()
    seg = out[:, seg_slice].copy()
    t = seg.shape[0]

    valid = _segment_valid(seg)
    if valid.sum() == 0:
        return out

    first_idx = int(np.argmax(valid))
    last_idx = int(t - 1 - np.argmax(valid[::-1]))

    seg[:first_idx] = seg[first_idx]
    seg[last_idx + 1:] = seg[last_idx]

    valid = _segment_valid(seg)
    i = first_idx
    while i <= last_idx:
        if valid[i]:
            i += 1
            continue

        j = i
        while j <= last_idx and not valid[j]:
            j += 1

        left = i - 1
        right = j

        if left >= 0 and right < t and valid[left] and valid[right]:
            gap_len = right - i
            for k in range(gap_len):
                ratio = (k + 1) / float(gap_len + 1)
                seg[i + k] = (1.0 - ratio) * seg[left] + ratio * seg[right]

        i = j

    out[:, seg_slice] = seg
    return out


def smooth_segment_ema(seq: np.ndarray, seg_slice: slice, alpha: float) -> np.ndarray:
    if alpha <= 0.0 or alpha >= 1.0:
        return np.asarray(seq, dtype=np.float32)

    out = np.asarray(seq, dtype=np.float32).copy()
    seg = out[:, seg_slice].copy()
    valid = _segment_valid(seg)

    prev = None
    for t in range(seg.shape[0]):
        if not valid[t]:
            prev = None
            continue

        if prev is None:
            prev = seg[t].copy()
        else:
            prev = alpha * seg[t] + (1.0 - alpha) * prev
            seg[t] = prev

    out[:, seg_slice] = seg
    return out


def rescue_sequence_264(seq: np.ndarray) -> np.ndarray:
    out = np.nan_to_num(
        np.asarray(seq, dtype=np.float32).copy(),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    ).astype(np.float32)

    segments = (RIGHT_HAND_SLICE, LEFT_HAND_SLICE, LIPS_SLICE, POSE_SLICE)

    if FILL_ALL_GAPS:
        for seg_slice in segments:
            out = interpolate_segment_all_gaps(out, seg_slice)

    if ENABLE_EMA_SMOOTHING and 0.0 < SMOOTH_ALPHA < 1.0:
        for seg_slice in segments:
            out = smooth_segment_ema(out, seg_slice, SMOOTH_ALPHA)

    return np.nan_to_num(
        out,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    ).astype(np.float32)


def _group_motion_vectorized(seq: np.ndarray, seg_slice: slice) -> np.ndarray:
    t = int(seq.shape[0])
    motion = np.zeros((t,), dtype=np.float32)

    if t <= 1:
        return motion

    pts = seq[:, seg_slice].reshape(t, -1, 3)
    prev = pts[:-1]
    curr = pts[1:]

    valid_prev = np.any(np.abs(prev) > EPS, axis=2)
    valid_curr = np.any(np.abs(curr) > EPS, axis=2)
    valid = valid_prev & valid_curr

    dist = np.linalg.norm(curr - prev, axis=2)
    dist = np.where(valid, dist, 0.0)
    motion[1:] = dist.sum(axis=1).astype(np.float32)

    return motion


def compute_motion_arrays(seq: np.ndarray) -> Dict[str, np.ndarray]:
    right_motion = _group_motion_vectorized(seq, RIGHT_HAND_SLICE)
    left_motion = _group_motion_vectorized(seq, LEFT_HAND_SLICE)
    lips_motion = _group_motion_vectorized(seq, LIPS_SLICE)
    pose_motion = _group_motion_vectorized(seq, POSE_SLICE)

    hand_motion = right_motion + left_motion
    weighted_motion = (
        HAND_MOTION_WEIGHT * hand_motion
        + LIPS_MOTION_WEIGHT * lips_motion
        + POSE_MOTION_WEIGHT * pose_motion
    ).astype(np.float32)

    return {
        "hand_motion": hand_motion.astype(np.float32),
        "lips_motion": lips_motion.astype(np.float32),
        "pose_motion": pose_motion.astype(np.float32),
        "weighted_motion": weighted_motion.astype(np.float32),
    }


def _window_sum(csum: np.ndarray, start: int, length: int) -> float:
    end = start + length
    return float(csum[end] - csum[start])


def _frame_shoulder_presence_score(frame: np.ndarray) -> float:
    frame = np.asarray(frame, dtype=np.float32).reshape(FEATURE_DIM)
    pose = _reshape_points(frame[POSE_SLICE], N_POSE_LM)

    left_shoulder = pose[0]
    right_shoulder = pose[1]

    return 1.0 if (_vector_present(left_shoulder) and _vector_present(right_shoulder)) else 0.0


def _frame_empty_score(frame: np.ndarray) -> float:
    frame = np.asarray(frame, dtype=np.float32).reshape(FEATURE_DIM)

    hand_ok = bool(
        _vector_present(frame[RIGHT_HAND_SLICE])
        or _vector_present(frame[LEFT_HAND_SLICE])
    )
    pose_ok = bool(_vector_present(frame[POSE_SLICE]))

    return 0.0 if (hand_ok or pose_ok) else 1.0


def _safe_norm01(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)

    if values.size == 0:
        return values

    vmin = float(np.min(values))
    vmax = float(np.max(values))

    if not np.isfinite(vmin) or not np.isfinite(vmax) or abs(vmax - vmin) < EPS:
        return np.zeros_like(values, dtype=np.float32)

    return ((values - vmin) / (vmax - vmin + EPS)).astype(np.float32)


def select_motion_window(
    seq: np.ndarray,
    window_size: int = SEQUENCE_LENGTH,
    stride: int = SLIDING_STRIDE,
    return_info: bool = False,
    task_type: str = "dynamic",
):
    """
    Window selection final:
    - static  : pilih window paling stabil dengan tangan terlihat.
    - dynamic : pilih window dengan motion, hand presence, shoulder presence,
                dan penalti frame kosong.

    Ini mengganti versi lama yang memakai kwargs tidak valid dan best_score
    belum diinisialisasi.
    """
    seq = np.asarray(seq, dtype=np.float32)
    t = int(seq.shape[0])
    task_type = str(task_type or "dynamic").strip().lower()

    if t <= window_size:
        info = {
            "dynamic_window_start": 0,
            "dynamic_window_end": int(t),
            "dynamic_window_score": 0.0,
            "dynamic_window_motion_score": 0.0,
            "dynamic_window_raw_motion_score": 0.0,
            "dynamic_window_hand_score": float(hand_presence_ratio(seq)) if t > 0 else 0.0,
            "dynamic_window_shoulder_score": None,
            "dynamic_window_empty_penalty": None,
            "dynamic_window_policy": "no_crop_t_le_window",
            "dynamic_window_task_type": task_type,
        }
        return (seq.astype(np.float32), info) if return_info else seq.astype(np.float32)

    stride = max(1, int(stride))
    starts = list(range(0, t - window_size + 1, stride))
    last_start = t - window_size

    if not starts or starts[-1] != last_start:
        starts.append(last_start)

    motion = compute_motion_arrays(seq)

    hand_presence_per_frame = np.logical_or(
        np.any(np.abs(seq[:, RIGHT_HAND_SLICE]) > EPS, axis=1),
        np.any(np.abs(seq[:, LEFT_HAND_SLICE]) > EPS, axis=1),
    ).astype(np.float32)

    shoulder_presence_per_frame = np.asarray(
        [_frame_shoulder_presence_score(seq[i]) for i in range(t)],
        dtype=np.float32,
    )

    empty_per_frame = np.asarray(
        [_frame_empty_score(seq[i]) for i in range(t)],
        dtype=np.float32,
    )

    csum_weighted = np.concatenate([[0.0], np.cumsum(motion["weighted_motion"], dtype=np.float64)])
    csum_presence = np.concatenate([[0.0], np.cumsum(hand_presence_per_frame, dtype=np.float64)])
    csum_shoulder = np.concatenate([[0.0], np.cumsum(shoulder_presence_per_frame, dtype=np.float64)])
    csum_empty = np.concatenate([[0.0], np.cumsum(empty_per_frame, dtype=np.float64)])

    raw_motion_scores = []
    hand_scores = []
    shoulder_scores = []
    empty_scores = []

    for start in starts:
        raw_motion_scores.append(_window_sum(csum_weighted, start, window_size))
        hand_scores.append(_window_sum(csum_presence, start, window_size) / float(window_size))
        shoulder_scores.append(_window_sum(csum_shoulder, start, window_size) / float(window_size))
        empty_scores.append(_window_sum(csum_empty, start, window_size) / float(window_size))

    raw_motion_scores = np.asarray(raw_motion_scores, dtype=np.float32)
    hand_scores = np.asarray(hand_scores, dtype=np.float32)
    shoulder_scores = np.asarray(shoulder_scores, dtype=np.float32)
    empty_scores = np.asarray(empty_scores, dtype=np.float32)
    motion_scores = _safe_norm01(raw_motion_scores)

    best_idx = 0
    best_score = -1e18

    for i, start in enumerate(starts):
        if task_type == "static":
            # Static: tangan harus terlihat, gerakan harus rendah.
            score = (
                2.00 * float(hand_scores[i])
                + 0.30 * float(shoulder_scores[i])
                - 1.20 * float(motion_scores[i])
                - 1.00 * float(empty_scores[i])
            )
            policy = "static_stable_quality_window"
        else:
            # Dynamic: gerakan penting, tapi tidak boleh menang karena noise.
            score = (
                1.00 * float(motion_scores[i])
                + 0.65 * float(hand_scores[i])
                + 0.20 * float(shoulder_scores[i])
                - 0.85 * float(empty_scores[i])
            )
            policy = "dynamic_motion_hand_shoulder_quality_window"

        if score > best_score:
            best_score = float(score)
            best_idx = int(i)

    best_start = int(starts[best_idx])
    best_end = best_start + window_size
    out = seq[best_start:best_end].astype(np.float32)

    info = {
        "dynamic_window_start": int(best_start),
        "dynamic_window_end": int(best_end),
        "dynamic_window_score": float(best_score),
        "dynamic_window_motion_score": float(motion_scores[best_idx]),
        "dynamic_window_raw_motion_score": float(raw_motion_scores[best_idx]),
        "dynamic_window_hand_score": float(hand_scores[best_idx]),
        "dynamic_window_shoulder_score": float(shoulder_scores[best_idx]),
        "dynamic_window_empty_penalty": float(empty_scores[best_idx]),
        "dynamic_window_policy": policy,
        "dynamic_window_task_type": task_type,
        "dynamic_window_weights": {
            "stride": int(stride),
            "static": {
                "hand": 2.00,
                "shoulder": 0.30,
                "motion_penalty": 1.20,
                "empty_penalty": 1.00,
            },
            "dynamic": {
                "motion": 1.00,
                "hand": 0.65,
                "shoulder": 0.20,
                "empty_penalty": 0.85,
            },
        },
    }

    return (out, info) if return_info else out


def find_last_valid_frame_index(seq: np.ndarray) -> int:
    hands = np.abs(seq[:, :HANDS_VEC]) > EPS
    valid_hand = np.any(hands, axis=1)
    valid_any = np.any(np.abs(seq) > EPS, axis=1)

    if np.any(valid_hand):
        return int(np.where(valid_hand)[0][-1])
    if np.any(valid_any):
        return int(np.where(valid_any)[0][-1])
    return -1


def sanitize_fps(fps_value: float, fallback: float = 30.0) -> float:
    try:
        val = float(fps_value)
        if val <= 0.0 or np.isnan(val) or np.isinf(val):
            return fallback
        return val
    except Exception:
        return fallback


def resample_sequence_linear(seq: np.ndarray, src_fps: float, target_fps: float = TARGET_FPS) -> np.ndarray:
    if seq.size == 0 or seq.shape[0] <= 1:
        return seq.astype(np.float32)

    src_fps = sanitize_fps(src_fps, fallback=target_fps)
    target_fps = sanitize_fps(target_fps, fallback=src_fps)

    if abs(src_fps - target_fps) < 0.25:
        return seq.astype(np.float32)

    T, F = seq.shape
    duration = (T - 1) / float(src_fps)
    out_len = max(1, int(round(duration * target_fps)) + 1)

    t_src = np.arange(T, dtype=np.float32) / float(src_fps)
    t_tgt = np.arange(out_len, dtype=np.float32) / float(target_fps)

    out = np.zeros((out_len, F), dtype=np.float32)

    for j in range(F):
        out[:, j] = np.interp(t_tgt, t_src, seq[:, j]).astype(np.float32)

    return out


def repeat_last_valid_frame_to_length(seq: np.ndarray, L: int = SEQUENCE_LENGTH) -> np.ndarray:
    T, F = seq.shape

    if T >= L:
        return seq[:L].astype(np.float32)

    last_valid_idx = find_last_valid_frame_index(seq)

    if last_valid_idx >= 0:
        pad_frame = seq[last_valid_idx:last_valid_idx + 1].copy()
    elif T > 0:
        pad_frame = seq[-1:].copy()
    else:
        pad_frame = np.zeros((1, F), dtype=np.float32)

    pad_count = L - T
    pad = np.repeat(pad_frame, repeats=pad_count, axis=0)

    out = np.concatenate([seq, pad], axis=0).astype(np.float32)

    return out


def make_sequence_105x264(
    raw_frames: List[np.ndarray],
    task_type: str = "dynamic",
    src_fps: float = TARGET_FPS,
    mode_hint: str = "unknown",
) -> Tuple[np.ndarray, Dict[str, Any]]:
    if not raw_frames:
        raise ValueError("Tidak ada raw frame untuk sequence.")

    diag: Dict[str, Any] = {
        "raw_frames_in": len(raw_frames),
        "sequence_length": SEQUENCE_LENGTH,
        "feature_dim": FEATURE_DIM,
        "normalization_policy": "per_frame_shoulder_scale",
    }

    raw_seq = np.stack(
        [np.asarray(f, dtype=np.float32).reshape(FEATURE_DIM) for f in raw_frames],
        axis=0,
    ).astype(np.float32)

    # [DUAL-HAND PROTECTION] 
    # Jika mode abjad/angka (1 tangan), bersihkan tangan yang tidak dominan.
    # Jangan lakukan di 'benda' karena benda butuh 2 tangan.
    if mode_hint.lower() in ("abjad", "angka"):
        rh_presence = np.mean(np.any(np.abs(raw_seq[:, RIGHT_HAND_SLICE]) > EPS, axis=1))
        lh_presence = np.mean(np.any(np.abs(raw_seq[:, LEFT_HAND_SLICE]) > EPS, axis=1))
        
        if rh_presence > 0.5 and lh_presence < 0.2:
            # Kanan dominan, bersihkan kiri (hallucination/background hand)
            raw_seq[:, LEFT_HAND_SLICE] = 0.0
        elif lh_presence > 0.5 and rh_presence < 0.2:
            # Kiri dominan, bersihkan kanan
            raw_seq[:, RIGHT_HAND_SLICE] = 0.0

    raw_hand_presence = hand_presence_ratio(raw_seq)
    diag["raw_hand_presence_ratio"] = float(raw_hand_presence)

    raw_shoulder_ratio, raw_valid_shoulder_scales = shoulder_validity_ratio_from_raw_frames(raw_frames)
    diag["raw_valid_shoulder_ratio"] = float(raw_shoulder_ratio)
    diag["valid_shoulder_ratio"] = float(raw_shoulder_ratio)
    diag["median_raw_valid_shoulder_scale"] = float(
        np.median(raw_valid_shoulder_scales)
    ) if raw_valid_shoulder_scales else 1.0

    # ========================================================
    # STABLE SCALING CONTRACT
    # --------------------------------------------------------
    # Gunakan median skala dari seluruh ronde agar stabil.
    # Jika per frame (jumping), model akan bingung karena temporal distribusi rusak.
    # ========================================================
    median_scale = float(diag.get("median_raw_valid_shoulder_scale", 0.30))
    if median_scale < 0.05: # Terlalu kecil, bahu mungkin glitch.
        median_scale = 0.30

    norm_seq = np.stack(
        [normalize_feature_vector_264(f, forced_scale=median_scale) for f in raw_frames],
        axis=0,
    ).astype(np.float32)

    norm_seq = rescue_sequence_264(norm_seq)
    diag["fill_all_gaps"] = bool(FILL_ALL_GAPS)
    diag["smoothing_enabled"] = bool(ENABLE_EMA_SMOOTHING)
    diag["smooth_alpha"] = float(SMOOTH_ALPHA) if ENABLE_EMA_SMOOTHING else None
    diag["smoothing_policy"] = (
        "segment_ema_after_interpolation" if ENABLE_EMA_SMOOTHING else "disabled"
    )

    if RESAMPLE_TO_TARGET_FPS:
        norm_seq = resample_sequence_linear(norm_seq, src_fps, TARGET_FPS)
        diag["resample_policy"] = "enabled"
    else:
        diag["resample_policy"] = "disabled"

    source_frames = int(norm_seq.shape[0])
    diag["src_fps"] = float(src_fps)
    diag["target_fps"] = float(TARGET_FPS)
    diag["resampled_frames"] = source_frames

    task_type = str(task_type or "dynamic").strip().lower()

    if source_frames < SEQUENCE_LENGTH:
        final_seq = repeat_last_valid_frame_to_length(norm_seq, SEQUENCE_LENGTH)
        policy = "repeat_last_valid_short_video"
        diag.setdefault("dynamic_window_policy", "not_used")
        diag.setdefault("dynamic_window_start", 0)
        diag.setdefault("dynamic_window_end", int(source_frames))
        diag.setdefault("dynamic_window_score", 0.0)
    elif source_frames == SEQUENCE_LENGTH:
        final_seq = norm_seq.astype(np.float32)
        policy = "exact_105_frames"
        diag.setdefault("dynamic_window_policy", "exact_105_frames")
        diag.setdefault("dynamic_window_start", 0)
        diag.setdefault("dynamic_window_end", int(SEQUENCE_LENGTH))
        diag.setdefault("dynamic_window_score", 0.0)
    else:
        final_seq, dynamic_window_info = select_motion_window(
            norm_seq,
            window_size=SEQUENCE_LENGTH,
            stride=SLIDING_STRIDE,
            return_info=True,
            task_type=task_type,
        )
        diag.update(dynamic_window_info)
        policy = f"window_selection_{dynamic_window_info.get('dynamic_window_policy', 'unknown')}"

    filled_hand_presence = hand_presence_ratio(final_seq)
    filled_shoulder_ratio, filled_valid_shoulder_scales = shoulder_validity_ratio_from_raw_frames(
        [f for f in final_seq]
    )

    diag.update({
        "source_frames": source_frames,
        "sequence_length": SEQUENCE_LENGTH,
        "feature_dim": FEATURE_DIM,
        "temporal_policy": policy,
        "task_type": task_type,
        "raw_hand_presence_ratio": float(raw_hand_presence),
        "filled_hand_presence_ratio": float(filled_hand_presence),
        "hand_presence_ratio": float(raw_hand_presence),
        "filled_valid_shoulder_ratio": float(filled_shoulder_ratio),
        "median_filled_valid_shoulder_scale": float(
            np.median(filled_valid_shoulder_scales)
        ) if filled_valid_shoulder_scales else 1.0,
    })

    return final_seq.astype(np.float32), diag


# ============================================================
# PREDICTION
# ============================================================

def apply_scaler(seq: np.ndarray, scaler: Any) -> np.ndarray:
    flat = seq.reshape(-1, seq.shape[-1])
    scaled = scaler.transform(flat).astype(np.float32)
    return scaled.reshape(seq.shape).astype(np.float32)


def predict_probs(bundle: ModelBundle, seq: np.ndarray) -> np.ndarray:
    seq = np.nan_to_num(seq, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    seq_scaled = apply_scaler(seq, bundle.scaler)

    x = np.expand_dims(seq_scaled, axis=0)

    device_scope = "/GPU:0" if TF_GPU_AVAILABLE and not FORCE_CPU else "/CPU:0"

    with tf.device(device_scope):
        logits = bundle.model(x, training=False)

    if hasattr(logits, "numpy"):
        logits = logits.numpy()

    probs = np.asarray(logits, dtype=np.float32).reshape(-1)

    probs = np.maximum(probs, 0.0)
    total = float(np.sum(probs))

    if not np.isfinite(total) or total <= 0:
        probs = np.ones((bundle.num_classes,), dtype=np.float32) / float(bundle.num_classes)
    elif abs(total - 1.0) > 1e-3:
        probs = probs / total

    return probs.astype(np.float32)


def predict_probs_base(
    bundle: ModelBundle,
    seq: np.ndarray,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    seq = np.asarray(seq, dtype=np.float32)
    base_probs = predict_probs(bundle, seq)
    base_conf = float(np.max(base_probs))

    return base_probs.astype(np.float32), {
        "orientation_variant": "base",
        "orientation_variant_scores": {"base": base_conf},
        "orientation_variant_confidence": base_conf,
        "orientation_variants_enabled": False,
    }


def topk(actions: Sequence[str], probs: np.ndarray, k: int = 3) -> List[Dict[str, Any]]:
    idxs = probs.argsort()[::-1][:k]

    return [
        {
            "label": str(actions[int(i)]),
            "confidence": float(probs[int(i)]),
        }
        for i in idxs
    ]


def norm_label(x: Any) -> str:
    return str(x or "").strip().lower()


def personal_memory_threshold_for_task(
    task_type: str,
    mode: str = "",
    target: str = "",
) -> float:
    """
    Ambil threshold personal memory sesuai task.

    - abjad statis: lebih ketat
    - J/Z: dinamis
    - angka/benda: dinamis
    """
    task = str(task_type or "").strip().lower()
    mode_norm = norm_label(mode)
    target_norm = str(target or "").strip().upper()

    if mode_norm in ("angka", "benda"):
        return float(PERSONAL_MEMORY_MAX_DISTANCE_DYNAMIC)

    if target_norm in ("J", "Z"):
        return float(PERSONAL_MEMORY_MAX_DISTANCE_DYNAMIC)

    if task == "dynamic":
        return float(PERSONAL_MEMORY_MAX_DISTANCE_DYNAMIC)

    return float(PERSONAL_MEMORY_MAX_DISTANCE_STATIC)


def live_calibration_feature(seq: np.ndarray) -> np.ndarray:
    seq = np.asarray(seq, dtype=np.float32).reshape(SEQUENCE_LENGTH, FEATURE_DIM)
    hands = np.concatenate([seq[:, RIGHT_HAND_SLICE], seq[:, LEFT_HAND_SLICE]], axis=1)
    feat = hands.reshape(-1).astype(np.float32)
    norm = float(np.linalg.norm(feat))

    if norm <= EPS:
        return feat

    return (feat / norm).astype(np.float32)


PROCESSED_CALIBRATION_CACHE: Dict[str, Dict[str, Any]] = {}
PROCESSED_CALIBRATION_LOCK = threading.RLock()


def _calibration_confidence(distance: float, threshold: float, floor: float) -> float:
    # [OPTIMIZED] Jika jarak sangat dekat (di bawah 1/3 threshold),
    # langsung berikan keyakinan tinggi (85%+) agar tidak terhambat security lock 60%.
    ratio = float(distance) / max(float(threshold), EPS)
    if ratio < 0.33:
        return float(max(0.90, 1.0 - ratio))
    
    raw = 1.0 - ratio
    return float(max(float(floor), min(1.0, raw)))


def purge_global_caches() -> None:
    """Bersihkan seluruh cache internal saat startup."""
    global PROCESSED_CALIBRATION_CACHE
    PROCESSED_CALIBRATION_CACHE.clear()
    print("OK Global caches purged.")


def _empty_processed_calibration(mode: str, target: str) -> Dict[str, Any]:
    return {
        "enabled": bool(PROCESSED_MEMORY_ENABLED),
        "accepted": False,
        "source": "processed",
        "mode": norm_label(mode),
        "target": norm_label(target),
        "prototype_count": 0,
        "distance": None,
        "nearest_label": None,
        "nearest_distance": None,
        "target_rank": None,
        "confidence": 0.0,
        "threshold": float(PROCESSED_CALIBRATION_MAX_DISTANCE),
    }


def _load_processed_calibration_bank(mode: str) -> Dict[str, Any]:
    mode_norm = norm_label(mode)

    empty = {
        "ok": False,
        "features": np.zeros((0, SEQUENCE_LENGTH * HAND_VEC * 2), dtype=np.float32),
        "labels": [],
        "label_norms": [],
    }

    # MASTER SWITCH:
    # Jika processed memory mati, jangan baca cache, jangan scan file.
    if not PROCESSED_MEMORY_ENABLED:
        return empty

    with PROCESSED_CALIBRATION_LOCK:
        cached = PROCESSED_CALIBRATION_CACHE.get(mode_norm)
        if cached is not None:
            return cached

        empty = {
            "ok": False,
            "features": np.zeros((0, SEQUENCE_LENGTH * HAND_VEC * 2), dtype=np.float32),
            "labels": [],
            "label_norms": [],
        }

        processed_dir = BASE_DIR.parent / "processed" / mode_norm
        x_path = processed_dir / "features" / f"{mode_norm}_X_data.npy"
        y_path = processed_dir / "features" / f"{mode_norm}_y_data.npy"
        labels_path = processed_dir / "models" / f"{mode_norm}_labels.json"

        if not (x_path.exists() and y_path.exists() and labels_path.exists()):
            PROCESSED_CALIBRATION_CACHE[mode_norm] = empty
            return empty

        try:
            labels_obj = _read_json_any(labels_path)
            labels = labels_obj.get("labels", []) if isinstance(labels_obj, dict) else []
            labels = [str(x).strip() for x in labels]

            if not labels:
                PROCESSED_CALIBRATION_CACHE[mode_norm] = empty
                return empty

            x_data = np.load(x_path, mmap_mode="r")
            y_data = np.load(y_path, mmap_mode="r")

            features: List[np.ndarray] = []
            feature_labels: List[str] = []

            for class_idx, label in enumerate(labels):
                idxs = np.where(np.asarray(y_data) == int(class_idx))[0]

                if len(idxs) == 0:
                    continue

                max_count = max(1, int(PROCESSED_CALIBRATION_MAX_SAMPLES_PER_CLASS))
                if len(idxs) > max_count:
                    pick = np.linspace(0, len(idxs) - 1, max_count).round().astype(int)
                    idxs = idxs[pick]

                for idx in idxs:
                    seq = np.asarray(x_data[int(idx)], dtype=np.float32)
                    features.append(live_calibration_feature(seq))
                    feature_labels.append(str(label))

            if not features:
                PROCESSED_CALIBRATION_CACHE[mode_norm] = empty
                return empty

            bank = {
                "ok": True,
                "features": np.stack(features).astype(np.float32),
                "labels": feature_labels,
                "label_norms": [norm_label(x) for x in feature_labels],
            }

            PROCESSED_CALIBRATION_CACHE[mode_norm] = bank
            return bank

        except Exception:
            PROCESSED_CALIBRATION_CACHE[mode_norm] = empty
            return empty


def processed_calibration_check(
    mode: str,
    target: str,
    seq: np.ndarray,
) -> Dict[str, Any]:
    result = _empty_processed_calibration(mode, target)
    target_norm = norm_label(target)

    if not PROCESSED_MEMORY_ENABLED or not target_norm:
        return result

    bank = _load_processed_calibration_bank(mode)

    if not bank.get("ok"):
        return result

    features = np.asarray(bank.get("features"), dtype=np.float32)
    label_norms = list(bank.get("label_norms") or [])
    labels = list(bank.get("labels") or [])

    if features.size == 0 or not label_norms:
        return result

    current = live_calibration_feature(seq)
    distances = np.linalg.norm(features - current[None, :], axis=1)

    if distances.size == 0:
        return result

    nearest_idx = int(np.argmin(distances))
    nearest_distance = float(distances[nearest_idx])
    nearest_label = str(labels[nearest_idx])

    target_idxs = [i for i, label in enumerate(label_norms) if label == target_norm]
    result["prototype_count"] = len(target_idxs)

    if not target_idxs:
        return result

    target_distances = distances[np.asarray(target_idxs, dtype=np.int64)]
    target_distance = float(np.min(target_distances))
    target_rank = int(np.sum(distances < target_distance) + 1)
    threshold = max(float(PROCESSED_CALIBRATION_MAX_DISTANCE), EPS)
    close_enough_to_nearest = bool(
        target_distance <= nearest_distance + float(PROCESSED_CALIBRATION_MARGIN_TOLERANCE)
    )
    accepted = bool(target_distance <= threshold and close_enough_to_nearest)

    result.update(
        {
            "accepted": accepted,
            "distance": target_distance,
            "nearest_label": nearest_label,
            "nearest_distance": nearest_distance,
            "target_rank": target_rank,
            "confidence": (
                _calibration_confidence(
                    target_distance,
                    threshold,
                    TARGET_MATCH_CONFIDENCE_THRESHOLD,
                )
                if accepted
                else 0.0
            ),
        }
    )

    return result


def _memory_distance_static(seq_a: np.ndarray, seq_b: np.ndarray) -> float:
    """
    Static distance:
    pakai median pose tangan sepanjang sequence agar tidak sensitif ke timing.
    Cocok untuk A/B/C dan pose statis.
    """
    a = np.asarray(seq_a, dtype=np.float32).reshape(SEQUENCE_LENGTH, FEATURE_DIM)
    b = np.asarray(seq_b, dtype=np.float32).reshape(SEQUENCE_LENGTH, FEATURE_DIM)

    ha = np.concatenate([a[:, RIGHT_HAND_SLICE], a[:, LEFT_HAND_SLICE]], axis=1)
    hb = np.concatenate([b[:, RIGHT_HAND_SLICE], b[:, LEFT_HAND_SLICE]], axis=1)

    va = np.any(np.abs(ha) > EPS, axis=1)
    vb = np.any(np.abs(hb) > EPS, axis=1)

    if np.any(va):
        fa = np.median(ha[va], axis=0)
    else:
        fa = np.zeros((HAND_VEC * 2,), dtype=np.float32)

    if np.any(vb):
        fb = np.median(hb[vb], axis=0)
    else:
        fb = np.zeros((HAND_VEC * 2,), dtype=np.float32)

    na = float(np.linalg.norm(fa))
    nb = float(np.linalg.norm(fb))

    if na > EPS:
        fa = fa / na

    if nb > EPS:
        fb = fb / nb

    return float(np.linalg.norm(fa - fb))


def _downsample_sequence(seq: np.ndarray, length: int = 32) -> np.ndarray:
    seq = np.asarray(seq, dtype=np.float32).reshape(SEQUENCE_LENGTH, FEATURE_DIM)

    idx = np.linspace(0, SEQUENCE_LENGTH - 1, length).round().astype(np.int64)
    return seq[idx]


def _memory_distance_dynamic(seq_a: np.ndarray, seq_b: np.ndarray) -> float:
    """
    Dynamic distance:
    pakai hands trajectory + velocity yang di-downsample.
    Lebih toleran terhadap gesture dinamis daripada flatten 105 frame penuh.
    """
    a = _downsample_sequence(seq_a, 32)
    b = _downsample_sequence(seq_b, 32)

    ha = np.concatenate([a[:, RIGHT_HAND_SLICE], a[:, LEFT_HAND_SLICE]], axis=1)
    hb = np.concatenate([b[:, RIGHT_HAND_SLICE], b[:, LEFT_HAND_SLICE]], axis=1)

    da = np.diff(ha, axis=0, prepend=ha[:1])
    db = np.diff(hb, axis=0, prepend=hb[:1])

    fa = np.concatenate([ha.reshape(-1), da.reshape(-1)], axis=0).astype(np.float32)
    fb = np.concatenate([hb.reshape(-1), db.reshape(-1)], axis=0).astype(np.float32)

    na = float(np.linalg.norm(fa))
    nb = float(np.linalg.norm(fb))

    if na > EPS:
        fa = fa / na

    if nb > EPS:
        fb = fb / nb

    return float(np.linalg.norm(fa - fb))


def _memory_distance(seq_a: np.ndarray, seq_b: np.ndarray, task_type: str) -> float:
    task_type = str(task_type or "dynamic").strip().lower()

    if task_type == "static":
        return _memory_distance_static(seq_a, seq_b)

    return _memory_distance_dynamic(seq_a, seq_b)


def _personal_memory_threshold(
    task_type: str,
    mode: str = "",
    target: str = "",
) -> float:
    return personal_memory_threshold_for_task(
        task_type=task_type,
        mode=mode,
        target=target,
    )


def personal_memory_check(
    mode: str,
    target: str,
    seq: np.ndarray,
    task_type: str = "dynamic",
) -> Dict[str, Any]:
    target_norm = norm_label(target)
    mode_norm = norm_label(mode)
    task_type = str(task_type or "dynamic").strip().lower()

    threshold = _personal_memory_threshold(
        task_type=task_type,
        mode=mode_norm,
        target=target_norm,
    )

    result: Dict[str, Any] = {
        "enabled": bool(PERSONAL_MEMORY_ENABLED),
        "accepted": False,
        "source": "personal_memory",
        "mode": mode_norm,
        "target": target_norm,
        "task_type": task_type,
        "prototype_count": 0,
        "distance": None,
        "confidence": 0.0,
        "threshold": float(threshold),
        "memory_dir": str(PERSONAL_MEMORY_DIR),
        "nearest_label": None,
        "nearest_distance": None,
        "target_rank": None,
        "nearest_path": None,
    }

    if not PERSONAL_MEMORY_ENABLED:
        return result

    if target_norm in ("none", "unknown", "") or mode_norm in ("none", "unknown", ""):
        return result

    mode_dir = PERSONAL_MEMORY_DIR / _safe_slug(mode_norm, "unknown")

    if not mode_dir.exists() or not mode_dir.is_dir():
        return result

    rows: List[Dict[str, Any]] = []

    # ========================================================
    # PENTING:
    # scan semua kelas dalam mode ini, bukan hanya folder target.
    # Ini mencegah memory mengamini target padahal sample lebih mirip kelas lain.
    # ========================================================
    for class_dir in sorted([p for p in mode_dir.iterdir() if p.is_dir()]):
        label = norm_label(class_dir.name)

        paths = sorted(
            [p for p in class_dir.glob("*.npz") if p.is_file()],
            key=lambda p: p.stat().st_mtime,
        )

        paths = paths[-PERSONAL_MEMORY_READ_MAX_FILES:]

        for path in paths:
            try:
                with np.load(path, allow_pickle=False) as obj:
                    proto_seq = obj["sequence_105x264"].astype(np.float32)

                    approved = bool(obj["approved"]) if "approved" in obj else True
                    raw_frame_count = int(obj["raw_frame_count"]) if "raw_frame_count" in obj else 0
                    raw_hp = float(obj["raw_hand_presence_ratio"]) if "raw_hand_presence_ratio" in obj else 0.0
                    raw_shoulder = (
                        float(obj["raw_valid_shoulder_ratio"])
                        if "raw_valid_shoulder_ratio" in obj
                        else 0.0
                    )

                if not approved:
                    continue

                if raw_frame_count < PERSONAL_MEMORY_MIN_RAW_FRAMES:
                    continue

                if raw_hp < PERSONAL_MEMORY_MIN_HAND_PRESENCE:
                    continue

                if raw_shoulder < PERSONAL_MEMORY_MIN_SHOULDER_RATIO:
                    continue

                if proto_seq.shape != (SEQUENCE_LENGTH, FEATURE_DIM):
                    continue

                # Filter tambahan untuk memory lama:
                # jangan pakai prototype yang sequence-nya terlalu banyak frame tangan kosong.
                proto_hand_presence = hand_presence_ratio(proto_seq)
                if proto_hand_presence < PERSONAL_MEMORY_MIN_HAND_PRESENCE:
                    continue

                dist = _memory_distance(seq, proto_seq, task_type)

                rows.append(
                    {
                        "label": label,
                        "distance": float(dist),
                        "path": str(path),
                    }
                )

            except Exception:
                continue

    result["prototype_count"] = len(rows)

    if len(rows) < PERSONAL_MEMORY_MIN_PROTOTYPES:
        return result

    rows = sorted(rows, key=lambda r: float(r["distance"]))
    nearest = rows[0]

    target_rows = [r for r in rows if r["label"] == target_norm]

    if not target_rows:
        result.update(
            {
                "nearest_label": nearest["label"],
                "nearest_distance": float(nearest["distance"]),
                "nearest_path": nearest["path"],
            }
        )
        return result

    best_target = min(target_rows, key=lambda r: float(r["distance"]))

    target_distance = float(best_target["distance"])
    nearest_distance = float(nearest["distance"])
    nearest_label = str(nearest["label"])

    target_rank = int(1 + sum(float(r["distance"]) < target_distance for r in rows))

    # Target hanya diterima jika:
    # 1. jarak target cukup dekat,
    # 2. target adalah kelas terdekat atau hampir sama dekat dengan nearest,
    # 3. target tidak kalah jauh dari kelas lain.
    close_to_threshold = target_distance <= threshold
    close_to_nearest = target_distance <= nearest_distance + 0.025
    nearest_is_target = nearest_label == target_norm

    accepted = bool(close_to_threshold and (nearest_is_target or close_to_nearest))

    confidence = (
        _calibration_confidence(
            target_distance,
            threshold,
            PERSONAL_MEMORY_CONFIDENCE_FLOOR,
        )
        if accepted
        else 0.0
    )

    result.update(
        {
            "accepted": accepted,
            "distance": target_distance,
            "confidence": float(confidence),
            "nearest_label": nearest_label,
            "nearest_distance": nearest_distance,
            "nearest_path": str(nearest["path"]),
            "target_rank": target_rank,
            "target_nearest_path": str(best_target["path"]),
        }
    )

    return result


def build_prediction_response(
    bundle: ModelBundle,
    probs: np.ndarray,
    diag: Dict[str, Any],
    target: str,
    seq: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    pred_idx = int(np.argmax(probs))
    pred_label = str(bundle.actions[pred_idx])
    pred_conf = float(probs[pred_idx])

    sorted_probs = np.sort(probs)[::-1]
    top2_conf = float(sorted_probs[1]) if len(sorted_probs) > 1 else 0.0
    margin = float(pred_conf - top2_conf)

    raw_hp_ratio = float(
        diag.get(
            "raw_hand_presence_ratio",
            diag.get("hand_presence_ratio", 0.0),
        )
    )

    filled_hp_ratio = float(
        diag.get(
            "filled_hand_presence_ratio",
            raw_hp_ratio,
        )
    )

    raw_shoulder_ratio = float(
        diag.get(
            "raw_valid_shoulder_ratio",
            diag.get("valid_shoulder_ratio", 0.0),
        )
    )

    filled_shoulder_ratio = float(
        diag.get(
            "filled_valid_shoulder_ratio",
            raw_shoulder_ratio,
        )
    )

    task_type = str(diag.get("task_type", task_type_for_mode(bundle.key))).strip().lower()

    if task_type == "static":
        base_conf_threshold = float(CONFIDENCE_THRESHOLD_STATIC)
        base_margin_threshold = float(MARGIN_THRESHOLD_STATIC)
    else:
        base_conf_threshold = float(CONFIDENCE_THRESHOLD_DYNAMIC)
        base_margin_threshold = float(MARGIN_THRESHOLD_DYNAMIC)

    confidence_threshold_used = base_conf_threshold
    margin_threshold_used = base_margin_threshold

    profile_source = "env_or_default"
    profile = RUNTIME_INFERENCE_PROFILES.get(bundle.key, {})
    if isinstance(profile, dict):
        if "final_threshold" in profile:
            try:
                confidence_threshold_used = float(profile["final_threshold"])
                profile_source = "runtime_profile"
            except Exception:
                pass
        if "min_margin" in profile:
            try:
                margin_threshold_used = max(
                    float(profile["min_margin"]),
                    base_margin_threshold,
                )
                profile_source = "runtime_profile"
            except Exception:
                pass

    # Acceptance HARUS memakai raw metrics.
    hp_ratio_for_acceptance = raw_hp_ratio
    shoulder_ratio_for_acceptance = raw_shoulder_ratio

    base_quality_ok = bool(
        pred_conf >= confidence_threshold_used
        and margin >= margin_threshold_used
        and hp_ratio_for_acceptance >= HAND_PRESENCE_THRESHOLD
        and (
            not REQUIRE_SHOULDERS_FOR_ACCEPTANCE
            or shoulder_ratio_for_acceptance >= SHOULDER_VISIBILITY_THRESHOLD
        )
    )

    reasons: List[str] = []

    target_norm = norm_label(target)
    pred_norm = norm_label(pred_label)
    target_match = bool(target_norm and pred_norm == target_norm)
    target_match_ok = bool(
        target_match and pred_conf >= TARGET_MATCH_CONFIDENCE_THRESHOLD
    )
    memory_threshold_used = personal_memory_threshold_for_task(
        task_type=task_type,
        mode=bundle.key,
        target=target,
    )

    personal_memory = (
        personal_memory_check(bundle.key, target, seq, task_type=task_type)
        if (seq is not None and PERSONAL_MEMORY_ENABLED)
        else {
            "enabled": bool(PERSONAL_MEMORY_ENABLED),
            "accepted": False,
            "source": "personal_memory",
            "target": target_norm,
            "prototype_count": 0,
            "distance": None,
            "confidence": 0.0,
            "threshold": float(memory_threshold_used),
        }
    )

    processed_calibration = (
        processed_calibration_check(bundle.key, target, seq)
        if (seq is not None and PROCESSED_CALIBRATION_ENABLED)
        else _empty_processed_calibration(bundle.key, target)
    )

    personal_memory_ok = bool(personal_memory.get("accepted", False))

    processed_calibration_raw_ok = bool(processed_calibration.get("accepted", False))
    processed_calibration_ok = bool(
        USE_PROCESSED_MEMORY_FOR_ACCEPTANCE
        and processed_calibration_raw_ok
    )

    # Acceptance hanya dari:
    # - personal_memory jika personal memory accepted
    # - processed_calibration hanya kalau USE_PROCESSED_MEMORY_FOR_ACCEPTANCE=1
    calibration_ok = bool(personal_memory_ok or processed_calibration_ok)

    if personal_memory_ok:
        calibration_source = "personal_memory"
        calibration_confidence = float(personal_memory.get("confidence", 0.0))
    elif processed_calibration_ok:
        calibration_source = "processed_calibration"
        calibration_confidence = float(processed_calibration.get("confidence", 0.0))
    else:
        calibration_source = "model"
        calibration_confidence = 0.0

    # Audit file (untuk melacak asal muasal "jawaban" jika dari memory)
    nearest_sample = None
    if personal_memory_ok:
        nearest_sample = personal_memory.get("nearest_path")
    elif processed_calibration_ok:
        nearest_sample = processed_calibration.get("nearest_sample")

    # [MEMORY DIAGNOSTICS]
    diag["personal_memory"] = {
        "enabled": bool(PERSONAL_MEMORY_ENABLED),
        "accepted": bool(personal_memory_ok),
        "distance": personal_memory.get("distance"),
        "threshold": float(memory_threshold_used),
        "prototype_count": personal_memory.get("prototype_count", 0),
        "nearest_label": personal_memory.get("nearest_label"),
        "nearest_distance": personal_memory.get("nearest_distance"),
        "target_rank": personal_memory.get("target_rank"),
        "nearest_path": personal_memory.get("nearest_path"),
    }
    diag["processed_calibration"] = {
        "enabled": bool(PROCESSED_MEMORY_ENABLED),
        "raw_accepted": bool(processed_calibration_raw_ok),
        "used_for_acceptance": bool(USE_PROCESSED_MEMORY_FOR_ACCEPTANCE),
        "accepted": bool(processed_calibration_ok),
        "distance": processed_calibration.get("distance"),
        "nearest_label": processed_calibration.get("nearest_label"),
        "nearest_distance": processed_calibration.get("nearest_distance"),
        "target_rank": processed_calibration.get("target_rank"),
        "threshold": float(PROCESSED_CALIBRATION_MAX_DISTANCE),
    }

    # ========================================================
    # TARGET-BASED GAME CONTRACT
    # ========================================================
    # Jika target soal ada, sistem hanya boleh accepted jika:
    # - model memprediksi target dengan confidence cukup, atau
    # - personal/processed memory menerima target.
    #
    # Jika model memprediksi label lain dengan confidence tinggi,
    # itu tetap salah untuk target saat ini.
    # ========================================================
    if target_norm:
        accepted = bool(target_match_ok or calibration_ok)
    else:
        accepted = bool(base_quality_ok)

    if calibration_ok:
        response_confidence = calibration_confidence
    elif target_match_ok:
        response_confidence = pred_conf
    else:
        response_confidence = pred_conf

    # Security lock hanya berlaku untuk accepted.
    if accepted and response_confidence < 0.60:
        accepted = False
        calibration_ok = False
        target_match_ok = False

    is_correct = bool(accepted and target_norm and (target_match_ok or calibration_ok))

    if accepted:
        prediction_label = str(target or "").strip() if calibration_ok else pred_label
    else:
        # Jangan menampilkan jawaban label lain sebagai final benar.
        # raw_prediction tetap menyimpan tebakan model untuk debug.
        prediction_label = None

    prediction_norm = norm_label(prediction_label)

    if not accepted:
        if target_match and pred_conf < TARGET_MATCH_CONFIDENCE_THRESHOLD:
            reasons.append("low_target_match_confidence")

        if target_norm and not target_match:
            reasons.append("predicted_other_label")

        if not target_norm:
            if pred_conf < confidence_threshold_used:
                reasons.append("low_confidence")

            if margin < margin_threshold_used:
                reasons.append("low_margin")

            if hp_ratio_for_acceptance < HAND_PRESENCE_THRESHOLD:
                reasons.append("low_raw_hand_presence")

            if (
                REQUIRE_SHOULDERS_FOR_ACCEPTANCE
                and shoulder_ratio_for_acceptance < SHOULDER_VISIBILITY_THRESHOLD
            ):
                reasons.append("low_shoulder_visibility")

    top3_list = topk(bundle.actions, probs, 3)
    top3_norm = [norm_label(x["label"]) for x in top3_list]

    return {
        "ok": True,
        "type": "final",
        "accepted": accepted,
        "prediction": prediction_label if accepted else None,
        "raw_prediction": pred_label,
        "prediction_index": pred_idx,
        "confidence": response_confidence,
        "raw_model_confidence": pred_conf,
        "top2_confidence": top2_conf,
        "confidence_margin": margin,
        "top3": top3_list,
        "mode": bundle.key,
        "model_key": bundle.key,
        "model_display_name": bundle.display_name,
        "target": str(target or ""),
        "target_norm": target_norm,
        "prediction_norm": prediction_norm,
        "is_correct": is_correct,
        "top1_match": bool(target_norm and pred_norm == target_norm),
        "top3_match": bool(target_norm and target_norm in top3_norm),
        "prediction_source": calibration_source if calibration_ok else "model",
        "calibration_ok": calibration_ok,
        "calibration_source": calibration_source,
        "calibration_nearest_sample": nearest_sample,
        "processed_calibration": processed_calibration,
        "personal_memory_max_distance": memory_threshold_used,
        "personal_memory_max_distance_static": PERSONAL_MEMORY_MAX_DISTANCE_STATIC,
        "personal_memory_max_distance_dynamic": PERSONAL_MEMORY_MAX_DISTANCE_DYNAMIC,
        "not_sure": not accepted,
        "not_sure_reasons": reasons,
        "diag": {
            "hand_presence": float(diag.get("hand_presence_ratio", 0.0)),
            "shoulder_ratio": float(diag.get("raw_valid_shoulder_ratio", 0.0)),
            "median_scale": float(diag.get("median_raw_valid_shoulder_scale", 0.30)),
            "temporal_policy": str(diag.get("temporal_policy", "unknown")),
            "rh_present": int(np.mean(np.any(np.abs(seq[:, RIGHT_HAND_SLICE]) > 1e-6, axis=1)) > 0.1) if seq is not None else 0,
            "lh_present": int(np.mean(np.any(np.abs(seq[:, LEFT_HAND_SLICE]) > 1e-6, axis=1)) > 0.1) if seq is not None else 0,
        },
        "message": (
            "Gerakan dikenali dengan yakin."
            if accepted
            else "Belum yakin. Ulangi dengan posisi tangan lebih jelas."
        ),
        "sequence_shape": [SEQUENCE_LENGTH, FEATURE_DIM],
        "frames_received": int(diag.get("source_frames", 0)),
        "frames_used": SEQUENCE_LENGTH,
        "duration_ms": int(diag.get("record_duration_ms", RECORD_DURATION_MS)),
        "frame_width": FRAME_WIDTH,
        "frame_height": FRAME_HEIGHT,
        "backend_device": DEVICE_NAME,
        "backend_cpu_only": bool(not TF_GPU_AVAILABLE or FORCE_CPU),
        "gpu": bool(TF_GPU_AVAILABLE and not FORCE_CPU),
        "tf_gpu_available": bool(TF_GPU_AVAILABLE),
        "tf_gpu_names": list(TF_GPU_NAMES),
        "capture_strategy": CAPTURE_STRATEGY,
        "inference_width": INFERENCE_WIDTH,
        "inference_height": INFERENCE_HEIGHT,
        # Backward compatibility:
        # hand_presence_ratio diarahkan ke raw value karena ini yang dipakai acceptance.
        "hand_presence_ratio": hp_ratio_for_acceptance,
        # Field eksplisit untuk debugging.
        "raw_hand_presence_ratio": raw_hp_ratio,
        "filled_hand_presence_ratio": filled_hp_ratio,
        "hand_presence_ratio_used_for_acceptance": hp_ratio_for_acceptance,
        # Shoulder visibility metrics.
        "raw_valid_shoulder_ratio": raw_shoulder_ratio,
        "filled_valid_shoulder_ratio": filled_shoulder_ratio,
        "valid_shoulder_ratio": shoulder_ratio_for_acceptance,
        "shoulder_ratio_used_for_acceptance": shoulder_ratio_for_acceptance,
        "temporal_policy": str(diag.get("temporal_policy", "")),
        "task_type": task_type,
        # Dynamic window diagnostics.
        "dynamic_window_policy": diag.get("dynamic_window_policy", "not_used"),
        "dynamic_window_start": diag.get("dynamic_window_start", None),
        "dynamic_window_end": diag.get("dynamic_window_end", None),
        "dynamic_window_score": diag.get("dynamic_window_score", None),
        "dynamic_window_motion_score": diag.get("dynamic_window_motion_score", None),
        "dynamic_window_raw_motion_score": diag.get("dynamic_window_raw_motion_score", None),
        "dynamic_window_hand_score": diag.get("dynamic_window_hand_score", None),
        "dynamic_window_shoulder_score": diag.get("dynamic_window_shoulder_score", None),
        "dynamic_window_empty_penalty": diag.get("dynamic_window_empty_penalty", None),
        "dynamic_window_weights": diag.get("dynamic_window_weights", None),
        "orientation_variant": str(diag.get("orientation_variant", "base")),
        "orientation_variant_scores": diag.get("orientation_variant_scores", {}),
        "thresholds": {
            "confidence": confidence_threshold_used,
            "margin": margin_threshold_used,
            "target_match_confidence": TARGET_MATCH_CONFIDENCE_THRESHOLD,
            "personal_memory_enabled": PERSONAL_MEMORY_ENABLED,
            "personal_memory_max_distance": PERSONAL_MEMORY_MAX_DISTANCE,
            "personal_memory_min_prototypes": PERSONAL_MEMORY_MIN_PROTOTYPES,
            "personal_memory_confidence_floor": PERSONAL_MEMORY_CONFIDENCE_FLOOR,
            "personal_memory_min_raw_frames": PERSONAL_MEMORY_MIN_RAW_FRAMES,
            "personal_memory_min_hand_presence": PERSONAL_MEMORY_MIN_HAND_PRESENCE,
            "personal_memory_min_shoulder_ratio": PERSONAL_MEMORY_MIN_SHOULDER_RATIO,
            "processed_memory_enabled": PROCESSED_MEMORY_ENABLED,
            "use_processed_memory_for_acceptance": USE_PROCESSED_MEMORY_FOR_ACCEPTANCE,
            "processed_calibration_max_distance": PROCESSED_CALIBRATION_MAX_DISTANCE,
            "processed_calibration_margin_tolerance": PROCESSED_CALIBRATION_MARGIN_TOLERANCE,
            "processed_calibration_max_samples_per_class": PROCESSED_CALIBRATION_MAX_SAMPLES_PER_CLASS,
            "confidence_static": CONFIDENCE_THRESHOLD_STATIC,
            "confidence_dynamic": CONFIDENCE_THRESHOLD_DYNAMIC,
            "margin_static": MARGIN_THRESHOLD_STATIC,
            "margin_dynamic": MARGIN_THRESHOLD_DYNAMIC,
            "source": profile_source,
            # Threshold ini diterapkan ke raw_hand_presence_ratio.
            "raw_hand_presence": HAND_PRESENCE_THRESHOLD,
            "hand_presence": HAND_PRESENCE_THRESHOLD,
            # Threshold ini diterapkan ke raw_valid_shoulder_ratio.
            "raw_shoulder_visibility": SHOULDER_VISIBILITY_THRESHOLD,
            "shoulder_visibility": SHOULDER_VISIBILITY_THRESHOLD,
            "require_shoulders_for_acceptance": REQUIRE_SHOULDERS_FOR_ACCEPTANCE,
        },
        "backend_device": DEVICE_NAME,
        "backend_cpu_only": True,
        "gpu": False,
    }


def _safe_slug(value: Any, fallback: str = "none") -> str:
    text = str(value or "").strip().lower().replace(" ", "_")
    text = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in text)
    return text or fallback


def _personal_memory_target_dir(mode: str, target: str) -> Path:
    safe_mode = _safe_slug(mode, "unknown")
    safe_target = _safe_slug(target, "none")
    return PERSONAL_MEMORY_DIR / safe_mode / safe_target


def _personal_memory_quality_gate(
    mode: str,
    target: str,
    raw_frames: List[np.ndarray],
    seq_105x264: np.ndarray,
    diag: Dict[str, Any],
) -> Tuple[bool, List[str]]:
    reasons: List[str] = []

    mode_norm = norm_label(mode)
    target_norm = norm_label(target)

    if not mode_norm:
        reasons.append("empty_mode")

    if not target_norm:
        reasons.append("empty_target")

    raw_count = int(len(raw_frames or []))

    if raw_count < PERSONAL_MEMORY_MIN_RAW_FRAMES:
        reasons.append(
            f"too_few_raw_frames_{raw_count}_lt_{PERSONAL_MEMORY_MIN_RAW_FRAMES}"
        )

    seq = np.asarray(seq_105x264, dtype=np.float32)

    if seq.shape != (SEQUENCE_LENGTH, FEATURE_DIM):
        reasons.append(f"invalid_sequence_shape_{seq.shape}")

    raw_hp = float(diag.get("raw_hand_presence_ratio", 0.0))
    filled_hp = float(diag.get("filled_hand_presence_ratio", raw_hp))

    raw_shoulder = float(diag.get("raw_valid_shoulder_ratio", 0.0))
    filled_shoulder = float(diag.get("filled_valid_shoulder_ratio", raw_shoulder))

    if raw_hp < PERSONAL_MEMORY_MIN_HAND_PRESENCE:
        reasons.append(
            f"low_raw_hand_presence_{raw_hp:.3f}_lt_{PERSONAL_MEMORY_MIN_HAND_PRESENCE:.3f}"
        )

    # filled hand presence hanya diagnostic, tetapi kalau filled juga rendah,
    # berarti sequence benar-benar buruk.
    if filled_hp < PERSONAL_MEMORY_MIN_HAND_PRESENCE:
        reasons.append(
            f"low_filled_hand_presence_{filled_hp:.3f}_lt_{PERSONAL_MEMORY_MIN_HAND_PRESENCE:.3f}"
        )

    if raw_shoulder < PERSONAL_MEMORY_MIN_SHOULDER_RATIO:
        reasons.append(
            f"low_raw_shoulder_{raw_shoulder:.3f}_lt_{PERSONAL_MEMORY_MIN_SHOULDER_RATIO:.3f}"
        )

    # Jangan wajibkan filled shoulder jika threshold shoulder dibuat 0.
    # Tapi kalau threshold > 0, filled shoulder juga harus masuk akal.
    if PERSONAL_MEMORY_MIN_SHOULDER_RATIO > 0.0 and filled_shoulder < PERSONAL_MEMORY_MIN_SHOULDER_RATIO:
        reasons.append(
            f"low_filled_shoulder_{filled_shoulder:.3f}_lt_{PERSONAL_MEMORY_MIN_SHOULDER_RATIO:.3f}"
        )

    if PERSONAL_MEMORY_REJECT_EMPTY_HANDS:
        seq = np.asarray(seq_105x264, dtype=np.float32)

        if seq.shape == (SEQUENCE_LENGTH, FEATURE_DIM):
            right_present = float(np.mean(np.any(np.abs(seq[:, RIGHT_HAND_SLICE]) > EPS, axis=1)))
            left_present = float(np.mean(np.any(np.abs(seq[:, LEFT_HAND_SLICE]) > EPS, axis=1)))
            both_missing_ratio = float(
                np.mean(
                    np.logical_not(
                        np.logical_or(
                            np.any(np.abs(seq[:, RIGHT_HAND_SLICE]) > EPS, axis=1),
                            np.any(np.abs(seq[:, LEFT_HAND_SLICE]) > EPS, axis=1),
                        )
                    )
                )
            )

            if max(right_present, left_present) < PERSONAL_MEMORY_MIN_HAND_PRESENCE:
                reasons.append(
                    f"dominant_hand_presence_too_low_{max(right_present, left_present):.3f}_lt_{PERSONAL_MEMORY_MIN_HAND_PRESENCE:.3f}"
                )

            if both_missing_ratio > (1.0 - PERSONAL_MEMORY_MIN_HAND_PRESENCE):
                reasons.append(
                    f"too_many_empty_hand_frames_{both_missing_ratio:.3f}"
                )

    return len(reasons) == 0, reasons


def save_personal_memory_sample(
    mode: str,
    target: str,
    raw_frames: List[np.ndarray],
    seq_105x264: np.ndarray,
    probs: np.ndarray,
    diag: Dict[str, Any],
    result: Dict[str, Any],
    capture_active: bool,
) -> Dict[str, Any]:
    """
    Simpan sample kalibrasi personal.

    Syarat:
    - CALIBRATION_FEATURE_ENABLED harus True.
    - tombol/toggle capture harus ON.
    - raw frame minimal PERSONAL_MEMORY_MIN_RAW_FRAMES.
    - sequence harus 105x264.
    - quality gate harus lolos.

    Catatan:
    - Label simpan SELALU target soal, bukan prediksi model.
    - File ini dipakai sebagai personal memory prototype.
    """

    status: Dict[str, Any] = {
        "feature_enabled": bool(CALIBRATION_FEATURE_ENABLED),
        "capture_active": bool(capture_active),
        "attempted": False,
        "saved": False,
        "path": None,
        "reasons": [],
    }

    # [MASTER SWITCH] Jika PERSONAL_MEMORY_ENABLED mati, jangan simpan apapun.
    if not PERSONAL_MEMORY_ENABLED:
        status["reasons"].append("personal_memory_system_disabled")
        return status

    if not CALIBRATION_FEATURE_ENABLED:
        status["reasons"].append("calibration_feature_disabled")
        return status

    if not capture_active:
        status["reasons"].append("calibration_capture_off")
        return status

    status["attempted"] = True

    ok, reasons = _personal_memory_quality_gate(
        mode=mode,
        target=target,
        raw_frames=raw_frames,
        seq_105x264=seq_105x264,
        diag=diag,
    )

    if not ok:
        status["reasons"].extend(reasons)
        return status

    # ========================================================
    # USER-APPROVED CALIBRATION
    # ========================================================
    # Jangan tolak sample hanya karena model salah dengan confidence tinggi.
    # Mode kalibrasi berarti user sedang menjadi guru.
    # Label simpan adalah target soal, bukan prediksi model.
    #
    # Konflik model tetap disimpan sebagai metadata untuk audit,
    # tetapi tidak menggagalkan penyimpanan.
    # ========================================================
    pred_label = str(
        result.get("raw_prediction")
        or result.get("prediction")
        or ""
    )
    pred_conf = float(
        result.get("raw_model_confidence", result.get("confidence", 0.0))
    )

    status["model_conflict"] = bool(
        pred_label
        and pred_label.lower() != str(target).lower()
        and pred_conf > 0.80
    )
    status["model_conflict_label"] = pred_label
    status["model_conflict_confidence"] = pred_conf

    try:
        target_dir = _personal_memory_target_dir(mode, target)
        target_dir.mkdir(parents=True, exist_ok=True)

        ts = int(time.time() * 1000)
        safe_mode = _safe_slug(mode, "unknown")
        safe_target = _safe_slug(target, "none")
        filename = f"{ts}_{safe_mode}_{safe_target}.npz"
        out_path = target_dir / filename

        raw = (
            np.stack(
                [np.asarray(f, dtype=np.float32).reshape(FEATURE_DIM) for f in raw_frames],
                axis=0,
            ).astype(np.float32)
            if raw_frames
            else np.zeros((0, FEATURE_DIM), dtype=np.float32)
        )

        top3_labels = []
        top3_conf = []
        try:
            top3 = result.get("top3", [])
            if isinstance(top3, list):
                for item in top3[:3]:
                    top3_labels.append(str(item.get("label", "")))
                    top3_conf.append(float(item.get("confidence", 0.0)))
        except Exception:
            top3_labels = []
            top3_conf = []

        np.savez_compressed(
            out_path,
            # Data utama
            raw_frames=raw,
            sequence_105x264=np.asarray(seq_105x264, dtype=np.float32),
            probs=np.asarray(probs, dtype=np.float32),

            # Label benar dari soal, bukan prediksi model
            mode=np.asarray(str(mode), dtype="<U64"),
            target=np.asarray(str(target), dtype="<U128"),
            saved_label=np.asarray(str(target), dtype="<U128"),
            label_source=np.asarray("target_from_calibration_toggle", dtype="<U64"),

            # Metadata prediksi model saat sample disimpan
            raw_prediction=np.asarray(str(result.get("raw_prediction", "")), dtype="<U128"),
            final_prediction=np.asarray(str(result.get("prediction", "")), dtype="<U128"),
            accepted=np.asarray(bool(result.get("accepted", False)), dtype=np.bool_),
            is_correct=np.asarray(bool(result.get("is_correct", False)), dtype=np.bool_),
            confidence=np.asarray(float(result.get("confidence", 0.0)), dtype=np.float32),
            raw_model_confidence=np.asarray(
                float(result.get("raw_model_confidence", result.get("confidence", 0.0))),
                dtype=np.float32,
            ),
            margin=np.asarray(float(result.get("confidence_margin", 0.0)), dtype=np.float32),
 
            # Model conflict metadata
            model_conflict=np.asarray(bool(status.get("model_conflict", False)), dtype=np.bool_),
            model_conflict_label=np.asarray(str(status.get("model_conflict_label", "")), dtype="<U128"),
            model_conflict_confidence=np.asarray(float(status.get("model_conflict_confidence", 0.0)), dtype=np.float32),

            # Quality metrics
            raw_frame_count=np.asarray(int(raw.shape[0]), dtype=np.int32),
            raw_hand_presence_ratio=np.asarray(
                float(diag.get("raw_hand_presence_ratio", 0.0)), dtype=np.float32
            ),
            filled_hand_presence_ratio=np.asarray(
                float(diag.get("filled_hand_presence_ratio", 0.0)), dtype=np.float32
            ),
            raw_valid_shoulder_ratio=np.asarray(
                float(diag.get("raw_valid_shoulder_ratio", 0.0)), dtype=np.float32
            ),
            filled_valid_shoulder_ratio=np.asarray(
                float(diag.get("filled_valid_shoulder_ratio", 0.0)), dtype=np.float32
            ),

            # Temporal diagnostics
            src_fps=np.asarray(float(diag.get("src_fps", 0.0)), dtype=np.float32),
            temporal_policy=np.asarray(str(diag.get("temporal_policy", "")), dtype="<U128"),
            dynamic_window_policy=np.asarray(
                str(diag.get("dynamic_window_policy", "not_used")), dtype="<U128"
            ),
            orientation_variant=np.asarray(
                str(diag.get("orientation_variant", "base")), dtype="<U64"
            ),

            # Top-3 ringan
            top3_labels=np.asarray(top3_labels, dtype="<U128"),
            top3_confidence=np.asarray(top3_conf, dtype=np.float32),

            # Metadata penyimpanan
            approved=np.asarray(True, dtype=np.bool_),
            source=np.asarray("personal_calibration_toggle", dtype="<U64"),
            timestamp_ms=np.asarray(ts, dtype=np.int64),
            sequence_length=np.asarray(SEQUENCE_LENGTH, dtype=np.int32),
            feature_dim=np.asarray(FEATURE_DIM, dtype=np.int32),
        )

        # Batasi jumlah file per kelas agar tidak menumpuk.
        files = sorted(
            [p for p in target_dir.glob("*.npz") if p.is_file()],
            key=lambda x: x.stat().st_mtime,
        )

        if len(files) > PERSONAL_MEMORY_MAX_FILES_PER_CLASS:
            for old_file in files[: len(files) - PERSONAL_MEMORY_MAX_FILES_PER_CLASS]:
                try:
                    old_file.unlink()
                except Exception:
                    pass

        status["saved"] = True
        status["path"] = str(out_path)
        return status

    except Exception as exc:
        status["reasons"].append(f"save_error: {exc}")
        return status


# ============================================================
# FRAME STANDARDIZATION
# ============================================================

def _is_ratio_16_9(width: int, height: int) -> bool:
    if height <= 0:
        return False

    return abs((width / height) - FRAME_ASPECT) <= RATIO_TOLERANCE


def standardize_camera_frame(frame_bgr: np.ndarray) -> Tuple[np.ndarray, bool, str]:
    """
    Output selalu FRAME_WIDTH x FRAME_HEIGHT.

    Jika kamera sudah 16:9:
    - resize langsung ke FRAME_WIDTH x FRAME_HEIGHT.

    Jika kamera tidak 16:9:
    - tidak crop
    - tidak stretch
    - pakai letterbox agar tetap proporsional
    - status ratio menjadi warning.
    """

    if frame_bgr is None or frame_bgr.size == 0:
        blank = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)
        return blank, False, "empty_frame"

    h, w = frame_bgr.shape[:2]

    if _is_ratio_16_9(w, h):
        resized = cv2.resize(frame_bgr, (FRAME_WIDTH, FRAME_HEIGHT), interpolation=cv2.INTER_AREA)
        return resized, True, f"camera_ratio_ok_{w}x{h}"

    # Letterbox fallback.
    scale = min(FRAME_WIDTH / float(w), FRAME_HEIGHT / float(h))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    resized = cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)

    canvas = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)

    x0 = (FRAME_WIDTH - new_w) // 2
    y0 = (FRAME_HEIGHT - new_h) // 2

    canvas[y0:y0 + new_h, x0:x0 + new_w] = resized

    return canvas, False, f"camera_ratio_letterbox_{w}x{h}"


# ============================================================
# SKELETON DRAWING
# ============================================================

MP_DRAWING = mp.solutions.drawing_utils
MP_DRAWING_STYLES = mp.solutions.drawing_styles
MP_HOLISTIC = mp.solutions.holistic
MP_HANDS = mp.solutions.hands


def draw_preview_overlay(
    frame_bgr: np.ndarray,
    results_holistic: Any,
    results_hands: Any,
    state_snapshot: Dict[str, Any],
    hand_box: Optional[Dict[str, float]],
    ratio_ok: bool,
    ratio_status: str,
) -> np.ndarray:
    """
    Preview kamera bersih.

    Kontrak:
    - Python hanya menggambar skeleton/landmark.
    - Tidak menggambar teks status.
    - Tidak menggambar REC.
    - Tidak menggambar confidence.
    - Tidak menggambar warning ratio.
    - Tidak menggambar bounding box.
    - Semua tulisan/status tampil dari JS/HTML.
    """
    annotated = frame_bgr.copy()

    # ========================================================
    # HAND SKELETON FROM HOLISTIC
    # ========================================================
    try:
        if getattr(results_holistic, "right_hand_landmarks", None):
            MP_DRAWING.draw_landmarks(
                annotated,
                results_holistic.right_hand_landmarks,
                MP_HOLISTIC.HAND_CONNECTIONS,
                MP_DRAWING.DrawingSpec(
                    color=(80, 220, 80),
                    thickness=2,
                    circle_radius=3,
                ),
                MP_DRAWING.DrawingSpec(
                    color=(80, 220, 80),
                    thickness=2,
                ),
            )

        if getattr(results_holistic, "left_hand_landmarks", None):
            MP_DRAWING.draw_landmarks(
                annotated,
                results_holistic.left_hand_landmarks,
                MP_HOLISTIC.HAND_CONNECTIONS,
                MP_DRAWING.DrawingSpec(
                    color=(80, 220, 80),
                    thickness=2,
                    circle_radius=3,
                ),
                MP_DRAWING.DrawingSpec(
                    color=(80, 220, 80),
                    thickness=2,
                ),
            )
    except Exception:
        pass

    # ========================================================
    # FALLBACK HANDS SKELETON
    # ========================================================
    # Dipakai kalau Holistic gagal menangkap hand landmarks,
    # tetapi Hands fallback berhasil.
    try:
        if (
            results_hands is not None
            and getattr(results_hands, "multi_hand_landmarks", None)
            and not getattr(results_holistic, "right_hand_landmarks", None)
            and not getattr(results_holistic, "left_hand_landmarks", None)
        ):
            for hand_lms in results_hands.multi_hand_landmarks:
                MP_DRAWING.draw_landmarks(
                    annotated,
                    hand_lms,
                    MP_HANDS.HAND_CONNECTIONS,
                    MP_DRAWING.DrawingSpec(
                        color=(80, 220, 80),
                        thickness=2,
                        circle_radius=3,
                    ),
                    MP_DRAWING.DrawingSpec(
                        color=(80, 220, 80),
                        thickness=2,
                    ),
                )
    except Exception:
        pass

    # ========================================================
    # LIGHT UPPER BODY SKELETON
    # ========================================================
    # Tetap gambar bahu/lengan karena UI meminta tangan, wajah, bahu jelas.
    # Tidak ada teks.
    try:
        if getattr(results_holistic, "pose_landmarks", None):
            pose_lms = results_holistic.pose_landmarks.landmark

            pairs = [
                (11, 12),
                (11, 13),
                (13, 15),
                (12, 14),
                (14, 16),
            ]

            for a, b in pairs:
                if a < len(pose_lms) and b < len(pose_lms):
                    pa = pose_lms[a]
                    pb = pose_lms[b]

                    xa = int(pa.x * FRAME_WIDTH)
                    ya = int(pa.y * FRAME_HEIGHT)
                    xb = int(pb.x * FRAME_WIDTH)
                    yb = int(pb.y * FRAME_HEIGHT)

                    cv2.line(
                        annotated,
                        (xa, ya),
                        (xb, yb),
                        (255, 180, 60),
                        2,
                    )
                    cv2.circle(
                        annotated,
                        (xa, ya),
                        4,
                        (255, 180, 60),
                        -1,
                    )
                    cv2.circle(
                        annotated,
                        (xb, yb),
                        4,
                        (255, 180, 60),
                        -1,
                    )
    except Exception:
        pass

    return annotated





def make_error_preview(message: str = "") -> bytes:
    """
    Preview fallback bersih.

    Tidak menulis teks ke frame kamera.
    Error/status tetap dikirim lewat API/JS, bukan dicetak ke gambar MJPEG.
    """
    frame = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)

    ok, buf = cv2.imencode(
        ".jpg",
        frame,
        [int(cv2.IMWRITE_JPEG_QUALITY), PREVIEW_JPEG_QUALITY],
    )

    if not ok:
        return b""

    return bytes(buf)


# ============================================================
# CAMERA GRABBER (THREADED)
# ============================================================
class CameraGrabber:
    """
    Async camera grabber.

    Fungsi:
    - Thread ini mengambil frame kamera secepat kamera mampu.
    - Worker loop boleh lambat karena MediaPipe, tetapi buffer kamera tetap
      menyimpan frame mentah berdasarkan timestamp.
    - Mode GPU/camera_frames_105 mengambil frame dari buffer ini agar
      3.5 detik bisa mendekati 105 frame jika kamera benar-benar 30 FPS.
    """

    def __init__(self, index: int, width: int, height: int) -> None:
        self.index = int(index)
        self.width = int(width)
        self.height = int(height)

        self.cap = cv2.VideoCapture(self.index, cv2.CAP_V4L2)

        try:
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        except Exception:
            pass

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.cap.set(cv2.CAP_PROP_FPS, CAMERA_REQUEST_FPS)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not self.cap.isOpened():
            raise RuntimeError(f"Kamera index {self.index} tidak bisa dibuka.")

        self.lock = threading.RLock()
        self.stopped = False

        self.frame: Optional[np.ndarray] = None
        self.frame_id = 0
        self.frame_time = 0.0

        self.buffer: Deque[Tuple[int, float, np.ndarray]] = deque(
            maxlen=CAMERA_FRAME_BUFFER_MAX
        )

        self.thread: Optional[threading.Thread] = None

    def start(self) -> "CameraGrabber":
        if self.thread and self.thread.is_alive():
            return self

        self.stopped = False
        self.thread = threading.Thread(
            target=self._update_loop,
            name="sibigo-camera-grabber",
            daemon=True,
        )
        self.thread.start()
        return self

    def stop(self) -> None:
        self.stopped = True

        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=1.0)

        try:
            self.cap.release()
        except Exception:
            pass

    def _update_loop(self) -> None:
        while not self.stopped:
            ok, frame = self.cap.read()

            if not ok or frame is None:
                time.sleep(0.003)
                continue

            now = time.monotonic()

            with self.lock:
                self.frame_id += 1
                self.frame_time = now
                self.frame = frame
                self.buffer.append((self.frame_id, now, frame.copy()))

    def read(self) -> Tuple[bool, Optional[np.ndarray], int, float]:
        with self.lock:
            if self.frame is None:
                return False, None, self.frame_id, self.frame_time

            return True, self.frame.copy(), int(self.frame_id), float(self.frame_time)

    def frames_between(
        self,
        start_time: float,
        end_time: float,
        max_frames: int = RECORD_TARGET_RAW_FRAMES,
    ) -> List[np.ndarray]:
        with self.lock:
            rows = [
                (fid, ts, frame)
                for fid, ts, frame in list(self.buffer)
                if float(start_time) <= float(ts) <= float(end_time)
            ]

        if not rows:
            return []

        rows = sorted(rows, key=lambda x: x[1])

        if len(rows) > max_frames:
            idxs = np.linspace(0, len(rows) - 1, max_frames).round().astype(np.int64)
            rows = [rows[int(i)] for i in idxs]

        return [frame.copy() for _, _, frame in rows]

    def count_between(self, start_time: float, end_time: float) -> int:
        with self.lock:
            return sum(
                1
                for _, ts, _ in self.buffer
                if float(start_time) <= float(ts) <= float(end_time)
            )

def extract_raw_vecs_from_bgr_images(
    images: List[np.ndarray],
    holistic_model: Any,
    hands_model: Any,
) -> List[np.ndarray]:
    """
    Ubah BGR camera frames menjadi raw landmark vector 264.

    Dipakai hanya untuk CAPTURE_STRATEGY=camera_frames_105.
    Ini membuat recording bisa mengambil 105 camera frame dari buffer async,
    lalu baru diekstrak landmark-nya setelah recording selesai.
    """
    out: List[np.ndarray] = []

    total = max(len(images), 1)

    for img in images:
        if img is None:
            continue

        frame_bgr, _, _ = standardize_camera_frame(img)

        inference_bgr = cv2.resize(
            frame_bgr,
            (INFERENCE_WIDTH, INFERENCE_HEIGHT),
            interpolation=cv2.INTER_LINEAR,
        )

        rgb = cv2.cvtColor(inference_bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False

        res_holistic = holistic_model.process(rgb)
        res_hands = None

        need_hands_fallback = (
            not getattr(res_holistic, "right_hand_landmarks", None)
            or not getattr(res_holistic, "left_hand_landmarks", None)
        )

        if need_hands_fallback:
            res_hands = hands_model.process(rgb)

        vec = merge_hybrid_raw_264(res_holistic, res_hands)
        out.append(vec.astype(np.float32))

    return out



# ============================================================
# CAMERA MANAGER + ROUND CONTROLLER
# ============================================================

class CameraManager:
    def __init__(self, bundles: Dict[str, ModelBundle]) -> None:
        self.bundles = bundles

        self.lock = threading.RLock()
        self.stop_event = threading.Event()

        self.thread: Optional[threading.Thread] = None
        self.grabber: Optional[CameraGrabber] = None

        self.latest_jpeg: bytes = make_error_preview("Camera starting...")
        self.camera_ok = False
        self.camera_ratio_ok = False
        self.camera_status = "not_started"

        self.last_hand_box: Optional[Dict[str, float]] = None
        self.current_hand_box: Optional[Dict[str, float]] = None

        self.round_state: Dict[str, Any] = {
            "state": "idle",
            "mode": None,
            "target": None,
            "stable_frames": 0,
            "required_stable_frames": STABLE_HAND_FRAMES,
            "progress": 0.0,
            "frames_collected": 0,
            "result": None,
            "message": "",
            "error": None,
        }

        self.record_buffer: List[np.ndarray] = []
        self.record_start_time: Optional[float] = None
        self.record_end_time: Optional[float] = None
        self.record_elapsed_time = 0.0

        # Toggle tombol kalibrasi.
        # Hanya berpengaruh jika CALIBRATION_FEATURE_ENABLED=True.
        self.calibration_capture_active = False

    def start(self) -> None:
        if self.thread and self.thread.is_alive():
            return

        self.stop_event.clear()

        self.thread = threading.Thread(
            target=self._worker_loop,
            name="sibigo-camera-worker",
            daemon=True,
        )

        self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()

        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=2.0)

        if self.grabber is not None:
            try:
                self.grabber.stop()
            except Exception:
                pass

        self.grabber = None

    def _open_camera(self) -> CameraGrabber:
        grabber = CameraGrabber(CAMERA_INDEX, FRAME_WIDTH, FRAME_HEIGHT)
        return grabber.start()

    def _set_latest_jpeg(self, jpeg: bytes) -> None:
        with self.lock:
            self.latest_jpeg = jpeg

    def get_latest_jpeg(self) -> bytes:
        with self.lock:
            return self.latest_jpeg or make_error_preview("No frame")

    def get_status(self) -> Dict[str, Any]:
        with self.lock:
            payload = dict(self.round_state)

            payload.update(
                {
                    "ok": True,
                    "camera_ok": self.camera_ok,
                    "camera_status": self.camera_status,
                    "camera_ratio_ok": self.camera_ratio_ok,
                    "frame_width": FRAME_WIDTH,
                    "frame_height": FRAME_HEIGHT,
                    "stable_required": int(payload.get("required_stable_frames", STABLE_HAND_FRAMES)),

                    # Calibration UI status
                    "calibration_feature_enabled": bool(CALIBRATION_FEATURE_ENABLED),
                    "calibration_capture_active": bool(
                        self.calibration_capture_active if CALIBRATION_FEATURE_ENABLED else False
                    ),

                    # Personal memory tetap bisa aktif walaupun fitur tombol kalibrasi mati.
                    "personal_memory_enabled": bool(PERSONAL_MEMORY_ENABLED),
                }
            )

            return payload

    def get_calibration_status(self) -> Dict[str, Any]:
        with self.lock:
            active = bool(self.calibration_capture_active)

        return {
            "ok": True,
            "feature_enabled": bool(CALIBRATION_FEATURE_ENABLED),
            "capture_active": bool(active if CALIBRATION_FEATURE_ENABLED else False),

            "personal_memory_enabled": bool(PERSONAL_MEMORY_ENABLED),
            "processed_memory_enabled": bool(PROCESSED_MEMORY_ENABLED),
            "use_processed_memory_for_acceptance": bool(USE_PROCESSED_MEMORY_FOR_ACCEPTANCE),

            "personal_memory_dir": str(PERSONAL_MEMORY_DIR),
            "min_raw_frames": int(PERSONAL_MEMORY_MIN_RAW_FRAMES),
            "min_hand_presence": float(PERSONAL_MEMORY_MIN_HAND_PRESENCE),
            "min_shoulder_ratio": float(PERSONAL_MEMORY_MIN_SHOULDER_RATIO),

            "personal_memory_max_distance_static": float(PERSONAL_MEMORY_MAX_DISTANCE_STATIC),
            "personal_memory_max_distance_dynamic": float(PERSONAL_MEMORY_MAX_DISTANCE_DYNAMIC),
        }

    def set_calibration_capture(self, active: bool) -> Dict[str, Any]:
        if not CALIBRATION_FEATURE_ENABLED:
            with self.lock:
                self.calibration_capture_active = False

            return {
                "ok": False,
                "feature_enabled": False,
                "capture_active": False,
                "message": "Fitur kalibrasi dimatikan di server.",
            }

        with self.lock:
            self.calibration_capture_active = bool(active)

        payload = self.get_calibration_status()
        payload["message"] = (
            "Mode kalibrasi aktif. Sample valid akan disimpan ke personal_memory."
            if payload["capture_active"]
            else "Mode kalibrasi nonaktif. Sample baru tidak disimpan."
        )
        return payload

    def toggle_calibration_capture(self) -> Dict[str, Any]:
        if not CALIBRATION_FEATURE_ENABLED:
            return self.set_calibration_capture(False)

        with self.lock:
            next_state = not bool(self.calibration_capture_active)

        return self.set_calibration_capture(next_state)

    def _flush_data_buffers(self) -> None:
        """Bersihkan hanya buffer data frame tanpa mengganggu state UI round_state."""
        with self.lock:
            self.record_buffer = []
            self.record_start_time = None
            self.record_end_time = None
            self.record_elapsed_time = 0.0
            self.last_hand_box = None
            self.current_hand_box = None

    def start_round(self, mode: str, target: str) -> Tuple[bool, Dict[str, Any]]:
        mode = str(mode or "").strip().lower()
        target = str(target or "").strip()

        if not mode:
            return False, {"message": "mode wajib diisi."}

        if mode not in self.bundles:
            return False, {
                "message": f"Mode '{mode}' tidak tersedia.",
                "available_models": sorted(self.bundles.keys()),
            }

        if not target:
            return False, {"message": "target wajib diisi."}

        task_type = task_type_for_mode(mode)
        if task_type == "static":
            record_duration_ms = int(STATIC_RECORD_DURATION_MS)
        else:
            record_duration_ms = int(DYNAMIC_RECORD_DURATION_MS)
        record_duration_sec = max(float(record_duration_ms) / 1000.0, 0.5)
        required_stable_frames = int(STABLE_HAND_FRAMES)
        profile = RUNTIME_INFERENCE_PROFILES.get(mode, {})
        if isinstance(profile, dict) and "stable_frames" in profile:
            try:
                required_stable_frames = max(1, int(profile["stable_frames"]))
            except Exception:
                required_stable_frames = int(STABLE_HAND_FRAMES)

        with self.lock:
            state = str(self.round_state.get("state", "idle"))

            if state in ("recording", "predicting"):
                return False, {
                    "message": f"Ronde sedang berjalan: {state}. Tunggu selesai atau skip."
                }

            self.round_state = {
                "state": "waiting_hand",
                "mode": mode,
                "target": target,
                "stable_frames": 0,
                "required_stable_frames": required_stable_frames,
                "progress": 0.0,
                "frames_collected": 0,
                "result": None,
                "message": "Menunggu tangan stabil.",
                "error": None,
                "record_duration_ms": int(record_duration_ms),
                "task_type": task_type,
            }

            self._flush_data_buffers()

        return True, self.get_status()

    def skip_round(self) -> Dict[str, Any]:
        with self.lock:
            self.round_state = {
                "state": "idle",
                "mode": None,
                "target": None,
                "stable_frames": 0,
                "required_stable_frames": STABLE_HAND_FRAMES,
                "progress": 0.0,
                "frames_collected": 0,
                "result": None,
                "message": "Ronde dibatalkan.",
                "error": None,
            }

            self._flush_data_buffers()

        return self.get_status()

    def reset_session(self) -> Dict[str, Any]:
        return self.skip_round()

    def _get_state_snapshot(self) -> Dict[str, Any]:
        with self.lock:
            return dict(self.round_state)

    def _set_state_fields(self, **kwargs: Any) -> None:
        with self.lock:
            self.round_state.update(kwargs)

    def _handle_waiting_hand(self, raw_vec: np.ndarray, hand_box: Optional[Dict[str, float]]) -> None:
        with self.lock:
            current_state = str(self.round_state.get("state", "idle"))

            if current_state != "waiting_hand":
                return

            if is_hand_box_stable(self.last_hand_box, hand_box):
                stable = int(self.round_state.get("stable_frames", 0)) + 1
            else:
                stable = 0

            required_stable_frames = int(
                self.round_state.get("required_stable_frames", STABLE_HAND_FRAMES)
            )
            self.last_hand_box = hand_box
            self.current_hand_box = hand_box

            self.round_state["stable_frames"] = stable
            self.round_state["progress"] = 0.0
            self.round_state["frames_collected"] = 0
            self.round_state["message"] = (
                f"Tangan stabil {stable}/{required_stable_frames}"
            )

            if stable >= required_stable_frames:
                record_duration_ms = int(self.round_state.get("record_duration_ms", RECORD_DURATION_MS))
                record_duration_sec = max(float(record_duration_ms) / 1000.0, 0.5)
                self._flush_data_buffers()
                self.round_state["state"] = "recording"
                self.round_state["message"] = f"Merekam otomatis {record_duration_sec:.1f} detik."
                self.record_buffer = []
                self.record_start_time = time.monotonic()
                self.record_end_time = None
                self.record_elapsed_time = 0.0

    def _handle_recording(self, raw_vec: np.ndarray) -> None:
        """
        Recording adaptive.

        live_landmarks:
        - simpan raw_vec 264 langsung.
        - cocok untuk CPU-only karena tidak ada post-process berat setelah recording.

        camera_frames_105:
        - tidak simpan raw_vec dari worker loop.
        - frame mentah diambil dari CameraGrabber buffer berdasarkan timestamp.
        - cocok saat GPU TensorFlow tersedia / mesin kuat.
        """
        with self.lock:
            current_state = str(self.round_state.get("state", "idle"))

            if current_state != "recording":
                return

            now = time.monotonic()

            if self.record_start_time is None:
                self.record_start_time = now

            record_duration_ms = int(self.round_state.get("record_duration_ms", RECORD_DURATION_MS))
            record_duration_sec = max(float(record_duration_ms) / 1000.0, 0.5)
            elapsed = now - self.record_start_time
            progress = min(1.0, elapsed / record_duration_sec)

            if CAPTURE_STRATEGY == "live_landmarks":
                if len(self.record_buffer) < MAX_RAW_FRAMES_PER_ROUND:
                    vec = np.asarray(raw_vec, dtype=np.float32).reshape(FEATURE_DIM)
                    self.record_buffer.append(vec.copy())

                frames_collected = len(self.record_buffer)

            else:
                # camera_frames_105:
                # frame asli dikumpulkan oleh CameraGrabber, bukan record_buffer.
                if self.grabber is not None:
                    frames_collected = self.grabber.count_between(
                        float(self.record_start_time),
                        float(now),
                    )
                else:
                    frames_collected = 0

            self.round_state["progress"] = progress
            self.round_state["frames_collected"] = int(frames_collected)
            self.round_state["capture_strategy"] = CAPTURE_STRATEGY
            self.round_state["message"] = (
                f"Merekam {progress * 100:.0f}% "
                f"({int(frames_collected)} frame, {CAPTURE_STRATEGY})."
            )

            if elapsed >= record_duration_sec:
                self.record_end_time = now
                self.record_elapsed_time = elapsed
                self.round_state["state"] = "predicting"
                self.round_state["progress"] = 1.0
                self.round_state["message"] = "Memproses prediksi."

    def _handle_predicting_if_needed(self, holistic_model, hands_model) -> None:
        with self.lock:
            current_state = str(self.round_state.get("state", "idle"))

            if current_state != "predicting":
                return

            mode = str(self.round_state.get("mode") or "")
            target = str(self.round_state.get("target") or "")

            record_duration_ms = int(self.round_state.get("record_duration_ms", RECORD_DURATION_MS))
            elapsed_time = getattr(
                self,
                "record_elapsed_time",
                max(float(record_duration_ms) / 1000.0, 0.5),
            )

            record_start_time = self.record_start_time
            record_end_time = self.record_end_time

            # Untuk live_landmarks, record_buffer sudah berisi raw_vec 264.
            live_landmark_frames = [f.copy() for f in self.record_buffer]

        # ========================================================
        # BUILD RAW FRAMES BY CAPTURE STRATEGY
        # ========================================================

        if CAPTURE_STRATEGY == "camera_frames_105":
            if self.grabber is None or record_start_time is None or record_end_time is None:
                raw_frames = []
                recorded_camera_frames = []
            else:
                recorded_camera_frames = self.grabber.frames_between(
                    start_time=float(record_start_time),
                    end_time=float(record_end_time),
                    max_frames=RECORD_TARGET_RAW_FRAMES,
                )

                with self.lock:
                    self.round_state["message"] = (
                        f"Ekstraksi landmark {len(recorded_camera_frames)} frame kamera..."
                    )
                    self.round_state["analysis_frames_total"] = len(recorded_camera_frames)
                    self.round_state["analysis_frames_done"] = 0

                raw_frames = []
                total = max(len(recorded_camera_frames), 1)

                for i, img in enumerate(recorded_camera_frames):
                    with self.lock:
                        pct = int((i / total) * 100)
                        self.round_state["message"] = f"Analisis landmark {pct}%"
                        self.round_state["analysis_frames_done"] = i

                    frame_bgr, _, _ = standardize_camera_frame(img)

                    inference_bgr = cv2.resize(
                        frame_bgr,
                        (INFERENCE_WIDTH, INFERENCE_HEIGHT),
                        interpolation=cv2.INTER_LINEAR,
                    )

                    rgb = cv2.cvtColor(inference_bgr, cv2.COLOR_BGR2RGB)
                    rgb.flags.writeable = False

                    res_holistic = holistic_model.process(rgb)
                    res_hands = None

                    need_hands_fallback = (
                        not getattr(res_holistic, "right_hand_landmarks", None)
                        or not getattr(res_holistic, "left_hand_landmarks", None)
                    )

                    if need_hands_fallback:
                        res_hands = hands_model.process(rgb)

                    raw_frames.append(
                        merge_hybrid_raw_264(res_holistic, res_hands).astype(np.float32)
                    )

                with self.lock:
                    self.round_state["analysis_frames_done"] = len(raw_frames)

        else:
            # CPU/adaptive mode: langsung pakai landmark yang sudah dikumpulkan saat recording.
            raw_frames = [
                np.asarray(f, dtype=np.float32).reshape(FEATURE_DIM)
                for f in live_landmark_frames
            ]

            recorded_camera_frames = []

        result: Optional[Dict[str, Any]] = None
        error_message: Optional[str] = None
        seq: Optional[np.ndarray] = None
        probs: Optional[np.ndarray] = None
        diag: Optional[Dict[str, Any]] = None

        try:
            if mode not in self.bundles:
                raise RuntimeError(f"Mode '{mode}' tidak tersedia.")

            # Minimal prediksi dibuat sedikit lebih longgar agar sistem tidak sering error.
            # Personal memory tetap memakai PERSONAL_MEMORY_MIN_RAW_FRAMES=40 untuk kualitas simpan.
            MIN_FRAMES_REQUIRED = int(os.getenv("MIN_FRAMES_REQUIRED_FOR_PREDICT", "30"))

            if len(raw_frames) < MIN_FRAMES_REQUIRED:
                result = {
                    "ok": True,
                    "type": "final",
                    "accepted": False,
                    "prediction": None,
                    "raw_prediction": None,
                    "confidence": 0.0,
                    "top3": [],
                    "mode": mode,
                    "target": target,
                    "is_correct": False,
                    "not_sure": True,
                    "not_sure_reasons": ["too_few_frames"],
                    "message": (
                        f"Frame terlalu sedikit ({len(raw_frames)}). "
                        "Pastikan tangan terlihat jelas di kamera."
                    ),
                    "frames_received": len(raw_frames),
                    "frames_used": 0,
                    "hand_presence_ratio": 0.0,
                    "temporal_policy": "too_few_frames",
                }
            else:
                bundle = self.bundles[mode]
                task_type = task_type_for_mode(mode)
                if str(target or "").strip().upper() in ("J", "Z"):
                    task_type = "dynamic"
                
                src_fps = len(raw_frames) / elapsed_time if elapsed_time > 0 else 30.0

                seq, diag = make_sequence_105x264(
                    raw_frames, 
                    task_type=task_type, 
                    src_fps=src_fps,
                    mode_hint=mode
                )

                if seq.shape != (SEQUENCE_LENGTH, FEATURE_DIM):
                    raise RuntimeError(f"Sequence invalid: {seq.shape}")

                probs, variant_diag = predict_probs_base(bundle, seq)
                diag.update(variant_diag)
                diag["record_duration_ms"] = int(record_duration_ms)
                diag["capture_strategy"] = CAPTURE_STRATEGY
                diag["tf_gpu_available"] = bool(TF_GPU_AVAILABLE)
                diag["tf_gpu_names"] = list(TF_GPU_NAMES)
                diag["recorded_camera_frames"] = int(len(recorded_camera_frames))
                diag["recorded_landmark_frames"] = int(len(raw_frames))
                diag["record_target_raw_frames"] = int(RECORD_TARGET_RAW_FRAMES)

                result = build_prediction_response(bundle, probs, diag, target, seq=seq)

                with self.lock:
                    calibration_capture_active = bool(self.calibration_capture_active)

                personal_memory_save = save_personal_memory_sample(
                    mode=mode,
                    target=target,
                    raw_frames=raw_frames,
                    seq_105x264=seq,
                    probs=probs,
                    diag=diag,
                    result=result,
                    capture_active=calibration_capture_active,
                )

                if isinstance(result, dict):
                    result["personal_memory_save"] = personal_memory_save

        except Exception as exc:
            error_message = str(exc)

        with self.lock:
            # Flush buffers ONLY once after process completed
            self._flush_data_buffers()
            if error_message:
                self.round_state["state"] = "error"
                self.round_state["error"] = error_message
                self.round_state["message"] = f"Backend gagal prediksi: {error_message}"
                self.round_state["result"] = None

            else:
                self.round_state["state"] = "done"
                self.round_state["progress"] = 1.0
                self.round_state["result"] = result
                self.round_state["message"] = (
                    result.get("message", "Prediksi selesai.")
                    if isinstance(result, dict)
                    else "Prediksi selesai."
                )

    def _worker_loop(self) -> None:
        try:
            self.grabber = self._open_camera()

            with self.lock:
                self.camera_ok = True
                self.camera_status = f"camera_opened_index_{CAMERA_INDEX}"

        except Exception as exc:
            with self.lock:
                self.camera_ok = False
                self.camera_status = f"camera_error: {exc}"
                self.latest_jpeg = make_error_preview(str(exc))

            return

        with MP_HOLISTIC.Holistic(
            static_image_mode=False,
            model_complexity=0,
            min_detection_confidence=MP_DET_CONF,
            min_tracking_confidence=MP_TRK_CONF,
        ) as holistic, MP_HANDS.Hands(
            static_image_mode=False,
            max_num_hands=2,
            model_complexity=0,
            min_detection_confidence=MP_DET_CONF,
            min_tracking_confidence=MP_TRK_CONF,
        ) as hands:

            last_seen_frame_id = -1
            while not self.stop_event.is_set():
                if self.grabber is None:
                    time.sleep(0.05)
                    continue

                ok, frame_bgr, frame_id, frame_ts = self.grabber.read()

                if not ok or frame_bgr is None:
                    time.sleep(0.003)
                    continue
 
                # Jangan proses frame yang sama berkali-kali.
                if frame_id == last_seen_frame_id:
                    time.sleep(0.001)
                    continue
 
                last_seen_frame_id = frame_id

                frame_bgr, ratio_ok, ratio_status = standardize_camera_frame(frame_bgr)

                # MODEL FRAME VS PREVIEW FRAME
                # ============================================================
                # frame_for_model:
                # - tidak di-mirror
                # - dipakai untuk MediaPipe Holistic + Hands
                # - dipakai untuk membentuk raw_vec 264 dimensi
                # - dipakai untuk sequence 105x264 dan prediksi Keras
                #
                # frame_for_preview:
                # - mode debugging akurasi: tidak di-mirror agar skeleton sejajar visual
                # - hanya untuk MJPEG /video_feed
                # - tidak boleh masuk ke model
                # ============================================================
                # [REDUCED COPIES]
                frame_for_model = frame_bgr
                frame_for_preview = frame_bgr

                state_snapshot = self._get_state_snapshot()
                state = str(state_snapshot.get("state", "idle"))
                with self.lock:
                    self.camera_ok = True
                    self.camera_ratio_ok = ratio_ok
                    self.camera_status = ratio_status

 
                # ========================================================
                # IDLE FAST PREVIEW
                # ========================================================
                if state == "idle":
                    ok_jpg, buf = cv2.imencode(
                        ".jpg",
                        frame_for_preview,
                        [int(cv2.IMWRITE_JPEG_QUALITY), PREVIEW_JPEG_QUALITY],
                    )
 
                    if ok_jpg:
                        self._set_latest_jpeg(bytes(buf))
 
                    time.sleep(0.001)
                    continue
 
                try:
                    # [DUAL-RESOLUTION]
                    # - Display memakai frame_for_preview (720p)
                    # - MediaPipe memakai inference_rgb (360p) untuk kecepatan maksimal.
                    # [TURBO RESIZE] INTER_NEAREST untuk kecepatan maksimal.
                    inference_bgr = cv2.resize(
                        frame_for_model,
                        (INFERENCE_WIDTH, INFERENCE_HEIGHT),
                        interpolation=cv2.INTER_LINEAR,
                    )
                    rgb = cv2.cvtColor(inference_bgr, cv2.COLOR_BGR2RGB)
                    rgb.flags.writeable = False
 
                    results_holistic = holistic.process(rgb)
                    results_hands = None
 
                    need_hands_fallback = (
                        not getattr(results_holistic, "right_hand_landmarks", None)
                        or not getattr(results_holistic, "left_hand_landmarks", None)
                    )
                    if need_hands_fallback:
                        results_hands = hands.process(rgb)

                    raw_vec = merge_hybrid_raw_264(results_holistic, results_hands)
                    hand_box = hand_box_from_raw_264(raw_vec)

                    state_snapshot = self._get_state_snapshot()
                    state = str(state_snapshot.get("state", "idle"))

                    if state == "waiting_hand":
                        self._handle_waiting_hand(raw_vec, hand_box)

                    elif state == "recording":
                        # Recording tetap lewat MediaPipe agar skeleton tetap muncul.
                        # Yang disimpan adalah raw_vec 264, bukan BGR frame.
                        self._handle_recording(raw_vec)

                    elif state == "predicting":
                        self._handle_predicting_if_needed(holistic, hands)

                    state_snapshot = self._get_state_snapshot()

                    # Mode debugging: preview tidak mirror agar overlay sejajar visual.
                    annotated = draw_preview_overlay(
                        frame_bgr=frame_for_preview,
                        results_holistic=results_holistic,
                        results_hands=results_hands,
                        state_snapshot=state_snapshot,
                        hand_box=hand_box,
                        ratio_ok=ratio_ok,
                        ratio_status=ratio_status,
                    )

                    ok_jpg, buf = cv2.imencode(
                        ".jpg",
                        annotated,
                        [int(cv2.IMWRITE_JPEG_QUALITY), PREVIEW_JPEG_QUALITY],
                    )

                    if ok_jpg:
                        self._set_latest_jpeg(bytes(buf))

                except Exception as exc:
                    with self.lock:
                        self.camera_status = f"processing_error: {exc}"
                        self.latest_jpeg = make_error_preview(f"Processing error: {exc}")

                time.sleep(0.001)


CAMERA = CameraManager(BUNDLES)
CAMERA.start()


# ============================================================
# FLASK APP
# ============================================================

app = Flask(__name__, static_folder=None)

if CORS is not None:
    CORS(app)


def error_response(
    message: str,
    code: str = "bad_request",
    status: int = 400,
    **extra: Any,
):
    payload = {
        "ok": False,
        "type": "error",
        "code": code,
        "message": message,
    }

    payload.update(extra)

    return jsonify(payload), status


@app.get("/")
def serve_index():
    path = STATIC_DIR / "index.html"

    if path.exists():
        return send_from_directory(STATIC_DIR, "index.html")

    return error_response("index.html not found", "not_found", 404)


@app.get("/script.js")
def serve_script():
    return send_from_directory(
        STATIC_DIR,
        "script.js",
        mimetype="application/javascript",
    )


@app.get("/styles.css")
def serve_styles():
    return send_from_directory(
        STATIC_DIR,
        "styles.css",
        mimetype="text/css",
    )


@app.get("/assets/<path:filename>")
def serve_assets(filename: str):
    return send_from_directory(STATIC_DIR / "assets", filename)


@app.get("/favicon.ico")
def serve_favicon():
    for name in ("favicon.ico", "logo.ico", "logo.png"):
        p = STATIC_DIR / "assets" / name

        if p.exists():
            return send_from_directory(STATIC_DIR / "assets", name)

    return "", 204


@app.get("/video_feed")
def video_feed():
    # [OPTIMIZED MJPEG] Preview di-deliver pada 24 fps.
    # Worker loop bebas berjalan secepat mungkin (sleep=0.001) untuk mengumpulkan frame.
    stream_fps = min(float(PREVIEW_FPS), 24.0)
    stream_delay = 1.0 / max(stream_fps, 1.0)

    def generate():
        boundary = b"--frame\r\n"

        while True:
            jpg = CAMERA.get_latest_jpeg()

            if not jpg:
                jpg = make_error_preview("No frame")

            yield (
                boundary
                + b"Content-Type: image/jpeg\r\n"
                + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                + jpg
                + b"\r\n"
            )

            time.sleep(stream_delay)

    return Response(
        generate(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.get("/api/health")
def api_health():
    status = CAMERA.get_status()

    active_key = next(iter(BUNDLES.keys()))
    active = BUNDLES[active_key]

    return jsonify(
        {
            "ok": True,
            "server": "SIBIGO Flask Camera Pipeline V2",
            "device": DEVICE_NAME,
            "gpu": bool(TF_GPU_AVAILABLE and not FORCE_CPU),
            "cpu_only": bool(not TF_GPU_AVAILABLE or FORCE_CPU),
            "tf_gpu_available": bool(TF_GPU_AVAILABLE),
            "tf_gpu_names": list(TF_GPU_NAMES),
            "accelerator": SIBIGO_ACCELERATOR,
            "capture_strategy": CAPTURE_STRATEGY,
            "cpu_threads": INFERENCE_CPU_THREADS,
            "calibration": {
                "feature_enabled": bool(CALIBRATION_FEATURE_ENABLED),
                "capture_active": bool(CAMERA.get_calibration_status().get("capture_active", False)) if CALIBRATION_FEATURE_ENABLED else False,

                # Memory read switches
                "personal_memory_enabled": bool(PERSONAL_MEMORY_ENABLED),
                "processed_memory_enabled": bool(PROCESSED_MEMORY_ENABLED),
                "use_processed_memory_for_acceptance": bool(USE_PROCESSED_MEMORY_FOR_ACCEPTANCE),

                # Paths / gates
                "personal_memory_dir": str(PERSONAL_MEMORY_DIR),
                "min_raw_frames": int(PERSONAL_MEMORY_MIN_RAW_FRAMES),
                "min_hand_presence": float(PERSONAL_MEMORY_MIN_HAND_PRESENCE),
                "min_shoulder_ratio": float(PERSONAL_MEMORY_MIN_SHOULDER_RATIO),

                # Thresholds
                "personal_memory_max_distance_static": float(PERSONAL_MEMORY_MAX_DISTANCE_STATIC),
                "personal_memory_max_distance_dynamic": float(PERSONAL_MEMORY_MAX_DISTANCE_DYNAMIC),
                "processed_memory_max_distance": float(PROCESSED_CALIBRATION_MAX_DISTANCE),
            },
            "camera": {
                "index": CAMERA_INDEX,
                "ok": status.get("camera_ok", False),
                "status": status.get("camera_status", ""),
                "ratio_ok": status.get("camera_ratio_ok", False),
                "frame_width": FRAME_WIDTH,
                "frame_height": FRAME_HEIGHT,
                "inference_width": INFERENCE_WIDTH,
                "inference_height": INFERENCE_HEIGHT,
                "camera_request_fps": CAMERA_REQUEST_FPS,
                "record_target_raw_frames": RECORD_TARGET_RAW_FRAMES,
            },
            "contract": {
                "preview": "GET /video_feed MJPEG",
                "round_start": "POST /api/start_round",
                "round_status": "GET /api/round_status",
                "skip_round": "POST /api/skip_round",
                "reset_session": "POST /api/reset_session",
                "frame_width": FRAME_WIDTH,
                "frame_height": FRAME_HEIGHT,
                "duration_ms": RECORD_DURATION_MS,
                "sequence_shape": [SEQUENCE_LENGTH, FEATURE_DIM],
                "no_browser_camera": True,
                "no_browser_mediapipe": True,
                "no_jpeg_upload": True,
                "no_websocket": True,
                "no_video_base64": True,
            },
            "active_model": active.key,
            "active_model_display": active.display_name,
            "available_models": sorted(BUNDLES.keys()),
            "classes": active.actions,
        }
    )


@app.get("/api/models")
def api_models():
    return jsonify(
        {
            "ok": True,
            "models": [BUNDLES[k].public_metadata() for k in sorted(BUNDLES.keys())],
            "active_model": next(iter(BUNDLES.keys())),
            "contract": {
                "frame_width": FRAME_WIDTH,
                "frame_height": FRAME_HEIGHT,
                "duration_ms": RECORD_DURATION_MS,
                "sequence_shape": [SEQUENCE_LENGTH, FEATURE_DIM],
                "preview_endpoint": "/video_feed",
                "start_round_endpoint": "/api/start_round",
                "status_endpoint": "/api/round_status",
            },
        }
    )


@app.post("/api/start_round")
def api_start_round():
    obj = request.get_json(silent=True) or {}

    mode = str(obj.get("mode", obj.get("model", ""))).strip().lower()
    target = str(obj.get("target", "")).strip()

    ok, payload = CAMERA.start_round(mode, target)

    if not ok:
        return error_response(
            payload.get("message", "Gagal memulai ronde."),
            "start_round_failed",
            400,
            **payload,
        )

    return jsonify(payload)


@app.get("/api/round_status")
def api_round_status():
    return jsonify(CAMERA.get_status())


@app.post("/api/skip_round")
def api_skip_round():
    return jsonify(CAMERA.skip_round())


@app.post("/api/reset_session")
def api_reset_session():
    return jsonify(CAMERA.reset_session())


@app.get("/api/calibration/status")
def api_calibration_status():
    if not CALIBRATION_FEATURE_ENABLED:
        return error_response(
            "Fitur kalibrasi dimatikan di server.",
            "calibration_feature_disabled",
            404,
            feature_enabled=False,
            personal_memory_enabled=PERSONAL_MEMORY_ENABLED,
        )

    return jsonify(CAMERA.get_calibration_status())


@app.post("/api/calibration/toggle")
def api_calibration_toggle():
    if not CALIBRATION_FEATURE_ENABLED:
        return error_response(
            "Fitur kalibrasi dimatikan di server.",
            "calibration_feature_disabled",
            404,
            feature_enabled=False,
            personal_memory_enabled=PERSONAL_MEMORY_ENABLED,
        )

    obj = request.get_json(silent=True) or {}

    if "active" in obj:
        active = bool(obj.get("active"))
        payload = CAMERA.set_calibration_capture(active)
    else:
        payload = CAMERA.toggle_calibration_capture()

    return jsonify(payload)


@app.post("/api/restart_camera")
def api_restart_camera():
    CAMERA.stop()
    time.sleep(0.25)
    CAMERA.start()

    return jsonify(
        {
            "ok": True,
            "message": "Camera restart requested.",
            "status": CAMERA.get_status(),
        }
    )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    purge_global_caches()
    port = int(os.getenv("PORT", "8000"))
    
    print("=" * 72)
    print("SIBIGO FLASK CAMERA PIPELINE V2")
    print("=" * 72)
    print(f"ACCESS_LOCAL : http://127.0.0.1:{port}")
    print(f"CAMERA_INDEX : {CAMERA_INDEX}")
    print(f"FRAME        : {FRAME_WIDTH}x{FRAME_HEIGHT}")
    print(f"SEQUENCE     : {SEQUENCE_LENGTH}x{FEATURE_DIM}")
    print(f"RECORD       : {RECORD_DURATION_MS} ms")
    print(f"STABLE_HAND  : {STABLE_HAND_FRAMES} frames")
    print(f"MODELS       : {', '.join(sorted(BUNDLES.keys()))}")
    print(f"MEMORY       : {'ENABLED' if PERSONAL_MEMORY_ENABLED else 'DISABLED'}")
    print(f"CALIBRATION  : {'ENABLED' if CALIBRATION_FEATURE_ENABLED else 'DISABLED'}")
    print("=" * 72)

    try:
        app.run(
            host="127.0.0.1",
            port=port,
            debug=False,
            threaded=True,
        )
    finally:
        CAMERA.stop()
