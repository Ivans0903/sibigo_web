// script.js — SIBIGO Flask Camera Pipeline V2
// ============================================================
// KONTRAK AKTIF:
// - Browser hanya UI + preview + gamifikasi.
// - Kamera dipegang Python/OpenCV.
// - Skeleton digambar backend Python.
// - Preview kamera dari Flask endpoint /video_feed.
// - Frontend tidak membuka kamera sisi klien.
// - Frontend tidak menjalankan pemrosesan landmark sisi klien.
// - Frontend tidak capture JPEG frames.
// - Frontend tidak upload frame/video.
// - Frontend tidak memakai transport streaming dua arah.
// - Frontend tidak memakai perekaman video sisi klien.
// ============================================================


// ============================================================
// CONFIG
// ============================================================

const APP_CONFIG = window.APP_CONFIG || {};

function resolveApiBase() {
  const sameOrigin =
    window.location.origin && window.location.origin !== "null"
      ? window.location.origin.replace(/\/$/, "")
      : "http://127.0.0.1:8000";

  const configured =
    typeof APP_CONFIG.API_BASE === "string" ? APP_CONFIG.API_BASE.trim() : "";

  if (!configured) return sameOrigin;

  if (/^https?:\/\//i.test(configured)) {
    try {
      const u = new URL(configured);

      if (
        u.hostname === "0.0.0.0" ||
        u.hostname === "::" ||
        u.hostname === "[::]"
      ) {
        return sameOrigin;
      }

      return u.origin.replace(/\/$/, "");
    } catch (_) {
      return sameOrigin;
    }
  }

  const path = configured.startsWith("/") ? configured : `/${configured}`;
  return `${sameOrigin}${path}`.replace(/\/$/, "");
}

const API_BASE = resolveApiBase();

const ENDPOINTS = {
  health: `${API_BASE}/api/health`,
  models: `${API_BASE}/api/models`,
  videoFeed: `${API_BASE}/video_feed`,
  startRound: `${API_BASE}/api/start_round`,
  roundStatus: `${API_BASE}/api/round_status`,
  skipRound: `${API_BASE}/api/skip_round`,
  resetSession: `${API_BASE}/api/reset_session`,

  calibrationStatus: `${API_BASE}/api/calibration/status`,
  calibrationToggle: `${API_BASE}/api/calibration/toggle`,
};

const POLL_INTERVAL_MS = 250;
const NEXT_AFTER_CORRECT_MS = 900;
const RETRY_AFTER_WRONG_MS = 1200;
const RETRY_AFTER_NOT_SURE_MS = 1200;

const QUIET_CONSOLE = true;

function logInfo(...args) {
  if (!QUIET_CONSOLE) console.info(...args);
}

function logWarn(...args) {
  if (!QUIET_CONSOLE) console.warn(...args);
}

function logError(...args) {
  if (!QUIET_CONSOLE) console.error(...args);
}

logInfo("[SIBIGO] Flask Camera Pipeline V2 JS aktif:", {
  API_BASE,
  videoFeed: ENDPOINTS.videoFeed,
  roundStatus: ENDPOINTS.roundStatus,
});


// ============================================================
// DOM HELPERS
// ============================================================

function $(id) {
  return document.getElementById(id);
}

const progressBar = $("progressBar");
const progressMeta = $("progressMeta");

const predictionText = $("predictionText");
const confText = $("confText");
const hintText = $("hintText");
const verifyBadge = $("verifyBadge");

const loadingOverlay = $("loadingOverlay");
const loadingHint = $("loadingHint");
const statusText = $("statusText");
const connDot = $("connDot");
const timerText = $("timerText");

const btnStartRound = $("btnStartRound");
const btnSkipQuestion = $("btnSkipQuestion");
const btnCalibrationToggle = $("btnCalibrationToggle");
const calibrationHint = $("calibrationHint");

const targetWord = $("targetWord");
const celebrate = $("celebrate");

const roundNow = $("roundNow");
const roundTotal = $("roundTotal");
const scoreText = $("scoreText");
const streakText = $("streakText");

const categoryGrid = $("categoryGrid");
const levelGrid = $("levelGrid");
const levelHeaderName = $("levelHeaderName");
const gameCategoryName = $("gameCategoryName");
const gameLevelName = $("gameLevelName");

const screenLanding = $("screenLanding");
const screenCategory = $("screenCategory");
const screenLevel = $("screenLevel");
const screenGame = $("screenGame");

const btnGoStart = $("btnGoStart");
const btnHow = $("btnHow");
const howBox = $("howBox");
const btnBackToLanding = $("btnBackToLanding");
const btnBackToCategory = $("btnBackToCategory");
const btnQuitGame = $("btnQuitGame");

const finishModal = $("finishModal");
const finishModelName = $("finishModelName");
const btnFinishToCategory = $("btnFinishToCategory");
const btnFinishToLanding = $("btnFinishToLanding");

let cameraFeed = $("cameraFeed");


// ============================================================
// STATE
// ============================================================

let modelsCatalog = [];
let modelMap = new Map();

let activeModelKey = "";
let activeModelMeta = null;

let words = [];
let idx = 0;
let score = 0;
let streak = 0;
let currentTarget = null;

let pollTimer = null;
let pollBusy = false;
let roundInFlight = false;
let handledDoneForCurrentRound = false;

let lastBackendState = "idle";
let lastStatusPayload = null;

let calibrationFeatureEnabled = false;
let calibrationCaptureActive = false;
let personalMemoryEnabled = false;
let processedMemoryEnabled = false;
let useProcessedForAcceptance = false;


// ============================================================
// UI BASIC
// ============================================================

function setConn(ok) {
  if (!connDot) return;

  connDot.style.background = ok
    ? "rgba(52,211,153,1)"
    : "rgba(251,113,133,1)";

  connDot.style.boxShadow = ok
    ? "0 0 0 6px rgba(52,211,153,0.18)"
    : "0 0 0 6px rgba(251,113,133,0.18)";
}

function setStatus(text, ok = null) {
  if (statusText) statusText.textContent = text;

  if (ok === true) setConn(true);
  if (ok === false) setConn(false);
}

function setHint(text = "", show = true) {
  if (!hintText) return;

  hintText.textContent = text || "";
  hintText.style.opacity = show ? "1" : "0";
}

function setVerify(stateClass, text) {
  if (!verifyBadge) return;

  verifyBadge.classList.remove(
    "verify-badge--idle",
    "verify-badge--good",
    "verify-badge--bad"
  );

  verifyBadge.classList.add(stateClass);
  verifyBadge.textContent = text;
}

function showScreen(screen) {
  [screenLanding, screenCategory, screenLevel, screenGame].forEach((s) => {
    if (s) s.classList.remove("screen--active");
  });

  if (screen) screen.classList.add("screen--active");
}

function isGameScreenVisible() {
  return Boolean(screenGame && screenGame.classList.contains("screen--active"));
}

function resetResultUI() {
  if (predictionText) {
    predictionText.textContent = "Menunggu Gerakan...";
    predictionText.className = "result-mini__pred";
  }

  if (confText) {
    confText.textContent = "";
    confText.style.opacity = "0";
  }

  setHint("", false);
}

function displayPrediction(kind, pred, conf, extra = "", top3 = []) {
  if (predictionText) {
    predictionText.textContent = pred || "-";
  }

  if (confText) {
    const confPct = Number.isFinite(conf)
      ? `${(conf * 100).toFixed(1)}%`
      : "-";

    confText.textContent = `Keyakinan: ${confPct}`;
    confText.style.opacity = "1";
  }

  let hint = extra || "";

  if (kind !== "not-sure" && Array.isArray(top3) && top3.length > 0) {
    const top3Text = top3
      .slice(0, 3)
      .map((x) => {
        const label = String(x.label || "-");
        const c = Number(x.confidence || 0);
        return `${label} ${(c * 100).toFixed(0)}%`;
      })
      .join(" • ");

    hint = hint ? `${hint} | Top3: ${top3Text}` : `Top3: ${top3Text}`;
  }

  setHint(hint, Boolean(hint));

  if (predictionText) {
    if (kind === "error") {
      predictionText.className = "result-mini__pred text-red-300";
    } else if (kind === "final") {
      predictionText.className = "result-mini__pred text-emerald-300";
    } else if (kind === "not-sure") {
      predictionText.className = "result-mini__pred text-amber-300";
    } else {
      predictionText.className = "result-mini__pred text-sky-300";
    }
  }
}

function displayError(message, extra = "") {
  displayPrediction(
    "error",
    "ERROR",
    0.0,
    extra ? `${message} | ${extra}` : message,
    []
  );

  setVerify("verify-badge--bad", message || "Terjadi kesalahan sistem.");
}

function celebrateOnce() {
  if (!celebrate) return;

  celebrate.classList.remove("hidden");

  setTimeout(() => {
    celebrate.classList.add("hidden");
  }, 900);
}

function updateRoundUI() {
  const total = Math.max(1, Array.isArray(words) ? words.length : 1);
  const now = Math.min(idx + 1, total);

  if (roundNow) roundNow.textContent = String(now);
  if (roundTotal) roundTotal.textContent = String(total);
  if (scoreText) scoreText.textContent = String(score);
  if (streakText) streakText.textContent = String(streak);
}

function resetProgressUI(label = "idle") {
  if (progressBar) progressBar.style.width = "0%";
  if (progressMeta) progressMeta.textContent = `Status: ${label}`;
  if (timerText) timerText.textContent = "Siap";
}

function safeButtonState(enabled, text) {
  if (!btnStartRound) return;

  btnStartRound.disabled = !enabled;

  // Kontrak V2: ronde dimulai otomatis oleh JS saat soal aktif.
  btnStartRound.style.display = "none";

  if (typeof text === "string") {
    btnStartRound.textContent = text;
  }
}

function updateCalibrationUi() {
  if (!btnCalibrationToggle) return;

  if (!calibrationFeatureEnabled) {
    btnCalibrationToggle.classList.add("hidden");
    btnCalibrationToggle.setAttribute("aria-pressed", "false");

    if (calibrationHint) {
      calibrationHint.classList.add("hidden");
      calibrationHint.textContent = "";
    }

    return;
  }

  btnCalibrationToggle.classList.remove("hidden");
  btnCalibrationToggle.setAttribute(
    "aria-pressed",
    calibrationCaptureActive ? "true" : "false"
  );

  btnCalibrationToggle.classList.toggle(
    "btn-calibration--on",
    calibrationCaptureActive
  );

  btnCalibrationToggle.textContent = calibrationCaptureActive
    ? "🟢 Kalibrasi ON — Menyimpan Sample"
    : "🔴 Kalibrasi OFF";

  if (calibrationHint) {
    calibrationHint.classList.remove("hidden");
    const memoryText =
      `Memory: personal ${personalMemoryEnabled ? "ON" : "OFF"} • processed ${processedMemoryEnabled ? "ON" : "OFF"}${processedMemoryEnabled && !useProcessedForAcceptance ? " diagnostic" : ""}`;

    calibrationHint.textContent = calibrationCaptureActive
      ? `Kalibrasi aktif. Setiap ronde valid akan disimpan ke personal_memory sebagai target soal. ${memoryText}.`
      : `Kalibrasi mati. Sample baru tidak disimpan. ${memoryText}.`;
  }
}

function applyCalibrationFromHealth(health) {
  const calibration = health && health.calibration ? health.calibration : {};

  calibrationFeatureEnabled = Boolean(calibration.feature_enabled);
  calibrationCaptureActive = Boolean(calibration.capture_active);
  personalMemoryEnabled = Boolean(calibration.personal_memory_enabled);
  processedMemoryEnabled = Boolean(calibration.processed_memory_enabled);
  useProcessedForAcceptance = Boolean(calibration.use_processed_memory_for_acceptance);

  updateCalibrationUi();
}

async function refreshCalibrationStatus() {
  if (!calibrationFeatureEnabled) {
    updateCalibrationUi();
    return;
  }

  try {
    const data = await fetchJson(ENDPOINTS.calibrationStatus);

    calibrationFeatureEnabled = Boolean(data.feature_enabled);
    calibrationCaptureActive = Boolean(data.capture_active);
    personalMemoryEnabled = Boolean(data.personal_memory_enabled);
    processedMemoryEnabled = Boolean(data.processed_memory_enabled);
    useProcessedForAcceptance = Boolean(data.use_processed_memory_for_acceptance);

    updateCalibrationUi();
  } catch (err) {
    calibrationFeatureEnabled = false;
    calibrationCaptureActive = false;
    updateCalibrationUi();
  }
}

async function toggleCalibration() {
  if (!calibrationFeatureEnabled) return;

  try {
    const data = await postJson(ENDPOINTS.calibrationToggle, {
      active: !calibrationCaptureActive,
    });

    calibrationFeatureEnabled = Boolean(data.feature_enabled);
    calibrationCaptureActive = Boolean(data.capture_active);
    personalMemoryEnabled = Boolean(data.personal_memory_enabled);
    processedMemoryEnabled = Boolean(data.processed_memory_enabled);
    useProcessedForAcceptance = Boolean(data.use_processed_memory_for_acceptance);

    updateCalibrationUi();

    setVerify(
      "verify-badge--idle",
      calibrationCaptureActive
        ? "Mode kalibrasi aktif. Sample valid akan disimpan."
        : "Mode kalibrasi nonaktif. Sample baru tidak disimpan."
    );
  } catch (err) {
    displayError("Gagal mengubah mode kalibrasi", err.message || String(err));
  }
}


// ============================================================
// CAMERA PREVIEW FROM BACKEND
// ============================================================

function ensureCameraFeedElement() {
  cameraFeed = $("cameraFeed");

  if (!cameraFeed) {
    logError('[SIBIGO] Elemen <img id="cameraFeed"> tidak ditemukan di index.html.');
    return null;
  }

  cameraFeed.classList.add("video-layer", "accelerated");
  cameraFeed.alt = "Preview kamera dari Flask";
  cameraFeed.decoding = "async";

  return cameraFeed;
}

function startBackendCameraPreview() {
  const img = ensureCameraFeedElement();

  if (!img) {
    logWarn("[SIBIGO] cameraFeed element tidak ditemukan.");
    return;
  }

  const url = `${ENDPOINTS.videoFeed}?t=${Date.now()}`;

  img.src = url;

  img.onload = () => {
    if (loadingOverlay) loadingOverlay.style.display = "none";
    setStatus("Preview kamera dari Flask aktif.", true);
  };

  img.onerror = () => {
    if (loadingOverlay) loadingOverlay.style.display = "flex";

    if (loadingHint) {
      loadingHint.textContent =
        "Preview MJPEG gagal. Pastikan Flask api.py berjalan, endpoint /video_feed aktif, dan kamera tersedia untuk Python/OpenCV.";
    }

    setStatus("Preview MJPEG gagal", false);
  };
}

function stopBackendCameraPreview() {
  const img = ensureCameraFeedElement();

  if (img) {
    img.removeAttribute("src");
  }
}


// ============================================================
// API HELPERS
// ============================================================

async function fetchJson(url, options = {}) {
  const res = await fetch(url, {
    cache: "no-store",
    ...options,
  });

  const text = await res.text();

  let data = null;

  try {
    data = text ? JSON.parse(text) : null;
  } catch (_) {
    data = null;
  }

  if (!res.ok) {
    const msg =
      data && data.message
        ? data.message
        : data && data.error
          ? data.error
          : text || `${res.status} ${res.statusText}`;

    throw new Error(msg);
  }

  return data;
}

async function postJson(url, body = {}) {
  return fetchJson(url, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify(body),
  });
}

async function fetchHealth() {
  return fetchJson(ENDPOINTS.health);
}

async function fetchModelCatalog() {
  const data = await fetchJson(ENDPOINTS.models);

  let arr = [];

  if (Array.isArray(data)) {
    arr = data;
  } else if (data && Array.isArray(data.models)) {
    arr = data.models;
  } else if (data && data.data && Array.isArray(data.data.models)) {
    arr = data.data.models;
  }

  modelsCatalog = arr.map((m) => normalizeModelMeta(m));
  modelMap = new Map(modelsCatalog.map((m) => [m.key, m]));

  return modelsCatalog;
}

function normalizeModelMeta(meta) {
  const key = String(meta.key || meta.model || meta.name || "").trim().toLowerCase();

  const actions =
    Array.isArray(meta.actions)
      ? meta.actions.map(String)
      : Array.isArray(meta.labels)
        ? meta.labels.map(String)
        : Array.isArray(meta.classes)
          ? meta.classes.map(String)
          : [];

  return {
    ...meta,
    key,
    display_name: meta.display_name || meta.name || key,
    actions,
    sequence_length: Number(meta.sequence_length || 105),
    input_dim: Number(meta.input_dim || 264),
    num_classes: Number(meta.num_classes || actions.length || 0),
  };
}

function applyModelMetadata(meta) {
  activeModelMeta = normalizeModelMeta(meta);
  activeModelKey = activeModelMeta.key;

  const actions = activeModelMeta.actions || [];
  words = actions.map(String);

  if (gameCategoryName) {
    gameCategoryName.textContent =
      activeModelMeta.display_name || activeModelKey || "Model SIBI";
  }

  if (gameLevelName) {
    gameLevelName.textContent = "Tantangan Penuh";
  }

  if (levelHeaderName) {
    levelHeaderName.textContent =
      activeModelMeta.display_name || activeModelKey || "Model SIBI";
  }
}


// ============================================================
// CATEGORY UI
// ============================================================

function defaultEmojiForKey(key) {
  const k = String(key || "").toLowerCase();

  if (k.includes("abjad")) return "🅰️";
  if (k.includes("angka")) return "🔢";
  if (k.includes("benda")) return "🎒";

  return "🤟";
}

function buildCategoryUI() {
  if (!categoryGrid) return;

  categoryGrid.innerHTML = "";

  if (!modelsCatalog || modelsCatalog.length === 0) {
    categoryGrid.innerHTML = `
      <div class="muted text-sm text-center w-full py-10" style="grid-column: span 12;">
        Tidak ada model tersedia. Periksa Flask /api/models.
      </div>
    `;
    return;
  }

  for (const meta of modelsCatalog) {
    const card = document.createElement("div");
    card.className = "card";

    const emoji = defaultEmojiForKey(meta.key);
    const title = meta.display_name || meta.key;
    const actionsCount = Array.isArray(meta.actions)
      ? meta.actions.length
      : Number(meta.num_classes || 0);

    card.innerHTML = `
      <div class="card-title">
        <span>${emoji}</span>
        <span>${title}</span>
      </div>
      <div class="card-desc">
        Model Keras • ${actionsCount} kelas • input ${meta.sequence_length || 105}x${meta.input_dim || 264}
      </div>
      <div class="card-badge">Pilih Modul</div>
    `;

    card.addEventListener("click", () => {
      applyModelMetadata(meta);
      buildLevelUI(meta);
      showScreen(screenLevel);
    });

    categoryGrid.appendChild(card);
  }
}

function buildLevelUI(meta) {
  if (!levelGrid) return;

  levelGrid.innerHTML = "";

  const actions = Array.isArray(meta.actions) ? meta.actions : [];

  const card = document.createElement("div");
  card.className = "card";
  card.style.gridColumn = "span 12";

  card.innerHTML = `
    <div class="card-title">
      <span>🎮</span>
      <span>Tantangan Penuh</span>
    </div>
    <div class="card-desc">
      Jumlah isyarat: <b>${actions.length}</b>.
      Kamera, skeleton, deteksi tangan stabil, dan prediksi dikendalikan oleh Flask/Python.
    </div>
    <div class="card-badge">Masuk Arena</div>
  `;

  card.addEventListener("click", async () => {
    resetGameState();
    applyModelMetadata(meta);

    words = actions.length ? actions.slice() : [];
    shuffleArray(words);

    if (gameCategoryName) {
      gameCategoryName.textContent = meta.display_name || meta.key;
    }

    if (gameLevelName) {
      gameLevelName.textContent = "Tantangan Penuh";
    }

    resetResultUI();
    resetProgressUI("menyiapkan preview");
    showScreen(screenGame);

    if (loadingOverlay) loadingOverlay.style.display = "flex";
    if (loadingHint) {
      loadingHint.textContent =
        "Menghubungkan preview MJPEG dari Flask /video_feed. Kamera diproses oleh Python/OpenCV backend.";
    }

    startBackendCameraPreview();

    await resetBackendSessionSafely();

    setTimeout(() => {
      nextQuestion();
    }, 500);
  });

  levelGrid.appendChild(card);
}

function shuffleArray(arr) {
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));

    [arr[i], arr[j]] = [arr[j], arr[i]];
  }

  return arr;
}


// ============================================================
// POLLING ROUND STATUS
// ============================================================

function startPolling() {
  if (pollTimer) return;

  pollTimer = setInterval(() => {
    pollRoundStatus();
  }, POLL_INTERVAL_MS);

  pollRoundStatus();
}

function stopPolling() {
  if (pollTimer) {
    clearInterval(pollTimer);
    pollTimer = null;
  }

  pollBusy = false;
}

async function pollRoundStatus() {
  if (pollBusy) return;
  if (!isGameScreenVisible()) return;

  pollBusy = true;

  try {
    const status = await fetchJson(ENDPOINTS.roundStatus);

    lastStatusPayload = status;
    handleRoundStatus(status);
  } catch (err) {
    logError("[SIBIGO] pollRoundStatus error:", err);

    setStatus("Gagal membaca status ronde", false);

    if (progressMeta) {
      progressMeta.textContent = `Polling error: ${err.message || err}`;
    }
  } finally {
    pollBusy = false;
  }
}

function handleRoundStatus(status) {
  if (!status || typeof status !== "object") return;

  const state = String(status.state || "idle").toLowerCase();
  lastBackendState = state;

  const stableFrames = Number(status.stable_frames || 0);
  const requiredStable =
    Number(status.required_stable_frames || status.stable_required || 10);

  const progress = clamp01(Number(status.progress || 0));
  const framesCollected = Number(status.frames_collected || 0);

  if (progressBar) {
    progressBar.style.width = `${Math.round(progress * 100)}%`;
  }

  if (state === "idle") {
    if (timerText) timerText.textContent = "Siap";

    if (progressMeta && roundInFlight) {
      progressMeta.textContent = "Backend idle.";
    }

    return;
  }

  if (state === "waiting_hand") {
    if (timerText) timerText.textContent = "Tangan?";

    if (progressMeta) {
      progressMeta.textContent =
        `Menunggu tangan stabil ${stableFrames}/${requiredStable}`;
    }

    setVerify(
      "verify-badge--idle",
      `Tampilkan tangan ke kamera. Stabil ${stableFrames}/${requiredStable}.`
    );

    return;
  }

  if (state === "recording") {
    if (timerText) {
      timerText.textContent = `Rekam ${Math.round(progress * 100)}%`;
    }

    if (progressMeta) {
      progressMeta.textContent =
        `Recording backend ${Math.round(progress * 100)}% • ${framesCollected} frame`;
    }

    setVerify(
      "verify-badge--idle",
      "Merekam otomatis 3.5 detik. Peragakan isyarat sekarang."
    );

    return;
  }

  if (state === "predicting") {
    if (timerText) timerText.textContent = "Memproses...";

    if (progressMeta) {
      progressMeta.textContent = "Backend menjalankan MediaPipe + scaler + Keras...";
    }

    setVerify(
      "verify-badge--idle",
      "Memproses prediksi di Python backend..."
    );

    return;
  }

  if (state === "done") {
    if (handledDoneForCurrentRound) return;

    handledDoneForCurrentRound = true;
    roundInFlight = false;

    stopPolling();

    const result = status.result || null;

    if (!result) {
      handleRoundError("Backend selesai tanpa result.");
      return;
    }

    handleFinalResult(result);
    return;
  }

  if (state === "error") {
    if (handledDoneForCurrentRound) return;

    handledDoneForCurrentRound = true;
    roundInFlight = false;

    stopPolling();

    const message =
      status.message ||
      status.error ||
      "Terjadi error di backend.";

    handleRoundError(message);
  }
}

function clamp01(x) {
  if (!Number.isFinite(x)) return 0;
  return Math.max(0, Math.min(1, x));
}


// ============================================================
// GAME FLOW
// ============================================================

function resetGameState() {
  stopPolling();

  idx = 0;
  score = 0;
  streak = 0;
  currentTarget = null;

  roundInFlight = false;
  handledDoneForCurrentRound = false;

  resetResultUI();
  resetProgressUI("reset_game");
  updateRoundUI();
}

async function resetBackendSessionSafely() {
  try {
    await postJson(ENDPOINTS.resetSession, {});
  } catch (err) {
    logWarn("[SIBIGO] reset backend gagal/diabaikan:", err);
  }
}

function nextQuestion() {
  stopPolling();

  roundInFlight = false;
  handledDoneForCurrentRound = false;

  if (!Array.isArray(words) || words.length === 0) {
    currentTarget = null;

    if (targetWord) targetWord.textContent = "-";
    if (timerText) timerText.textContent = "Kosong";

    setVerify("verify-badge--idle", "Model tidak memiliki label kelas.");
    safeButtonState(false, "Tidak Ada Label");

    updateRoundUI();
    return;
  }

  if (idx >= words.length) {
    finishGame();
    return;
  }

  currentTarget = String(words[idx]);

  if (targetWord) targetWord.textContent = currentTarget;
  if (timerText) timerText.textContent = "Siap";

  resetResultUI();
  resetProgressUI("soal_baru");

  setVerify(
    "verify-badge--idle",
    "Bersiap. Backend akan mencari tangan stabil dan merekam otomatis."
  );

  safeButtonState(false, "Sistem Otomatis...");
  updateRoundUI();

  setTimeout(() => {
    if (currentTarget && isGameScreenVisible()) {
      startChallengeRound();
    }
  }, 500);
}

async function startChallengeRound() {
  if (!currentTarget) return;
  if (!activeModelKey) {
    displayError("Model belum dipilih", "Pilih modul terlebih dahulu.");
    return;
  }

  if (roundInFlight) return;

  roundInFlight = true;
  handledDoneForCurrentRound = false;

  resetResultUI();
  resetProgressUI("start_round");

  setVerify(
    "verify-badge--idle",
    `Target "${currentTarget}". Tampilkan tangan ke kamera.`
  );

  if (progressMeta) {
    progressMeta.textContent = "Mengirim perintah start_round ke Flask...";
  }

  try {
    await postJson(ENDPOINTS.startRound, {
      mode: activeModelKey,
      target: currentTarget,
    });

    setStatus("Ronde aktif di backend Flask.", true);

    if (progressMeta) {
      progressMeta.textContent = "Menunggu tangan stabil di backend...";
    }

    startPolling();
  } catch (err) {
    logError("[SIBIGO] startChallengeRound error:", err);

    roundInFlight = false;
    handledDoneForCurrentRound = false;

    displayError(
      "Gagal memulai ronde",
      err.message || String(err)
    );

    setTimeout(() => {
      if (currentTarget && isGameScreenVisible()) {
        startChallengeRound();
      }
    }, 1500);
  }
}

function normalizeLabel(v) {
  return String(v || "").trim().toLowerCase();
}

function formatTop3(top3) {
  if (!Array.isArray(top3) || top3.length === 0) return "";

  return top3
    .slice(0, 3)
    .map((x) => {
      const label = String(x.label || "-");
      const conf = Number(x.confidence || 0);
      return `${label} ${(conf * 100).toFixed(1)}%`;
    })
    .join(" • ");
}

function handleFinalResult(result) {
  const target = currentTarget || result.target || "";
  const accepted = Boolean(result.accepted);

  const rawPred = result.raw_prediction || "-";
  const finalPred = result.prediction || "";
  const shownPred = accepted ? (finalPred || rawPred || "-") : "Belum benar";

  const source = result.prediction_source || "model";
  const conf = Number(result.confidence || 0);
  const rawModelConf = Number(result.raw_model_confidence || 0);
  const top3 = Array.isArray(result.top3) ? result.top3 : [];

  const confPct = Number.isFinite(conf)
    ? `${(conf * 100).toFixed(1)}%`
    : "-";
  const rawModelConfPct = Number.isFinite(rawModelConf)
    ? `${(rawModelConf * 100).toFixed(1)}%`
    : "-";

  const top3Text = formatTop3(top3);

  const isCorrect =
    Boolean(result.is_correct) ||
    (accepted && normalizeLabel(shownPred) === normalizeLabel(target));

  if (progressBar) {
    progressBar.style.width = "100%";
  }

  if (timerText) {
    timerText.textContent = "Selesai";
  }

  if (progressMeta) {
    const framesReceived = Number(result.frames_received || 0);
    const rawHpValue =
      result.raw_hand_presence_ratio != null
        ? result.raw_hand_presence_ratio
        : result.hand_presence_ratio != null
          ? result.hand_presence_ratio
          : 0;
    const rawHp = Number(rawHpValue);
    const temporal = result.temporal_policy || "";
    const variant = result.orientation_variant || "base";
    const winStart = result.dynamic_window_start;
    const winEnd = result.dynamic_window_end;
    const winPolicy = result.dynamic_window_policy || "not_used";

    const winText =
      Number.isFinite(Number(winStart)) && Number.isFinite(Number(winEnd))
        ? `win ${winStart}-${winEnd}`
        : "win -";

    const diag = result.diag || {};
    const shRatio = Number(diag.shoulder_ratio || 0);
    const mScale = Number(diag.median_scale || 0);

    progressMeta.textContent =
      `Final 105x264 • src ${framesReceived} f • hand ${(rawHp * 100).toFixed(0)}% • shld ${(shRatio * 100).toFixed(0)}% • scale ${mScale.toFixed(2)} • ${temporal}`;
    
    if (shRatio < 0.3) {
      progressMeta.style.color = "#ef4444";
      progressMeta.textContent += " (Posisi bahu kurang jelas!)";
    } else {
      progressMeta.style.color = "";
    }

    const memorySave = result.personal_memory_save || null;

    if (memorySave && memorySave.attempted) {
      if (memorySave.saved) {
        setHint("Sample kalibrasi tersimpan ke personal_memory.", true);
      } else if (Array.isArray(memorySave.reasons) && memorySave.reasons.length > 0) {
        setHint(`Sample kalibrasi tidak disimpan: ${memorySave.reasons.join(", ")}`, true);
      }
    }
  }

  const diag = result.diag || {};
  const pmDiag = diag.personal_memory || {};
  let memoryStatus = "";
  if (pmDiag.enabled && !pmDiag.accepted) {
    if (pmDiag.prototype_count > 0) {
      const dist = pmDiag.distance ? pmDiag.distance.toFixed(3) : "N/A";
      memoryStatus = `Memori: d=${dist} (th=${pmDiag.threshold.toFixed(2)})`;
    } else {
      memoryStatus = "Memori: Belum ada sampel";
    }
  }

  const extra = [
    `Target: ${target}`,
    accepted ? `Prediksi: ${shownPred}` : `Prediksi mentah: ${rawPred}`,
    `Keyakinan: ${confPct}`,
    memoryStatus,
    accepted && source !== "model" ? `Sumber: ${source}` : "",
    accepted && normalizeLabel(rawPred) !== normalizeLabel(shownPred)
      ? `Prediksi mentah: ${rawPred} (${rawModelConfPct})`
      : "",
    accepted && top3Text ? `Top3: ${top3Text}` : "",
  ]
    .filter(Boolean)
    .join(" | ");

  if (isCorrect) {
    displayPrediction(
      "final",
      target,
      conf,
      extra,
      top3
    );

    score += 1;
    streak += 1;
    updateRoundUI();

    setVerify(
      "verify-badge--good",
      `Benar! Target "${target}" terbaca dengan yakin (${confPct}).`
    );

    celebrateOnce();

    setTimeout(() => {
      idx += 1;
      nextQuestion();
    }, NEXT_AFTER_CORRECT_MS);

    return;
  }

  streak = 0;
  updateRoundUI();

  if (!accepted) {
    displayPrediction(
      "not-sure",
      shownPred,
      rawModelConf || conf,
      `Target: ${target} • Model mentah: ${rawPred} ${(rawModelConf * 100).toFixed(1)}%`,
      result.top3 || []
    );

    setVerify(
      "verify-badge--bad",
      `Belum cocok dengan target "${target}".`
    );

    setTimeout(() => {
      if (currentTarget && isGameScreenVisible()) {
        startChallengeRound();
      }
    }, RETRY_AFTER_NOT_SURE_MS);

    return;
  }

  // Jika accepted tapi !isCorrect (seharusnya jarang jika logic backend sudah benar)
  setVerify(
    "verify-badge--bad",
    `Belum cocok. Target "${target}", prediksi mentah "${rawPred}". Ulangi lagi.`
  );

  setTimeout(() => {
    if (currentTarget && isGameScreenVisible()) {
      startChallengeRound();
    }
  }, RETRY_AFTER_WRONG_MS);
}

function handleRoundError(message) {
  displayError("Backend error", message || "Ronde gagal diproses.");

  streak = 0;
  updateRoundUI();

  setTimeout(async () => {
    await resetBackendSessionSafely();

    if (currentTarget && isGameScreenVisible()) {
      startChallengeRound();
    }
  }, 1500);
}

function finishGame() {
  currentTarget = null;
  roundInFlight = false;
  handledDoneForCurrentRound = false;

  stopPolling();

  if (targetWord) targetWord.textContent = "Selesai!";
  if (timerText) timerText.textContent = "Mantap!";

  setVerify("verify-badge--good", `Selesai! Skor akhir ${score} ⭐`);
  resetProgressUI("finish");

  safeButtonState(false, "Latihan Selesai");
  updateRoundUI();
  celebrateOnce();

  setTimeout(() => {
    const activeName = activeModelMeta
      ? activeModelMeta.display_name || activeModelMeta.key
      : "Modul";

    if (finishModelName) finishModelName.textContent = activeName;
    if (finishModal) finishModal.classList.remove("hidden");
  }, 800);
}

async function skipCurrentQuestion() {
  stopPolling();

  try {
    await postJson(ENDPOINTS.skipRound, {});
  } catch (err) {
    logWarn("[SIBIGO] skip backend gagal/diabaikan:", err);
  }

  roundInFlight = false;
  handledDoneForCurrentRound = false;

  streak = 0;

  if (idx < words.length) {
    const skippedWord = words.splice(idx, 1)[0];
    words.push(skippedWord);
  }

  resetResultUI();
  resetProgressUI("skip_question");
  updateRoundUI();

  nextQuestion();
}


// ============================================================
// UI EVENTS
// ============================================================

function bindUiEvents() {
  if (btnHow) {
    btnHow.addEventListener("click", () => {
      if (howBox) howBox.classList.toggle("hidden");
    });
  }

  if (btnGoStart) {
    btnGoStart.addEventListener("click", async () => {
      try {
        setStatus("Menghubungkan ke Flask...", null);

        await fetchHealth();
        await fetchModelCatalog();

        buildCategoryUI();
        showScreen(screenCategory);

        setStatus("Flask siap. Pilih modul.", true);
      } catch (err) {
        logError("[SIBIGO] fetch model gagal:", err);

        setStatus("Flask tidak tersambung", false);
        displayError("Gagal mengambil model", err.message || String(err));

        if (categoryGrid) {
          categoryGrid.innerHTML = `
            <div class="muted text-sm text-center w-full py-10" style="grid-column: span 12;">
              Flask belum tersambung. Jalankan api.py lalu refresh halaman.
            </div>
          `;
        }
      }
    });
  }

  if (btnBackToLanding) {
    btnBackToLanding.addEventListener("click", async () => {
      stopPolling();
      await resetBackendSessionSafely();
      stopBackendCameraPreview();
      showScreen(screenLanding);
    });
  }

  if (btnBackToCategory) {
    btnBackToCategory.addEventListener("click", () => {
      showScreen(screenCategory);
    });
  }

  if (btnQuitGame) {
    btnQuitGame.addEventListener("click", async () => {
      stopPolling();

      roundInFlight = false;
      handledDoneForCurrentRound = false;

      await resetBackendSessionSafely();

      resetProgressUI("quit_game");
      resetResultUI();

      showScreen(screenCategory);
    });
  }

  if (btnFinishToCategory) {
    btnFinishToCategory.addEventListener("click", async () => {
      if (finishModal) finishModal.classList.add("hidden");

      stopPolling();
      await resetBackendSessionSafely();

      showScreen(screenCategory);
    });
  }

  if (btnFinishToLanding) {
    btnFinishToLanding.addEventListener("click", async () => {
      if (finishModal) finishModal.classList.add("hidden");

      stopPolling();
      await resetBackendSessionSafely();
      stopBackendCameraPreview();

      showScreen(screenLanding);
    });
  }

  if (btnStartRound) {
    btnStartRound.addEventListener("click", () => {
      if (currentTarget && !roundInFlight) {
        startChallengeRound();
      }
    });
  }

  if (btnCalibrationToggle) {
    btnCalibrationToggle.addEventListener("click", () => {
      toggleCalibration();
    });
  }

  if (btnSkipQuestion) {
    btnSkipQuestion.addEventListener("click", () => {
      skipCurrentQuestion();
    });
  }
}


// ============================================================
// BOOT
// ============================================================

async function boot() {
  bindUiEvents();
  ensureCameraFeedElement();

  resetResultUI();
  resetProgressUI("boot");
  updateRoundUI();

  setVerify("verify-badge--idle", "Sistem siap. Pilih modul untuk mulai.");
  setStatus("Menghubungkan ke Flask...", null);

  try {
    const health = await fetchHealth();

    applyCalibrationFromHealth(health);

    await fetchModelCatalog();
    buildCategoryUI();

    if (calibrationFeatureEnabled) {
      await refreshCalibrationStatus();
    }

    const camera = health.camera || {};
    const cameraOk = Boolean(camera.ok);

    setStatus(
      cameraOk
        ? "Flask siap. Kamera backend aktif."
        : "Flask siap, tetapi kamera belum aktif.",
      cameraOk
    );
  } catch (err) {
    logWarn("[SIBIGO] boot API belum siap:", err);

    setStatus("Flask belum tersambung", false);

    if (categoryGrid) {
      categoryGrid.innerHTML = `
        <div class="muted text-sm text-center w-full py-10" style="grid-column: span 12;">
          Flask belum tersambung. Jalankan api.py lalu tekan Mulai Berlatih lagi.
        </div>
      `;
    }
  }
}

window.addEventListener("beforeunload", () => {
  stopPolling();

  // Tidak pakai await di beforeunload.
  try {
    if (navigator.sendBeacon) {
      navigator.sendBeacon(ENDPOINTS.resetSession);
    }
  } catch (_) {
    // ignore
  }
});

boot();


// ============================================================
// DEBUG
// ============================================================

window.SIBIGO_DEBUG = {
  API_BASE,
  ENDPOINTS,
  getState: () => ({
    activeModelKey,
    currentTarget,
    wordsLength: words.length,
    idx,
    score,
    streak,
    roundInFlight,
    handledDoneForCurrentRound,
    lastBackendState,
    lastStatusPayload,
  }),
  pollRoundStatus,
  startChallengeRound,
  skipCurrentQuestion,
};
