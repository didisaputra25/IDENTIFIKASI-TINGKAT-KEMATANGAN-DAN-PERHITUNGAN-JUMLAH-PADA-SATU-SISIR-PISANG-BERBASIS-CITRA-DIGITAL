"""
╔══════════════════════════════════════════════════════════════════╗
║  BANANA VISION v7 — Dark Tip · DBSCAN · Kalman · GPU·OpenCL    ║
║  Hitung Pisang via Ujung Gelap + Klasifikasi Kematangan         ║
╠══════════════════════════════════════════════════════════════════╣
║  Kelompok 11 — Pengolahan Citra Digital                         ║
║  Maulana Akbar Faishal  [122400041]                             ║
║  Rama Saputra           [122400066]                             ║
║  Didi Tri Saputra       [122400048]                             ║
║  Dosen: Aji Pamungkas Tri Nurcahyo, S.T., M.Sc.                ║
╠══════════════════════════════════════════════════════════════════╣
║  Perubahan v7 (Optimasi Besar):                                 ║
║  · Anti-Blink: frame terakhir di-cache, tanpa flicker           ║
║  · CountKalman: MovingAvg + Q=0.08 R=3.0 → super stabil        ║
║  · Per-Fruit CC ROI: klasifikasi per-buah via Connected Comp    ║
║  · Ripeness Scoring: histogram+median hue+saturation+texture    ║
║  · Manual Save/Load Config: simpan/muat tuning ke file JSON     ║
║  · Debug Mask Overlay: toggle ON/OFF untuk bantu tuning         ║
║  · Tracker: min_hits=3 max_age=12 → lebih stabil                ║
╚══════════════════════════════════════════════════════════════════╝

Install:
    pip install PySide6 opencv-python numpy scikit-learn openpyxl
    python banana_fix.py
"""

# ─── Standard Library ────────────────────────────────────────────────────────
import sys
import time
import platform
import logging
import traceback
from typing import List, Tuple, Dict, Optional
from pathlib import Path
from datetime import datetime

# ─── Third-party ─────────────────────────────────────────────────────────────
try:
    import cv2
    import numpy as np
except ImportError:
    print("[ERROR] pip install opencv-python numpy")
    sys.exit(1)

# Optional sklearn
try:
    from sklearn.cluster import DBSCAN as _DBSCAN
    _SKLEARN = True
except ImportError:
    _SKLEARN = False
    class _DBSCAN:
        """Minimal DBSCAN fallback."""
        def __init__(self, eps=12, min_samples=1):
            self.eps = eps
            self.min_samples = min_samples
            self.labels_ = []

        def fit(self, X):
            n = len(X)
            labels = [-1] * n
            visited = [False] * n

            def region_query(idx):
                neighbors = []
                for j in range(n):
                    dx = X[idx][0] - X[j][0]
                    dy = X[idx][1] - X[j][1]
                    if dx*dx + dy*dy <= self.eps*self.eps:
                        neighbors.append(j)
                return neighbors

            cid = 0
            for i in range(n):
                if visited[i]:
                    continue
                visited[i] = True
                neighbors = region_query(i)
                if len(neighbors) < self.min_samples:
                    labels[i] = -1  # noise
                else:
                    labels[i] = cid
                    stack = list(neighbors)
                    while stack:
                        j = stack.pop()
                        if not visited[j]:
                            visited[j] = True
                            nb2 = region_query(j)
                            if len(nb2) >= self.min_samples:
                                stack.extend(nb2)
                        if labels[j] == -1:
                            labels[j] = cid
                    cid += 1
            self.labels_ = labels
            return self

# Optional openpyxl untuk export Excel
try:
    import openpyxl
    from openpyxl.styles import (
        PatternFill, Font, Alignment, Border, Side
    )
    from openpyxl.utils import get_column_letter
    _OPENPYXL = True
except ImportError:
    _OPENPYXL = False
    print("[WARN] pip install openpyxl — fitur Export Excel tidak tersedia")

# PySide6
try:
    from PySide6.QtWidgets import (
        QApplication, QMainWindow, QWidget, QLabel, QPushButton,
        QVBoxLayout, QHBoxLayout, QComboBox, QSizePolicy, QStatusBar,
        QMessageBox, QSlider, QGroupBox, QFrame, QScrollArea, QGridLayout,
        QFileDialog, QTableWidget, QTableWidgetItem, QHeaderView,
        QDialog, QDialogButtonBox, QAbstractItemView, QCheckBox,
    )
    from PySide6.QtCore import (
        Qt, QThread, Signal, QTimer, QMutex, QMutexLocker,
    )
    from PySide6.QtGui import (
        QImage, QPixmap, QColor,
    )
except ImportError:
    print("[ERROR] pip install PySide6")
    sys.exit(1)


# ══════════════════════════════════════════════════════════════════════════════
#  LOGGING
# ══════════════════════════════════════════════════════════════════════════════

logging.basicConfig(
    level=logging.ERROR,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("banana_errors.log", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger("BananaVisionV6")


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 1 — GPU / OPENCL INIT
# ══════════════════════════════════════════════════════════════════════════════

def _init_opencl() -> Tuple[bool, str]:
    try:
        if cv2.ocl.haveOpenCL():
            cv2.ocl.setUseOpenCL(True)
            name = cv2.ocl.Device.getDefault().name()
            print(f"[GPU] OpenCL aktif: {name}")
            return True, name
    except Exception:
        pass
    print("[GPU] OpenCL tidak tersedia → fallback CPU")
    return False, "CPU"

_OCL, _GPU_NAME = _init_opencl()

# Resolusi proses internal
_PW, _PH = 640, 360

# Pre-allocated morphology kernels
_K3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
_K5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
_K7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
_K9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))


def _g(a: np.ndarray) -> cv2.UMat:
    return cv2.UMat(a)

def _c(u) -> np.ndarray:
    return u.get() if isinstance(u, cv2.UMat) else u


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 1B — COUNT KALMAN FILTER (v7: MovingAvg + Hysteresis)
# ══════════════════════════════════════════════════════════════════════════════

class _MovingAvgBuffer:
    """Ring buffer untuk moving average pre-filter sebelum Kalman."""
    def __init__(self, size: int = 5):
        self._buf: List[int] = []
        self._size = size

    def reset(self):
        self._buf.clear()

    def add(self, v: int) -> float:
        self._buf.append(v)
        if len(self._buf) > self._size:
            self._buf.pop(0)
        return sum(self._buf) / len(self._buf)


class CountKalman:
    """
    Kalman Filter 1D + MovingAvg pre-filter untuk stabilisasi counting.

    Perbaikan v7:
    - MovingAvg window=5: smooth raw count sebelum masuk Kalman
    - Q=0.08 (sangat kecil) → angka sangat lambat berubah
    - R=3.0  (besar) → sangat skeptis terhadap noise
    - stable_n=5: harus konsisten 5 frame untuk lonjakan diterima
    - Hysteresis: output hanya berubah jika diff >= 1 selama 3+ frame
    """

    def __init__(self, Q: float = 0.08, R: float = 3.0,
                 jump_thr: int = 3, stable_n: int = 5):
        self._Q        = Q
        self._R        = R
        self._jump_thr = jump_thr
        self._stable_n = stable_n
        self._x        = 0.0
        self._P        = 5.0
        self._initialized = False
        self._last_raw    = 0
        self._candidate   = 0
        self._cand_count  = 0
        self._mavg        = _MovingAvgBuffer(5)
        # Hysteresis: tahan output sampai konsisten
        self._output      = 0
        self._pending     = 0
        self._pend_count  = 0

    def reset(self):
        self._x           = 0.0
        self._P           = 5.0
        self._initialized = False
        self._last_raw    = 0
        self._candidate   = 0
        self._cand_count  = 0
        self._mavg.reset()
        self._output      = 0
        self._pending     = 0
        self._pend_count  = 0

    def update(self, z: int) -> int:
        # ── Pre-filter: moving average ────────────────────────────────────────
        z_smooth = self._mavg.add(z)
        z_int = int(round(z_smooth))

        if not self._initialized:
            self._x = float(z_int)
            self._last_raw = z_int
            self._initialized = True
            self._output = z_int
            return z_int

        # ── Anti-spike: cek lonjakan mendadak ────────────────────────────────
        delta = abs(z_int - int(round(self._x)))
        if delta > self._jump_thr:
            if z_int == self._candidate:
                self._cand_count += 1
            else:
                self._candidate  = z_int
                self._cand_count = 1
            if self._cand_count >= self._stable_n:
                self._x = float(z_int)
                self._P = 5.0
                self._cand_count = 0
            raw_kalman = int(round(self._x))
        else:
            self._candidate  = 0
            self._cand_count = 0
            # ── Kalman normal ─────────────────────────────────────────────────
            x_pred = self._x
            P_pred = self._P + self._Q
            K      = P_pred / (P_pred + self._R)
            self._x = x_pred + K * (float(z_int) - x_pred)
            self._P = (1.0 - K) * P_pred
            self._x = max(0.0, self._x)
            raw_kalman = int(round(self._x))

        self._last_raw = z_int

        # ── Hysteresis: hanya update output jika konsisten 3 frame ────────────
        if raw_kalman != self._output:
            if raw_kalman == self._pending:
                self._pend_count += 1
            else:
                self._pending = raw_kalman
                self._pend_count = 1
            if self._pend_count >= 3:
                self._output = raw_kalman
                self._pend_count = 0
        else:
            self._pending = raw_kalman
            self._pend_count = 0

        return self._output


_COUNT_KALMAN = CountKalman(Q=0.08, R=3.0, jump_thr=3, stable_n=5)


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 2 — PARAMETER STORE (thread-safe)
# ══════════════════════════════════════════════════════════════════════════════

_P_DEFAULT: Dict = {
    # Segmentasi badan pisang
    "seg_h_lo":  10,   "seg_h_hi":  45,
    "seg_s_lo":  40,   "seg_s_hi": 255,
    "seg_v_lo":  50,   "seg_v_hi": 255,

    # Dark Tip Detection
    "tip_h_lo":   0,   "tip_h_hi":  25,
    "tip_s_lo":   0,   "tip_s_hi": 255,
    "tip_v_lo":   0,   "tip_v_hi":  80,
    "tip_area":  18,
    "tip_min_dist": 14,
    "tip_circularity": 30,

    # Kematangan HSV
    "grn_h_lo":  35,   "grn_h_hi":  90,
    "yel_h_lo":  18,   "yel_h_hi":  38,
    "brn_h_lo":   5,   "brn_h_hi":  22,
    "thr_grn":   35,   "thr_yel":   35,   "thr_brn": 8,

    # Umum
    "frame_skip": 2,
}

HSV_PRESETS: Dict[str, Dict] = {
    # ═══════════════════════════════════════════════════════════════════════════
    # PRESET v7.1 — Di-tune untuk kondisi pengujian:
    #   - Indoor, pencahayaan lampu putih/daylight
    #   - Background putih/abu-abu terang
    #   - Pisang lokal (kepok, raja, ambon)
    # ═══════════════════════════════════════════════════════════════════════════

    # ── DEFAULT ────────────────────────────────────────────────────────────────
    "🍌 Default":              dict(_P_DEFAULT),

    # ── OPTIMAL (recommended, tuned dari foto referensi) ──────────────────────
    "⭐ Optimal Indoor":       dict(_P_DEFAULT,
                                    seg_h_lo=12, seg_h_hi=50, seg_s_lo=35,
                                    seg_v_lo=55,
                                    tip_h_hi=22, tip_v_hi=75, tip_area=20,
                                    tip_min_dist=16, tip_circularity=25,
                                    grn_h_lo=35, grn_h_hi=85,
                                    yel_h_lo=18, yel_h_hi=36,
                                    brn_h_lo=4,  brn_h_hi=20,
                                    thr_grn=30,  thr_yel=30, thr_brn=10),

    # ── PENCAHAYAAN ───────────────────────────────────────────────────────────
    "☀️ Cahaya Terang":        dict(_P_DEFAULT,
                                    seg_h_lo=15, seg_h_hi=42, seg_s_lo=65,
                                    seg_v_lo=80,
                                    tip_v_hi=65, tip_area=16,
                                    tip_min_dist=16,
                                    grn_h_lo=36, grn_h_hi=82,
                                    yel_h_lo=20, yel_h_hi=36,
                                    thr_grn=32, thr_yel=32),

    "🌥️ Cahaya Redup":        dict(_P_DEFAULT,
                                    seg_h_lo=8,  seg_h_hi=55, seg_s_lo=22,
                                    seg_v_lo=35,
                                    tip_v_hi=95, tip_area=12,
                                    tip_min_dist=10,
                                    grn_h_lo=30, grn_h_hi=95,
                                    yel_h_lo=15, yel_h_hi=40,
                                    brn_h_lo=3,  brn_h_hi=25,
                                    thr_grn=25, thr_yel=25, thr_brn=6),

    "💡 Lampu Kuning":         dict(_P_DEFAULT,
                                    seg_h_lo=12, seg_h_hi=48, seg_s_lo=30,
                                    seg_v_lo=45,
                                    tip_v_hi=80, tip_area=16,
                                    grn_h_lo=32, grn_h_hi=88,
                                    yel_h_lo=16, yel_h_hi=38,
                                    brn_h_lo=4,  brn_h_hi=22,
                                    thr_grn=28, thr_yel=28),

    "🔆 Lampu Neon":           dict(_P_DEFAULT,
                                    seg_h_lo=14, seg_h_hi=45, seg_s_lo=50,
                                    seg_v_lo=65,
                                    tip_v_hi=70, tip_area=18,
                                    tip_min_dist=15,
                                    grn_h_lo=34, grn_h_hi=85,
                                    yel_h_lo=19, yel_h_hi=36,
                                    thr_grn=33, thr_yel=33),

    # ── BACKGROUND ────────────────────────────────────────────────────────────
    "🏪 Latar Putih":          dict(_P_DEFAULT,
                                    seg_s_lo=50, seg_v_lo=60,
                                    tip_s_lo=10, tip_v_hi=72,
                                    tip_area=20, tip_min_dist=16,
                                    grn_h_lo=35, grn_h_hi=85,
                                    yel_h_lo=18, yel_h_hi=36,
                                    thr_grn=30, thr_yel=30),

    "🪵 Latar Kayu":           dict(_P_DEFAULT,
                                    seg_h_lo=12, seg_h_hi=42, seg_s_lo=45,
                                    seg_v_lo=55,
                                    tip_v_hi=78, tip_area=16,
                                    brn_h_hi=18, thr_brn=12),

    # ── JENIS PISANG ──────────────────────────────────────────────────────────
    "🌿 Pisang Mentah":        dict(_P_DEFAULT,
                                    seg_h_lo=18, seg_h_hi=75,
                                    seg_s_lo=30, seg_v_lo=50,
                                    tip_h_hi=28, tip_v_hi=85,
                                    tip_area=15, tip_min_dist=12,
                                    grn_h_lo=28, grn_h_hi=95,
                                    yel_h_lo=20, yel_h_hi=35,
                                    thr_grn=25, thr_yel=50),

    "🟡 Pisang Matang":        dict(_P_DEFAULT,
                                    seg_h_lo=10, seg_h_hi=40,
                                    seg_s_lo=50, seg_v_lo=70,
                                    tip_h_hi=20, tip_v_hi=70,
                                    tip_area=20, tip_min_dist=16,
                                    grn_h_lo=38, grn_h_hi=80,
                                    yel_h_lo=16, yel_h_hi=38,
                                    thr_grn=45, thr_yel=25),

    "🟤 Pisang Overripe":      dict(_P_DEFAULT,
                                    seg_h_lo=5,  seg_h_hi=45,
                                    seg_s_lo=25, seg_v_lo=35,
                                    tip_h_hi=30, tip_v_hi=90,
                                    tip_area=14,
                                    brn_h_lo=3,  brn_h_hi=25,
                                    thr_grn=50, thr_yel=45, thr_brn=5),

    "🍌 Campuran (Sisir)":     dict(_P_DEFAULT,
                                    seg_h_lo=10, seg_h_hi=55,
                                    seg_s_lo=30, seg_v_lo=45,
                                    tip_h_hi=24, tip_v_hi=80,
                                    tip_area=16, tip_min_dist=13,
                                    grn_h_lo=32, grn_h_hi=90,
                                    yel_h_lo=17, yel_h_hi=38,
                                    brn_h_lo=4,  brn_h_hi=22,
                                    thr_grn=28, thr_yel=28, thr_brn=8),

    # ── SENSITIFITAS ──────────────────────────────────────────────────────────
    "🔍 Sensitif (lebih banyak deteksi)":
                               dict(_P_DEFAULT,
                                    seg_h_lo=8,  seg_h_hi=60,
                                    seg_s_lo=20, seg_v_lo=35,
                                    tip_h_hi=30, tip_v_hi=100,
                                    tip_area=10, tip_min_dist=10,
                                    tip_circularity=20,
                                    thr_grn=22, thr_yel=22, thr_brn=5),

    "🎯 Ketat (kurangi noise)":
                               dict(_P_DEFAULT,
                                    seg_h_lo=15, seg_h_hi=40,
                                    seg_s_lo=60, seg_v_lo=70,
                                    tip_h_hi=18, tip_v_hi=65,
                                    tip_area=25, tip_min_dist=20,
                                    tip_circularity=35,
                                    thr_grn=40, thr_yel=40, thr_brn=12),
}

_P: Dict = dict(_P_DEFAULT)
_P_LOCK   = QMutex()

# ── Global flags (v7) ─────────────────────────────────────────────────────────
_AUTO_SAVE_ENABLED: bool = True    # auto-save config saat slider berubah
_DEBUG_MASK_ENABLED: bool = False  # debug mask overlay (toggle via UI)

def getp() -> Dict:
    with QMutexLocker(_P_LOCK): return dict(_P)

def setp(d: Dict):
    with QMutexLocker(_P_LOCK): _P.update(d)


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 3 — DARK TIP DETECTOR (DIPERBAIKI v6)
# ══════════════════════════════════════════════════════════════════════════════

class DarkTipDetector:
    """
    Perbaikan v6:
    - DBSCAN eps adaptif berdasarkan ukuran frame
    - min_samples=2 → titik tunggal (noise) langsung dibuang
    - Weighted centroid lebih akurat (bobot = area²)
    - Double-mask: HSV gelap + very_dark digabung lebih ketat
    - Morphology sequence dioptimasi untuk ujung pisang
    """

    def __init__(self):
        self._setup_blob_detector()

    def _setup_blob_detector(self):
        p = getp()
        params = cv2.SimpleBlobDetector_Params()
        params.filterByArea        = True
        params.minArea             = max(6, p.get("tip_area", 18))
        params.maxArea             = 2500
        params.filterByCircularity = True
        params.minCircularity      = max(0.15, p.get("tip_circularity", 30) / 100.0)
        params.filterByConvexity   = True
        params.minConvexity        = 0.5
        params.filterByInertia     = True
        params.minInertiaRatio     = 0.15
        params.minThreshold        = 10
        params.maxThreshold        = 200
        params.thresholdStep       = 10
        params.minRepeatability    = 2
        params.minDistBetweenBlobs = max(8, p.get("tip_min_dist", 14))
        self._blob = cv2.SimpleBlobDetector_create(params)

    def refresh_params(self):
        self._setup_blob_detector()

    def detect_tips(self, small: np.ndarray,
                    banana_mask: np.ndarray) -> List[Tuple[int, int, float]]:
        p = getp()

        # ── Step 1: Expand mask pisang untuk tangkap ujung ────────────────────
        mask_exp = cv2.dilate(banana_mask, _K9, iterations=4)

        # ── Step 2: Konversi ke HSV ───────────────────────────────────────────
        hsv = _c(cv2.cvtColor(_g(small), cv2.COLOR_BGR2HSV))

        # ── Step 3: Mask ujung gelap (HSV range cokelat/hitam) ────────────────
        lo_tip = np.array([p["tip_h_lo"], p["tip_s_lo"], p["tip_v_lo"]])
        hi_tip = np.array([p["tip_h_hi"], p["tip_s_hi"], p["tip_v_hi"]])
        tip_mask = cv2.inRange(hsv, lo_tip, hi_tip)

        # ── Step 4: Tambahkan piksel sangat gelap (hitam pekat) ───────────────
        very_dark = cv2.inRange(hsv,
                                np.array([0,   0,  0]),
                                np.array([180, 90, 55]))
        tip_mask = cv2.bitwise_or(tip_mask, very_dark)

        # ── Step 5: Batasi hanya di area pisang (expanded) ───────────────────
        tip_mask = cv2.bitwise_and(tip_mask, mask_exp)

        # ── Step 6: Exclude badan pisang yang kuning/hijau ───────────────────
        body_exclude = cv2.inRange(hsv,
                                   np.array([10,  80, 100]),
                                   np.array([45, 255, 255]))
        tip_mask = cv2.bitwise_and(tip_mask,
                                   cv2.bitwise_not(body_exclude))

        # ── Step 6.5 (v7.1): INTERIOR SPOT EXCLUSION ─────────────────────────
        # Noda kecil di TENGAH badan pisang bukan tip — hanya blemish.
        # Gunakan distance transform: jika titik gelap jauh dari tepi
        # banana mask (deep inside), itu bukan ujung → buang.
        #
        # Distance transform: setiap pixel di banana_mask mendapat nilai
        # = jarak ke pixel non-banana terdekat. Pixel di tengah badan
        # punya distance tinggi, pixel di tepi punya distance rendah.
        if cv2.countNonZero(banana_mask) > 100:
            dist_map = cv2.distanceTransform(banana_mask, cv2.DIST_L2, 3)
            # Threshold: jika distance > 12px, ini deep interior → exclude
            interior_mask = (dist_map > 12).astype(np.uint8) * 255
            # Hanya buang titik gelap yang KECIL dan di interior
            # (tip asli di ujung selalu dekat tepi, distance rendah)
            tip_mask = cv2.bitwise_and(tip_mask,
                                       cv2.bitwise_not(interior_mask))

        # ── Step 7: Morphology — bersihkan noise, perkuat ujung ──────────────
        # Open lebih agresif: buang noise/noda kecil 1-3px
        tip_clean = cv2.morphologyEx(tip_mask,  cv2.MORPH_OPEN,  _K5, iterations=1)
        # Close sedang: sambungkan fragmen ujung yang terputus
        tip_clean = cv2.morphologyEx(tip_clean, cv2.MORPH_CLOSE, _K5, iterations=2)
        # Dilate ringan: perbesar sedikit agar CC lebih mudah terhubung
        tip_clean = cv2.dilate(tip_clean, _K3, iterations=1)

        # ── Step 8: DBSCAN filtering (UTAMA) ─────────────────────────────────
        tips = self._dbscan_filter(tip_clean, p)

        # ── Step 9: Fallback ke SimpleBlobDetector ────────────────────────────
        if not tips:
            inv = cv2.bitwise_not(tip_clean)
            keypoints = self._blob.detect(inv)
            if keypoints:
                tips = [(int(kp.pt[0]), int(kp.pt[1]), kp.size / 2.0)
                        for kp in keypoints]
                tips = self._nms_dist(tips, min_dist=p["tip_min_dist"])

        # ── Step 10 (v7.1): EDGE POSITION VALIDATION ─────────────────────────
        # Final filter: setiap tip harus dekat boundary banana mask.
        # Jika tip terlalu jauh di dalam badan pisang → itu noda, bukan tip.
        if tips and cv2.countNonZero(banana_mask) > 100:
            dist_map_final = cv2.distanceTransform(banana_mask, cv2.DIST_L2, 3)
            validated = []
            for (tx, ty, tr) in tips:
                # Cek distance di posisi tip
                if 0 <= ty < dist_map_final.shape[0] and 0 <= tx < dist_map_final.shape[1]:
                    d = dist_map_final[ty, tx]
                    # Tip asli: dekat tepi (distance < 15px) ATAU
                    # di luar banana mask (distance = 0, tip di expanded area)
                    if d < 15 or d == 0:
                        validated.append((tx, ty, tr))
                    # Else: ini noda di tengah badan → skip
                else:
                    validated.append((tx, ty, tr))  # di luar frame → keep
            tips = validated

        return tips

    def _dbscan_filter(self, tip_clean: np.ndarray,
                       p: Dict) -> List[Tuple[int, int, float]]:
        """
        DBSCAN v6 — noise removal lebih agresif.

        Perubahan dari v5:
        - min_samples=2: titik tunggal langsung jadi noise (label=-1)
          → menghilangkan noise isolated pixel yang lolos morphology
        - eps adaptif: min_dist * 1.2 (lebih longgar merge duplikat)
        - Bobot centroid: area² (bukan area) → titik besar lebih dominan
        - Filter tambahan: aspect ratio CC (ujung pisang tidak terlalu lonjong)
        """
        min_area = max(6, p.get("tip_area", 18))

        # Connected Components
        n, labels_cc, stats, centroids = cv2.connectedComponentsWithStats(
            tip_clean, connectivity=8)

        candidates: List[Dict] = []
        for i in range(1, n):
            area = float(stats[i, cv2.CC_STAT_AREA])
            w_cc = float(stats[i, cv2.CC_STAT_WIDTH])
            h_cc = float(stats[i, cv2.CC_STAT_HEIGHT])

            # Buang CC terlalu kecil (< 8px) — pasti noise / noda kecil
            if area < 8.0:
                continue

            # Buang CC terlalu lonjong (aspect ratio > 4)
            # Ujung pisang cenderung bulat/oval, bukan garis panjang
            if h_cc > 0 and w_cc > 0:
                ar = max(w_cc, h_cc) / (min(w_cc, h_cc) + 1e-6)
                if ar > 4.0:
                    continue

            candidates.append({
                "cx":   centroids[i][0],
                "cy":   centroids[i][1],
                "area": area,
                "w":    w_cc,
                "h":    h_cc,
            })

        if not candidates:
            return []

        if len(candidates) == 1:
            c = candidates[0]
            if c["area"] >= min_area:
                return [(int(c["cx"]), int(c["cy"]),
                         (c["area"] ** 0.5) / 2.0)]
            return []

        # DBSCAN dengan min_samples=2
        # → titik yang tidak punya tetangga dalam eps = noise (label -1)
        eps = max(10.0, p.get("tip_min_dist", 14) * 1.2)

        # Gunakan min_samples=2 jika sklearn tersedia (lebih akurat)
        # Fallback min_samples=1 jika pakai implementasi manual
        ms = 2 if _SKLEARN else 1

        coords = np.array([[c["cx"], c["cy"]] for c in candidates],
                          dtype=np.float32)
        db     = _DBSCAN(eps=eps, min_samples=ms).fit(coords)
        labels = db.labels_

        # Agregasi per cluster
        cluster_map: Dict[int, List[Dict]] = {}
        for idx, lbl in enumerate(labels):
            cluster_map.setdefault(lbl, []).append(candidates[idx])

        tips: List[Tuple[int, int, float]] = []
        for lbl, members in cluster_map.items():
            # label -1 = noise DBSCAN → buang
            if lbl == -1:
                continue

            total_area = sum(m["area"] for m in members)

            # Cluster terlalu kecil → noise
            if total_area < min_area:
                continue

            # Weighted centroid dengan bobot area²
            # (titik besar lebih dominan → centroid lebih akurat)
            w2_sum = sum(m["area"] ** 2 for m in members)
            if w2_sum < 1e-6:
                continue
            wx = sum(m["cx"] * m["area"]**2 for m in members) / w2_sum
            wy = sum(m["cy"] * m["area"]**2 for m in members) / w2_sum
            radius = (total_area ** 0.5) / 2.0
            tips.append((int(wx), int(wy), radius))

        return self._nms_dist(tips, min_dist=p["tip_min_dist"])

    @staticmethod
    def _nms_dist(tips: List[Tuple], min_dist: float) -> List[Tuple]:
        if not tips:
            return []
        tips = sorted(tips, key=lambda t: t[2], reverse=True)
        kept = []
        for t in tips:
            too_close = False
            for k in kept:
                dx = t[0] - k[0]
                dy = t[1] - k[1]
                if (dx*dx + dy*dy) < (min_dist * min_dist):
                    too_close = True
                    break
            if not too_close:
                kept.append(t)
        return kept


_TIP_DETECTOR = DarkTipDetector()


# Legacy HOG (dipertahankan untuk kompatibilitas UI)
class BananaHOGDetector:
    def __init__(self):
        self._trained = False
        self._pos: List = []
        self._neg: List = []
    @property
    def n_pos(self): return len(self._pos)
    @property
    def n_neg(self): return len(self._neg)
    @property
    def status_text(self): return "Dark Tip Detector v6 [aktif]"
    def add_positive_rois(self, *a, **kw): return 0
    def add_negative_random(self, *a, **kw): return 0
    def train(self): return False, "HOG tidak aktif di v6"
    def reset_training(self): pass

_HOG = BananaHOGDetector()


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 4 — HSV RIPENESS CLASSIFIER (DIPERBAIKI v6)
# ══════════════════════════════════════════════════════════════════════════════

BGR_COLOR: Dict[str, Tuple] = {
    "Mentah":         ( 50, 200,  50),
    "Matang":         ( 30, 200, 220),
    "Terlalu Matang": ( 50,  50, 200),
}

RIPENESS_HEX: Dict[str, str] = {
    "Mentah":         "#30D158",
    "Matang":         "#FFD60A",
    "Terlalu Matang": "#FF453A",
}


def classify_ripeness(roi_bgr: np.ndarray,
                      banana_mask: np.ndarray,
                      is_individual: bool = False) -> Tuple[str, float]:
    """
    Klasifikasi kematangan v7.1 — Enhanced Per-Fruit Scoring.

    Perbaikan v7.1:
    - Percentile H analysis (25th/75th) untuk deteksi campuran warna
    - Histogram H-channel binning yang lebih detail
    - Penguatan bobot scoring untuk green vs yellow discrimination
    - Saturation + Value combo analysis
    - Lebih agresif membedakan hijau murni vs kuning murni
    """
    if roi_bgr is None or roi_bgr.size == 0:
        return "Matang", 50.0

    hsv = _c(cv2.cvtColor(_g(roi_bgr), cv2.COLOR_BGR2HSV))

    # ── Buat mask piksel VALID ─────────────────────────────────────────────
    if is_individual:
        valid_mask = cv2.inRange(hsv,
                                 np.array([0,  20,  45]),
                                 np.array([180, 255, 245]))
    else:
        valid_mask = cv2.inRange(hsv,
                                 np.array([0,  15,  50]),
                                 np.array([180, 255, 245]))

    valid_mask = cv2.bitwise_and(valid_mask, banana_mask)
    total_valid = cv2.countNonZero(valid_mask)
    if total_valid < (15 if is_individual else 50):
        return "Matang", 50.0

    p = getp()

    # ── Extract channel values di area valid ───────────────────────────────
    valid_bool = valid_mask > 0
    h_vals = hsv[:, :, 0][valid_bool]
    s_vals = hsv[:, :, 1][valid_bool]
    v_vals = hsv[:, :, 2][valid_bool]

    if len(h_vals) < 10:
        return "Matang", 50.0

    # ── Proporsi warna (pixel counting) ────────────────────────────────────
    def _pct(h_lo, h_hi, s_lo=50, s_hi=255, v_lo=50, v_hi=245) -> float:
        lo = np.array([h_lo, s_lo, v_lo])
        hi = np.array([h_hi, s_hi, v_hi])
        raw_mask = cv2.inRange(hsv, lo, hi)
        combined = cv2.bitwise_and(raw_mask, valid_mask)
        return cv2.countNonZero(combined) / (total_valid + 1e-6)

    # Hijau: H 35-90, S cukup, V cukup
    pg = _pct(p["grn_h_lo"], p["grn_h_hi"], s_lo=30,  v_lo=50)
    # Kuning: H 18-38, S tinggi, V tinggi (kuning cerah)
    py = _pct(p["yel_h_lo"], p["yel_h_hi"], s_lo=60,  v_lo=80)
    # Cokelat: H 5-22, S rendah-sedang, V rendah
    pb = _pct(p["brn_h_lo"], p["brn_h_hi"], s_lo=30,  v_lo=30)

    tg = p["thr_grn"] / 100.0
    ty = p["thr_yel"] / 100.0
    tb = p["thr_brn"] / 100.0

    # ── v7.1: Statistical H analysis ───────────────────────────────────────
    median_h  = float(np.median(h_vals))
    mean_h    = float(np.mean(h_vals))
    mean_s    = float(np.mean(s_vals))
    mean_v    = float(np.mean(v_vals))
    v_var     = float(np.var(v_vals)) if len(v_vals) > 10 else 0.0

    # Percentile analysis: membedakan dominan hijau vs dominan kuning
    h_p25 = float(np.percentile(h_vals, 25))
    h_p75 = float(np.percentile(h_vals, 75))

    # ── Histogram H-channel binning ────────────────────────────────────────
    # Bin H values: brown(0-17), yellow(18-38), green(39-90), other(91+)
    n_total = len(h_vals)
    n_brown  = np.sum((h_vals >= 0)  & (h_vals < 18))
    n_yellow = np.sum((h_vals >= 18) & (h_vals <= 38))
    n_green  = np.sum((h_vals >= 35) & (h_vals <= 90))  # overlap intentional

    pct_brown  = n_brown  / n_total
    pct_yellow = n_yellow / n_total
    pct_green  = n_green  / n_total

    # ── Weighted Scoring System (v7.1 — stronger discrimination) ──────────
    score_mentah  = 0.0
    score_matang  = 0.0
    score_terlalu = 0.0

    # === BASE SCORE: pixel proportion (0-60 points) ===
    score_mentah  += pg * 60.0
    score_matang  += py * 60.0
    score_terlalu += pb * 60.0

    # === HISTOGRAM SCORE: H-channel distribution (0-40 points) ===
    score_mentah  += pct_green  * 40.0
    score_matang  += pct_yellow * 40.0
    score_terlalu += pct_brown  * 40.0

    # === MEDIAN HUE BONUS (0-25 points) ===
    # Hijau murni: median H > 38
    if median_h > 45:
        score_mentah += 25.0
    elif median_h > 38:
        score_mentah += 18.0
    # Kuning murni: median H 20-35
    elif 20 <= median_h <= 35:
        score_matang += 25.0
    elif 18 <= median_h < 20:
        score_matang += 15.0
    # Cokelat/terlalu matang: median H < 18
    elif median_h < 15:
        score_terlalu += 25.0
    elif median_h < 18:
        score_terlalu += 15.0

    # === PERCENTILE CONSISTENCY (0-15 points) ===
    # Jika 25th percentile masih di zona hijau, ini PASTI mentah
    if h_p25 > 38:
        score_mentah += 15.0
    elif h_p25 > 30:
        score_mentah += 8.0

    # Jika 75th percentile masih di zona kuning, ini cenderung matang
    if h_p75 < 35 and h_p25 > 15:
        score_matang += 15.0

    # Jika 75th percentile rendah (cokelat), terlalu matang
    if h_p75 < 20:
        score_terlalu += 15.0

    # === THRESHOLD BONUS (backward compatible) (0-20 points) ===
    if pg >= tg:
        score_mentah += 20.0
    if py >= ty:
        score_matang += 20.0
    if pb >= tb:
        score_terlalu += 25.0

    # === SATURATION + VALUE COMBO (0-12 points) ===
    # Pisang matang kuning: S tinggi + V tinggi
    if mean_s > 100 and mean_v > 150:
        score_matang += 12.0
    elif mean_s > 80 and mean_v > 120:
        score_matang += 6.0

    # Pisang mentah hijau: S sedang, V sedang
    if 40 < mean_s < 130 and 60 < mean_v < 170 and median_h > 35:
        score_mentah += 10.0

    # Pisang terlalu matang: S rendah
    if mean_s < 50:
        score_terlalu += 8.0

    # === TEXTURE (V variance) (0-10 points) ===
    if v_var > 800:
        score_terlalu += 10.0
    elif v_var > 500:
        score_terlalu += 5.0

    # ── Tentukan hasil ─────────────────────────────────────────────────────
    scores = {
        "Mentah":         score_mentah,
        "Matang":         score_matang,
        "Terlalu Matang": score_terlalu,
    }
    best = max(scores, key=lambda k: scores[k])
    total_score = sum(scores.values())
    if total_score < 1e-6:
        return "Matang", 50.0

    conf = scores[best] / (total_score + 1e-6) * 100.0
    conf = min(99.0, max(30.0, conf))
    return best, round(conf, 1)


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 5 — GPU PREPROCESSING + FULL PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

# Pre-build CLAHE sekali
_CLAHE = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))


def _enhance_frame(frame: np.ndarray) -> np.ndarray:
    """
    Enhancement kamera eksternal v6.

    Perbaikan:
    - clipLimit=2.5 (naik dari 2.0) → kontras lebih kuat untuk kamera gelap
    - Unsharp mask alpha=1.5, sigma=1.2 → lebih tajam, sigma kecil = detail
    - Auto brightness correction: jika mean frame < 80 → boost brightness
    - Denoise ringan sebelum sharpen → noise tidak diperkuat
    """
    try:
        # ── Denoise ringan (bilateral — jaga tepi, buang noise) ──────────────
        # d=5 → radius kecil, cepat; sigmaColor=35 → tidak blur warna
        denoised = cv2.bilateralFilter(frame, d=5,
                                       sigmaColor=35, sigmaSpace=35)

        # ── CLAHE pada channel L ──────────────────────────────────────────────
        lab   = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l_eq  = _CLAHE.apply(l)

        # ── Auto brightness: jika frame terlalu gelap, boost L ───────────────
        mean_l = float(np.mean(l_eq))
        if mean_l < 80:
            # Boost proporsional: semakin gelap semakin besar boost
            boost = int((80 - mean_l) * 0.6)
            l_eq  = np.clip(l_eq.astype(np.int32) + boost, 0, 255).astype(np.uint8)

        lab_eq   = cv2.merge([l_eq, a, b])
        enhanced = cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)

        # ── Unsharp mask ──────────────────────────────────────────────────────
        blur  = cv2.GaussianBlur(enhanced, (0, 0), sigmaX=1.2)
        sharp = cv2.addWeighted(enhanced, 1.5, blur, -0.5, 0)
        return sharp

    except Exception:
        return frame


def preprocess_gpu(frame: np.ndarray) -> Tuple[np.ndarray, cv2.UMat, float, float]:
    oh, ow = frame.shape[:2]
    sx, sy = ow / _PW, oh / _PH

    enhanced = _enhance_frame(frame)
    g        = _g(enhanced)
    g_small  = cv2.resize(g, (_PW, _PH), interpolation=cv2.INTER_LINEAR)
    g_hsv    = cv2.cvtColor(g_small, cv2.COLOR_BGR2HSV)
    g_blur   = cv2.GaussianBlur(g_hsv, (7, 7), 0)
    return _c(g_small), g_blur, sx, sy


def segment_mask_gpu(g_hsv_blur) -> np.ndarray:
    p  = getp()
    lo = np.array([p["seg_h_lo"], p["seg_s_lo"], p["seg_v_lo"]])
    hi = np.array([p["seg_h_hi"], p["seg_s_hi"], p["seg_v_hi"]])
    g_mask = cv2.inRange(g_hsv_blur, lo, hi)
    g_mask = cv2.morphologyEx(g_mask, cv2.MORPH_OPEN,  _K7, iterations=2)
    g_mask = cv2.morphologyEx(g_mask, cv2.MORPH_CLOSE, _K7, iterations=3)
    return _c(g_mask)


def process_frame(frame: np.ndarray) -> Tuple[np.ndarray, Dict]:
    p = getp()

    # ── Preprocessing ─────────────────────────────────────────────────────────
    small, g_blur, sx, sy = preprocess_gpu(frame)

    # ── [COUNTING] Dark Tip Detection + DBSCAN ────────────────────────────────
    banana_mask = segment_mask_gpu(g_blur)
    tips        = _TIP_DETECTOR.detect_tips(small, banana_mask)

    # ──────────────────────────────────────────────────────────────────────────
    # [RIPENESS] Per-Buah via Voronoi Partitioning (v7.1)
    # ──────────────────────────────────────────────────────────────────────────
    # MASALAH v7: Ketika pisang menempel dalam 1 sisir, mereka membentuk
    # 1 Connected Component (CC) besar → semua buah diklasifikasi sama.
    #
    # SOLUSI: Voronoi Partitioning
    # 1. Cari CC yang berisi setiap dark tip
    # 2. Jika 1 CC berisi >1 tip → bagi CC menjadi zona per-tip
    #    menggunakan distance transform (Voronoi)
    # 3. Setiap zona diklasifikasi individual → campuran matang/mentah
    #    dalam 1 sisir bisa dibedakan

    tip_ripeness = []  # List: [(tx, ty, ripeness_label, confidence), ...]

    # Label CCs di banana_mask
    n_cc, cc_labels, cc_stats, cc_cents = cv2.connectedComponentsWithStats(
        banana_mask, connectivity=8)

    # ── Step 1: Map setiap tip ke CC-nya ──────────────────────────────────
    tip_cc_map = []  # [(tip_idx, cc_id), ...]
    for tip_idx, (tx, ty, tr) in enumerate(tips):
        cc_id = 0
        if 0 <= ty < banana_mask.shape[0] and 0 <= tx < banana_mask.shape[1]:
            cc_id = int(cc_labels[ty, tx])

        # Jika tip di luar banana mask, cari CC terdekat
        if cc_id == 0:
            search_r = max(40, int(tr * 4))
            sy1 = max(0, ty - search_r)
            sy2 = min(banana_mask.shape[0], ty + search_r)
            sx1 = max(0, tx - search_r)
            sx2 = min(banana_mask.shape[1], tx + search_r)
            patch = cc_labels[sy1:sy2, sx1:sx2]
            unique_lbl = np.unique(patch)
            unique_lbl = unique_lbl[unique_lbl > 0]
            if len(unique_lbl) > 0:
                min_d = float('inf')
                for ul in unique_lbl:
                    cx_cc, cy_cc = cc_cents[ul]
                    d = (cx_cc - tx)**2 + (cy_cc - ty)**2
                    if d < min_d:
                        min_d = d
                        cc_id = int(ul)

        tip_cc_map.append((tip_idx, cc_id))

    # ── Step 2: Group tips by CC ──────────────────────────────────────────
    from collections import defaultdict
    cc_to_tips: Dict[int, List[int]] = defaultdict(list)
    for tip_idx, cc_id in tip_cc_map:
        if cc_id > 0:
            cc_to_tips[cc_id].append(tip_idx)

    # ── Step 3: Voronoi partitioning untuk CC dengan >1 tip ───────────────
    # Pre-compute voronoi zones per CC
    voronoi_masks: Dict[int, np.ndarray] = {}  # tip_idx -> mask
    for cc_id, tip_indices in cc_to_tips.items():
        if len(tip_indices) <= 1:
            # Single tip → gunakan seluruh CC
            if len(tip_indices) == 1:
                fruit_mask = (cc_labels == cc_id).astype(np.uint8) * 255
                voronoi_masks[tip_indices[0]] = fruit_mask
            continue

        # Multiple tips dalam 1 CC → Voronoi partitioning
        # Buat distance map dari setiap tip, assign pixel ke tip terdekat
        cc_mask = (cc_labels == cc_id)
        cc_ys, cc_xs = np.where(cc_mask)

        if len(cc_ys) == 0:
            continue

        # Hitung jarak setiap pixel CC ke setiap tip
        tip_coords = np.array(
            [[tips[ti][0], tips[ti][1]] for ti in tip_indices],
            dtype=np.float32)  # shape: (n_tips, 2) → (x, y)

        # Pixel coords: (N, 2) → (x, y)
        pixel_coords = np.column_stack([cc_xs, cc_ys]).astype(np.float32)

        # Distance matrix: (N_pixels, n_tips)
        # Broadcast: pixel_coords[:, None, :] - tip_coords[None, :, :]
        diffs = pixel_coords[:, None, :] - tip_coords[None, :, :]
        dists = np.sum(diffs ** 2, axis=2)  # squared distance ok for comparison

        # Assign setiap pixel ke tip terdekat
        nearest_tip_local = np.argmin(dists, axis=1)

        # Buat mask per tip
        for local_idx, tip_idx in enumerate(tip_indices):
            zone_mask = np.zeros(banana_mask.shape, dtype=np.uint8)
            belongs = (nearest_tip_local == local_idx)
            zone_mask[cc_ys[belongs], cc_xs[belongs]] = 255
            voronoi_masks[tip_idx] = zone_mask

    # ── Step 4: Classify ripeness per-zona ────────────────────────────────
    for tip_idx, (tx, ty, tr) in enumerate(tips):
        _, cc_id = tip_cc_map[tip_idx]

        if tip_idx in voronoi_masks:
            fruit_mask = voronoi_masks[tip_idx]
            area = cv2.countNonZero(fruit_mask)
            if area > 20:
                roi_bgr = cv2.bitwise_and(small, small, mask=fruit_mask)
                ripeness_label, confidence = classify_ripeness(
                    roi_bgr, fruit_mask, is_individual=True)
                tip_ripeness.append((tx, ty, ripeness_label, confidence))
                continue

        # Fallback: radius adaptif (jika Voronoi gagal)
        r_roi = max(40, int(tr * 3))
        x1 = max(0, tx - r_roi)
        y1 = max(0, ty - r_roi)
        x2 = min(small.shape[1], tx + r_roi)
        y2 = min(small.shape[0], ty + r_roi)
        if x2 <= x1 or y2 <= y1 or (x2-x1) < 8 or (y2-y1) < 8:
            tip_ripeness.append((tx, ty, "Matang", 50.0))
            continue
        roi_bgr = small[y1:y2, x1:x2]
        roi_mask = banana_mask[y1:y2, x1:x2]
        ripeness_label, confidence = classify_ripeness(
            roi_bgr, roi_mask, is_individual=True)
        tip_ripeness.append((tx, ty, ripeness_label, confidence))

    # Global ripeness: agregasi dari individual
    if tip_ripeness:
        from collections import Counter
        ripe_labels = [r[2] for r in tip_ripeness]
        ripe_counter = Counter(ripe_labels)
        ripeness_global = ripe_counter.most_common(1)[0][0]
        conf_global = round(sum(r[3] for r in tip_ripeness) / len(tip_ripeness), 1)
    else:
        banana_area = cv2.countNonZero(banana_mask)
        if banana_area > 80:
            roi_whole = cv2.bitwise_and(small, small, mask=banana_mask)
            ripeness_global, conf_global = classify_ripeness(
                roi_whole, banana_mask, is_individual=False)
        else:
            ripeness_global, conf_global = "Matang", 50.0

    # ── Tracking ──────────────────────────────────────────────────────────────
    tip_dets = []
    for idx, (tx, ty, tr) in enumerate(tips):
        r = max(6, int(tr))
        # Gunakan ripeness dari tip_ripeness list
        if idx < len(tip_ripeness):
            ripeness_ind, conf_ind = tip_ripeness[idx][2], tip_ripeness[idx][3]
        else:
            ripeness_ind, conf_ind = ripeness_global, conf_global
        
        tip_dets.append((tx - r, ty - r, r * 2, r * 2,
                         ripeness_ind, conf_ind))
    
    tracked = _TRACKER.update(tip_dets)

    # ── [COUNT KALMAN] Stabilisasi angka ──────────────────────────────────────
    raw_count    = len(tracked)
    stable_count = _COUNT_KALMAN.update(raw_count)

    # ── Anotasi ───────────────────────────────────────────────────────────────
    annotated = frame.copy()

    # Overlay mask badan pisang
    body_overlay = np.zeros_like(frame)
    body_mask_full = cv2.resize(banana_mask,
                                (frame.shape[1], frame.shape[0]),
                                interpolation=cv2.INTER_NEAREST)
    body_overlay[body_mask_full > 0] = (0, 60, 0)
    cv2.addWeighted(annotated, 1.0, body_overlay, 0.25, 0, annotated)

    results: Dict = {
        "total":           stable_count,
        "total_raw":       raw_count,
        "Mentah":          0,
        "Matang":          0,
        "Terlalu Matang":  0,
        "detections":      [],
        "ripeness_global": ripeness_global,
        "conf_global":     conf_global,
        "_small":          small,
        "_tips_small":     tips,
        "_banana_mask":    banana_mask,
    }

    for trk in tracked:
        tx, ty, tw, th, label, conf, tid = trk
        cx_f = int((tx + tw / 2) * sx)
        cy_f = int((ty + th / 2) * sy)
        r_f  = max(10, int(max(tw, th) / 2 * min(sx, sy)))

        cx_f = max(r_f, min(frame.shape[1] - r_f, cx_f))
        cy_f = max(r_f, min(frame.shape[0] - r_f, cy_f))

        results[label] = results.get(label, 0) + 1
        results["detections"].append(
            (cx_f, cy_f, r_f, label, conf, tid))

        # Warna berdasarkan kematangan individual buah
        color_bgr = BGR_COLOR.get(label, (200, 200, 200))

        # Lingkaran di titik ujung
        cv2.circle(annotated, (cx_f, cy_f), r_f + 4, color_bgr, 2)
        cv2.circle(annotated, (cx_f, cy_f), 4, color_bgr, -1)

        # Label nomor + kematangan
        tag = f"#{tid} {label[:3].upper()}"
        fs  = 0.38
        (tw_t, th_t), _ = cv2.getTextSize(
            tag, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
        tx_t = cx_f - tw_t // 2
        ty_t = cy_f - r_f - 8
        cv2.rectangle(annotated,
                      (tx_t - 2, ty_t - th_t - 2),
                      (tx_t + tw_t + 2, ty_t + 2),
                      color_bgr, -1)
        cv2.putText(annotated, tag, (tx_t, ty_t),
                    cv2.FONT_HERSHEY_SIMPLEX, fs,
                    (0, 0, 0), 1, cv2.LINE_AA)

    # Banner atas - dengan breakdown per kematangan
    ripe_color = BGR_COLOR.get(ripeness_global, (200, 200, 200))
    mentah_cnt = results.get("Mentah", 0)
    matang_cnt = results.get("Matang", 0)
    over_cnt   = results.get("Terlalu Matang", 0)
    
    banner = (f"Jumlah: {stable_count} buah  |  "
              f"Mentah:{mentah_cnt}  Matang:{matang_cnt}  "
              f"Terlalu:{over_cnt}  |  "
              f"Kematangan Dominan: {ripeness_global} ({int(conf_global)}%)")
    cv2.rectangle(annotated, (0, 0), (frame.shape[1], 30), (20, 20, 20), -1)
    cv2.putText(annotated, banner,
                (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                ripe_color, 1, cv2.LINE_AA)

    gpu_tag = f"GPU·{_GPU_NAME[:14]}" if _OCL else "CPU"
    cv2.putText(annotated,
                f"Banana Vision v7.1 · Voronoi · Kalman · Scoring | {gpu_tag}",
                (8, annotated.shape[0] - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                (120, 120, 120), 1, cv2.LINE_AA)

    return annotated, results


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 6 — KALMAN MULTI-OBJECT TRACKER
# ══════════════════════════════════════════════════════════════════════════════

class _KalmanTrack:
    _ctr: int = 0

    def __init__(self, bbox: Tuple, label: str, conf: float):
        _KalmanTrack._ctr += 1
        self.id    = _KalmanTrack._ctr
        self.label = label
        self.conf  = conf
        self.hits  = 1
        self.age   = 0
        self.miss  = 0

        cx = bbox[0] + bbox[2] / 2.0
        cy = bbox[1] + bbox[3] / 2.0
        self.x = np.array([[cx], [cy], [float(bbox[2])],
                            [float(bbox[3])], [0.], [0.]])
        self.P = np.diag([100., 100., 100., 100., 500., 500.])
        self.F = np.array([
            [1, 0, 0, 0, 1, 0],
            [0, 1, 0, 0, 0, 1],
            [0, 0, 1, 0, 0, 0],
            [0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 1],
        ], dtype=float)
        self.H = np.array([
            [1, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0],
            [0, 0, 0, 1, 0, 0],
        ], dtype=float)
        self.Q = np.diag([1., 1., 2., 2., 10., 10.])
        self.R = np.diag([5., 5., 10., 10.])

    def predict(self) -> Tuple:
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        self.age  += 1
        self.miss += 1
        return self._box()

    def update(self, bbox: Tuple, label: str, conf: float):
        cx = bbox[0] + bbox[2] / 2.0
        cy = bbox[1] + bbox[3] / 2.0
        z  = np.array([[cx], [cy], [float(bbox[2])], [float(bbox[3])]])
        S  = self.H @ self.P @ self.H.T + self.R
        K  = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (z - self.H @ self.x)
        self.P = (np.eye(6) - K @ self.H) @ self.P
        self.hits += 1
        self.miss  = 0
        self.label = label
        self.conf  = conf

    def _box(self) -> Tuple:
        cx, cy = self.x[0, 0], self.x[1, 0]
        w, h   = max(1., self.x[2, 0]), max(1., self.x[3, 0])
        return int(cx - w/2), int(cy - h/2), int(w), int(h)

    def state(self) -> Tuple:
        return (*self._box(), self.label, self.conf, self.id)


class MultiObjectTracker:
    def __init__(self, max_age: int = 8, min_hits: int = 2,
                 iou_thr: float = 0.25):
        self.max_age  = max_age
        self.min_hits = min_hits
        self.iou_thr  = iou_thr
        self._tracks: List[_KalmanTrack] = []

    def reset(self):
        self._tracks.clear()
        _KalmanTrack._ctr = 0

    @staticmethod
    def _iou(a: Tuple, b: Tuple) -> float:
        ax2, ay2 = a[0] + a[2], a[1] + a[3]
        bx2, by2 = b[0] + b[2], b[1] + b[3]
        ix1 = max(a[0], b[0]); iy1 = max(a[1], b[1])
        ix2 = min(ax2, bx2);   iy2 = min(ay2, by2)
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        if inter == 0:
            return 0.
        return inter / (a[2]*a[3] + b[2]*b[3] - inter + 1e-6)

    def update(self,                 dets: List[Tuple]) -> List[Tuple]:
        preds      = [t.predict() for t in self._tracks]
        matched_d  = set()
        matched_t  = set()

        if dets and self._tracks:
            nd, nt = len(dets), len(self._tracks)
            imat   = np.zeros((nd, nt))
            for di, d in enumerate(dets):
                for ti, pr in enumerate(preds):
                    imat[di, ti] = self._iou(d[:4], pr)
            for idx in np.argsort(imat.ravel())[::-1]:
                if imat.ravel()[idx] < self.iou_thr:
                    break
                di, ti = divmod(int(idx), nt)
                if di in matched_d or ti in matched_t:
                    continue
                self._tracks[ti].update(dets[di][:4], dets[di][4], dets[di][5])
                matched_d.add(di)
                matched_t.add(ti)

        for di, d in enumerate(dets):
            if di not in matched_d:
                self._tracks.append(_KalmanTrack(d[:4], d[4], d[5]))

        self._tracks = [t for t in self._tracks
                        if t.miss <= self.max_age]
        return [t.state() for t in self._tracks
                if t.hits >= self.min_hits or t.miss == 0]


_TRACKER = MultiObjectTracker(max_age=12, min_hits=3, iou_thr=0.15)


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 7 — CAMERA THREAD (DIPERBAIKI v6)
# ══════════════════════════════════════════════════════════════════════════════

def scan_cameras(max_n: int = 6) -> List[Tuple[int, str, int]]:
    found = []
    if platform.system() == "Windows":
        backends = [(cv2.CAP_DSHOW, "DShow"), (cv2.CAP_MSMF, "MSMF")]
    else:
        backends = [(cv2.CAP_ANY, "V4L2")]

    for i in range(max_n):
        for bk, bname in backends:
            try:
                cap = cv2.VideoCapture(i, bk)
                if cap.isOpened():
                    ret, frm = cap.read()
                    cap.release()
                    if (ret and frm is not None
                            and frm.size > 0 and frm.ndim == 3):
                        label = (f"Kamera {i} — "
                                 f"{'Built-in' if i == 0 else 'USB'}"
                                 f" [{bname}]")
                        found.append((i, label, bk))
                        break
                else:
                    cap.release()
            except Exception:
                pass
    return found


class CameraThread(QThread):
    sig_frame  = Signal(np.ndarray)
    sig_detect = Signal(np.ndarray, dict)
    sig_fps    = Signal(float)
    sig_error  = Signal(str)

    MODE_PREVIEW  = "preview"
    MODE_DETECT   = "detect"
    MODE_SNAPSHOT = "snap"

    _FAIL_THRESH   = 25
    _RECONNECT_MAX = 8
    _RECONNECT_DLY = 0.6
    _WARMUP_FRAMES = 10   # buang N frame pertama (kamera belum stabil)

    def __init__(self, cam_idx: int, backend: int = cv2.CAP_ANY):
        super().__init__()
        self._idx     = cam_idx
        self._backend = backend
        self._mode    = self.MODE_PREVIEW
        self._running = True
        self._lock    = QMutex()
        self._last_annotated: Optional[np.ndarray] = None  # v7: anti-blink cache

    def set_mode(self, mode: str):
        with QMutexLocker(self._lock):
            self._mode = mode

    def stop(self):
        self._running = False
        self.wait(4000)

    def run(self):
        reconnects = 0
        _TRACKER.reset()
        _COUNT_KALMAN.reset()

        while self._running and reconnects <= self._RECONNECT_MAX:
            cap = self._open_cap()
            if cap is None:
                reconnects += 1
                if reconnects > self._RECONNECT_MAX:
                    self.sig_error.emit(
                        f"Kamera {self._idx} tidak dapat dibuka "
                        f"setelah {self._RECONNECT_MAX} percobaan.")
                    return
                time.sleep(self._RECONNECT_DLY)
                continue

            reconnects = 0
            frame_n    = 0
            fail_n     = 0
            fps_buf    = []
            t0         = time.perf_counter()

            # ── Warmup: buang frame pertama (exposure belum stabil) ───────────
            for _ in range(self._WARMUP_FRAMES):
                cap.read()

            while self._running:
                ret, frame = cap.read()
                if not ret or frame is None or frame.size == 0:
                    fail_n += 1
                    if fail_n >= self._FAIL_THRESH:
                        cap.release()
                        break
                    time.sleep(0.02)
                    continue
                if (frame.ndim != 3
                        or frame.shape[0] < 4
                        or frame.shape[1] < 4):
                    fail_n += 1
                    time.sleep(0.02)
                    continue
                fail_n = 0

                now = time.perf_counter()
                dt  = now - t0
                t0  = now
                if dt > 0:
                    fps_buf.append(1.0 / dt)
                    if len(fps_buf) > 20:
                        fps_buf.pop(0)
                    self.sig_fps.emit(sum(fps_buf) / len(fps_buf))

                with QMutexLocker(self._lock):
                    mode = self._mode
                frame_n += 1

                if mode == self.MODE_DETECT:
                    skip = max(1, getp()["frame_skip"])
                    if frame_n % skip == 0:
                        try:
                            ann, res = process_frame(frame)
                            self._last_annotated = ann  # v7: cache
                            self.sig_detect.emit(ann, res)
                        except Exception as e:
                            logger.error(f"process_frame: {e}\n"
                                         f"{traceback.format_exc()}")
                            self.sig_frame.emit(frame)
                    else:
                        # v7 Anti-Blink: emit cached annotated frame
                        if self._last_annotated is not None:
                            self.sig_frame.emit(self._last_annotated)
                        else:
                            self.sig_frame.emit(frame)

                elif mode == self.MODE_SNAPSHOT:
                    try:
                        ann, res = process_frame(frame)
                        self.sig_detect.emit(ann, res)
                    except Exception as e:
                        logger.error(f"snap: {e}")
                        self.sig_frame.emit(frame)
                    with QMutexLocker(self._lock):
                        self._mode = self.MODE_PREVIEW

                else:
                    self.sig_frame.emit(frame)

                self.msleep(1)

            cap.release()
            if self._running:
                reconnects += 1
                time.sleep(self._RECONNECT_DLY)

    def _open_cap(self) -> Optional[cv2.VideoCapture]:
        if platform.system() == "Windows":
            backends_to_try = [cv2.CAP_DSHOW, cv2.CAP_MSMF]
        else:
            backends_to_try = [cv2.CAP_ANY]

        _RES_CANDIDATES = [
            (1920, 1080),
            (1280, 720),
            (1024, 576),
            (800,  600),
            (640,  480),
        ]

        for bk in backends_to_try:
            for attempt in range(2):
                cap = cv2.VideoCapture(self._idx, bk)
                if not cap.isOpened():
                    cap.release()
                    time.sleep(0.25)
                    continue

                # Codec MJPG
                cap.set(cv2.CAP_PROP_FOURCC,
                        cv2.VideoWriter_fourcc(*"MJPG"))

                # Auto-negotiate resolusi terbaik
                best_w, best_h = 640, 480
                for (tw, th) in _RES_CANDIDATES:
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  tw)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, th)
                    aw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    ah = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    if aw >= 640 and ah >= 480:
                        best_w, best_h = aw, ah
                        break

                cap.set(cv2.CAP_PROP_FRAME_WIDTH,  best_w)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, best_h)
                cap.set(cv2.CAP_PROP_FPS,          30)
                cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)   # buffer=1 → frame fresh

                # ── Flush buffer lama ─────────────────────────────────────────
                # Baca dan buang beberapa frame agar buffer bersih
                for _ in range(3):
                    cap.read()

                ret, frm = cap.read()
                if (ret and frm is not None
                        and frm.size > 0 and frm.ndim == 3):
                    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    actual_f = int(cap.get(cv2.CAP_PROP_FPS))
                    print(f"[CAM] Kamera {self._idx} dibuka: "
                          f"{actual_w}×{actual_h} @ {actual_f}fps "
                          f"[{bk}]")
                    return cap

                cap.release()
                time.sleep(0.25)
        return None


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 7B — CONFIG PERSISTENCE (TUNING SAVE/LOAD)
# ══════════════════════════════════════════════════════════════════════════════

import json

CONFIG_FILE = Path.home() / ".banana_vision_config.json"

def save_tuning_config():
    """Simpan parameter tuning ke file JSON."""
    try:
        p = getp()
        with open(CONFIG_FILE, 'w', encoding='utf-8') as f:
            json.dump(p, f, indent=2)
        logger.info(f"Tuning config saved: {CONFIG_FILE}")
    except Exception as e:
        logger.error(f"Failed to save config: {e}")

def load_tuning_config() -> bool:
    """Load parameter tuning dari file JSON."""
    try:
        if not CONFIG_FILE.exists():
            logger.info("No config file found, using defaults")
            return False
        with open(CONFIG_FILE, 'r', encoding='utf-8') as f:
            config_data = json.load(f)
        if not isinstance(config_data, dict):
            logger.warning("Invalid config format")
            return False
        valid_keys = set(_P_DEFAULT.keys())
        filtered_config = {k: v for k, v in config_data.items() if k in valid_keys}
        if filtered_config:
            setp(filtered_config)
            logger.info(f"Tuning config loaded: {len(filtered_config)} parameters restored")
            return True
        return False
    except Exception as e:
        logger.error(f"Failed to load config: {e}")
        return False


def save_tuning_config_to(filepath: str) -> Tuple[bool, str]:
    """Simpan parameter tuning ke file JSON pilihan user."""
    try:
        p = getp()
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(p, f, indent=2, ensure_ascii=False)
        return True, f"Config tersimpan ke:\n{filepath}"
    except Exception as e:
        return False, f"Gagal menyimpan: {e}"


def load_tuning_config_from(filepath: str) -> Tuple[bool, str, Dict]:
    """Load parameter tuning dari file JSON pilihan user."""
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            config_data = json.load(f)
        if not isinstance(config_data, dict):
            return False, "Format file tidak valid (bukan dict JSON)", {}
        valid_keys = set(_P_DEFAULT.keys())
        filtered = {k: v for k, v in config_data.items() if k in valid_keys}
        if not filtered:
            return False, "Tidak ada parameter valid dalam file", {}
        setp(filtered)
        return True, f"{len(filtered)} parameter dimuat dari:\n{Path(filepath).name}", filtered
    except json.JSONDecodeError:
        return False, "File bukan JSON yang valid", {}
    except Exception as e:
        return False, f"Gagal memuat: {e}", {}


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 8 — DATA CAPTURE & EXCEL EXPORT
# ══════════════════════════════════════════════════════════════════════════════

class DataCapture:
    """
    Menyimpan data hasil deteksi setiap kali tombol Capture ditekan.
    Data disimpan dalam list of dict, lalu bisa di-export ke Excel.

    Kolom data:
    - No          : nomor urut capture
    - Timestamp   : waktu capture (YYYY-MM-DD HH:MM:SS)
    - Jumlah_Buah : jumlah pisang stabil (CountKalman)
    - Jumlah_Raw  : jumlah pisang mentah (sebelum Kalman)
    - Kematangan  : label kematangan global (Mentah/Matang/Terlalu Matang)
    - Confidence  : confidence kematangan (%)
    - Mentah      : jumlah buah terdeteksi sebagai Mentah
    - Matang      : jumlah buah terdeteksi sebagai Matang
    - Terlalu_Matang : jumlah buah terdeteksi sebagai Terlalu Matang
    - Catatan     : kosong (bisa diisi manual di Excel)
    """

    COLUMNS = [
        "No", "Timestamp", "Jumlah_Buah", "Jumlah_Raw",
        "Kematangan", "Confidence_%",
        "Mentah", "Matang", "Terlalu_Matang", "Catatan",
    ]

    def __init__(self):
        self._records: List[Dict] = []
        self._counter: int = 0

    def capture(self, results: Dict) -> Dict:
        """
        Simpan 1 baris data dari results dict.
        Return: record yang baru disimpan.
        """
        self._counter += 1
        record = {
            "No":             self._counter,
            "Timestamp":      datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "Jumlah_Buah":    results.get("total", 0),
            "Jumlah_Raw":     results.get("total_raw", 0),
            "Kematangan":     results.get("ripeness_global", "—"),
            "Confidence_%":   round(results.get("conf_global", 0.0), 1),
            "Mentah":         results.get("Mentah", 0),
            "Matang":         results.get("Matang", 0),
            "Terlalu_Matang": results.get("Terlalu Matang", 0),
            "Catatan":        "",
        }
        self._records.append(record)
        return record

    def get_records(self) -> List[Dict]:
        return list(self._records)

    def clear(self):
        self._records.clear()
        self._counter = 0

    @property
    def count(self) -> int:
        return len(self._records)

    def export_excel(self, filepath: str) -> Tuple[bool, str]:
        """
        Export semua record ke file Excel (.xlsx).
        Return: (success, message)
        """
        if not _OPENPYXL:
            return False, ("openpyxl tidak terinstall.\n"
                           "Jalankan: pip install openpyxl")

        if not self._records:
            return False, "Tidak ada data untuk di-export."

        try:
            wb = openpyxl.Workbook()
            ws = wb.active
            ws.title = "Data Deteksi Pisang"

            # ── Warna tema ────────────────────────────────────────────────────
            CLR_HEADER   = "1C6B2A"   # hijau tua
            CLR_SUBHDR   = "2D9E3A"   # hijau sedang
            CLR_MENTAH   = "C8F7C5"   # hijau muda
            CLR_MATANG   = "FFF9C4"   # kuning muda
            CLR_OVER     = "FFCDD2"   # merah muda
            CLR_ROW_ODD  = "F9FBF9"   # putih kehijauan
            CLR_ROW_EVEN = "FFFFFF"   # putih

            thin = Side(style="thin", color="CCCCCC")
            border_thin = Border(left=thin, right=thin,
                                 top=thin, bottom=thin)

            # ── Judul utama ───────────────────────────────────────────────────
            ws.merge_cells("A1:J1")
            title_cell = ws["A1"]
            title_cell.value = "🍌  BANANA VISION v6 — Data Hasil Deteksi Pisang"
            title_cell.font      = Font(bold=True, size=14,
                                        color="FFFFFF", name="Segoe UI")
            title_cell.fill      = PatternFill("solid", fgColor=CLR_HEADER)
            title_cell.alignment = Alignment(horizontal="center",
                                             vertical="center")
            ws.row_dimensions[1].height = 28

            # ── Info export ───────────────────────────────────────────────────
            ws.merge_cells("A2:J2")
            info_cell = ws["A2"]
            info_cell.value = (
                f"Diekspor: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  |  "
                f"Total Capture: {len(self._records)} data  |  "
                f"Kelompok 11 — Pengolahan Citra Digital"
            )
            info_cell.font      = Font(size=9, color="FFFFFF",
                                       italic=True, name="Segoe UI")
            info_cell.fill      = PatternFill("solid", fgColor=CLR_SUBHDR)
            info_cell.alignment = Alignment(horizontal="center",
                                            vertical="center")
            ws.row_dimensions[2].height = 16

            # ── Header kolom ──────────────────────────────────────────────────
            header_labels = {
                "No":             "No.",
                "Timestamp":      "Timestamp",
                "Jumlah_Buah":    "Jumlah Buah\n(Stabil)",
                "Jumlah_Raw":     "Jumlah Buah\n(Raw)",
                "Kematangan":     "Kematangan",
                "Confidence_%":   "Confidence\n(%)",
                "Mentah":         "Mentah",
                "Matang":         "Matang",
                "Terlalu_Matang": "Terlalu\nMatang",
                "Catatan":        "Catatan",
            }

            col_widths = {
                "No":             6,
                "Timestamp":      22,
                "Jumlah_Buah":    14,
                "Jumlah_Raw":     14,
                "Kematangan":     16,
                "Confidence_%":   13,
                "Mentah":         10,
                "Matang":         10,
                "Terlalu_Matang": 12,
                "Catatan":        28,
            }

            HDR_ROW = 3
            for col_idx, col_key in enumerate(self.COLUMNS, start=1):
                cell = ws.cell(row=HDR_ROW, column=col_idx)
                cell.value     = header_labels[col_key]
                cell.font      = Font(bold=True, size=10,
                                      color="FFFFFF", name="Segoe UI")
                cell.fill      = PatternFill("solid", fgColor=CLR_HEADER)
                cell.alignment = Alignment(horizontal="center",
                                           vertical="center",
                                           wrap_text=True)
                cell.border    = border_thin
                # Set lebar kolom
                col_letter = get_column_letter(col_idx)
                ws.column_dimensions[col_letter].width = col_widths[col_key]
            ws.row_dimensions[HDR_ROW].height = 32

            # ── Data rows ─────────────────────────────────────────────────────
            RIPENESS_COLORS = {
                "Mentah":         CLR_MENTAH,
                "Matang":         CLR_MATANG,
                "Terlalu Matang": CLR_OVER,
            }

            for row_idx, record in enumerate(self._records, start=1):
                excel_row = HDR_ROW + row_idx
                row_color = CLR_ROW_ODD if row_idx % 2 == 1 else CLR_ROW_EVEN
                ripe_key  = record.get("Kematangan", "Matang")
                ripe_color = RIPENESS_COLORS.get(ripe_key, CLR_ROW_EVEN)

                for col_idx, col_key in enumerate(self.COLUMNS, start=1):
                    cell  = ws.cell(row=excel_row, column=col_idx)
                    value = record.get(col_key, "")
                    cell.value  = value
                    cell.border = border_thin
                    cell.font   = Font(size=10, name="Segoe UI")

                    # Alignment per kolom
                    if col_key in ("No", "Jumlah_Buah", "Jumlah_Raw",
                                   "Mentah", "Matang", "Terlalu_Matang",
                                   "Confidence_%"):
                        cell.alignment = Alignment(horizontal="center",
                                                   vertical="center")
                    elif col_key == "Timestamp":
                        cell.alignment = Alignment(horizontal="center",
                                                   vertical="center")
                    else:
                        cell.alignment = Alignment(horizontal="left",
                                                   vertical="center")

                    # Warna baris: kolom Kematangan pakai warna ripeness
                    if col_key == "Kematangan":
                        cell.fill = PatternFill("solid", fgColor=ripe_color)
                        cell.font = Font(size=10, bold=True, name="Segoe UI")
                    else:
                        cell.fill = PatternFill("solid", fgColor=row_color)

                ws.row_dimensions[excel_row].height = 18

            # ── Freeze panes (header tetap saat scroll) ───────────────────────
            ws.freeze_panes = f"A{HDR_ROW + 1}"

            # ── Auto filter ───────────────────────────────────────────────────
            ws.auto_filter.ref = (
                f"A{HDR_ROW}:{get_column_letter(len(self.COLUMNS))}"
                f"{HDR_ROW + len(self._records)}"
            )

            # ── Sheet ringkasan statistik ─────────────────────────────────────
            ws2 = wb.create_sheet("Ringkasan")
            self._build_summary_sheet(ws2, CLR_HEADER, CLR_SUBHDR,
                                      border_thin)

            # ── Simpan file ───────────────────────────────────────────────────
            wb.save(filepath)
            return True, f"Berhasil export {len(self._records)} data ke:\n{filepath}"

        except Exception as e:
            logger.error(f"Export Excel error: {e}\n{traceback.format_exc()}")
            return False, f"Gagal export: {str(e)}"

    def _build_summary_sheet(self, ws, clr_hdr: str, clr_sub: str,
                              border):
        """Buat sheet ringkasan statistik dari semua capture."""
        ws.column_dimensions["A"].width = 28
        ws.column_dimensions["B"].width = 18

        # Judul
        ws.merge_cells("A1:B1")
        c = ws["A1"]
        c.value     = "Ringkasan Statistik"
        c.font      = Font(bold=True, size=13, color="FFFFFF",
                           name="Segoe UI")
        c.fill      = PatternFill("solid", fgColor=clr_hdr)
        c.alignment = Alignment(horizontal="center", vertical="center")
        ws.row_dimensions[1].height = 24

        if not self._records:
            return

        # Hitung statistik
        jumlah_list  = [r["Jumlah_Buah"]    for r in self._records]
        mentah_list  = [r["Mentah"]          for r in self._records]
        matang_list  = [r["Matang"]          for r in self._records]
        over_list    = [r["Terlalu_Matang"]  for r in self._records]
        conf_list    = [r["Confidence_%"]    for r in self._records]

        from collections import Counter
        ripe_counter = Counter(r["Kematangan"] for r in self._records)
        most_common  = ripe_counter.most_common(1)[0][0]

        stats = [
            ("Total Capture",          len(self._records)),
            ("Rata-rata Jumlah Buah",  round(sum(jumlah_list) /
                                             len(jumlah_list), 2)),
            ("Maks Jumlah Buah",       max(jumlah_list)),
            ("Min Jumlah Buah",        min(jumlah_list)),
            ("Total Buah Mentah",      sum(mentah_list)),
            ("Total Buah Matang",      sum(matang_list)),
            ("Total Buah Terlalu Matang", sum(over_list)),
            ("Rata-rata Confidence",   f"{round(sum(conf_list) / len(conf_list), 1)}%"),
            ("Kematangan Dominan",     most_common),
            ("Waktu Pertama Capture",  self._records[0]["Timestamp"]),
            ("Waktu Terakhir Capture", self._records[-1]["Timestamp"]),
        ]

        for row_i, (label, value) in enumerate(stats, start=2):
            lc = ws.cell(row=row_i, column=1, value=label)
            vc = ws.cell(row=row_i, column=2, value=value)
            lc.font   = Font(size=10, name="Segoe UI")
            vc.font   = Font(size=10, bold=True, name="Segoe UI")
            lc.border = border
            vc.border = border
            lc.alignment = Alignment(vertical="center")
            vc.alignment = Alignment(horizontal="center", vertical="center")
            bg = "F0F8F0" if row_i % 2 == 0 else "FFFFFF"
            lc.fill = PatternFill("solid", fgColor=bg)
            vc.fill = PatternFill("solid", fgColor=bg)
            ws.row_dimensions[row_i].height = 18


# Instance global
_DATA_CAPTURE = DataCapture()


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 9 — QSS STYLESHEET
# ══════════════════════════════════════════════════════════════════════════════

QSS = """
* {
    font-family: "Segoe UI Variable", "Segoe UI", "SF Pro Display",
                 "Helvetica Neue", Arial, sans-serif;
    font-size: 11px;
    color: #EBEBF5;
    selection-background-color: #30D158;
    selection-color: #000;
}
QMainWindow, QWidget#root { background: #1C1C1E; }
QWidget { background: transparent; }
QWidget#panel {
    background: #232325;
    border-left: 1px solid #333335;
}
QScrollArea { border: none; background: transparent; }
QScrollBar:vertical {
    background: transparent; width: 5px; border: none;
}
QScrollBar::handle:vertical {
    background: #444446; border-radius: 2px; min-height: 20px;
}
QScrollBar::add-line:vertical,
QScrollBar::sub-line:vertical { height: 0; }

QGroupBox {
    border: 1px solid #3A3A3C; border-radius: 9px;
    margin-top: 12px; padding: 8px 7px 7px 7px;
    font-size: 10px; font-weight: 700; color: #636366;
    letter-spacing: 1.2px;
}
QGroupBox::title {
    subcontrol-origin: margin; subcontrol-position: top left;
    left: 10px; padding: 0 5px;
}

QComboBox {
    background: #3A3A3C; border: 1px solid #48484A;
    border-radius: 7px; padding: 6px 28px 6px 10px;
    font-size: 12px; min-height: 30px;
}
QComboBox:hover  { border-color: #636366; }
QComboBox:focus  { border: 1.5px solid #30D158; }
QComboBox::drop-down { border: none; width: 22px; }
QComboBox::down-arrow {
    border-left:  4px solid transparent;
    border-right: 4px solid transparent;
    border-top:   5px solid #8E8E93;
    margin-right: 7px;
}
QComboBox QAbstractItemView {
    background: #3A3A3C; border: 1px solid #48484A;
    border-radius: 7px;
    selection-background-color: #30D158;
    selection-color: #000;
    padding: 3px; outline: none;
}

QPushButton#btnPrimary {
    background: qlineargradient(x1:0,y1:0,x2:0,y2:1,
        stop:0 #34D060, stop:1 #289648);
    color: #000; font-weight: 700; font-size: 12px;
    border: none; border-radius: 8px;
    padding: 7px 12px; min-height: 32px;
}
QPushButton#btnPrimary:hover   { background: #3EE06B; }
QPushButton#btnPrimary:pressed { background: #1E8040; }
QPushButton#btnPrimary:disabled { background: #2C2C2E; color: #48484A; }

QPushButton#btnDanger {
    background: qlineargradient(x1:0,y1:0,x2:0,y2:1,
        stop:0 #FF5548, stop:1 #C81818);
    color: #FFF; font-weight: 700; font-size: 12px;
    border: none; border-radius: 8px;
    padding: 7px 12px; min-height: 32px;
}
QPushButton#btnDanger:hover   { background: #FF6B62; }
QPushButton#btnDanger:pressed { background: #A01010; }
QPushButton#btnDanger:disabled { background: #2C2C2E; color: #48484A; }

QPushButton#btnSecondary {
    background: #3A3A3C; color: #EBEBF5; font-size: 11px;
    border: 1px solid #48484A; border-radius: 7px;
    padding: 6px 10px; min-height: 28px;
}
QPushButton#btnSecondary:hover   { background: #48484A; border-color: #636366; }
QPushButton#btnSecondary:pressed { background: #2C2C2E; }
QPushButton#btnSecondary:disabled { color: #48484A; border-color: #3A3A3C; }

QPushButton#btnWarn {
    background: qlineargradient(x1:0,y1:0,x2:0,y2:1,
        stop:0 #FFD60A, stop:1 #BEA000);
    color: #000; font-weight: 700; font-size: 11px;
    border: none; border-radius: 7px;
    padding: 6px 10px; min-height: 28px;
}
QPushButton#btnWarn:hover   { background: #FFE040; }
QPushButton#btnWarn:pressed { background: #A07800; }

QPushButton#btnCapture {
    background: qlineargradient(x1:0,y1:0,x2:0,y2:1,
        stop:0 #0A84FF
                stop:0 #0A84FF, stop:1 #0055CC);
    color: #FFF; font-weight: 700; font-size: 12px;
    border: none; border-radius: 8px;
    padding: 7px 12px; min-height: 34px;
}
QPushButton#btnCapture:hover   { background: #2E9BFF; }
QPushButton#btnCapture:pressed { background: #0040AA; }
QPushButton#btnCapture:disabled { background: #2C2C2E; color: #48484A; }

QPushButton#btnExport {
    background: qlineargradient(x1:0,y1:0,x2:0,y2:1,
        stop:0 #30D158, stop:1 #1A8C38);
    color: #000; font-weight: 700; font-size: 12px;
    border: none; border-radius: 8px;
    padding: 7px 12px; min-height: 34px;
}
QPushButton#btnExport:hover   { background: #3EE06B; }
QPushButton#btnExport:pressed { background: #0E6020; }
QPushButton#btnExport:disabled { background: #2C2C2E; color: #48484A; }

QPushButton#btnClearData {
    background: #3A3A3C; color: #FF453A; font-size: 11px;
    border: 1px solid #FF453A; border-radius: 7px;
    padding: 5px 10px; min-height: 26px;
}
QPushButton#btnClearData:hover   { background: #FF453A; color: #FFF; }
QPushButton#btnClearData:pressed { background: #C81818; color: #FFF; }

QSlider::groove:horizontal {
    height: 4px; background: #3A3A3C; border-radius: 2px;
}
QSlider::handle:horizontal {
    width: 14px; height: 14px; margin: -5px 0;
    background: #30D158; border-radius: 7px;
}
QSlider::sub-page:horizontal {
    background: #30D158; border-radius: 2px;
}

QLabel#videoPlaceholder {
    background: #0C0C0E; border-radius: 10px;
    color: #3A3A3C; font-size: 13px;
}
QStatusBar {
    background: #1C1C1E; color: #636366;
    font-size: 11px; border-top: 1px solid #2C2C2E;
}

QTableWidget {
    background: #1C1C1E;
    border: 1px solid #3A3A3C;
    border-radius: 6px;
    gridline-color: #2C2C2E;
    font-size: 10px;
}
QTableWidget::item {
    padding: 3px 6px;
    border: none;
}
QTableWidget::item:selected {
    background: #30D158;
    color: #000;
}
QHeaderView::section {
    background: #2C2C2E;
    color: #8E8E93;
    font-size: 9px;
    font-weight: 700;
    padding: 4px;
    border: none;
    border-bottom: 1px solid #3A3A3C;
    letter-spacing: 0.8px;
}

QCheckBox {
    font-size: 11px;
    color: #EBEBF5;
    spacing: 6px;
}
QCheckBox::indicator {
    width: 16px; height: 16px;
    border: 1.5px solid #48484A;
    border-radius: 4px;
    background: #2C2C2E;
}
QCheckBox::indicator:checked {
    background: #30D158;
    border-color: #30D158;
}
QCheckBox::indicator:hover {
    border-color: #636366;
}
"""


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 10 — UI COMPONENTS
# ══════════════════════════════════════════════════════════════════════════════

class StatCard(QFrame):
    def __init__(self, label: str, accent: str = "#EBEBF5", parent=None):
        super().__init__(parent)
        self._accent = accent
        self.setFixedHeight(68)
        self.setStyleSheet(f"""
            StatCard {{
                background: #2A2A2C;
                border: 1px solid #3A3A3C;
                border-left: 3px solid {accent};
                border-radius: 9px;
            }}
        """)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 5, 10, 5)
        lay.setSpacing(1)

        self._num = QLabel("0")
        self._num.setAlignment(Qt.AlignCenter)
        self._num.setStyleSheet(
            f"font-size: 28px; font-weight: 700; color: {accent};"
        )
        self._lbl = QLabel(label.upper())
        self._lbl.setAlignment(Qt.AlignCenter)
        self._lbl.setStyleSheet(
            "font-size: 9px; font-weight: 600; "
            "color: #636366; letter-spacing: 1.2px;"
        )
        lay.addWidget(self._num)
        lay.addWidget(self._lbl)

    def set_value(self, v: int):
        self._num.setText(str(v))


class SliderRow(QWidget):
    value_changed = Signal(int)

    def __init__(self, label: str, lo: int, hi: int, val: int,
                 label_width: int = 68, parent=None):
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 1, 0, 1)
        lay.setSpacing(5)

        lbl = QLabel(label)
        lbl.setFixedWidth(label_width)
        lbl.setStyleSheet("font-size: 10px; color: #8E8E93;")

        self._sl = QSlider(Qt.Horizontal)
        self._sl.setRange(lo, hi)
        self._sl.setValue(val)
        self._sl.setFixedHeight(20)

        self._val = QLabel(str(val))
        self._val.setFixedWidth(30)
        self._val.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self._val.setStyleSheet("font-size: 10px; color: #EBEBF5;")

        self._sl.valueChanged.connect(self._emit)
        lay.addWidget(lbl)
        lay.addWidget(self._sl, 1)
        lay.addWidget(self._val)

    def _emit(self, v: int):
        self._val.setText(str(v))
        self.value_changed.emit(v)
        # v7: conditional auto-save
        if _AUTO_SAVE_ENABLED:
            save_tuning_config()

    def get_value(self) -> int:  return self._sl.value()
    def set_value(self, v: int): self._sl.setValue(v)


class VideoDisplay(QLabel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignCenter)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMinimumSize(520, 292)
        self._placeholder()

    def _placeholder(self):
        self.setObjectName("videoPlaceholder")
        self.setText("📷   Pilih kamera lalu klik  ▶ Preview")
        self.setStyleSheet(
            "background: #0C0C0E; border-radius: 10px; "
            "color: #3A3A3C; font-size: 13px;"
        )

    def update_frame(self, frame: np.ndarray):
        h, w = frame.shape[:2]
        rgb  = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img  = QImage(rgb.data, w, h, rgb.strides[0],
                      QImage.Format_RGB888)
        pix  = QPixmap.fromImage(img).scaled(
            self.width(), self.height(),
            Qt.KeepAspectRatio, Qt.SmoothTransformation,
        )
        self.setPixmap(pix)
        self.setStyleSheet("background: #000; border-radius: 10px;")

    def clear(self):
        self.setPixmap(QPixmap())
        self._placeholder()


class CaptureTableDialog(QDialog):
    """
    Dialog popup untuk menampilkan tabel data capture.
    Muncul saat user klik 'Lihat Data'.
    """

    def __init__(self, records: List[Dict], parent=None):
        super().__init__(parent)
        self.setWindowTitle("📊  Data Capture — Banana Vision v6")
        self.resize(820, 420)
        self.setStyleSheet("""
            QDialog { background: #1C1C1E; }
            QLabel  { color: #EBEBF5; }
        """)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 12, 12, 12)
        lay.setSpacing(8)

        # Judul
        title = QLabel(f"📊  Data Capture  ({len(records)} entri)")
        title.setStyleSheet(
            "font-size: 13px; font-weight: 700; color: #EBEBF5;")
        lay.addWidget(title)

        # Tabel
        cols = DataCapture.COLUMNS
        tbl  = QTableWidget(len(records), len(cols))
        tbl.setHorizontalHeaderLabels(cols)
        tbl.setEditTriggers(QAbstractItemView.NoEditTriggers)
        tbl.setSelectionBehavior(QAbstractItemView.SelectRows)
        tbl.verticalHeader().setVisible(False)
        tbl.horizontalHeader().setStretchLastSection(True)
        tbl.setAlternatingRowColors(True)
        tbl.setStyleSheet("""
            QTableWidget {
                background: #1C1C1E;
                alternate-background-color: #232325;
                color: #EBEBF5;
                border: 1px solid #3A3A3C;
                gridline-color: #2C2C2E;
                font-size: 10px;
            }
            QTableWidget::item:selected {
                background: #30D158; color: #000;
            }
            QHeaderView::section {
                background: #2C2C2E; color: #8E8E93;
                font-size: 9px; font-weight: 700;
                padding: 4px; border: none;
                border-bottom: 1px solid #3A3A3C;
            }
        """)

        # Warna per kematangan
        RIPE_COLORS = {
            "Mentah":         QColor(48, 209, 88,  60),
            "Matang":         QColor(255, 214, 10,  60),
            "Terlalu Matang": QColor(255, 69,  58,  60),
        }

        for row_i, rec in enumerate(records):
            ripe_key = rec.get("Kematangan", "Matang")
            row_color = RIPE_COLORS.get(ripe_key, QColor(0, 0, 0, 0))

            for col_i, col_key in enumerate(cols):
                val  = rec.get(col_key, "")
                item = QTableWidgetItem(str(val))
                item.setTextAlignment(Qt.AlignCenter)
                item.setBackground(row_color)
                tbl.setItem(row_i, col_i, item)

        tbl.resizeColumnsToContents()
        lay.addWidget(tbl)

        # Tombol tutup
        btn_close = QPushButton("Tutup")
        btn_close.setObjectName("btnSecondary")
        btn_close.setFixedWidth(100)
        btn_close.clicked.connect(self.accept)
        btn_row = QHBoxLayout()
        btn_row.addStretch()
        btn_row.addWidget(btn_close)
        lay.addLayout(btn_row)


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 11 — MAIN WINDOW
# ══════════════════════════════════════════════════════════════════════════════

class MainWindow(QMainWindow):

    def __init__(self):
        super().__init__()
        self.setWindowTitle(
            "🍌  Banana Vision v7 — CC-ROI · DBSCAN · Kalman · Scoring")
        self.resize(1160, 720)
        self.setMinimumSize(960, 580)

        # Load tuning parameters dari config file (jika ada)
        self._config_loaded = load_tuning_config()

        self._cam_thread:   Optional[CameraThread] = None
        self._cameras:      List[Tuple] = []
        self._last_frame:   Optional[np.ndarray] = None
        self._last_small:   Optional[np.ndarray] = None
        self._last_dets_s:  List[Tuple] = []
        self._last_results: Dict = {}
        self._fps:          float = 0.0
        self._detecting:    bool  = False
        self._config_name:  str   = "auto"  # v7: nama config aktif

        self._build_ui()
        QTimer.singleShot(200, self._scan_cameras)

    # ── UI Construction ───────────────────────────────────────────────────────

    def _build_ui(self):
        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)

        outer = QHBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # ════════ LEFT — Video ════════
        left = QWidget()
        ll   = QVBoxLayout(left)
        ll.setContentsMargins(12, 10, 6, 6)
        ll.setSpacing(7)

        # Header
        hdr = QHBoxLayout()
        title = QLabel("🍌  Banana Vision v7")
        title.setStyleSheet(
            "font-size: 15px; font-weight: 700; color: #EBEBF5;")
        sub = QLabel("CC-ROI · Scoring · Kalman · Anti-Blink")
        sub.setStyleSheet(
            "font-size: 10px; color: #636366; margin-top:2px;")

        self._gpu_lbl = QLabel(
            f"🟢 {_GPU_NAME[:18]}" if _OCL else "🔴 CPU mode")
        self._gpu_lbl.setStyleSheet(
            f"font-size: 11px; "
            f"color: {'#0A84FF' if _OCL else '#FF453A'}; "
            f"font-weight: 600;")
        self._fps_lbl = QLabel("FPS: —")
        self._fps_lbl.setStyleSheet(
            "font-size: 11px; color: #30D158; font-weight: 600;")

        hdr.addWidget(title)
        hdr.addSpacing(8)
        hdr.addWidget(sub)
        hdr.addStretch()
        hdr.addWidget(self._gpu_lbl)
        hdr.addSpacing(10)
        hdr.addWidget(self._fps_lbl)
        ll.addLayout(hdr)

        # Video display
        self._video = VideoDisplay()
        ll.addWidget(self._video, 1)

        # Status kematangan
        self._hog_lbl = QLabel("Dark Tip Detector v6 — siap")
        self._hog_lbl.setStyleSheet(
            "font-size: 10px; color: #FF9F0A; padding: 2px 0;")
        self._hog_lbl.setWordWrap(True)
        ll.addWidget(self._hog_lbl)
                # ════════ RIGHT — Control panel ════════
        right = QWidget()
        right.setObjectName("panel")
        right.setFixedWidth(295)
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        sw  = QWidget()
        swl = QVBoxLayout(sw)
        swl.setContentsMargins(10, 8, 10, 8)
        swl.setSpacing(8)

        # ── Stats ─────────────────────────────────────────────────────────────
        stat_grp = QGroupBox("STATISTIK DETEKSI")
        sg       = QGridLayout(stat_grp)
        sg.setSpacing(5)

        self._c_total  = StatCard("Total",          "#EBEBF5")
        self._c_mentah = StatCard("Mentah",          "#30D158")
        self._c_matang = StatCard("Matang",          "#FFD60A")
        self._c_over   = StatCard("Terlalu Matang",  "#FF453A")

        sg.addWidget(self._c_total,  0, 0, 1, 2)
        sg.addWidget(self._c_mentah, 1, 0)
        sg.addWidget(self._c_matang, 1, 1)
        sg.addWidget(self._c_over,   2, 0, 1, 2)
        swl.addWidget(stat_grp)

        # ── Kamera ────────────────────────────────────────────────────────────
        cam_grp = QGroupBox("KAMERA")
        cg      = QVBoxLayout(cam_grp)
        cg.setSpacing(5)

        combo_row = QHBoxLayout()
        self._cam_combo = QComboBox()
        self._cam_combo.setSizePolicy(
            QSizePolicy.Expanding, QSizePolicy.Fixed)
        btn_refresh = QPushButton("🔄")
        btn_refresh.setObjectName("btnSecondary")
        btn_refresh.setFixedWidth(34)
        btn_refresh.setToolTip("Scan ulang kamera")
        btn_refresh.clicked.connect(self._scan_cameras)
        combo_row.addWidget(self._cam_combo)
        combo_row.addWidget(btn_refresh)
        cg.addLayout(combo_row)

        skip_row = SliderRow("Frame Skip", 1, 8,
                             _P_DEFAULT["frame_skip"], 68)
        skip_row.value_changed.connect(
            lambda v: setp({"frame_skip": v}))
        self._sl_skip = skip_row
        cg.addWidget(skip_row)

        btn_row = QHBoxLayout()
        self._btn_preview = QPushButton("▶  Preview")
        self._btn_preview.setObjectName("btnPrimary")
        self._btn_detect  = QPushButton("🔍  Deteksi")
        self._btn_detect.setObjectName("btnSecondary")
        self._btn_detect.setEnabled(False)
        self._btn_stop = QPushButton("⏹")
        self._btn_stop.setObjectName("btnDanger")
        self._btn_stop.setFixedWidth(38)
        self._btn_stop.setEnabled(False)

        btn_row.addWidget(self._btn_preview)
        btn_row.addWidget(self._btn_detect)
        btn_row.addWidget(self._btn_stop)
        cg.addLayout(btn_row)

        self._btn_preview.clicked.connect(self._start_preview)
        self._btn_detect.clicked.connect(self._toggle_detect)
        self._btn_stop.clicked.connect(self._stop_camera)
        swl.addWidget(cam_grp)

        # ── DATA CAPTURE GROUP ────────────────────────────────────────────────
        cap_grp = QGroupBox("DATA CAPTURE & EXPORT")
        capg    = QVBoxLayout(cap_grp)
        capg.setSpacing(6)

        # Info jumlah data
        self._cap_info_lbl = QLabel("Belum ada data capture")
        self._cap_info_lbl.setStyleSheet(
            "font-size: 10px; color: #8E8E93; padding: 2px 0;")
        self._cap_info_lbl.setAlignment(Qt.AlignCenter)
        capg.addWidget(self._cap_info_lbl)

        # Tombol Capture Data (besar, biru)
        self._btn_capture = QPushButton("📸  Capture Data")
        self._btn_capture.setObjectName("btnCapture")
        self._btn_capture.setToolTip(
            "Simpan hasil deteksi saat ini ke tabel data (1 baris)")
        self._btn_capture.setEnabled(False)
        self._btn_capture.clicked.connect(self._do_capture)
        capg.addWidget(self._btn_capture)

        # Baris: Lihat Data + Clear
        view_row = QHBoxLayout()
        self._btn_view_data = QPushButton("📋  Lihat Data")
        self._btn_view_data.setObjectName("btnSecondary")
        self._btn_view_data.setEnabled(False)
        self._btn_view_data.clicked.connect(self._show_data_table)

        self._btn_clear_data = QPushButton("🗑 Clear")
        self._btn_clear_data.setObjectName("btnClearData")
        self._btn_clear_data.setFixedWidth(64)
        self._btn_clear_data.setEnabled(False)
        self._btn_clear_data.clicked.connect(self._clear_data)

        view_row.addWidget(self._btn_view_data)
        view_row.addWidget(self._btn_clear_data)
        capg.addLayout(view_row)

        # Tombol Export Excel (besar, hijau)
        self._btn_export = QPushButton("📊  Export Excel (.xlsx)")
        self._btn_export.setObjectName("btnExport")
        self._btn_export.setToolTip(
            "Export semua data capture ke file Excel")
        self._btn_export.setEnabled(False)
        self._btn_export.clicked.connect(self._export_excel)
        capg.addWidget(self._btn_export)

        # Last capture info
        self._last_cap_lbl = QLabel("")
        self._last_cap_lbl.setStyleSheet(
            "font-size: 9px; color: #636366; padding: 1px 0;")
        self._last_cap_lbl.setAlignment(Qt.AlignCenter)
        self._last_cap_lbl.setWordWrap(True)
        capg.addWidget(self._last_cap_lbl)

        swl.addWidget(cap_grp)

        # ── HSV Kalibrasi ─────────────────────────────────────────────────────
        hsv_grp = QGroupBox("KALIBRASI HSV")
        hg      = QVBoxLayout(hsv_grp)
        hg.setSpacing(4)

        preset_row = QHBoxLayout()
        preset_row.addWidget(self._mini_label("Preset:"))
        self._preset_combo = QComboBox()
        for name in HSV_PRESETS:
            self._preset_combo.addItem(name)
        self._preset_combo.currentTextChanged.connect(self._apply_preset)
        preset_row.addWidget(self._preset_combo)
        hg.addLayout(preset_row)

        hg.addWidget(self._section_label("Segmentasi (temukan pisang)"))
        p0 = _P_DEFAULT
        self._sl: Dict[str, SliderRow] = {}

        seg_sliders = [
            ("seg_h_lo", "H min",  0,  90, p0["seg_h_lo"]),
            ("seg_h_hi", "H max",  0,  90, p0["seg_h_hi"]),
            ("seg_s_lo", "S min",  0, 255, p0["seg_s_lo"]),
            ("seg_v_lo", "V min",  0, 255, p0["seg_v_lo"]),
        ]
        for key, lbl, lo, hi, val in seg_sliders:
            sr = SliderRow(lbl, lo, hi, val)
            sr.value_changed.connect(lambda v, k=key: setp({k: v}))
            self._sl[key] = sr
            hg.addWidget(sr)

        hg.addWidget(self._section_label(
            "Kematangan (HSV seluruh badan pisang)"))
        ripe_sliders = [
            ("grn_h_lo", "H↓ Hijau",   0,  90, p0["grn_h_lo"]),
            ("grn_h_hi", "H↑ Hijau",   0,  90, p0["grn_h_hi"]),
            ("yel_h_lo", "H↓ Kuning",  0,  90, p0["yel_h_lo"]),
            ("yel_h_hi", "H↑ Kuning",  0,  90, p0["yel_h_hi"]),
            ("brn_h_lo", "H↓ Cokelat", 0,  30, p0["brn_h_lo"]),
            ("brn_h_hi", "H↑ Cokelat", 0,  30, p0["brn_h_hi"]),
            ("thr_grn",  "Thr Mentah", 0, 100, p0["thr_grn"]),
            ("thr_yel",  "Thr Matang", 0, 100, p0["thr_yel"]),
            ("thr_brn",  "Thr Terlalu",0,  50, p0["thr_brn"]),
        ]
        for key, lbl, lo, hi, val in ripe_sliders:
            sr = SliderRow(lbl, lo, hi, val)
            sr.value_changed.connect(lambda v, k=key: setp({k: v}))
            self._sl[key] = sr
            hg.addWidget(sr)

        swl.addWidget(hsv_grp)

        # ── Dark Tip Tuning ───────────────────────────────────────────────────
        tip_grp = QGroupBox("DARK TIP TUNING")
        gg      = QVBoxLayout(tip_grp)
        gg.setSpacing(5)

        tip_sliders = [
            ("tip_v_hi",       "Tip V max",  20, 150, _P_DEFAULT["tip_v_hi"]),
            ("tip_h_hi",       "Tip H max",   0,  40, _P_DEFAULT["tip_h_hi"]),
            ("tip_area",       "Min Area",    4,  80, _P_DEFAULT["tip_area"]),
            ("tip_min_dist",   "Min Dist",    4,  50, _P_DEFAULT["tip_min_dist"]),
            ("tip_circularity","Min Circle",  5,  80,
             _P_DEFAULT["tip_circularity"]),
        ]
        for key, lbl, lo, hi, val in tip_sliders:
            sr = SliderRow(lbl, lo, hi, val, label_width=78)
            sr.value_changed.connect(
                lambda v, k=key: (
                    setp({k: v}),
                    _TIP_DETECTOR.refresh_params()
                )
            )
            self._sl[key] = sr
            gg.addWidget(sr)

        tip_note = QLabel(
            "💡 Tip V max: naikkan jika ujung tidak terdeteksi\n"
            "    Min Dist: naikkan jika 1 ujung terhitung 2×\n"
            "    Min Area: naikkan untuk buang noise lebih agresif")
        tip_note.setStyleSheet(
            "font-size: 9px; color: #636366; padding: 3px 0;")
        tip_note.setWordWrap(True)
        gg.addWidget(tip_note)

        self._buf_lbl = QLabel("Dark Tip Detector v7 aktif")
        self._buf_lbl.setStyleSheet(
            "font-size: 10px; color: #636366;")
        gg.addWidget(self._buf_lbl)

        # Reset tip button
        btn_reset_tip = QPushButton("🔄 Reset Tip ke Default")
        btn_reset_tip.setObjectName("btnSecondary")
        btn_reset_tip.clicked.connect(self._reset_tip_params)
        gg.addWidget(btn_reset_tip)

        # Reset all parameters button
        btn_reset_all = QPushButton("⚠️ Reset SEMUA Parameter")
        btn_reset_all.setObjectName("btnDanger")
        btn_reset_all.setToolTip("Reset semua parameter ke default")
        btn_reset_all.clicked.connect(self._reset_all_params)
        gg.addWidget(btn_reset_all)

        swl.addWidget(tip_grp)

        # ── TUNING CONFIG GROUP (v7) ─────────────────────────────────────────
        cfg_grp = QGroupBox("TUNING CONFIG")
        cfl     = QVBoxLayout(cfg_grp)
        cfl.setSpacing(5)

        self._cfg_name_lbl = QLabel("📄 Config: auto (default)")
        self._cfg_name_lbl.setStyleSheet(
            "font-size: 10px; color: #8E8E93; padding: 2px 0;")
        self._cfg_name_lbl.setAlignment(Qt.AlignCenter)
        cfl.addWidget(self._cfg_name_lbl)

        cfg_btn_row = QHBoxLayout()
        btn_save_cfg = QPushButton("💾 Save Config")
        btn_save_cfg.setObjectName("btnSecondary")
        btn_save_cfg.setToolTip("Simpan tuning ke file JSON pilihan")
        btn_save_cfg.clicked.connect(self._save_config_manual)

        btn_load_cfg = QPushButton("📂 Load Config")
        btn_load_cfg.setObjectName("btnSecondary")
        btn_load_cfg.setToolTip("Muat tuning dari file JSON")
        btn_load_cfg.clicked.connect(self._load_config_manual)

        cfg_btn_row.addWidget(btn_save_cfg)
        cfg_btn_row.addWidget(btn_load_cfg)
        cfl.addLayout(cfg_btn_row)

        self._chk_autosave = QCheckBox("✅ Auto-save saat slider berubah")
        self._chk_autosave.setChecked(True)
        self._chk_autosave.stateChanged.connect(self._toggle_autosave)
        cfl.addWidget(self._chk_autosave)

        swl.addWidget(cfg_grp)

        # ── DEBUG OVERLAY GROUP (v7) ──────────────────────────────────────────
        dbg_grp = QGroupBox("DEBUG")
        dbl     = QVBoxLayout(dbg_grp)
        dbl.setSpacing(4)

        self._chk_debug = QCheckBox("🔍 Tampilkan Mask Overlay")
        self._chk_debug.setChecked(False)
        self._chk_debug.setToolTip(
            "Overlay mask segmentasi pisang pada video.\n"
            "Berguna untuk melihat apa yang dilihat algoritma saat tuning.")
        self._chk_debug.stateChanged.connect(self._toggle_debug_mask)
        dbl.addWidget(self._chk_debug)

        dbg_note = QLabel(
            "💡 Aktifkan untuk melihat area segmentasi\n"
            "    Hijau = badan pisang terdeteksi")
        dbg_note.setStyleSheet(
            "font-size: 9px; color: #636366; padding: 2px 0;")
        dbg_note.setWordWrap(True)
        dbl.addWidget(dbg_note)

        swl.addWidget(dbg_grp)

        # ── Snapshot ──────────────────────────────────────────────────────────
        self._btn_snap = QPushButton("📸  Snapshot Deteksi")
        self._btn_snap.setObjectName("btnSecondary")
        self._btn_snap.setEnabled(False)
        self._btn_snap.clicked.connect(self._do_snapshot)
        swl.addWidget(self._btn_snap)

        swl.addStretch()
        scroll.setWidget(sw)
        rl.addWidget(scroll)

        # Status bar
        self._status = QStatusBar()
        self.setStatusBar(self._status)
        
        if self._config_loaded:
            self._status.showMessage(
                f"✅ Tuning parameter dimuat dari config | "
                f"Siap · Pilih kamera untuk memulai")
        else:
            self._status.showMessage(
                "Menggunakan parameter default · Pilih kamera untuk memulai")

        outer.addWidget(left, 1)
        outer.addWidget(right)

    # ── Helper widgets ────────────────────────────────────────────────────────

    @staticmethod
    def _mini_label(text: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setStyleSheet("font-size: 10px; color: #8E8E93;")
        return lbl

    @staticmethod
    def _section_label(text: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setStyleSheet(
            "font-size: 9px; font-weight: 700; color: #48484A; "
            "letter-spacing: 0.8px; margin-top: 4px;"
        )
        return lbl

    # ── Camera scanning ───────────────────────────────────────────────────────

    def _scan_cameras(self):
        self._status.showMessage("Memindai kamera…")
        QApplication.processEvents()
        self._cameras = scan_cameras()
        self._cam_combo.blockSignals(True)
        self._cam_combo.clear()
        if self._cameras:
            for _, lbl, _ in self._cameras:
                self._cam_combo.addItem(lbl)
            self._status.showMessage(
                f"{len(self._cameras)} kamera ditemukan · "
                f"Klik ▶ Preview untuk mulai")
        else:
            self._cam_combo.addItem("Tidak ada kamera ditemukan")
            self._status.showMessage(
                "Tidak ada kamera — sambungkan kamera lalu tekan 🔄")
        self._cam_combo.blockSignals(False)

    # ── Camera control ────────────────────────────────────────────────────────

    def _selected_camera(self) -> Optional[Tuple[int, str, int]]:
        idx = self._cam_combo.currentIndex()
        if 0 <= idx < len(self._cameras):
            return self._cameras[idx]
        return None

    def _start_preview(self):
        cam = self._selected_camera()
        if cam is None:
            QMessageBox.warning(self, "Kamera",
                                "Pilih kamera terlebih dahulu.")
            return

        self._stop_camera(silent=True)
        self._detecting = False

        cam_idx, cam_lbl, backend = cam
        self._cam_thread = CameraThread(cam_idx, backend)
        self._cam_thread.sig_frame.connect(self._on_frame)
        self._cam_thread.sig_detect.connect(self._on_detect)
        self._cam_thread.sig_fps.connect(self._on_fps)
        self._cam_thread.sig_error.connect(self._on_cam_error)
        self._cam_thread.set_mode(CameraThread.MODE_PREVIEW)
        self._cam_thread.start()

        self._btn_preview.setEnabled(False)
        self._btn_detect.setEnabled(True)
        self._btn_stop.setEnabled(True)
        self._btn_snap.setEnabled(True)

        self._status.showMessage(f"Preview aktif: {cam_lbl}")

    def _toggle_detect(self):
        if self._cam_thread is None:
            return
        self._detecting = not self._detecting
        if self._detecting:
            _TRACKER.reset()
            _COUNT_KALMAN.reset()
            self._cam_thread.set_mode(CameraThread.MODE_DETECT)
            self._btn_detect.setText("⏸  Pause")
            self._btn_detect.setObjectName("btnWarn")
            self._btn_detect.setStyle(self._btn_detect.style())
            # Aktifkan tombol capture saat deteksi berjalan
            self._btn_capture.setEnabled(True)
            self._status.showMessage(
                "Deteksi aktif — Banana Vision v7 berjalan…")
        else:
            self._cam_thread.set_mode(CameraThread.MODE_PREVIEW)
            self._btn_detect.setText("🔍  Deteksi")
            self._btn_detect.setObjectName("btnSecondary")
            self._btn_detect.setStyle(self._btn_detect.style())
            self._btn_capture.setEnabled(False)
            self._status.showMessage("Preview — deteksi dijeda")

    def _stop_camera(self, silent: bool = False):
        if self._cam_thread is not None:
            self._cam_thread.stop()
            self._cam_thread = None
        self._detecting = False
        self._video.clear()

        self._btn_preview.setEnabled(True)
        self._btn_detect.setEnabled(False)
        self._btn_detect.setText("🔍  Deteksi")
        self._btn_detect.setObjectName("btnSecondary")
        self._btn_stop.setEnabled(False)
        self._btn_snap.setEnabled(False)
        self._btn_capture.setEnabled(False)
        self._fps_lbl.setText("FPS: —")

        if not silent:
            self._status.showMessage("Kamera dihentikan")

    def _do_snapshot(self):
        if self._cam_thread is not None:
            self._cam_thread.set_mode(CameraThread.MODE_SNAPSHOT)
            self._status.showMessage(
                "Snapshot — memproses deteksi sekali…")

    # ── Signal handlers ───────────────────────────────────────────────────────

    def _on_frame(self, frame: np.ndarray):
        self._last_frame = frame
        self._video.update_frame(frame)

    def _on_detect(self, annotated: np.ndarray, results: Dict):
        self._last_frame   = annotated
        self._last_results = results
        self._last_small   = results.get("_small")
        self._last_dets_s  = [
            (t[0], t[1], t[2], t[2])
            for t in results.get("_tips_small", [])
        ]

        # v7: Debug mask overlay (lightweight — hanya blend saat toggle ON)
        display_frame = annotated
        if _DEBUG_MASK_ENABLED:
            bmask = results.get("_banana_mask")
            if bmask is not None:
                try:
                    mask_full = cv2.resize(
                        bmask,
                        (annotated.shape[1], annotated.shape[0]),
                        interpolation=cv2.INTER_NEAREST)
                    overlay = annotated.copy()
                    overlay[mask_full > 0] = (
                        overlay[mask_full > 0] * 0.5 +
                        np.array([0, 180, 0], dtype=np.uint8) * 0.5
                    ).astype(np.uint8)
                    display_frame = overlay
                except Exception:
                    pass

        self._video.update_frame(display_frame)

        # Update stat cards
        self._c_total.set_value(results.get("total", 0))
        self._c_mentah.set_value(results.get("Mentah", 0))
        self._c_matang.set_value(results.get("Matang", 0))
        self._c_over.set_value(results.get("Terlalu Matang", 0))

        ripe = results.get("ripeness_global", "—")
        conf = results.get("conf_global", 0)
        raw  = results.get("total_raw", 0)
        stbl = results.get("total", 0)

        self._hog_lbl.setText(
            f"Kematangan: {ripe}  ({int(conf)}%)  |  "
            f"Raw: {raw} → Kalman: {stbl}  |  "
            f"v7 CC-ROI"
        )

    def _on_fps(self, fps: float):
        self._fps = fps
        self._fps_lbl.setText(f"FPS: {fps:.1f}")

    def _on_cam_error(self, msg: str):
        QMessageBox.critical(self, "Error Kamera", msg)
        self._stop_camera(silent=True)

    # ── DATA CAPTURE handlers ─────────────────────────────────────────────────

    def _do_capture(self):
        """
        Simpan 1 baris data dari hasil deteksi terakhir ke DataCapture.
        Dipanggil saat user klik tombol 'Capture Data'.
        """
        if not self._last_results:
            self._status.showMessage(
                "⚠️  Tidak ada hasil deteksi — jalankan deteksi dulu")
            return

        # Simpan record
        record = _DATA_CAPTURE.capture(self._last_results)
        n      = _DATA_CAPTURE.count

        # Update UI
        self._update_capture_ui()

        # Tampilkan info capture terakhir
        self._last_cap_lbl.setText(
            f"✅ #{record['No']}  {record['Timestamp']}\n"
            f"   {record['Jumlah_Buah']} buah · {record['Kematangan']} "
            f"({record['Confidence_%']}%)"
        )

        self._status.showMessage(
            f"✅ Data #{record['No']} tersimpan — "
            f"Total: {n} capture"
        )

    def _update_capture_ui(self):
        """Perbarui label info dan status tombol capture/export."""
        n = _DATA_CAPTURE.count
        if n == 0:
            self._cap_info_lbl.setText("Belum ada data capture")
            self._btn_view_data.setEnabled(False)
            self._btn_clear_data.setEnabled(False)
            self._btn_export.setEnabled(False)
        else:
            self._cap_info_lbl.setText(
                f"📦  {n} data tersimpan")
            self._btn_view_data.setEnabled(True)
            self._btn_clear_data.setEnabled(True)
            self._btn_export.setEnabled(True)

    def _show_data_table(self):
        """Tampilkan dialog tabel data capture."""
        records = _DATA_CAPTURE.get_records()
        if not records:
            QMessageBox.information(
                self, "Data Capture",
                "Belum ada data capture.\n"
                "Jalankan deteksi lalu klik 'Capture Data'.")
            return
        dlg = CaptureTableDialog(records, parent=self)
        dlg.exec()

    def _clear_data(self):
        """Hapus semua data capture setelah konfirmasi."""
        n = _DATA_CAPTURE.count
        if n == 0:
            return
        reply = QMessageBox.question(
            self,
            "Hapus Data",
            f"Hapus semua {n} data capture?\nTindakan ini tidak dapat dibatalkan.",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if reply == QMessageBox.Yes:
            _DATA_CAPTURE.clear()
            self._last_cap_lbl.setText("")
            self._update_capture_ui()
            self._status.showMessage("🗑  Semua data capture dihapus")

    def _export_excel(self):
        """
        Buka dialog simpan file lalu export data ke Excel.
        Nama file default: BananaVision_YYYYMMDD_HHMMSS.xlsx
        """
        if _DATA_CAPTURE.count == 0:
            QMessageBox.information(
                self, "Export Excel",
                "Belum ada data untuk di-export.\n"
                "Lakukan beberapa capture terlebih dahulu.")
            return

        if not _OPENPYXL:
            QMessageBox.critical(
                self, "Export Excel",
                "Library openpyxl tidak terinstall.\n\n"
                "Jalankan perintah berikut di terminal:\n"
                "    pip install openpyxl\n\n"
                "Lalu restart program.")
            return

        # Nama file default dengan timestamp
        default_name = (
            f"BananaVision_"
            f"{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
        )

        filepath, _ = QFileDialog.getSaveFileName(
            self,
            "Export Data ke Excel",
            str(Path.home() / default_name),
            "Excel Files (*.xlsx);;All Files (*)",
        )

        if not filepath:
            return  # user cancel

        # Pastikan ekstensi .xlsx
        if not filepath.lower().endswith(".xlsx"):
            filepath += ".xlsx"

        self._status.showMessage("⏳ Mengexport data ke Excel…")
        QApplication.processEvents()

        ok, msg = _DATA_CAPTURE.export_excel(filepath)

        if ok:
            self._status.showMessage(
                f"✅ Export berhasil: {Path(filepath).name}")
            QMessageBox.information(
                self, "Export Berhasil", msg)
        else:
            self._status.showMessage("❌ Export gagal")
            QMessageBox.critical(
                self, "Export Gagal", msg)

    # ── Tip params reset ──────────────────────────────────────────────────────

    def _reset_tip_params(self):
        tip_defaults = {
            k: _P_DEFAULT[k]
            for k in _P_DEFAULT
            if k.startswith("tip_")
        }
        setp(tip_defaults)
        for key, sr in self._sl.items():
            if key in tip_defaults:
                sr.set_value(tip_defaults[key])
        _TIP_DETECTOR.refresh_params()
        save_tuning_config()
        self._status.showMessage(
            "🔄 Parameter Dark Tip direset ke default")

    def _reset_all_params(self):
        """Reset semua parameter ke default (HSV, Tip, dll)."""
        reply = QMessageBox.question(
            self,
            "Reset Semua Parameter",
            "Reset SEMUA parameter tuning ke default?\n"
            "Ini akan menghapus config file yang tersimpan.",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if reply == QMessageBox.No:
            return
        
        # Reset ke default
        setp(dict(_P_DEFAULT))
        
        # Update semua slider
        for key, sr in self._sl.items():
            if key in _P_DEFAULT:
                sr.set_value(_P_DEFAULT[key])
        
        # Refresh detector
        _TIP_DETECTOR.refresh_params()
        
        # Hapus config file dan save default config
        if CONFIG_FILE.exists():
            try:
                CONFIG_FILE.unlink()
            except Exception as e:
                logger.error(f"Failed to delete config file: {e}")
        
        save_tuning_config()
        self._status.showMessage(
            "⚠️ SEMUA parameter direset ke default")

    # ── v7: Config management handlers ─────────────────────────────────────────

    def _save_config_manual(self):
        """Simpan config tuning ke file JSON pilihan user."""
        default_name = f"banana_tuning_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        filepath, _ = QFileDialog.getSaveFileName(
            self, "Simpan Config Tuning",
            str(Path.home() / default_name),
            "JSON Files (*.json);;All Files (*)")
        if not filepath:
            return
        if not filepath.lower().endswith(".json"):
            filepath += ".json"
        ok, msg = save_tuning_config_to(filepath)
        if ok:
            self._config_name = Path(filepath).stem
            self._cfg_name_lbl.setText(f"📄 Config: {self._config_name}")
            self._status.showMessage(f"✅ Config tersimpan: {Path(filepath).name}")
            QMessageBox.information(self, "Config Tersimpan", msg)
        else:
            QMessageBox.critical(self, "Gagal Simpan", msg)

    def _load_config_manual(self):
        """Muat config tuning dari file JSON pilihan user."""
        filepath, _ = QFileDialog.getOpenFileName(
            self, "Muat Config Tuning",
            str(Path.home()),
            "JSON Files (*.json);;All Files (*)")
        if not filepath:
            return
        ok, msg, loaded = load_tuning_config_from(filepath)
        if ok:
            # Update semua slider sesuai config yang dimuat
            for key, sr in self._sl.items():
                if key in loaded:
                    sr.set_value(loaded[key])
            _TIP_DETECTOR.refresh_params()
            self._config_name = Path(filepath).stem
            self._cfg_name_lbl.setText(f"📄 Config: {self._config_name}")
            self._status.showMessage(f"✅ {msg}")
            QMessageBox.information(self, "Config Dimuat", msg)
        else:
            QMessageBox.critical(self, "Gagal Memuat", msg)

    def _toggle_autosave(self, state):
        """Toggle auto-save config saat slider berubah."""
        global _AUTO_SAVE_ENABLED
        _AUTO_SAVE_ENABLED = (state == Qt.Checked)
        status = "ON" if _AUTO_SAVE_ENABLED else "OFF"
        self._status.showMessage(f"Auto-save config: {status}")

    def _toggle_debug_mask(self, state):
        """Toggle debug mask overlay."""
        global _DEBUG_MASK_ENABLED
        _DEBUG_MASK_ENABLED = (state == Qt.Checked)
        status = "ON" if _DEBUG_MASK_ENABLED else "OFF"
        self._status.showMessage(f"Debug mask overlay: {status}")

    # ── Preset ────────────────────────────────────────────────────────────────

    def _apply_preset(self, name: str):
        preset = HSV_PRESETS.get(name)
        if preset is None:
            return
        setp(preset)
        for key, sr in self._sl.items():
            if key in preset:
                sr.set_value(preset[key])
        _TIP_DETECTOR.refresh_params()
        save_tuning_config()
        self._cfg_name_lbl.setText(f"📄 Config: {name}")
        self._status.showMessage(f"Preset diterapkan: {name}")

    # ── Close event ───────────────────────────────────────────────────────────

    def closeEvent(self, event):
        # v7: SELALU auto-save config sebelum tutup (safety net)
        # Ini melindungi jika user lupa manual save
        save_tuning_config()

        # Jika ada data yang belum di-export, tanya user
        if _DATA_CAPTURE.count > 0:
            reply = QMessageBox.question(
                self,
                "Data Belum Di-export",
                f"Ada {_DATA_CAPTURE.count} data capture yang belum di-export.\n"
                "Keluar tanpa export?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if reply == QMessageBox.No:
                event.ignore()
                return

        self._stop_camera(silent=True)
        event.accept()


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 12 — ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

def main():
    app = QApplication(sys.argv)
    app.setStyleSheet(QSS)

    try:
        app.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    except Exception:
        pass

    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()