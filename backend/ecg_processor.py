"""
ECG Paper-Strip Processor
--------------------------
Digitizes a photographed/scanned ECG paper strip and computes:
  - RR interval / heart rate
  - QRS duration
  - QT interval and QTc (Bazett + Fridericia)
  - Rule-based normal/abnormal flags

IMPORTANT: This is a research/educational prototype. Measurements from a
photographed paper trace are inherently less reliable than measurements from
raw digital signal. All outputs are estimates and must be reviewed by a
qualified clinician before any clinical use. This tool does not diagnose.
"""

import cv2
import numpy as np
from scipy.signal import find_peaks, savgol_filter

STANDARD_MM_PER_SEC = 25.0   # standard ECG paper speed
STANDARD_MM_PER_MV = 10.0    # standard ECG gain


class ECGProcessingError(Exception):
    pass


class ECGProcessor:
    def __init__(self, image_bgr: np.ndarray):
        if image_bgr is None or image_bgr.size == 0:
            raise ECGProcessingError("Empty or unreadable image.")
        self.image = image_bgr
        self.gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        self.height, self.width = self.gray.shape
        self.warnings = []
        self.calibration = {}
        self.signal_time = None      # seconds, per sample
        self.signal_mv = None        # millivolts, per sample
        self.r_peaks = None          # sample indices
        self.debug = {}

    # ------------------------------------------------------------------
    # STEP 1: Grid calibration (pixels -> mm -> seconds / mV)
    # ------------------------------------------------------------------
    def detect_grid_calibration(self):
        hsv = cv2.cvtColor(self.image, cv2.COLOR_BGR2HSV)
        # ECG grid is typically pink/red. Cover both ends of the hue wheel.
        mask1 = cv2.inRange(hsv, np.array([140, 15, 140]), np.array([179, 130, 255]))
        mask2 = cv2.inRange(hsv, np.array([0, 15, 140]), np.array([12, 130, 255]))
        grid_mask = cv2.bitwise_or(mask1, mask2)

        col_sum = grid_mask.sum(axis=0).astype(float)
        px_per_small_square = None

        if col_sum.max() > 0:
            peaks, _ = find_peaks(col_sum, distance=3, prominence=col_sum.max() * 0.12)
            if len(peaks) > 5:
                spacings = np.diff(peaks)
                spacings = spacings[spacings > 2]
                if len(spacings) > 0:
                    px_per_small_square = float(np.median(spacings))

        if not px_per_small_square or px_per_small_square < 2:
            self.warnings.append(
                "Grid spacing could not be reliably auto-detected from this image. "
                "Falling back to a heuristic calibration assuming standard 25 mm/s, "
                "10 mm/mV settings. Timing/amplitude accuracy may be reduced -- "
                "verify against the calibration pulse or printed settings on the strip "
                "if precision matters."
            )
            px_per_small_square = self.width / 250.0  # rough heuristic fallback

        self.calibration = {
            "px_per_small_square_mm": px_per_small_square,
            "sec_per_px": 0.04 / px_per_small_square,   # 1 small sq = 0.04s @ 25mm/s
            "mv_per_px": 0.1 / px_per_small_square,     # 1 small sq = 0.1mV @ 10mm/mV
        }
        return self.calibration

    # ------------------------------------------------------------------
    # STEP 2: Trace extraction (isolate ink trace from grid/background)
    # ------------------------------------------------------------------
    def extract_trace(self):
        hsv = cv2.cvtColor(self.image, cv2.COLOR_BGR2HSV)
        # Trace ink is usually black/dark blue -- low value, low-to-mid saturation,
        # OR strongly desaturated compared to the pink grid.
        b, g, r = cv2.split(self.image.astype(np.int16))
        # Grid pixels tend to be reddish (r notably > g,b). Ink tends to be dark/neutral.
        redness = r - ((g + b) / 2.0)
        darkness = 255 - self.gray.astype(np.int16)

        ink_score = darkness.astype(np.float32) - np.clip(redness, 0, None).astype(np.float32) * 0.8
        ink_mask = (ink_score > 60).astype(np.uint8) * 255

        # Clean small noise
        kernel = np.ones((2, 2), np.uint8)
        ink_mask = cv2.morphologyEx(ink_mask, cv2.MORPH_OPEN, kernel)

        if ink_mask.sum() == 0:
            raise ECGProcessingError(
                "Could not detect an ECG trace in this image. Please supply a "
                "clearer, well-lit, non-glare photo/scan of the strip."
            )

        self.debug["ink_mask"] = ink_mask
        return ink_mask

    def digitize_signal(self, ink_mask):
        """
        For each pixel column, take the centroid (or topmost cluster) of ink
        pixels as the trace y-position. Produces a 1D pixel-space signal.
        """
        col_positions = np.full(self.width, np.nan)
        for x in range(self.width):
            ys = np.nonzero(ink_mask[:, x])[0]
            if len(ys) > 0:
                col_positions[x] = np.mean(ys)

        valid = ~np.isnan(col_positions)
        if valid.sum() < self.width * 0.5:
            self.warnings.append(
                "Trace has significant gaps in some columns; those regions were "
                "interpolated. Check the source image for missing/faded ink."
            )
        # Interpolate small gaps
        idx = np.arange(self.width)
        col_positions_interp = np.interp(idx, idx[valid], col_positions[valid])

        # Invert (image y grows downward -> voltage should grow upward)
        y_inverted = -col_positions_interp

        # Smooth lightly to reduce pixelation noise, preserving QRS sharpness
        window = max(5, (self.width // 250) | 1)  # odd window
        try:
            y_smooth = savgol_filter(y_inverted, window_length=window, polyorder=2)
        except Exception:
            y_smooth = y_inverted

        # Convert to real units
        sec_per_px = self.calibration["sec_per_px"]
        mv_per_px = self.calibration["mv_per_px"]

        time_s = idx * sec_per_px
        # Baseline-correct using a rolling median as isoelectric reference
        baseline = np.median(y_smooth)
        mv = (y_smooth - baseline) * mv_per_px

        self.signal_time = time_s
        self.signal_mv = mv
        return time_s, mv

    # ------------------------------------------------------------------
    # STEP 3: R-peak detection -> RR interval / heart rate
    # ------------------------------------------------------------------
    def detect_r_peaks(self):
        mv = self.signal_mv
        sec_per_px = self.calibration["sec_per_px"]
        # Minimum physiological RR ~ 300ms (200bpm) -> min distance in samples
        min_distance_samples = max(1, int(0.3 / sec_per_px))

        prominence = (mv.max() - np.median(mv)) * 0.4
        peaks, props = find_peaks(mv, distance=min_distance_samples,
                                   prominence=max(prominence, 1e-6))

        if len(peaks) < 2:
            raise ECGProcessingError(
                "Fewer than 2 R-peaks detected -- cannot compute RR interval. "
                "The strip may be too short, too noisy, or a lead with low R-wave "
                "amplitude was captured. Try a longer strip or a limb/precordial "
                "lead with a clearer R wave."
            )

        self.r_peaks = peaks
        return peaks

    def compute_rr_and_hr(self):
        sec_per_px = self.calibration["sec_per_px"]
        rr_samples = np.diff(self.r_peaks)
        rr_seconds = rr_samples * sec_per_px
        rr_ms = rr_seconds * 1000.0
        hr_bpm = 60.0 / rr_seconds

        return {
            "rr_intervals_ms": [round(v, 1) for v in rr_ms.tolist()],
            "mean_rr_ms": round(float(np.mean(rr_ms)), 1),
            "heart_rate_bpm": round(float(np.mean(hr_bpm)), 1),
            "beats_detected": len(self.r_peaks),
        }

    # ------------------------------------------------------------------
    # STEP 4: QRS duration (onset/offset around each R peak via slope threshold)
    # ------------------------------------------------------------------
    def compute_qrs_duration(self):
        """
        QRS onset/offset via a local energy (squared-derivative) threshold.
        Note: the derivative crosses near zero *at* the R peak itself (the
        top of the spike), so we expand outward from the R peak across a
        contiguous "high slew rate" region rather than simply scanning for
        the first low-derivative sample -- that naive approach falsely
        stops immediately at the peak.
        """
        mv = self.signal_mv
        sec_per_px = self.calibration["sec_per_px"]
        deriv = np.gradient(mv, sec_per_px)

        durations_ms = []
        window_px = max(3, int(0.08 / sec_per_px))  # search +/-80ms around R peak

        for r in self.r_peaks:
            lo = max(0, r - window_px)
            hi = min(len(mv), r + window_px)

            energy = deriv[lo:hi] ** 2
            if energy.max() <= 0:
                continue
            local_thresh = energy.max() * 0.15
            above = energy > local_thresh

            r_local = r - lo
            left = r_local
            while left > 0 and (above[left - 1] or (left - 2 >= 0 and above[left - 2])):
                left -= 1
            right = r_local
            while right < len(above) - 1 and (above[right + 1] or (right + 2 < len(above) and above[right + 2])):
                right += 1

            onset, offset = lo + left, lo + right
            dur_ms = (offset - onset) * sec_per_px * 1000.0
            if 20 <= dur_ms <= 200:  # physiologically plausible QRS width
                durations_ms.append(dur_ms)

        if not durations_ms:
            self.warnings.append(
                "QRS onset/offset detection was unreliable for this trace; "
                "QRS duration estimate may be less accurate."
            )
            return None

        return round(float(np.mean(durations_ms)), 1)

    # ------------------------------------------------------------------
    # STEP 5: QT interval (QRS onset -> T-wave end, tangent method) & QTc
    # ------------------------------------------------------------------
    def compute_qt_and_qtc(self, qrs_duration_ms, mean_rr_ms):
        mv = self.signal_mv
        sec_per_px = self.calibration["sec_per_px"]

        if len(self.r_peaks) < 2 or qrs_duration_ms is None:
            return None

        qt_estimates_ms = []
        for i in range(len(self.r_peaks) - 1):
            r = self.r_peaks[i]
            next_r = self.r_peaks[i + 1]
            search_start = r + int(0.08 / sec_per_px)   # skip past QRS
            search_end = r + int(0.5 / sec_per_px)       # T wave typically within 500ms
            search_end = min(search_end, next_r - 1)
            if search_end <= search_start:
                continue

            segment = mv[search_start:search_end]
            if len(segment) < 5:
                continue

            # T-wave peak = max abs deviation in the search window
            t_peak_rel = int(np.argmax(np.abs(segment)))
            t_peak_idx = search_start + t_peak_rel

            # Tangent method: steepest slope on the descending limb after T peak
            seg2 = mv[t_peak_idx:search_end]
            if len(seg2) < 5:
                continue
            deriv2 = np.gradient(seg2, sec_per_px)
            steepest_rel = int(np.argmin(deriv2)) if mv[t_peak_idx] > 0 else int(np.argmax(deriv2))
            steepest_idx = t_peak_idx + steepest_rel

            slope = deriv2[steepest_rel]
            if slope == 0:
                continue
            v0 = mv[steepest_idx]
            t0 = steepest_idx * sec_per_px
            # Tangent line intercept with baseline (mv=0)
            t_end = t0 - (v0 / slope)
            qt_ms = (t_end - r * sec_per_px) * 1000.0

            if 200 <= qt_ms <= 600:  # plausible QT range
                qt_estimates_ms.append(qt_ms)

        if not qt_estimates_ms:
            self.warnings.append(
                "T-wave end could not be reliably identified -- QT/QTc not computed. "
                "This is common on single-lead strips with low T-wave amplitude."
            )
            return None

        qt_ms = float(np.mean(qt_estimates_ms))
        rr_s = mean_rr_ms / 1000.0
        qtc_bazett = qt_ms / (rr_s ** 0.5)
        qtc_fridericia = qt_ms / (rr_s ** (1 / 3))

        return {
            "qt_ms": round(qt_ms, 1),
            "qtc_bazett_ms": round(qtc_bazett, 1),
            "qtc_fridericia_ms": round(qtc_fridericia, 1),
        }

    # ------------------------------------------------------------------
    # STEP 6: Rule-based classification against standard reference ranges
    # ------------------------------------------------------------------
    @staticmethod
    def classify(hr_bpm, qrs_ms, qtc_bazett_ms):
        flags = []

        if hr_bpm is not None:
            if hr_bpm < 60:
                flags.append(f"Bradycardia (HR {hr_bpm:.0f} bpm < 60)")
            elif hr_bpm > 100:
                flags.append(f"Tachycardia (HR {hr_bpm:.0f} bpm > 100)")

        if qrs_ms is not None:
            if qrs_ms > 120:
                flags.append(f"Prolonged QRS ({qrs_ms:.0f} ms > 120 ms) -- possible bundle branch block")

        if qtc_bazett_ms is not None:
            if qtc_bazett_ms > 460:
                flags.append(f"Prolonged QTc ({qtc_bazett_ms:.0f} ms > 460 ms) -- long QT risk")
            elif qtc_bazett_ms < 350:
                flags.append(f"Short QTc ({qtc_bazett_ms:.0f} ms < 350 ms)")

        overall = "ABNORMAL" if flags else "NORMAL (within measured parameters)"
        return overall, flags

    # ------------------------------------------------------------------
    # Full pipeline
    # ------------------------------------------------------------------
    def run(self):
        self.detect_grid_calibration()
        ink_mask = self.extract_trace()
        self.digitize_signal(ink_mask)
        self.detect_r_peaks()

        rr_info = self.compute_rr_and_hr()
        qrs_ms = self.compute_qrs_duration()
        qt_info = self.compute_qt_and_qtc(qrs_ms, rr_info["mean_rr_ms"])

        qtc_bazett = qt_info["qtc_bazett_ms"] if qt_info else None
        overall, flags = self.classify(rr_info["heart_rate_bpm"], qrs_ms, qtc_bazett)

        result = {
            "calibration": self.calibration,
            "rr": rr_info,
            "qrs_duration_ms": qrs_ms,
            "qt": qt_info,
            "classification": {
                "overall": overall,
                "flags": flags,
            },
            "warnings": self.warnings,
            "disclaimer": (
                "This is an automated research/educational estimate derived from a "
                "photographed ECG strip, not a validated diagnostic device. Accuracy "
                "depends heavily on image quality, lead selected, and grid visibility. "
                "All results must be confirmed by a qualified clinician against the "
                "original ECG before any clinical decision is made."
            ),
        }
        return result, self.r_peaks.tolist()
