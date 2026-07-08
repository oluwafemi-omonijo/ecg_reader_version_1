# ECG Reading Agent

Digitizes a photographed/scanned ECG paper strip and computes:
- RR interval + heart rate
- QRS duration
- QT interval and QTc (Bazett + Fridericia formulas)
- Rule-based NORMAL / ABNORMAL flag against standard reference ranges

## Why this isn't "just ask an LLM to read the image"

A vision-language model looking at an ECG photo cannot reliably measure
millisecond-level intervals or millivolt amplitudes -- it has no notion of
the paper's calibration (mm/s, mm/mV) or pixel-precise waveform timing.
This tool instead does real signal digitization:

1. **Grid calibration** -- detects the pink grid's small-square spacing to
   convert pixels to seconds and millivolts (falls back to the standard
   25mm/s, 10mm/mV assumption if grid detection fails, with a warning).
2. **Trace extraction** -- isolates the dark ink trace from the grid/background
   using color-based masking.
3. **Digitization** -- converts the pixel trace into a real-valued
   time/voltage signal, one sample per column.
4. **R-peak detection** -- `scipy.signal.find_peaks` on the digitized signal.
5. **QRS boundary detection** -- expands outward from each R-peak across the
   contiguous high-slew-rate region (squared-derivative energy threshold).
6. **QT measurement** -- tangent method on the T-wave's steepest descending
   slope, per beat, then averaged.
7. **Classification** -- simple rule-based normal ranges:
   - HR 60-100 bpm normal
   - QRS ≤120 ms normal
   - QTc (Bazett) 350-460 ms normal

Every response includes a debug plot of the digitized signal with detected
R-peaks overlaid, so you can visually sanity-check the extraction, plus a
`warnings` list flagging anything the pipeline wasn't confident about.

## Validated against synthetic ground truth

Tested against a synthetically generated ECG strip (known RR=800ms/HR=75bpm)
including simulated photo conditions (1.5° skew, Gaussian noise, blur):
RR/HR recovered exactly; QRS and QTc estimates landed in plausible ranges.
Real photographed strips will be noisier -- accuracy depends heavily on
image quality, lighting, skew, and which lead is visible.

## Setup

### Backend
```bash
cd backend
pip install -r requirements.txt
python main.py
# or: uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```
Runs on `http://localhost:8000`. Check `http://localhost:8000/health`.

### Frontend
Just open `frontend/index.html` in a browser (no build step needed).
If your backend runs somewhere other than `localhost:8000`, update the
"Backend" URL field at the top of the page.

## Known limitations (be aware of these)

- **Single-lead assumption.** The current trace extractor assumes one
  waveform per image. A multi-lead 12-lead printout will need per-lead
  region cropping before running through this pipeline (I can add this
  next if you're working with 12-lead strips).
- **QT/QTc is the hardest measurement.** T-wave end detection is
  inherently ambiguous even for cardiologists on paper strips; treat the
  QTc output as a rough estimate, not a precise clinical value.
- **Grid detection can fail** on low-contrast photos, heavy compression,
  or unusual paper colors -- it falls back to a standard-calibration
  assumption and tells you so via `warnings`.
- **Not validated against real patient strips yet.** Test with a handful
  of your own real ECG photos and compare against manual caliper
  measurements before trusting it on anything that matters.

## Disclaimer

This is a research/educational prototype, not a certified diagnostic
device. It has not been clinically validated. Every output must be
reviewed against the original ECG by a qualified clinician before
informing any care decision.
