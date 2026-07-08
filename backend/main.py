import io
import base64
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles

from ecg_processor import ECGProcessor, ECGProcessingError

app = FastAPI(title="ECG Reading Agent")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==========================================================
# FRONTEND CONFIGURATION
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"

# Serve frontend assets
app.mount("/frontend", StaticFiles(directory=FRONTEND_DIR), name="frontend")


# Serve index.html at the root URL
@app.get("/")
def home():
    return FileResponse(FRONTEND_DIR / "index.html")


# ==========================================================
# API ENDPOINTS
# ==========================================================

@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/analyze")
async def analyze_ecg(file: UploadFile = File(...)):
    contents = await file.read()

    npimg = np.frombuffer(contents, np.uint8)
    image_bgr = cv2.imdecode(npimg, cv2.IMREAD_COLOR)

    if image_bgr is None:
        raise HTTPException(
            status_code=400,
            detail="Could not decode image."
        )

    try:
        processor = ECGProcessor(image_bgr)
        result, _ = processor.run()

    except ECGProcessingError as e:
        raise HTTPException(status_code=422, detail=str(e))

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )

    plot_b64 = _render_debug_plot(processor)

    return JSONResponse(
        {
            "result": result,
            "debug_plot_png_base64": plot_b64,
        }
    )


def _render_debug_plot(processor):
    import matplotlib
    matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 3))

    ax.plot(
        processor.signal_time,
        processor.signal_mv,
        color="black",
        linewidth=1,
    )

    if processor.r_peaks is not None:
        ax.plot(
            processor.signal_time[processor.r_peaks],
            processor.signal_mv[processor.r_peaks],
            "ro",
            markersize=4,
            label="Detected R Peaks",
        )

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude (mV)")
    ax.set_title("Digitized ECG")
    ax.legend()

    fig.tight_layout()

    buf = io.BytesIO()

    fig.savefig(buf, format="png", dpi=120)

    plt.close(fig)

    buf.seek(0)

    return base64.b64encode(buf.read()).decode()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host="127.0.0.1",
        port=9000,
    )
