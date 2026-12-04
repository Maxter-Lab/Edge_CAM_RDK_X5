# EdgeCam RDK X5

Personal edge-AI project for real-time detection and recognition of Russian vehicle license plates on the D-Robotics RDK X5 platform.

The application combines a YOLO-style ONNX plate detector running through ONNX Runtime on the CPU with a PaddleOCR recognition model executed on the RDK X5 BPU through `hbm_runtime`. It provides a local live view and a separate dashboard for camera settings and recognition status.

> **Demo / Experimental:** this repository presents a demonstration version of the project. It is under active development and is not a production-ready deployment. Recognition accuracy and performance depend on the models, camera, lighting conditions, and device configuration.

> Application code only. Model weights are not included. Provide model files that you are authorized to use.
<img width="1018" height="996" alt="2custom" src="https://github.com/user-attachments/assets/735489a3-70af-4d3a-b75c-760a3c35a2f4" />
<img width="1046" height="990" alt="1custom" src="https://github.com/user-attachments/assets/5057dd07-4602-4d47-9fe0-a9da2ffda7fd" />

## Pipeline

1. Capture frames from a V4L2 camera using OpenCV.
2. Detect license-plate regions with the ONNX model (`edgecam_plate_detector.py`).
3. Run text recognition on the BPU using `hbm_runtime` and a compatible PaddleOCR recognition `.bin` model (`edgecam_ocr.py`).
4. Normalize OCR output, validate Russian plate syntax, and aggregate recognition across frames.
5. Display annotated video and status through the live-view and dashboard HTTP interfaces.

## Hardware and software

- D-Robotics RDK X5 (aarch64)
- Ubuntu image supported by the RDK X5 software stack
- Python 3
- OpenCV with V4L2 support
- NumPy
- ONNX Runtime compatible with the target environment
- D-Robotics `hbm_runtime` Python package and runtime libraries
- Compatible YOLO plate-detection ONNX model
- Compatible PaddleOCR recognition model compiled for the RDK X5 BPU (`.bin`)

`hbm_runtime` is supplied by the D-Robotics software environment and is not installed from PyPI by this project. Select an ONNX Runtime wheel/version compatible with the installed RDK X5 image and Python ABI.

## Repository layout

```text
.
├── edgecam_live_view.py
├── edgecam_dashboard.py
├── edgecam_plate_detector.py
├── edgecam_ocr.py
├── requirements.txt
└── models/
    └── license_plate/
        └── best.onnx   # provide locally; not tracked
```

## Model files

The live-view application defaults to:

- Detector: `models/license_plate/best.onnx`
- OCR: `~/rdk_model_zoo/samples/vision/PaddleOCR/model/en_PP-OCRv3_rec_48x320_rgb.bin`

The detector model is expected to expose output shape `(1, 5, 8400)` for a 640×640 input. The OCR model is expected to accept `(1, 3, 48, 320)` and return 40×97 CTC scores. These assumptions are enforced by the current code; other models may require adaptation.

Do not commit model weights until their provenance and redistribution terms have been checked.

## Installation

Create a virtual environment using the Python version supported by your RDK X5 image:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Install and configure the D-Robotics BPU runtime according to the official RDK X5 software documentation. Verify that `import hbm_runtime` works before starting the application.

## Run

Connect a V4L2 camera and verify its device index. Start the live view:

```bash
python edgecam_live_view.py --camera 0 --port 8088 --conf 0.10 --min-votes 2
```

In another terminal, start the dashboard:

```bash
python edgecam_dashboard.py --port 8091 --upstream-port 8088
```

Both services bind to `127.0.0.1` by default. Access them through an SSH tunnel rather than exposing the development interface directly to a network.

From a client computer:

```bash
ssh -L 19090:127.0.0.1:8088 -L 19091:127.0.0.1:8091 <user>@<rdk-host>
```

Open:

- Live view: http://127.0.0.1:19090
- Dashboard: http://127.0.0.1:19091

## Standalone tools

`edgecam_plate_detector.py` provides an ONNX-only detector test. `edgecam_ocr.py` provides a BPU OCR test for a cropped plate image. Run either with `--help` to inspect command-line arguments.

## Current limitations

- Experimental personal engineering project; performance depends on camera, model, image quality, and RDK X5 software versions.
- The current implementation is tuned for standard Russian vehicle registration plate patterns.
- The web interface is intended for local/trusted access and should not be exposed publicly without authentication, TLS, and additional hardening.
- Recognition output is not an authorization decision and must not be used as the sole basis for access control.

## Third-party components

This project integrates OpenCV, NumPy, ONNX Runtime, and the D-Robotics `hbm_runtime` environment. PaddleOCR model assets and RDK Model Zoo examples are external dependencies; review their respective licenses and terms before redistributing related assets.
