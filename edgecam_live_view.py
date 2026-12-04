#!/usr/bin/env python3
"""EdgeCam RDK X5 live ANPR service: V4L2 capture, ONNX detection and BPU OCR."""
import argparse
import json
import re
import subprocess
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import hbm_runtime
import numpy as np
import onnxruntime as ort

from edgecam_plate_detector import detect
from edgecam_ocr import LATIN_TO_CYR, PLATE_PATTERN, decode_ctc

MAIN_RE = re.compile(r'^[АВЕКМНОРСТУХ]\d{3}[АВЕКМНОРСТУХ]{2}')
REGION_BOXES = [(0.72, 0.05, 0.96, 0.70), (0.70, 0.00, 0.98, 0.75), (0.69, 0.04, 0.97, 0.66)]
CAMERA_CONTROLS = {
    'brightness': (-64, 64), 'contrast': (0, 95), 'saturation': (0, 255),
    'hue': (-2000, 2000), 'gamma': (64, 300), 'gain': (1, 240),
    'sharpness': (0, 7), 'backlight_compensation': (16, 160),
    'exposure_time_absolute': (1, 10000), 'white_balance_temperature': (2800, 6500),
    'auto_exposure': (1, 3), 'white_balance_automatic': (0, 1),
    'focus_automatic_continuous': (0, 1), 'focus_absolute': (0, 1023),
    'power_line_frequency': (0, 2),
}


def normalize(text):
    return re.sub(r'[^A-Z0-9]', '', text.upper()).translate(LATIN_TO_CYR)


class OCR:
    def __init__(self, model_path):
        self.model = hbm_runtime.HB_HBMRuntime(str(model_path))
        self.name = self.model.model_names[0]
        self.input_name = self.model.input_names[self.name][0]
        self.output_name = self.model.output_names[self.name][0]

    def read(self, image):
        if image is None or image.size == 0:
            return ''
        resized = cv2.resize(image, (320, 48))
        rgb = resized[:, :, [2, 1, 0]].astype(np.float32) / 255.0
        tensor = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None])
        output = self.model.run({self.name: {self.input_name: tensor}})
        raw, _ = decode_ctc(np.asarray(output[self.name][self.output_name]))
        return raw


def recognize(ocr, crop):
    raw = ocr.read(crop)
    full = normalize(raw)
    if PLATE_PATTERN.fullmatch(full):
        return full
    h, w = crop.shape[:2]
    main = MAIN_RE.match(normalize(ocr.read(crop[int(h * .15):int(h * .85), :int(w * .73)])))
    if not main:
        return ''
    regions = []
    for x1, y1, x2, y2 in REGION_BOXES:
        region = crop[int(h*y1):int(h*y2), int(w*x1):int(w*x2)]
        regions.append(normalize(ocr.read(region)))
    valid = [value for value in regions if re.fullmatch(r'\d{2,3}', value)]
    if not valid or len(set(valid)) != 1:
        return ''
    candidate = main.group(0) + valid[0]
    return candidate if PLATE_PATTERN.fullmatch(candidate) else ''


class State:
    def __init__(self):
        self.lock = threading.Lock()
        self.frame = None
        self.jpeg = None
        self.result = {'status': 'starting', 'plate': '', 'votes': {}, 'barrier_authorized': False}
        self.settings = {'jpeg_quality': 75, 'preview_width': 960, 'preview_fps': 15}
        self.running = True

    def publish(self, frame, result):
        with self.lock:
            self.result = result
            width = min(frame.shape[1], self.settings['preview_width'])
            scale = width / frame.shape[1]
            preview = cv2.resize(frame, (width, max(1, round(frame.shape[0] * scale))))
            ok, encoded = cv2.imencode('.jpg', preview, [cv2.IMWRITE_JPEG_QUALITY, self.settings['jpeg_quality']])
            if ok:
                self.jpeg = encoded.tobytes()

    def snapshot(self):
        with self.lock:
            return self.jpeg, dict(self.result)


def camera_controls(device):
    run = subprocess.run(['v4l2-ctl', '-d', f'/dev/video{device}', '--list-ctrls'],
                         capture_output=True, text=True, timeout=5)
    if run.returncode:
        raise RuntimeError(run.stderr.strip() or 'v4l2-ctl failed')
    values = {}
    for line in run.stdout.splitlines():
        match = re.match(r'\s*([a-z_]+)\s+0x[0-9a-f]+.*?value=(-?\d+)', line)
        if match and match.group(1) in CAMERA_CONTROLS:
            values[match.group(1)] = int(match.group(2))
    return values


def set_camera_control(device, key, value):
    if key not in CAMERA_CONTROLS:
        raise ValueError('Unsupported camera control')
    low, high = CAMERA_CONTROLS[key]
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f'Allowed range: {low}..{high}')
    if key == 'auto_exposure' and value not in (1, 3):
        raise ValueError('Exposure mode must be 1 (manual) or 3 (automatic)')
    run = subprocess.run(['v4l2-ctl', '-d', f'/dev/video{device}', f'--set-ctrl={key}={value}'],
                         capture_output=True, text=True, timeout=5)
    if run.returncode:
        raise RuntimeError(run.stderr.strip() or 'Camera rejected control')


def inference_worker(camera, state, session, ocr, args):
    votes = deque(maxlen=args.window)
    last_frame = None
    while state.running:
        ok, frame = camera.read()
        if not ok:
            time.sleep(.05)
            continue
        if last_frame is frame:
            continue
        last_frame = frame
        height, width = frame.shape[:2]
        x1, y1, x2, y2 = args.roi
        left, top, right, bottom = int(width*x1), int(height*y1), int(width*x2), int(height*y2)
        started = time.perf_counter()
        detections, yolo_ms = detect(frame[top:bottom, left:right], session, args.conf, .45)
        annotated = frame.copy()
        plate_candidates = []
        for det in detections[:args.max_plates]:
            a, b, c, d = det['box']
            box = (left+a, top+b, left+c, top+d)
            px1, py1, px2, py2 = box
            dx, dy = max(3, int((px2-px1)*.04)), max(3, int((py2-py1)*.08))
            crop = frame[max(0,py1-dy):min(height,py2+dy), max(0,px1-dx):min(width,px2+dx)]
            plate = recognize(ocr, crop)
            plate_candidates.append({'plate': plate, 'score': round(det['score'], 3), 'box': list(box)})
            cv2.rectangle(annotated, (px1, py1), (px2, py2), (0, 220, 0) if plate else (0, 160, 255), 3)
        current = next((item['plate'] for item in plate_candidates if item['plate']), '')
        votes.append(current)
        counts = {plate: sum(value == plate for value in votes) for plate in set(votes) if plate}
        winner = max(counts, key=counts.get) if counts else ''
        confirmed = bool(winner and counts[winner] >= args.min_votes and len(counts) == 1)
        status = 'candidate_consistent' if confirmed else ('conflict' if len(counts) > 1 else 'pending')
        frame_ms = (time.perf_counter() - started) * 1000
        cv2.putText(annotated, f'ANPR: {current or "---"} | {status}', (14, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, .8, (255, 255, 255), 2)
        result = {'status': status, 'plate': current, 'candidate': winner if confirmed else '',
                  'votes': counts, 'detections': plate_candidates, 'yolo_ms': round(yolo_ms, 1),
                  'frame_ms': round(frame_ms, 1), 'barrier_authorized': False}
        state.publish(annotated, result)
        print(f'plate={current or "-"} status={status} yolo={yolo_ms:.1f}ms total={frame_ms:.1f}ms', flush=True)


class Handler(BaseHTTPRequestHandler):
    state = None
    camera_device = 0

    def do_GET(self):
        route = self.path.split('?', 1)[0]
        if route == '/':
            body = b'<!doctype html><meta charset="utf-8"><title>EdgeCam RDK X5</title><h2>EdgeCam RDK X5</h2><img src="/stream.mjpg" style="max-width:100%"><pre id="r"></pre><script>setInterval(async()=>r.textContent=JSON.stringify(await(await fetch("/result.json")).json(),null,2),1000)</script>'
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif route == '/result.json':
            _, result = self.state.snapshot()
            body = json.dumps(result, ensure_ascii=False).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif route == '/camera/settings.json':
            try:
                body = json.dumps({'camera': camera_controls(self.camera_device),
                                   'preview': dict(self.state.settings)}, ensure_ascii=False).encode()
                self.send_response(200)
            except Exception as exc:
                body = json.dumps({'error': str(exc)}).encode()
                self.send_response(500)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif route == '/stream.mjpg':
            self.send_response(200)
            self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
            self.send_header('Cache-Control', 'no-cache')
            self.end_headers()
            previous = None
            try:
                while True:
                    jpeg, _ = self.state.snapshot()
                    if jpeg is None or jpeg is previous:
                        time.sleep(.05)
                        continue
                    previous = jpeg
                    self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: ' +
                                     str(len(jpeg)).encode() + b'\r\n\r\n' + jpeg + b'\r\n')
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != '/camera/settings.json' or self.client_address[0] != '127.0.0.1':
            self.send_error(403)
            return
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if not 0 < length <= 4096:
                raise ValueError('Invalid request length')
            values = json.loads(self.rfile.read(length))
            if not isinstance(values, dict) or len(values) != 1:
                raise ValueError('Expected one setting')
            key, value = next(iter(values.items()))
            if key in self.state.settings:
                ranges = {'jpeg_quality': (35, 95), 'preview_width': (320, 1920), 'preview_fps': (1, 30)}
                low, high = ranges[key]
                if type(value) is not int or not low <= value <= high:
                    raise ValueError(f'Allowed range: {low}..{high}')
                self.state.settings[key] = value
            else:
                set_camera_control(self.camera_device, key, value)
            body = json.dumps({'ok': True}, ensure_ascii=False).encode()
            self.send_response(200)
        except Exception as exc:
            body = json.dumps({'ok': False, 'error': str(exc)}, ensure_ascii=False).encode()
            self.send_response(400)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        if self.path.split('?', 1)[0] not in ('/result.json',):
            super().log_message(fmt, *args)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--camera', type=int, default=0)
    parser.add_argument('--port', type=int, default=8088)
    parser.add_argument('--conf', type=float, default=.10)
    parser.add_argument('--roi', type=float, nargs=4, default=[.20, .20, .75, .75])
    parser.add_argument('--width', type=int, default=1920)
    parser.add_argument('--height', type=int, default=1080)
    parser.add_argument('--fps', type=int, default=30)
    parser.add_argument('--window', type=int, default=5)
    parser.add_argument('--min-votes', type=int, default=2)
    parser.add_argument('--max-plates', type=int, default=1)
    parser.add_argument('--yolo', default='models/license_plate/best.onnx')
    parser.add_argument('--ocr', default=str(Path.home() / 'rdk_model_zoo/samples/vision/PaddleOCR/model/en_PP-OCRv3_rec_48x320_rgb.bin'))
    args = parser.parse_args()
    if not (0 <= args.roi[0] < args.roi[2] <= 1 and 0 <= args.roi[1] < args.roi[3] <= 1):
        parser.error('ROI must be fractional X1 Y1 X2 Y2 within [0,1]')
    if args.min_votes > args.window:
        parser.error('--min-votes cannot exceed --window')
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    session = ort.InferenceSession(args.yolo, sess_options=options, providers=['CPUExecutionProvider'])
    ocr = OCR(args.ocr)
    camera = cv2.VideoCapture(args.camera, cv2.CAP_V4L2)
    if not camera.isOpened():
        parser.error(f'Cannot open /dev/video{args.camera}')
    camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    camera.set(cv2.CAP_PROP_FPS, args.fps)
    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    state = State()
    Handler.state = state
    Handler.camera_device = args.camera
    threading.Thread(target=inference_worker, args=(camera, state, session, ocr, args), daemon=True).start()
    server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    print(f'LIVE READY: http://127.0.0.1:{args.port}/ (use SSH tunnel)', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        state.running = False
        server.server_close()
        camera.release()


if __name__ == '__main__':
    main()
