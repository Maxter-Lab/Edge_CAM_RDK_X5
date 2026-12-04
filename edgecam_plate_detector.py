#!/usr/bin/env python3
"""EdgeCam RDK X5: YOLOv8 single-class license-plate detection using ONNX Runtime CPU."""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


def letterbox(image, size=640):
    h, w = image.shape[:2]
    scale = min(size / w, size / h)
    nw, nh = round(w * scale), round(h * scale)
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
    left = (size - nw) // 2
    top = (size - nh) // 2
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[top:top + nh, left:left + nw] = resized
    return canvas, scale, left, top


def detect(image, session, confidence, iou):
    h, w = image.shape[:2]
    inp, scale, left, top = letterbox(image)
    rgb = cv2.cvtColor(inp, cv2.COLOR_BGR2RGB)
    tensor = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
    start = time.perf_counter()
    output = session.run(None, {session.get_inputs()[0].name: tensor})[0]
    elapsed = (time.perf_counter() - start) * 1000
    if output.shape != (1, 5, 8400):
        raise RuntimeError(f"Unexpected model output: {output.shape}; expected (1,5,8400)")
    pred = output[0].T
    pred = pred[pred[:, 4] >= confidence]
    boxes, scores = [], []
    for cx, cy, bw, bh, score in pred:
        x1 = int(np.clip((cx - bw / 2 - left) / scale, 0, w - 1))
        y1 = int(np.clip((cy - bh / 2 - top) / scale, 0, h - 1))
        x2 = int(np.clip((cx + bw / 2 - left) / scale, 0, w))
        y2 = int(np.clip((cy + bh / 2 - top) / scale, 0, h))
        if x2 <= x1 or y2 <= y1:
            continue
        boxes.append([x1, y1, x2 - x1, y2 - y1])
        scores.append(float(score))
    indices = cv2.dnn.NMSBoxes(boxes, scores, confidence, iou)
    results = []
    if len(indices):
        for idx in np.asarray(indices).reshape(-1):
            x, y, bw, bh = boxes[int(idx)]
            results.append({'box': [x, y, x + bw, y + bh], 'score': round(scores[int(idx)], 4)})
    results.sort(key=lambda r: r['score'], reverse=True)
    return results, elapsed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--image', default='images/camera/full_frame.jpg')
    ap.add_argument('--model', default='models/license_plate/best.onnx')
    ap.add_argument('--out', default='results/plate_detector')
    ap.add_argument('--conf', type=float, default=0.25)
    ap.add_argument('--iou', type=float, default=0.45)
    args = ap.parse_args()
    image = cv2.imread(args.image)
    if image is None:
        ap.error(f'Cannot read image: {args.image}')
    if not (0 < args.conf <= 1 and 0 < args.iou <= 1):
        ap.error('conf and iou must be in (0,1]')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    session = ort.InferenceSession(args.model, providers=['CPUExecutionProvider'])
    load_ms = (time.perf_counter() - start) * 1000
    detections, infer_ms = detect(image, session, args.conf, args.iou)
    marked = image.copy()
    for i, det in enumerate(detections):
        x1, y1, x2, y2 = det['box']
        dx = max(3, round((x2 - x1) * 0.04))
        dy = max(3, round((y2 - y1) * 0.08))
        crop = image[max(0, y1-dy):min(image.shape[0], y2+dy), max(0, x1-dx):min(image.shape[1], x2+dx)]
        filename = f'plate_{i:02d}.jpg'
        cv2.imwrite(str(out / filename), crop)
        det['crop'] = str(out / filename)
        cv2.rectangle(marked, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(marked, f'{i}: {det["score"]:.2f}', (x1, max(20, y1 - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.imwrite(str(out / 'marked.jpg'), marked)
    result = {'image': args.image, 'detections': detections, 'count': len(detections), 'model_load_ms': round(load_ms, 2), 'inference_ms': round(infer_ms, 2), 'marked': str(out / 'marked.jpg'), 'note': 'Detection only; OCR not yet executed.'}
    (out / 'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
