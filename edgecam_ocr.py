#!/usr/bin/env python3
"""EdgeCam RDK X5: isolated RDK X5 BPU OCR recognizer for cropped plate images."""
import argparse
import json
import re
import time
from pathlib import Path

import cv2
import hbm_runtime
import numpy as np

# Alphabet used by the RDK Model Zoo PaddleOCR Python example.
ALPHABET = r'''0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\]^_`abcdefghijklmnopqrstuvwxyz{|}~!"#$%&'()*+,-./  '''
LATIN_TO_CYR = str.maketrans({"A":"А","B":"В","E":"Е","K":"К","M":"М","H":"Н","O":"О","P":"Р","C":"С","T":"Т","Y":"У","X":"Х"})
PLATE_PATTERN = re.compile(r"^[АВЕКМНОРСТУХ]\d{3}[АВЕКМНОРСТУХ]{2}\d{2,3}$")


def decode_ctc(scores):
    scores = np.asarray(scores).reshape(-1, 97)
    if scores.shape[1] != len(ALPHABET) + 1:
        raise ValueError(f"Class count mismatch: output={scores.shape[1]}, alphabet={len(ALPHABET)}")
    ids = np.argmax(scores, axis=1)
    chars = []
    selected = []
    last = None
    for t, index in enumerate(ids):
        index = int(index)
        if index != 0 and index != last:
            chars.append(ALPHABET[index - 1])
            selected.append(float(scores[t, index]))
        last = index
    return ''.join(chars), selected


def main():
    parser = argparse.ArgumentParser(description='EdgeCam RDK X5 OCR on RDK X5 BPU')
    parser.add_argument('image', help='Cropped plate image JPG/PNG')
    parser.add_argument('--model', default=str(Path.home() / 'rdk_model_zoo/samples/vision/PaddleOCR/model/en_PP-OCRv3_rec_48x320_rgb.bin'))
    parser.add_argument('--runs', type=int, default=1)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error('--runs must be >= 1')
    image = cv2.imread(args.image)
    if image is None:
        parser.error(f'Cannot read image: {args.image}')
    start = time.perf_counter()
    model = hbm_runtime.HB_HBMRuntime(args.model)
    name = model.model_names[0]
    input_name = model.input_names[name][0]
    output_name = model.output_names[name][0]
    shape = tuple(model.input_shapes[name][input_name])
    if shape != (1, 3, 48, 320):
        raise ValueError(f'Unexpected model input shape: {shape}')
    load_ms = (time.perf_counter() - start) * 1000
    start = time.perf_counter()
    resized = cv2.resize(image, (320, 48))
    rgb = resized[:, :, [2, 1, 0]].astype(np.float32) / 255.0
    tensor = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None])
    prep_ms = (time.perf_counter() - start) * 1000
    times = []
    result = None
    for _ in range(args.runs):
        start = time.perf_counter()
        result = model.run({name: {input_name: tensor}})
        times.append((time.perf_counter() - start) * 1000)
    scores = np.asarray(result[name][output_name])
    if scores.size != 40 * 97:
        raise ValueError(f'Unexpected output shape: {scores.shape}')
    raw, values = decode_ctc(scores)
    normalized = re.sub(r'[^A-Z0-9]', '', raw.upper()).translate(LATIN_TO_CYR)
    output = {
        'image': args.image,
        'raw': raw,
        'normalized_ru': normalized,
        'valid_standard_ru_plate': bool(PLATE_PATTERN.fullmatch(normalized)),
        'model_load_ms': round(load_ms, 2),
        'preprocess_ms': round(prep_ms, 2),
        'inference_ms_avg': round(float(np.mean(times)), 2),
        'inference_ms_min': round(float(np.min(times)), 2),
        'runs': args.runs,
        'output_shape': list(scores.shape),
        'note': 'Raw model scores are not calibrated confidence probabilities; no confidence reported.'
    }
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
