# Edge AI ANPR Demo for RDK X5

A demonstration project for automatic number plate recognition (ANPR) on the D-Robotics RDK X5 edge AI platform.

The project demonstrates a local computer-vision pipeline that processes a camera stream and recognizes Russian vehicle registration plates directly on an edge device.

## Components

- Camera capture through V4L2.
- Vehicle plate detection using a YOLO ONNX model.
- Character recognition on the BPU using a compiled OCR model.
- CTC decoding and recognition-result normalization.
- Validation of Russian license plate formats.
- Temporal aggregation of recognition results across multiple frames.
- A web interface for viewing the recognition output.

## Project status

**Demo / Experimental**

This repository contains a demonstration implementation and source code for selected parts of the system.

The project is under active development. Performance and recognition accuracy depend on the models, camera, lighting conditions, and device configuration. The repository should not be considered a production-ready deployment.

Model weights and compiled BPU binaries are not included.

## Hardware and software

- D-Robotics RDK X5
- Ubuntu 22.04 (ARM64)
- BPU accelerator
- USB / V4L2 camera

## Project goal

Explore neural-network acceleration on edge devices and build an autonomous vehicle plate recognition pipeline that can process video locally, without sending the camera stream to a remote server.
