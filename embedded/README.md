# YOLF Embedded & Microcontroller Support

YOLF supports small edge microprocessors and microcontrollers at two tiers depending on hardware memory:

| Hardware Tier | Examples | Recommended Path |
|---|---|---|
| **Edge Microprocessors (Linux SBCs)** | Raspberry Pi Zero 2 W / Pi 4 / Pi 5, Coral Edge TPU, Orange Pi / RK3588, Jetson | Run Python `yolf` directly with `backend="tflite"` (`ai-edge-litert` / Coral Edge TPU), `backend="ncnn"` (ARM NEON), `backend="onnxruntime"`, or `backend="rknn"`. |
| **PSRAM Microcontrollers (Bare-metal / RTOS)** | Arduino Portenta H7, Nicla Vision, ESP32-S3 (8 MB PSRAM), STM32N6 | Include [`yolf_micro.h`](yolf_micro.h) (zero-allocation C99/C++11 header) alongside LiteRT for Microcontrollers, ESP-DL, or CMSIS-NN. |
| **RAM-Constrained MCUs (< 1 MB SRAM)** | Arduino Uno / Nano / ESP32-CAM | Capture JPEG on the MCU and `POST` to `yolf serve` (`POST /predict`) over Wi-Fi/Ethernet. |
