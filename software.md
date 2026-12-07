# Software guide

## Arduino sketches

Open each sketch from its own folder. Copy that sketch’s `arduino_secrets.example.h` to `arduino_secrets.h` in the same folder. The templates contain placeholders for an independent local Wi-Fi and broker setup. The complete train used separate MQTT accounts for the recorder and combined controller.

| Board | Entry point | Tested configuration |
| --- | --- | --- |
| Nano 33 IoT | [mqtt_recorder.ino](firmware/mqtt_recorder/mqtt_recorder.ino), recorder v0.1.12 | Arduino SAMD Boards 1.8.14, WiFiNINA 1.9.1, ArduinoMqttClient 0.1.8. Final captures reported NINA firmware 3.0.2. |
| ESP32-C3 DevKitM-1 | [c3_live_inference.ino](firmware/c3_live_inference/c3_live_inference.ino), combined controller v0.1.2 | ESP32C3 Dev Module, Espressif core 3.3.11, ArduinoMqttClient 0.1.8. The [model header](firmware/c3_live_inference/ModelAssets.h) contains the five deployed r07 references. |

The Nano reads the IMU FIFO and publishes timestamped batches. The C3 builds the features, evaluates the five models and publishes signed speeds. A separate FreeRTOS worker sends timed motor commands and handles STOP. Distance scoring uses the recorded speeds and overhead reference. A distance-triggered motor stop was proposed as future work.

## Python source

See the [Python README](python/README.md) for the offline replay command and a guide to the research scripts.

| Task | Starting point |
| --- | --- |
| MQTT setup | [Docker Compose](python/compose.yaml), [broker setup](python/tools/setup_mqtt.py) and [controller account setup](python/tools/setup_inference_mqtt.py) |
| Train control and raw capture | [Batch runner](python/tools/collect_final_test_r16.py), [five-capture continuation](python/tools/collect_s02_completion_r02.py), [capture coordinator](python/tools/capture_final_test_r16.py) and [Nano MQTT decoder](python/analysis/mqtt_protocol.py) |
| Camera reference | [Optical synchronization](python/analysis/align_optical_sync.py), [filmed-run marker extraction](python/reference/review-source.py), [native camera mapping](python/reference/native-review-source.py) and [continuation reference review](python/analysis/review_s02_completion_reference_r02.py) |
| Model development | [Multi-session training](python/analysis/develop_multisession_r06.py), [training-data selection](python/analysis/phase03_r07_data.py), [PTQ and QAT study](python/analysis/phase03_r07_quantization.py) and [device export](python/analysis/phase03_r07_export.py) |
| Final scoring | [Frozen assessment](python/analysis/final_assessment_amended_r05.py) and [assessment driver](python/tools/review_amended_final_r05.py) |
| Laptop replay | [Python scoring example](example/replay.py) and [desktop adapter for the deployed C++ models](example/replay_models.cpp) |

The research scripts preserve the project’s original directory and archive conventions. Full training, video calibration, and two-group rescoring require the original session archives, source videos and frozen manifests. The [worked example](README.md#reproduce-the-filmed-journey) carries its own inputs. Its desktop adapter reuses the deployed feature and inference headers and omits the embedded timing probes.

The research environment pins [MQTT and progress dependencies](python/analysis/requirements-mqtt.txt), [serial capture dependencies](python/analysis/requirements.txt), and [video and numerical dependencies](python/analysis/video-requirements.txt). The laptop scoring example runs without those packages.
