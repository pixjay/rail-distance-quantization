#pragma once
// Compile-only placeholders. Copy to ignored arduino_secrets.h for local setup.
// Dedicated account: read input data/status and own command; write own
// data/status.
#define WIFI_SSID "SET_WIFI_SSID"
#define WIFI_PASSWORD "SET_WIFI_PASSWORD"
#define MQTT_HOST "192.0.2.1"
#define MQTT_PORT 1883
#define MQTT_USERNAME "SET_INFERENCE_USERNAME"
#define MQTT_PASSWORD "SET_INFERENCE_PASSWORD"
// Final train configuration subscribes to the Nano recorder.
#define INFERENCE_INPUT_PREFIX "brickscout/quantization/pilot-01"
#define INFERENCE_OUTPUT_PREFIX "brickscout/quantization/c3-infer-01"
