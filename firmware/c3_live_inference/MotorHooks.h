#pragma once
// Explicit combined candidate only. Network/inference stay on the Arduino task;
// this higher-priority worker owns Controller, RMT and all transmission state.
#include <atomic>
#include <esp32-hal-rmt.h>
#include "controller.h"
namespace livemotor {
constexpr bool enabled = true;
constexpr uint8_t kIrPin = 3, kButtonPin = 9;
constexpr const char *commandTopic = "brickscout/quantization/c3-ir-01/command";
constexpr const char *statusTopic = "brickscout/quantization/c3-ir-01/status";
struct Input {
  bool session;
  uint32_t receivedAt;
  char bytes[128];
  uint16_t length;
};
struct Snapshot {
  char session[33], mode[12], command[8], reason[40], stopCause[40];
  uint32_t t, seq, event, arms, jogs, jogMs, driveElapsedMs, probe;
  uint8_t step, stops;
  bool forward, healthy, single;
};
QueueHandle_t inputs = nullptr, states = nullptr;
std::atomic<bool> connected{false}, urgentStop{false};
std::atomic<uint32_t> workerAt{0};
bool hardwareReady = false;
rmt_data_t symbols[18];
c3ir::Controller controller;
uint32_t reportedEvent = UINT32_MAX, reportedAt = 0;
bool transmit(uint16_t word) {
  for (uint8_t i = 0; i < 18; i++) {
    symbols[i].level0 = 1;
    symbols[i].duration0 = 158;
    symbols[i].level1 = 0;
    symbols[i].duration1 = (i == 0 || i == 17)        ? 1026
                           : ((word >> (16 - i)) & 1) ? 553
                                                      : 263;
  }
  if (rmtWrite(kIrPin, symbols, 18, 50))
    return true;
  rmtDeinit(kIrPin);
  digitalWrite(kIrPin, LOW);
  return false;
}
// Extracted iteration allows deterministic native scheduling checks; production
// invokes it only from the worker task. No inference or socket work here.
void step() {
  uint32_t now = millis();
  const bool cancel =
      urgentStop.exchange(false) || digitalRead(kButtonPin) == LOW;
  if (cancel)
    controller.stop(now, "local_or_transport_stop");
  controller.tick(
      now, connected.load() && uint32_t(now - workerAt.load()) < 250, transmit);
  Input input;
  for (uint8_t i = 0; i < 4 && xQueueReceive(inputs, &input, 0) == pdTRUE;
       i++) {
    now = millis();
    if (input.session)
      controller.newSession(input.bytes, now);
    else if (cancel)
      continue;
    else if (uint32_t(now - input.receivedAt) >= 150)
      controller.stop(now, "stale_queue");
    else
      controller.message(input.bytes, input.length, now);
  }
  now = millis();
  controller.tick(
      now, connected.load() && uint32_t(now - workerAt.load()) < 250, transmit);
  if (controller.event != reportedEvent || uint32_t(now - reportedAt) >= 500) {
    Snapshot s = {};
    memcpy(s.session, controller.session, sizeof(s.session));
    snprintf(s.mode, sizeof(s.mode), "%s", c3ir::name(controller.mode));
    snprintf(s.command, sizeof(s.command), "%s", controller.command);
    snprintf(s.reason, sizeof(s.reason), "%s", controller.reason);
    snprintf(s.stopCause, sizeof(s.stopCause), "%s", controller.stopCause);
    s.t = now;
    s.seq = controller.lastSeq;
    s.event = controller.event;
    s.arms = controller.arms;
    s.jogs = controller.jogs;
    s.jogMs = controller.jogMs;
    s.driveElapsedMs = controller.driveElapsedMs;
    s.probe = controller.probe;
    s.step = controller.step;
    s.stops = controller.stops;
    s.forward = controller.forward;
    s.healthy = controller.healthy;
    s.single = controller.single;
    xQueueOverwrite(states, &s);
    reportedEvent = controller.event;
    reportedAt = now;
  }
}
void worker(void *) {
  controller.initialize(millis(), hardwareReady);
  for (;;) {
    step();
    vTaskDelay(pdMS_TO_TICKS(2));
  }
}
void configureWiFi() {
  WiFi.setSleep(false);
  WiFi.setAutoReconnect(true);
}
template <class Client> void configureTransport(Client &network) {
  network.setNoDelay(true);
}
bool begin() {
  digitalWrite(kIrPin, LOW);
  pinMode(kIrPin, OUTPUT);
  pinMode(kButtonPin, INPUT_PULLUP);
  inputs = xQueueCreate(4, sizeof(Input));
  states = xQueueCreate(1, sizeof(Snapshot));
  hardwareReady = inputs && states &&
                  rmtInit(kIrPin, RMT_TX_MODE, RMT_MEM_NUM_BLOCKS_1, 1000000) &&
                  rmtSetEOT(kIrPin, LOW) &&
                  rmtSetCarrier(kIrPin, true, false, 38000, 1.0f / 3.0f);
  if (!hardwareReady || xTaskCreate(worker, "ir-inference", 4096, nullptr, 3,
                                    &resourceprobe::workerHandle) != pdPASS) {
    rmtDeinit(kIrPin);
    digitalWrite(kIrPin, LOW);
    return false;
  }
  return true;
}
void cancel() { urgentStop.store(true); }
void offline() {
  connected.store(false);
  cancel();
}
void heartbeat() { workerAt.store(millis()); }
bool online() {
  Input input = {};
  input.session = true;
  input.receivedAt = millis();
  for (unsigned i = 0; i < 4; i++)
    snprintf(input.bytes + 8 * i, 9, "%08lx",
             static_cast<unsigned long>(esp_random()));
  cancel(); // No queued motion survives this new connection.
  if (xQueueSend(inputs, &input, 0) != pdTRUE) {
    offline();
    return false;
  }
  heartbeat();
  connected.store(true);
  return true;
}
template <class Mqtt> bool subscribe(Mqtt &mqtt) {
  return mqtt.subscribe(commandTopic, 0) != 0;
}
bool receive(const char *topic, const char *payload, unsigned length,
             bool retained) {
  if (strcmp(topic, commandTopic) != 0)
    return false;
  if (retained || length < 1 || length > 127) {
    cancel();
    return true;
  }
  Input input = {};
  input.receivedAt = millis();
  input.length = length;
  memcpy(input.bytes, payload, length);
  if (xQueueSend(inputs, &input, 0) != pdTRUE)
    cancel();
  return true;
}
template <class Send> bool service(Send send) {
  stageprobe::Scope stage(stageprobe::MotorService);
  // BOOT is STOP-only. All serial input except STATUS is also STOP-only.
  static char line[16] = {};
  static unsigned used = 0;
  static bool bad = false;
  static Snapshot latest = {};
  for (unsigned i = 0; i < 32 && Serial.available(); i++) {
    const int c = Serial.read();
    if (c == '\r' || c == '\n') {
      if (bad || used) {
        line[used] = 0;
        if (bad || strcmp(line, "STATUS") != 0)
          cancel();
      }
      used = 0;
      bad = false;
    } else if (c < 32 || c > 126 || used >= sizeof(line) - 1) {
      cancel();
      bad = true;
    } else if (!bad)
      line[used++] = char(c);
  }
  if (xQueueReceive(states, &latest, 0) != pdTRUE)
    return true;
  char json[800];
  int count = snprintf(
      json, sizeof(json),
      "{\"firmware\":\"c3_train_inference_v0.1.2\",\"session\":\"%s\",\"t_ms\":"
      "%lu,\"mode\":\"%s\",\"seq\":%lu,\"command\":\"%s\",\"reason\":\"%s\","
      "\"link\":%s,\"direction\":\"%s\",\"step\":%u,\"stops\":%u,\"arms\":%lu,"
      "\"jogs\":%lu,\"jog_ms\":%lu,\"stop_cause\":\"%s\",\"drive_elapsed_ms\":%"
      "lu,\"probe\":%lu,\"drive_protocol\":\"%s\"}",
      latest.session, (unsigned long)latest.t, latest.mode,
      (unsigned long)latest.seq, latest.command, latest.reason,
      latest.healthy ? "true" : "false", latest.forward ? "FWD" : "REV",
      latest.step, latest.stops, (unsigned long)latest.arms,
      (unsigned long)latest.jogs, (unsigned long)latest.jogMs, latest.stopCause,
      (unsigned long)latest.driveElapsedMs, (unsigned long)latest.probe,
      latest.single ? "single_pwm_once" : "combo_pwm_refresh");
  if (count < 0 || count >= int(sizeof(json))) {
    offline();
    return false;
  }
  {
    stageprobe::Scope serial(stageprobe::MotorSerial);
    Serial.println(json);
  }
  if (connected.load() && !send(statusTopic, json)) {
    offline();
    return false;
  }
  return true;
}
} // namespace livemotor
