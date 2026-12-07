#include "ResourceRuntime.h"
// Non-actuating by default; explicit train preparation supplies motor hooks.
#include <Arduino.h>
#include <WiFi.h>
#include <ArduinoMqttClient.h>
#include <esp_system.h>
#include "c3_inference/ArmControl.h"
#include "ReplayCore.h"
#include "ModelAssets.h"
#include "arduino_secrets.h"
#include "MotorHooks.h"
#if !defined(CONFIG_IDF_TARGET_ESP32C3)
#error "Select ESP32C3 Dev Module"
#endif
namespace {
const char *dataTopic = INFERENCE_INPUT_PREFIX "/data";
const char *statusTopic = INFERENCE_INPUT_PREFIX "/status";
const char *commandTopic = INFERENCE_OUTPUT_PREFIX "/command";
const char *predictionTopic = INFERENCE_OUTPUT_PREFIX "/data";
const char *lifecycleTopic = INFERENCE_OUTPUT_PREFIX "/status";
WiFiClient network;
MqttClient mqtt(network);
inference::Session session(dataTopic, statusTopic);
char boot[33];
inference::ArmControl *control = nullptr;
uint32_t lastConnect = 0, lastStatus = 0, windows = 0, rxFaults = 0,
         lastRxBytes = 0, lastRxMs = 0;
const char *lastDrop = "none";
char payload[1729];
bool send(const char *topic, const char *value) {
  const unsigned length = strlen(value);
  stageprobe::Publication purpose(
      strcmp(topic, predictionTopic) == 0  ? stageprobe::PredictionPublication
      : strcmp(topic, lifecycleTopic) == 0 ? stageprobe::LifecyclePublication
                                           : stageprobe::MotorPublication);
  int begun;
  {
    stageprobe::Scope stage(stageprobe::TxBegin);
    begun = mqtt.beginMessage(topic, length, false, 0);
  }
  if (begun != 1)
    return false;
  size_t written;
  {
    stageprobe::Scope stage(stageprobe::TxWrite);
    written = mqtt.write(reinterpret_cast<const uint8_t *>(value), length);
  }
  if (written != length)
    return false;
  int ended;
  {
    stageprobe::Scope stage(stageprobe::TxEnd);
    ended = mqtt.endMessage();
  }
  return ended == 1;
}
void drop(const char *reason) {
  resourceprobe::recorder.clear();
  livemotor::offline();
  lastDrop = reason;
  session.transport(false);
  mqtt.stop();
}
void report() {
  stageprobe::Scope stage(stageprobe::Format);
  char message[512];
  snprintf(message, sizeof(message),
           "STATE,v2,%s,%lu,%s,phase=%u,fault=%u,armed=%u,samples=%lu,windows=%"
           "lu,heap=%lu,last_drop=%s,rx_bytes=%lu,rx_ms=%lu,rx_faults=%lu,"
           "input_prefix=%s",
           boot, static_cast<unsigned long>(control->sequence()),
           control->token()[0] ? control->token() : "NA",
           unsigned(session.adapter().phase()),
           unsigned(session.adapter().fault()), session.armed() ? 1 : 0,
           static_cast<unsigned long>(session.adapter().samples()),
           static_cast<unsigned long>(windows),
           static_cast<unsigned long>(ESP.getFreeHeap()), lastDrop,
           static_cast<unsigned long>(lastRxBytes),
           static_cast<unsigned long>(lastRxMs),
           static_cast<unsigned long>(rxFaults), INFERENCE_INPUT_PREFIX);
  {
    stageprobe::Scope serial(stageprobe::StatusSerial);
    Serial.println(message);
  }
  if (!send(lifecycleTopic, message))
    drop("status_publish");
  lastStatus = millis();
  resourceprobe::emitLoops(control->token()[0] ? control->token() : "NA",
                           windows);
}
void receive(int length) {
  stageprobe::Scope stage(stageprobe::Dispatch);
  stageprobe::tracker.tag(unsigned(length), "READ");
  resourceprobe::beginPacket();
  const String topic = mqtt.messageTopic();
  const bool retained = mqtt.messageRetain() != 0;
  if (length < 1 || length > 1728) {
    ++rxFaults;
    lastRxBytes = lastRxMs = 0;
    session.invalidate();
    drop("rx_length");
    return;
  }
  stageprobe::tracker.mark(stageprobe::now(), stageprobe::Read);
  const uint32_t started = millis();
  int used = 0;
  while (used < length && mqtt.connected() &&
         uint32_t(millis() - started) < 250) {
    // MqttClient bulk reads otherwise wait up to one second per missing byte.
    // Single owner: read only bytes already buffered by the underlying socket.
    int buffered = network.available();
    if (buffered > length - used)
      buffered = length - used;
    if (buffered > 0) {
      int n = mqtt.read(reinterpret_cast<uint8_t *>(payload + used), buffered);
      if (n > 0)
        used += n;
    } else
      delay(1);
  }
  if (used != length) {
    ++rxFaults;
    lastRxBytes = used;
    lastRxMs = uint32_t(millis() - started);
    session.invalidate();
    drop("rx_incomplete");
    return;
  }
  payload[used] = 0;
  resourceprobe::recorder.readDone(resourceprobe::now());
  stageprobe::tracker.mark(stageprobe::now(), stageprobe::Dispatch);
  stageprobe::tracker.tag(unsigned(used), payload);
  if (livemotor::receive(topic.c_str(), payload, used, retained))
    return;
  // Read-only final snapshot: a new loop has begun after all active END work.
  if (topic == commandTopic && !retained && used == 40 &&
      strncmp(payload, "STAGES?,", 8) == 0 &&
      strcmp(payload + 8, control->token()) == 0 &&
      session.adapter().phase() == nanomqtt::Phase::Ended) {
    report();
    stageprobe::finish(control->token());
    return;
  }
  if (topic == commandTopic) {
    if (control->command(payload, used, retained, millis())) {
      windows = 0;
      resourceprobe::resetCapture();
    } else
      livemotor::cancel();
    report();
  } else {
    resourceprobe::recorder.decodeBegin(resourceprobe::now());
    {
      stageprobe::Scope decode(stageprobe::Decode);
      session.receive(topic.c_str(), payload, used, retained, millis());
    }
    resourceprobe::recorder.decodeDone(resourceprobe::now(),
                                       resourceprobe::featureUs);
    if (session.adapter().phase() == nanomqtt::Phase::Invalid)
      livemotor::cancel();
  }
}
void publishPending() {
  stageprobe::Scope stage(stageprobe::Prediction);
  streamfeatures::Output output;
  while (session.take(output, millis())) {
    resourceprobe::Window observation;
    const uint64_t taken = resourceprobe::now();
    if (!resourceprobe::recorder.take(output.generation, output.startUs,
                                      observation)) {
      session.invalidate();
      drop("prediction_publish");
      return;
    }
    uint32_t modelUs[5] = {};
    float predictions[kModelCount];
    bool finite = true;
    for (unsigned m = 0; m < kModelCount; m++) {
      stageprobe::Scope modelStage(stageprobe::Model);
      const uint64_t modelAt = resourceprobe::now();
      predictions[m] = replay::predict(models[m], output.features, featureMean,
                                       featureScale);
      modelUs[m] = uint32_t(resourceprobe::now() - modelAt);
      finite = finite && std::isfinite(predictions[m]);
    }
    // One atomic output message for all models. Never a partial model set.
    stageprobe::tracker.mark(stageprobe::now(), stageprobe::Format);
    const uint64_t formatAt = resourceprobe::now();
    char value[600];
    int used = snprintf(
        value, sizeof(value), "PRED,v1,%s,%lu,%llu,%llu,provisional=1",
        control->token(), static_cast<unsigned long>(control->sequence()),
        static_cast<unsigned long long>(output.startUs),
        static_cast<unsigned long long>(output.endUs));
    for (unsigned m = 0;
         m < kModelCount && used > 0 && used < int(sizeof(value)); m++)
      used += snprintf(value + used, sizeof(value) - used, ",%s=%.9g",
                       models[m].id, predictions[m]);
    const uint32_t formatUs = uint32_t(resourceprobe::now() - formatAt);
    stageprobe::tracker.mark(stageprobe::now(), stageprobe::Prediction);
    session.tick(millis());
    const uint64_t publishAt = resourceprobe::now();
    if (!finite || used < 0 || used >= int(sizeof(value)) || !session.armed() ||
        !send(predictionTopic, value)) {
      session.invalidate();
      drop("prediction_publish");
      return;
    }
    const uint64_t published = resourceprobe::now();
    windows++;
    resourceprobe::emit(control->token(), observation, output.endUs, taken,
                        modelUs, formatUs, uint32_t(published - publishAt),
                        published);
  }
}
} // namespace
void setup() {
  resourceprobe::setupBegin();
  pinMode(3, OUTPUT);
  digitalWrite(3, LOW);
  Serial.begin(115200);
  if (!livemotor::begin()) {
    Serial.println("# FAULT motor startup; reset required");
    for (;;)
      delay(1000);
  }
  for (unsigned i = 0; i < 4; i++)
    snprintf(boot + 8 * i, 9, "%08lx",
             static_cast<unsigned long>(esp_random()));
  control = new inference::ArmControl(session, boot);
  livemotor::configureWiFi();
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  mqtt.setId((String("c3-infer-") + boot).c_str());
  mqtt.setUsernamePassword(MQTT_USERNAME, MQTT_PASSWORD);
  mqtt.setCleanSession(true);
  mqtt.setConnectionTimeout(1000);
  mqtt.setKeepAliveInterval(10000);
  Serial.println(
      livemotor::enabled
          ? "# c3_train_inference_v0.1.2; boot STOP; r07 combined diagnostic; "
            "separate arms"
          : "# c3_live_inference_v0.1.2 IR_DISABLED; explicit ARM required");
  lastConnect = millis() - 3000;
  resourceprobe::setupEnd(replayAssetId);
}
void loop() {
  resourceprobe::LoopTrace loopTrace(
      session.armed() && session.adapter().phase() == nanomqtt::Phase::Active,
      control->token()[0] ? control->token() : "NA", windows);
  stageprobe::flush();
  const uint32_t now = millis();
  const bool wasArmed = session.armed();
  session.tick(now);
  // Reset MQTT framing after a session timeout, including an incomplete header.
  if (wasArmed && !session.armed())
    drop("session_timeout");
  bool offline;
  {
    stageprobe::Scope connection(stageprobe::Connect);
    offline = WiFi.status() != WL_CONNECTED || !mqtt.connected();
  }
  if (offline) {
    stageprobe::Scope connection(stageprobe::Connect);
    if (session.armed())
      lastDrop = "transport";
    session.transport(false);
    livemotor::offline();
    if (uint32_t(now - lastConnect) < 3000) {
      delay(2);
      return;
    }
    lastConnect = now;
    if (WiFi.status() != WL_CONNECTED) {
      WiFi.reconnect();
      return;
    }
    if (!mqtt.connect(MQTT_HOST, MQTT_PORT))
      return;
    livemotor::configureTransport(network);
    // State stays unarmed after reconnect. A clean subscription never resumes
    // history.
    if (!mqtt.subscribe(commandTopic, 0) || !mqtt.subscribe(dataTopic, 0) ||
        !mqtt.subscribe(statusTopic, 0) || !livemotor::subscribe(mqtt) ||
        !livemotor::online()) {
      drop("subscribe");
      return;
    }
    session.transport(true);
    report();
    resourceprobe::connected(replayAssetId);
  }
  resourceprobe::parseAt = resourceprobe::now();
  int length;
  bool available;
  {
    stageprobe::Scope parse(stageprobe::Parse);
    length = mqtt.parseMessage();
    available = length >= 0 && mqtt.messageTopic().length();
  }
  if (available)
    receive(length);
  publishPending();
  if (uint32_t(millis() - lastStatus) >= 500)
    report();
  if (!livemotor::service(send))
    drop("motor_status_publish");
  {
    stageprobe::Scope heartbeat(stageprobe::Heartbeat);
    if (mqtt.connected() && WiFi.status() == WL_CONNECTED)
      livemotor::heartbeat();
  }
  {
    stageprobe::Scope delayStage(stageprobe::Delay);
    delay(1);
  }
}
