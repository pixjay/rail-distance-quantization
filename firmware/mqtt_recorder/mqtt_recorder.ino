// Sensor-only MQTT/FIFO pilot v0.1.12. Motor control remains on the separate
// C3. 0x6C does not prove the fitted IMU. Raw FIFO words retain exact evidence.
#include <Arduino.h>
#include <Wire.h>
#include <WiFiNINA.h>
#include <ArduinoMqttClient.h>
#include <stdio.h>
#include <string.h>
#include "arduino_secrets.h"
#include "MqttSupport.h"
#include "TimedWiFiClient.h"
#include "OpticalSync.h"

#if !defined(ARDUINO_SAMD_NANO_33_IOT)
#error "Select Arduino Nano 33 IoT (arduino:samd:nano_33_iot)."
#endif

DiagnosticSerial diagnostics;
TimedWiFiClient network;
MqttClient mqtt(network);
Clock64 deviceClock;
char commandTopic[128], dataTopic[128], statusTopic[128];
char token[33] = {}, armed[33] = {}, ninaVersion[32] = {};
constexpr uint16_t MAX_FIFO_WORDS_PER_PACKET = 96;
constexpr uint32_t MQTT_TIMEOUT_MS = 2000;
constexpr uint8_t CAPTURE_BUFFER_SLOTS = 8;
constexpr uint32_t ACQUISITION_POLL_MS = 5;
struct CapturedBatch {
  uint64_t began, ended;
  uint16_t count;
  uint8_t status[2];
  uint8_t raw[MAX_FIFO_WORDS_PER_PACKET][7];
};
// Head remains reserved until its publication is ACKed. Network progress may
// only append batches, never mutate a queued batch or the outgoing payload.
CapturedBatch captureBuffer[CAPTURE_BUFFER_SLOTS];
uint8_t bufferHead = 0, bufferCount = 0;
uint16_t bufferedWords = 0, peakBufferedWords = 0;
uint32_t acquiredWords = 0, bufferFaults = 0, lastAcquisitionPollMs = 0;
bool acquisitionFault = false;
constexpr uint8_t SYNC_BUFFER_SLOTS = 16;
constexpr uint32_t SYNC_MAX_BRACKET_TICKS =
    4096; // Candidate ~0.1 s sanity limit, not accuracy.
OpticalSyncEvent syncBuffer[SYNC_BUFFER_SLOTS];
uint8_t syncHead = 0, syncCount = 0;
uint32_t syncAcquired = 0, syncSent = 0, syncFaults = 0, syncScheduleIndex = 0;
bool syncHigh = false;
const char *captureSyncEdge(bool high);
void serviceOpticalSync();
void serviceAcquisitionDuringNetwork();
// At most 1344 hex characters plus bounded token, counters, clocks and status.
char incoming[96], output[1536];
bool resetPending = false;
bool used = false, active = false, finishing = false, terminalSent = false;
bool failed = false, pending = false, pendingMalformed = false,
     commandDisconnect = false;
const char *reason = "duration";
uint32_t durationMs = 0, beganMs = 0, lastWordMs = 0;
uint32_t packets = 0, words = 0, accelerationWords = 0, readFailures = 0,
         fifoFaults = 0;
uint32_t retainedCommands = 0, invalidCommands = 0;
uint32_t maxAckWaitMs = 0;
uint8_t freqFineRaw = 0;
int16_t freqFineSigned = 0;
uint16_t timestampDenominator = 0;
bool freqFineValid = false;
uint64_t lastService = 0, maxServiceGap = 0;
uint32_t publishAttempts = 0, publishSuccess = 0, publishFailures = 0,
         reconnectAttempts = 0;
uint32_t connectedMs = 0, beginMessageMs = 0, payloadWriteMs = 0,
         packetWriteMs = 0, ackMs = 0, publishMs = 0;
uint32_t lastFifoMs = 0, maxI2cMs = 0, maxWifiStatusMs = 0, lastSnapshotMs = 0;
uint16_t lastFifoWords = 0, peakFifoWords = 0;
uint8_t lastFifoFlags = 0;
int cachedWifiStatus = -1;
int32_t cachedRssi = 0;
uint32_t rssiMs = 0, rssiCallMs = 0;
bool rssiValid = false, snapshotRequested = false, rssiRequested = false,
     serialWasOpen = false;
uint8_t verboseRemaining = 0;
const char *publishKind = "none";
const char *firstFailure = nullptr;

const char *captureState() {
  return active ? "capture" : finishing ? "drain" : used ? "finished" : "idle";
}
void logWireTrace() {
  for (uint8_t i = 0; i < network.wire.count; ++i) {
    const auto &e =
        network.wire
            .events[(network.wire.next + 8 - network.wire.count + i) % 8];
    diagnostics.log("# WIRE ms=%lu dir=%s type=%u id=%u len=%lu",
                    static_cast<unsigned long>(e.ms), e.incoming ? "rx" : "tx",
                    e.type, e.id, static_cast<unsigned long>(e.length));
  }
}
void logSnapshot() {
  const uint32_t now = millis();
  char gap[21], age[21];
  const uint64_t serviceAge =
      lastService ? deviceClock.elapsed +
                        static_cast<uint32_t>(micros() - deviceClock.previous) -
                        lastService
                  : 0;
  diagnostics.log("# STATE ms=%lu fw=v0.1.12 state=%s seq=%lu words=%lu "
                  "accel=%lu fifo=%u peak=%u flags=0x%02x fifo_age_ms=%lu "
                  "read_fail=%lu fifo_fault=%lu first=%s",
                  static_cast<unsigned long>(now), captureState(),
                  static_cast<unsigned long>(packets),
                  static_cast<unsigned long>(words),
                  static_cast<unsigned long>(accelerationWords), lastFifoWords,
                  peakFifoWords, lastFifoFlags,
                  static_cast<unsigned long>(now - lastFifoMs),
                  static_cast<unsigned long>(readFailures),
                  static_cast<unsigned long>(fifoFaults),
                  firstFailure ? firstFailure : "none");
  diagnostics.log("# BUFFER ms=%lu slots=%u words=%u peak_words=%u "
                  "acquired=%lu sent=%lu faults=%lu",
                  static_cast<unsigned long>(now), bufferCount, bufferedWords,
                  peakBufferedWords, static_cast<unsigned long>(acquiredWords),
                  static_cast<unsigned long>(words),
                  static_cast<unsigned long>(bufferFaults));
  diagnostics.log(
      "# LINK ms=%lu wifi_cached=%d tcp_cached=%u rssi_valid=%u rssi_dbm=%ld "
      "rssi_age_ms=%lu rssi_call_ms=%lu tx_pub_id=%u rx_ack_id=%u "
      "rx_ack_count=%lu rx_age_ms=%lu trace_errors=%lu",
      static_cast<unsigned long>(now), cachedWifiStatus, network.lastConnected,
      rssiValid, static_cast<long>(cachedRssi),
      static_cast<unsigned long>(now - rssiMs),
      static_cast<unsigned long>(rssiCallMs), network.wire.lastPublishId,
      network.wire.lastAckId,
      static_cast<unsigned long>(network.wire.rxPubacks),
      static_cast<unsigned long>(now - network.wire.lastRxMs),
      static_cast<unsigned long>(network.wire.parseErrors));
  diagnostics.log(
      "# TIMING ms=%lu kind=%s attempts=%lu acked=%lu failed=%lu check_ms=%lu "
      "header_ms=%lu payload_ms=%lu packet_write_ms=%lu ack_ms=%lu "
      "total_ms=%lu max_ack_ms=%lu service_gap_us=%s service_age_us=%s "
      "i2c_max_ms=%lu wifi_status_max_ms=%lu diag_drop=%lu usb_fail=%lu "
      "usb_max_ms=%lu",
      static_cast<unsigned long>(now), publishKind,
      static_cast<unsigned long>(publishAttempts),
      static_cast<unsigned long>(publishSuccess),
      static_cast<unsigned long>(publishFailures),
      static_cast<unsigned long>(connectedMs),
      static_cast<unsigned long>(beginMessageMs),
      static_cast<unsigned long>(payloadWriteMs),
      static_cast<unsigned long>(packetWriteMs),
      static_cast<unsigned long>(ackMs), static_cast<unsigned long>(publishMs),
      static_cast<unsigned long>(maxAckWaitMs), decimal64(maxServiceGap, gap),
      decimal64(serviceAge, age), static_cast<unsigned long>(maxI2cMs),
      static_cast<unsigned long>(maxWifiStatusMs),
      static_cast<unsigned long>(diagnostics.droppedLines),
      static_cast<unsigned long>(diagnostics.writeFailures),
      static_cast<unsigned long>(diagnostics.maxWriteMs));
  diagnostics.log(
      "# IO ms=%lu tx_bytes=%lu rx_bytes=%lu driver_max_ms_write=%lu "
      "available=%lu read=%lu connected=%lu stop=%lu",
      static_cast<unsigned long>(now),
      static_cast<unsigned long>(network.wire.txBytes),
      static_cast<unsigned long>(network.wire.rxBytes),
      static_cast<unsigned long>(
          network.lifetimeMaximumMs[TimedWiFiClient::Write]),
      static_cast<unsigned long>(
          network.lifetimeMaximumMs[TimedWiFiClient::Available]),
      static_cast<unsigned long>(
          network.lifetimeMaximumMs[TimedWiFiClient::Read]),
      static_cast<unsigned long>(
          network.lifetimeMaximumMs[TimedWiFiClient::Connected]),
      static_cast<unsigned long>(
          network.lifetimeMaximumMs[TimedWiFiClient::Stop]));
}
int observedWifiStatus() {
  const uint32_t began = millis();
  cachedWifiStatus = WiFi.status();
  const uint32_t elapsed = static_cast<uint32_t>(millis() - began);
  if (elapsed > maxWifiStatusMs)
    maxWifiStatusMs = elapsed;
  if (elapsed >= 500)
    diagnostics.log("# DRIVER ms=%lu op=wifi_status elapsed_ms=%lu",
                    static_cast<unsigned long>(millis()),
                    static_cast<unsigned long>(elapsed));
  if (cachedWifiStatus != WL_CONNECTED)
    rssiValid = false;
  return cachedWifiStatus;
}
void sampleRssi() {
  if (active || finishing) {
    diagnostics.log(
        "# RSSI deferred: acquisition/drain active; cached value only.");
    return;
  }
  if (cachedWifiStatus != WL_CONNECTED) {
    rssiValid = false;
    diagnostics.log("# RSSI unavailable: no cached Wi-Fi association.");
    return;
  }
  const uint32_t began = millis();
  cachedRssi = WiFi.RSSI();
  rssiMs = millis();
  rssiCallMs = static_cast<uint32_t>(rssiMs - began);
  rssiValid = true;
  diagnostics.log(
      "# RSSI ms=%lu dbm=%ld call_ms=%lu", static_cast<unsigned long>(rssiMs),
      static_cast<long>(cachedRssi), static_cast<unsigned long>(rssiCallMs));
}
void serviceDiagnostics() {
  const bool opened = Serial.dtr();
  if (opened && !serialWasOpen)
    snapshotRequested = true;
  serialWasOpen = opened;
  for (uint8_t n = 0; n < 8 && Serial.available(); ++n) {
    const int c = Serial.read();
    if (c == 'd')
      snapshotRequested = true;
    else if (c == 'r')
      rssiRequested = true;
    else if (c == 'v') {
      verboseRemaining = 20;
      diagnostics.log("# Verbose: next 20 publication results.");
    } else if (c == '?')
      diagnostics.log("# Serial: d=cached snapshot; r=RSSI idle only; v=next "
                      "20 publishes; ?=help. No acquisition commands.");
  }
  if (rssiRequested) {
    rssiRequested = false;
    sampleRssi();
    snapshotRequested = true;
  }
  if (snapshotRequested) {
    snapshotRequested = false;
    logSnapshot();
    logWireTrace();
  } else if (static_cast<uint32_t>(millis() - lastSnapshotMs) >= 5000) {
    lastSnapshotMs = millis();
    if (diagnostics.pending() < 512)
      logSnapshot();
    else
      ++diagnostics.droppedLines;
  }
  diagnostics.pump();
}

bool readBytes(uint8_t reg, uint8_t *data, uint8_t count) {
  const uint32_t began = millis();
  const bool ok = checkedRead(Wire, 0x6A, reg, data, count);
  const uint32_t elapsed = static_cast<uint32_t>(millis() - began);
  if (elapsed > maxI2cMs)
    maxI2cMs = elapsed;
  if (!ok)
    diagnostics.log("# I2C_READ_FAIL ms=%lu reg=0x%02x count=%u elapsed_ms=%lu",
                    static_cast<unsigned long>(millis()), reg, count,
                    static_cast<unsigned long>(elapsed));
  return ok;
}
bool writeByte(uint8_t reg, uint8_t value) {
  Wire.beginTransmission(0x6A);
  Wire.write(reg);
  Wire.write(value);
  const uint32_t began = millis();
  const int result = Wire.endTransmission();
  const uint32_t elapsed = static_cast<uint32_t>(millis() - began);
  if (elapsed > maxI2cMs)
    maxI2cMs = elapsed;
  if (result)
    diagnostics.log("# I2C_WRITE_FAIL ms=%lu reg=0x%02x code=%d elapsed_ms=%lu",
                    static_cast<unsigned long>(millis()), reg, result,
                    static_cast<unsigned long>(elapsed));
  return result == 0;
}
bool setAndCheck(uint8_t reg, uint8_t value) {
  uint8_t actual = 0;
  return writeByte(reg, value) && readBytes(reg, &actual, 1) && actual == value;
}
bool validToken(const char *value) {
  if (strlen(value) != 32)
    return false;
  for (uint8_t i = 0; i < 32; ++i)
    if (!((value[i] >= '0' && value[i] <= '9') ||
          (value[i] >= 'a' && value[i] <= 'f')))
      return false;
  return true;
}
bool publish(const char *topic, const char *payload) {
  const size_t size = strlen(payload);
  const uint32_t started = millis();
  publishKind = payload[0] == 'F' && payload[1] == ',' ? "F"
                : strncmp(payload, "END,", 4) == 0     ? "END"
                : strncmp(payload, "CONFIG,", 7) == 0  ? "CONFIG"
                : strncmp(payload, "SYNC,", 5) == 0    ? "SYNC"
                : strncmp(payload, "BEGIN,", 6) == 0   ? "BEGIN"
                : strncmp(payload, "READY,", 6) == 0   ? "READY"
                                                       : "status";
  ++publishAttempts;
  connectedMs = beginMessageMs = payloadWriteMs = packetWriteMs = ackMs = 0;
  const char *failure = nullptr;
  uint32_t stage = millis();
  const bool connected = mqtt.connected();
  connectedMs = static_cast<uint32_t>(millis() - stage);
  if (!connected)
    failure = "disconnected";
  if (!failure && !network.beginPublishWrite())
    failure = "packet_begin";
  if (!failure) {
    stage = millis();
    const int ok =
        mqtt.beginMessage(topic, static_cast<unsigned long>(size), false, 1);
    beginMessageMs = static_cast<uint32_t>(millis() - stage);
    if (!ok)
      failure = "beginMessage";
  }
  if (!failure) {
    stage = millis();
    const size_t written =
        mqtt.write(reinterpret_cast<const uint8_t *>(payload), size);
    payloadWriteMs = static_cast<uint32_t>(millis() - stage);
    if (written != size)
      failure = "short_write";
  }
  if (!failure) {
    stage = millis();
    const bool written = network.commitPublishWrite();
    packetWriteMs = static_cast<uint32_t>(millis() - stage);
    if (!written)
      failure = "packet_write";
  }
  network.abortPublishWrite(); // Also discard any staged bytes after a failed
                               // begin/write.
  if (!failure) {
    stage = millis();
    const int acknowledged = mqtt.endMessage();
    ackMs = static_cast<uint32_t>(millis() - stage);
    if (ackMs > maxAckWaitMs)
      maxAckWaitMs = ackMs;
    if (acknowledged != 1)
      failure = "endMessage_ack";
  }
  publishMs = static_cast<uint32_t>(millis() - started);
  network.reportSlowCalls();
  if (failure)
    ++publishFailures;
  else
    ++publishSuccess;
  if (failure || verboseRemaining) {
    if (verboseRemaining)
      --verboseRemaining;
    diagnostics.log(
        "# PUB ms=%lu kind=%s seq=%lu last_tx_pub_id=%u bytes=%u result=%s "
        "check_ms=%lu header_ms=%lu payload_ms=%lu packet_write_ms=%lu "
        "ack_ms=%lu total_ms=%lu last_ack_id=%u ack_count=%lu",
        static_cast<unsigned long>(millis()), publishKind,
        static_cast<unsigned long>(packets), network.wire.lastPublishId,
        static_cast<unsigned>(size), failure ? failure : "ok",
        static_cast<unsigned long>(connectedMs),
        static_cast<unsigned long>(beginMessageMs),
        static_cast<unsigned long>(payloadWriteMs),
        static_cast<unsigned long>(packetWriteMs),
        static_cast<unsigned long>(ackMs),
        static_cast<unsigned long>(publishMs), network.wire.lastAckId,
        static_cast<unsigned long>(network.wire.rxPubacks));
  }
  if (failure) {
    logWireTrace();
    diagnostics.log(
        "# MQTT publish failed: stage=%s ack_wait_ms=%lu tcp_cached=%u",
        failure, static_cast<unsigned long>(ackMs), network.lastConnected);
    return false;
  }
  return true;
}
void stopCapture(const char *why, bool error) {
  // Capture a final falling edge while the sensor counter still runs. On an
  // existing sync fault force LOW without inventing a successful event.
  if (syncHigh) {
    const char *syncError =
        syncFaults ? "sync_force_low" : captureSyncEdge(false);
    if (syncError) {
      if (!syncFaults)
        ++syncFaults;
      error = true;
      if (!firstFailure)
        firstFailure = syncError;
      digitalWrite(LED_BUILTIN, LOW);
      syncHigh = false;
      diagnostics.critical("# SYNC_FORCE_LOW ms=%lu reason=%s",
                           static_cast<unsigned long>(millis()), syncError);
    }
  }
  active = false;
  finishing = true;
  reason = why;
  failed = failed || error;
  if (error && !firstFailure)
    firstFailure = why;
  // Freeze FIFO producers before changing sensor ODR/clock mode. The candidate
  // family requires BDR <= ODR; bypass here would erase queued evidence.
  const bool batchingOff = setAndCheck(0x09, 0x00);
  if (!batchingOff) {
    ++readFailures;
    failed = true;
    reason = "fifo_freeze_failed";
    if (!firstFailure)
      firstFailure = reason;
  }
  // Retain queued words; attempt both power-down writes even after a failure.
  const bool xlOff = setAndCheck(0x10, 0x08);
  const bool gyroOff = setAndCheck(0x11, 0x00);
  if (!xlOff || !gyroOff) {
    ++readFailures;
    failed = true;
    reason = "powerdown_failed";
  }
  diagnostics.critical("# STOP ms=%lu reason=%s failed=%u",
                       static_cast<unsigned long>(millis()), why, failed);
  logSnapshot();
}
bool configureSensor() {
  uint8_t value = 0;
  freqFineValid = false;
  timestampDenominator = 0;
  if (!readBytes(0x0F, &value, 1) || value != 0x6C ||
      !setAndCheck(0x10, 0x08) || !setAndCheck(0x11, 0x00) ||
      !writeByte(0x12, 1))
    return false;
  const uint32_t resetStart = millis();
  do {
    if (!readBytes(0x12, &value, 1))
      return false;
    if (!(value & 1))
      break;
    if (static_cast<uint32_t>(millis() - resetStart) > 100)
      return false;
    delay(1);
  } while (true);
  // Candidate DSO/DSOX: gyro runs for the measured clock mode, but its FIFO
  // batching remains disabled. Retain the raw factory byte, never write it.
  if (!readBytes(0x63, &freqFineRaw, 1))
    return false;
  freqFineSigned =
      freqFineRaw < 128 ? freqFineRaw : static_cast<int16_t>(freqFineRaw) - 256;
  timestampDenominator = static_cast<uint16_t>(2000 + 3 * freqFineSigned);
  freqFineValid = true;
  if (!(setAndCheck(0x12, 0x44) && setAndCheck(0x11, 0x40) &&
        setAndCheck(0x0A, 0) && setAndCheck(0x08, 0) && setAndCheck(0x15, 0) &&
        setAndCheck(0x17, 0) && setAndCheck(0x19, 0x20) &&
        setAndCheck(0x10, 0x48)))
    return false;
  delay(100); // Candidate-family gyro turn-on settling, before FIFO capture.
  // Discard 20 genuinely new samples before enabling FIFO; no network work
  // here.
  uint8_t remaining = 20, discard[6];
  const uint32_t warmupStart = millis();
  while (remaining) {
    if (static_cast<uint32_t>(millis() - warmupStart) > 1500)
      return false;
    if (!readBytes(0x1E, &value, 1))
      return false;
    if (value & 1) {
      if (!readBytes(0x28, discard, 6))
        return false;
      --remaining;
    }
    delay(1);
  }
  // Verify the acquisition profile, then park FIFO in bypass while CONFIG/BEGIN
  // block on MQTT. Bypass empties FIFO; XL remains running after its warm-up.
  uint8_t status[2];
  return setAndCheck(0x09, 0x04) && setAndCheck(0x0A, 0x46) &&
         setAndCheck(0x0A, 0x40) && readBytes(0x3A, status, 2) &&
         status[0] == 0 && !(status[1] & 0x6B);
}
void sendTerminal() {
  if (terminalSent || !mqtt.connected())
    return;
  if (!setAndCheck(0x09, 0) || !setAndCheck(0x0A, 0)) {
    ++readFailures;
    failed = true;
    reason = "fifo_shutdown_failed";
  }
  char gapText[21];
  snprintf(
      output, sizeof(output),
      "END,%s,packets=%lu,fifo_words=%lu,accel_words=%lu,read_failures=%lu,"
      "fifo_faults=%lu,max_service_gap_us=%s,retained_commands=%lu,invalid_"
      "commands=%lu,"
      "max_ack_wait_ms=%lu,buffer_faults=%lu,acquired_fifo_words=%lu,buffered_"
      "words=%u,"
      "peak_buffered_words=%u,sync_events=%lu,sync_acquired=%lu,sync_buffered=%"
      "u,sync_faults=%lu,sync_final_level=%u,reason=%s,ok=%u",
      token, static_cast<unsigned long>(packets),
      static_cast<unsigned long>(words),
      static_cast<unsigned long>(accelerationWords),
      static_cast<unsigned long>(readFailures),
      static_cast<unsigned long>(fifoFaults), decimal64(maxServiceGap, gapText),
      static_cast<unsigned long>(retainedCommands),
      static_cast<unsigned long>(invalidCommands),
      static_cast<unsigned long>(maxAckWaitMs),
      static_cast<unsigned long>(bufferFaults),
      static_cast<unsigned long>(acquiredWords), bufferedWords,
      peakBufferedWords, static_cast<unsigned long>(syncSent),
      static_cast<unsigned long>(syncAcquired), syncCount,
      static_cast<unsigned long>(syncFaults), syncHigh ? 1 : 0, reason,
      failed ? 0 : 1);
  terminalSent = publish(statusTopic, output);
  if (terminalSent) {
    finishing = false;
    diagnostics.critical(
        "# ENDED ms=%lu reason=%s failed=%u; reset before next capture.",
        static_cast<unsigned long>(millis()), reason, failed);
  }
}
void acquisitionFailed(const char *why) {
  acquisitionFault = true;
  stopCapture(why,
              true); // Sensor/I2C only; never publish from network progress.
}
void collectFifo(bool force) {
  if ((!active && !finishing) || terminalSent || acquisitionFault)
    return;
  if (active && static_cast<uint32_t>(millis() - beganMs) >= durationMs)
    stopCapture("duration", false);
  if (!force && static_cast<uint32_t>(millis() - lastAcquisitionPollMs) <
                    ACQUISITION_POLL_MS)
    return;
  lastAcquisitionPollMs = millis();
  const uint64_t now = deviceClock.update(micros());
  if (lastService && now - lastService > maxServiceGap)
    maxServiceGap = now - lastService;
  lastService = now;
  uint8_t status[2];
  if (!readBytes(0x3A, status, 2)) {
    ++readFailures;
    acquisitionFailed("fifo_status_read_failed");
    return;
  }
  const uint16_t count = status[0] | ((status[1] & 3) << 8);
  lastFifoMs = millis();
  lastFifoWords = count;
  lastFifoFlags = status[1];
  if (count > peakFifoWords)
    peakFifoWords = count;
  if ((status[1] & 0x68) || count > 512) {
    ++fifoFaults;
    acquisitionFailed("fifo_full_or_overrun");
    return;
  }
  if (!count) {
    if (active && static_cast<uint32_t>(millis() - lastWordMs) > 2000)
      acquisitionFailed("no_fifo_data");
    return;
  }
  // During network waits take full batches: tiny queued reads would consume
  // slots and reduce throughput. Idle sender/duration drain may flush a tail.
  if (!force && !finishing && count < MAX_FIFO_WORDS_PER_PACKET)
    return;
  if (bufferCount == CAPTURE_BUFFER_SLOTS) {
    ++bufferFaults;
    acquisitionFailed("capture_buffer_full");
    return;
  }
  CapturedBatch &batch =
      captureBuffer[(bufferHead + bufferCount) % CAPTURE_BUFFER_SLOTS];
  batch.began = now;
  batch.count =
      count < MAX_FIFO_WORDS_PER_PACKET ? count : MAX_FIFO_WORDS_PER_PACKET;
  memcpy(batch.status, status, sizeof(status));
  for (uint16_t i = 0; i < batch.count; ++i) {
    if (!readBytes(0x78, batch.raw[i], 7)) {
      ++readFailures;
      acquisitionFailed("fifo_word_read_failed");
      return;
    }
    ++acquiredWords;
    lastWordMs = millis();
  }
  batch.ended = deviceClock.update(micros());
  ++bufferCount;
  bufferedWords += batch.count;
  if (bufferedWords > peakBufferedWords)
    peakBufferedWords = bufferedWords;
}
// ST's candidate-family driver reads TIMESTAMP0..3 in one four-byte burst.
// Keep both raw reads and their MCU windows; no claim of zero read/latch error.
const char *captureSyncEdge(bool high) {
  if (syncCount == SYNC_BUFFER_SLOTS)
    return "sync_buffer_full";
  OpticalSyncEvent &event =
      syncBuffer[(syncHead + syncCount) % SYNC_BUFFER_SLOTS];
  event.sequence = syncAcquired;
  event.high = high;
  event.clocks[0] = deviceClock.update(micros());
  if (!readBytes(0x40, event.before, 4)) {
    ++readFailures;
    return "sync_before_read_failed";
  }
  event.clocks[1] = deviceClock.update(micros());
  event.clocks[2] = deviceClock.update(micros());
  digitalWrite(LED_BUILTIN, high ? HIGH : LOW);
  syncHigh = high;
  event.clocks[3] = deviceClock.update(micros());
  event.clocks[4] = deviceClock.update(micros());
  if (!readBytes(0x40, event.after, 4)) {
    ++readFailures;
    return "sync_after_read_failed";
  }
  event.clocks[5] = deviceClock.update(micros());
  const uint32_t delta =
      static_cast<uint32_t>(syncTicks(event.after) - syncTicks(event.before));
  if (!delta || delta > SYNC_MAX_BRACKET_TICKS)
    return "sync_counter_bracket_invalid";
  ++syncCount;
  ++syncAcquired;
  diagnostics.log("# SYNC seq=%lu level=%u before=%lu after=%lu",
                  static_cast<unsigned long>(event.sequence), high ? 1 : 0,
                  static_cast<unsigned long>(syncTicks(event.before)),
                  static_cast<unsigned long>(syncTicks(event.after)));
  return nullptr;
}
void serviceOpticalSync() {
  if (!active)
    return;
  const uint32_t elapsed = static_cast<uint32_t>(millis() - beganMs);
  if (elapsed < syncDeadlineMs(syncScheduleIndex))
    return;
  // Never compress multiple overdue transitions into an artificial burst.
  const char *error = elapsed >= syncDeadlineMs(syncScheduleIndex + 1)
                          ? "sync_deadline_missed"
                          : captureSyncEdge((syncScheduleIndex & 1) == 0);
  if (error) {
    ++syncFaults;
    acquisitionFailed(error);
    return;
  }
  ++syncScheduleIndex;
}
void serviceAcquisitionDuringNetwork() {
  collectFifo(false);
  serviceOpticalSync();
}
void sendSync() {
  const OpticalSyncEvent &event = syncBuffer[syncHead];
  char clocks[6][21], before[9], after[9];
  syncHex(event.before, before);
  syncHex(event.after, after);
  const int length = snprintf(
      output, sizeof(output), "SYNC,%s,%lu,%u,%s,%s,%s,%s,%s,%s,%s,%s", token,
      static_cast<unsigned long>(event.sequence), event.high ? 1 : 0, before,
      after, decimal64(event.clocks[0], clocks[0]),
      decimal64(event.clocks[1], clocks[1]),
      decimal64(event.clocks[2], clocks[2]),
      decimal64(event.clocks[3], clocks[3]),
      decimal64(event.clocks[4], clocks[4]),
      decimal64(event.clocks[5], clocks[5]));
  if (length < 0 || static_cast<size_t>(length) >= sizeof(output) ||
      !publish(statusTopic, output)) {
    if (!acquisitionFault)
      acquisitionFailed("sync_publish_failed");
    mqtt.stop();
    return;
  }
  ++syncSent;
  syncHead = (syncHead + 1) % SYNC_BUFFER_SLOTS;
  --syncCount;
}
void serviceFifo() {
  collectFifo(bufferCount == 0);
  serviceOpticalSync();
  // Queue entries remain immutable while publishing. Network callbacks only
  // collect FIFO words/edge evidence; they never publish recursively.
  if (syncCount) {
    sendSync();
    return;
  }
  if (acquisitionFault) {
    sendTerminal();
    return;
  }
  if (!bufferCount) {
    if (finishing && !lastFifoWords)
      sendTerminal();
    return;
  }
  const CapturedBatch &batch = captureBuffer[bufferHead];
  char beginText[21], endText[21];
  const int length = snprintf(
      output, sizeof(output), "F,%s,%lu,%s,%s,%02x%02x,", token,
      static_cast<unsigned long>(packets), decimal64(batch.began, beginText),
      decimal64(batch.ended, endText), batch.status[0], batch.status[1]);
  const char hex[] = "0123456789abcdef";
  for (uint16_t i = 0; i < batch.count; ++i) {
    for (uint8_t j = 0; j < 7; ++j) {
      output[length + i * 14 + j * 2] = hex[batch.raw[i][j] >> 4];
      output[length + i * 14 + j * 2 + 1] = hex[batch.raw[i][j] & 15];
    }
  }
  output[length + batch.count * 14] = '\0';
  if (!publish(dataTopic, output)) {
    if (!acquisitionFault)
      acquisitionFailed("publish_failed");
    mqtt.stop();
    return;
  }
  // Count only acknowledged batches. Callback acquisitions cannot mutate head.
  ++packets;
  words += batch.count;
  for (uint16_t i = 0; i < batch.count; ++i)
    if ((batch.raw[i][0] >> 3) == 2)
      ++accelerationWords;
  bufferedWords -= batch.count;
  bufferHead = (bufferHead + 1) % CAPTURE_BUFFER_SLOTS;
  --bufferCount;
}
void receiveCommand(int size) {
  const bool retained = mqtt.messageRetain();
  const bool occupied = pending;
  size_t count = 0;
  bool bad = size < 1 || size >= static_cast<int>(sizeof(incoming));
  if (bad) {
    commandDisconnect = pendingMalformed = pending = true;
    if (retained)
      ++retainedCommands;
    return; // Bound malformed input work; close outside the callback.
  }
  while (mqtt.available()) {
    const int value = mqtt.read();
    if (value < 0) {
      bad = commandDisconnect = true;
      break;
    }
    if (value <= 0 || value > 126 || value < 32)
      bad = true;
    if (!retained && !occupied && count + 1 < sizeof(incoming))
      incoming[count++] = static_cast<char>(value);
    else if (!retained && !occupied)
      bad = true;
  }
  if (retained) {
    ++retainedCommands;
    if (commandDisconnect)
      pendingMalformed = pending = true;
    return; // Consume, never execute retained commands.
  }
  if (!occupied)
    incoming[count] = '\0';
  pendingMalformed = pendingMalformed || bad || occupied;
  pending = true;
}
void processCommand() {
  if (resetPending || !pending)
    return;
  pending = false;
  const bool bad = pendingMalformed;
  pendingMalformed = false;
  if (bad) {
    ++invalidCommands;
    if (active)
      stopCapture("malformed_command", true);
    if (commandDisconnect) {
      commandDisconnect = false;
      mqtt.stop();
    }
    return;
  }
  // Read-only, nonce-correlated discovery. Never arms a capture or resets it.
  if (strncmp(incoming, "INFO ", 5) == 0 && validToken(incoming + 5)) {
    snprintf(output, sizeof(output), "INFO,%s,mqtt_recorder_v0.1.12,%s,%s",
             incoming + 5, captureState(), used ? token : "NA");
    publish(statusTopic, output);
    return;
  }
  // A reset consumes the completed capture token (or the unused HELLO token).
  // It never discards an active capture, drain or unACKed END. RESET_FAILED
  // explicitly abandons leftover buffers only after an ACKed failed terminal.
  const bool discardFailed = strncmp(incoming, "RESET_FAILED ", 13) == 0;
  if (discardFailed || strncmp(incoming, "RESET ", 6) == 0) {
    const char *supplied = incoming + (discardFailed ? 13 : 6);
    const char *expected = used ? token : armed;
    const bool safe = !active && !finishing && (!used || terminalSent) &&
                      (discardFailed ? (used && terminalSent && failed)
                                     : (!bufferCount && !syncCount));
    if (safe && validToken(supplied) && expected[0] &&
        strcmp(supplied, expected) == 0) {
      snprintf(output, sizeof(output),
               "RESETTING,%s,mqtt_recorder_v0.1.12,discard_failed=%u,discarded_"
               "fifo_words=%u,discarded_sync_events=%u",
               expected, discardFailed ? 1 : 0, bufferedWords, syncCount);
      resetPending = publish(statusTopic, output); // Require broker ACK first.
    } else {
      publish(statusTopic, "RESET_REJECTED,busy_or_wrong_token");
    }
    return;
  }
  if (!used && strncmp(incoming, "HELLO ", 6) == 0 &&
      validToken(incoming + 6)) {
    strcpy(armed, incoming + 6);
    snprintf(output, sizeof(output), "READY,%s,mqtt_recorder_v0.3", armed);
    publish(statusTopic, output);
    return;
  }
  if (!used && strncmp(incoming, "START ", 6) == 0) {
    char candidate[33] = {}, extra = 0;
    unsigned long requested = 0;
    if (sscanf(incoming + 6, "%32s %lu%c", candidate, &requested, &extra) !=
            2 ||
        !validToken(candidate) || strcmp(candidate, armed) != 0 ||
        requested < 1000 || requested > 600000)
      return;
    used = true;
    strcpy(token, candidate);
    durationMs = requested;
    const bool configured = configureSensor();
    snprintf(
        output, sizeof(output),
        "CONFIG,%s,configuration_ok=%u,profile=DSO_DSOX_4g_fifo_candidate,who="
        "0x6C,address=0x6A,"
        "odr_nominal_hz=104,ctrl1_xl=0x48,ctrl2_g=0x40,ctrl3_c=0x44,ctrl7_g="
        "0x00,ctrl8_xl=0x00,ctrl10_c=0x20,"
        "fifo_ctrl2=0x00,fifo_ctrl3=0x04,fifo_ctrl4=0x46,warmup_samples=20,"
        "timestamp_tick_nominal_us=25,timestamp_tick_numerator_us=50000,"
        "timestamp_tick_denominator=%u,"
        "freq_fine_read_ok=%u,freq_fine_raw=%u,freq_fine_signed=%d,clock_mode="
        "gyro_enabled_factory_trim,"
        "raw_units=counts,protocol=mqtt_fifo_v0.3,"
        "firmware_revision=mqtt_recorder_v0.1.12,max_fifo_words_per_packet=96,"
        "mqtt_timeout_ms=%lu,nina_firmware=%s,"
        "fifo_start=after_begin_ack,fifo_stop=batch_off_before_powerdown,"
        "serial_diagnostics=1,"
        "acquisition_service=network_progress,buffer_slots=8,buffer_slot_words="
        "96,acquisition_poll_ms=5,"
        "publish_write=coalesced_driver_call,publish_packet_capacity=1728,"
        "sync_protocol=optical_edges_v0.1,sync_pin=LED_BUILTIN_D13,sync_"
        "pattern=triple_500ms_10s_mcu,"
        "sync_counter_register=0x40,sync_counter_bytes=4,sync_buffer_slots=16,"
        "sync_max_bracket_ticks=4096",
        token, configured ? 1 : 0, timestampDenominator, freqFineValid ? 1 : 0,
        freqFineRaw, freqFineSigned,
        static_cast<unsigned long>(MQTT_TIMEOUT_MS), ninaVersion);
    if (!publish(statusTopic, output)) {
      stopCapture("config_publish_failed", true);
      mqtt.stop();
      return;
    }
    if (!configured) {
      ++readFailures;
      stopCapture("configuration_failed", true);
      sendTerminal();
      return;
    }
    snprintf(output, sizeof(output), "BEGIN,%s,duration_ms=%lu", token,
             static_cast<unsigned long>(durationMs));
    if (!publish(statusTopic, output)) {
      stopCapture("begin_publish_failed", true);
      mqtt.stop();
      return;
    }
    // BEGIN marks the host ready to receive, not a sensor-time measurement.
    // Reset the counter and arm only after both control publications are ACKed.
    if (!writeByte(0x42, 0xAA) || !setAndCheck(0x0A, 0x46)) {
      ++readFailures;
      stopCapture("fifo_arm_failed", true);
      sendTerminal();
      return;
    }
    beganMs = lastWordMs = millis();
    lastService = deviceClock.update(micros());
    active = true;
    diagnostics.log("# START ms=%lu duration_ms=%lu",
                    static_cast<unsigned long>(millis()),
                    static_cast<unsigned long>(durationMs));
    return;
  }
  if (used && strncmp(incoming, "STOP ", 5) == 0 &&
      strcmp(incoming + 5, token) == 0) {
    if (active)
      stopCapture("host_stop", true);
    return;
  }
  // QoS 1 can redeliver START; matching duplicate must not restart the sensor.
  if (used && strncmp(incoming, "START ", 6) == 0 &&
      strncmp(incoming + 6, token, 32) == 0 && incoming[38] == ' ')
    return;
  ++invalidCommands;
  if (active)
    stopCapture("unexpected_command", true);
  else if (used)
    publish(statusTopic, "BUSY,reset_board_before_next_capture");
}
void setup() {
  digitalWrite(LED_BUILTIN, LOW);
  pinMode(LED_BUILTIN, OUTPUT);
  Serial.begin(115200);
  diagnostics.log(
      "# BOOT fw=mqtt_recorder_v0.1.12 diag_schema=1 compiler=%s build=%s %s",
      __VERSION__, __DATE__, __TIME__);
  Wire.begin();
  Wire.setClock(100000);
  snprintf(commandTopic, sizeof(commandTopic), "%s/command", MQTT_PREFIX);
  snprintf(dataTopic, sizeof(dataTopic), "%s/data", MQTT_PREFIX);
  snprintf(statusTopic, sizeof(statusTopic), "%s/status", MQTT_PREFIX);
  snprintf(ninaVersion, sizeof(ninaVersion), "%s", WiFi.firmwareVersion());
  mqtt.setId("quantization-nano-pilot-01");
  mqtt.setCleanSession(true);
  mqtt.setUsernamePassword(MQTT_USERNAME, MQTT_PASSWORD);
  mqtt.setConnectionTimeout(MQTT_TIMEOUT_MS);
  mqtt.setKeepAliveInterval(15 * 1000UL);
  // Network callbacks only copy/mark commands. Executing acquisition or
  // publishing recursively inside mqtt.poll/endMessage can corrupt client
  // state.
  mqtt.onMessage(receiveCommand);
  network.onProgress = serviceAcquisitionDuringNetwork;
}
void loop() {
  serviceDiagnostics();
  network.reportSlowCalls();
  deviceClock.update(micros());
  if (active && static_cast<uint32_t>(millis() - beganMs) >= durationMs)
    stopCapture("duration", false);
  if (active || finishing) {
    if (!mqtt.connected() || observedWifiStatus() != WL_CONNECTED) {
      if (active)
        stopCapture("disconnect", true);
      // Never resume sensor production after reconnect.
      if (!terminalSent) {
        failed = true;
        reason = "disconnect";
      }
    } else
      serviceFifo();
  }
  if (!mqtt.connected()) {
    if (observedWifiStatus() != WL_CONNECTED) {
      rssiValid = false;
      WiFi.setTimeout(10000);
      const uint32_t began = millis();
      const int result = WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
      cachedWifiStatus = result;
      diagnostics.log(
          "# WIFI_BEGIN ms=%lu result=%d elapsed_ms=%lu",
          static_cast<unsigned long>(millis()), result,
          static_cast<unsigned long>(static_cast<uint32_t>(millis() - began)));
    }
    if (observedWifiStatus() == WL_CONNECTED) {
      ++reconnectAttempts;
      network.resetConnectionTrace();
      const uint32_t began = millis();
      const int result = mqtt.connect(MQTT_HOST, MQTT_PORT);
      diagnostics.log(
          "# MQTT_CONNECT ms=%lu attempt=%lu result=%d code=%d elapsed_ms=%lu",
          static_cast<unsigned long>(millis()),
          static_cast<unsigned long>(reconnectAttempts), result,
          mqtt.connectError(),
          static_cast<unsigned long>(static_cast<uint32_t>(millis() - began)));
      if (result) {
        if (!used)
          sampleRssi();
        publish(statusTopic, "BOOT,mqtt_recorder_v0.3");
        const int subscribed = mqtt.subscribe(commandTopic, 1);
        diagnostics.log("# MQTT_SUBSCRIBE ms=%lu result=%d qos=%d",
                        static_cast<unsigned long>(millis()), subscribed,
                        mqtt.subscribeQoS());
      }
    }
    diagnostics.pump();
    delay(500);
    return;
  }
  mqtt.poll();
  network.reportSlowCalls();
  processCommand();
  if (resetPending) {
    // Outside the MQTT callback, after the RESETTING QoS-1 ACK. Fresh setup
    // clears every capture counter/token and leaves the sensor unarmed.
    digitalWrite(LED_BUILTIN, LOW);
    mqtt.stop();
    NVIC_SystemReset();
    return;
  }
  diagnostics.pump();
  delay(1);
}
