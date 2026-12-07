#pragma once
#include <Arduino.h>
#include <WiFiNINA.h>
#include <string.h>
#include "DiagnosticSerial.h"
#include "MqttWireTrace.h"

// Preserve driver return values/timeouts. Cooperatively service acquisition
// between calls; a single blocked driver call cannot be preempted here.
// Never log addresses, credentials, packet contents, or sensor samples here.
class TimedWiFiClient : public WiFiClient {
public:
  enum Operation { Write, Available, Read, Connected, Stop, OperationCount };
  uint32_t maximumMs[OperationCount] = {};
  uint32_t lifetimeMaximumMs[OperationCount] = {};
  MqttWireTrace wire;
  uint8_t lastConnected = 0;
  void (*onProgress)() = nullptr;
  static constexpr size_t PUBLISH_PACKET_CAPACITY = 1728;
  uint32_t publishPacketWrites = 0, publishPacketFailures = 0;
  uint16_t maxPublishPacketBytes = 0;
  void resetConnectionTrace() {
    wire.tx = MqttWireTrace::Parser();
    wire.rx = MqttWireTrace::Parser();
  }

  // The caller brackets only beginMessage(size) + payload writes, and commits
  // before endMessage waits for PUBACK. Other MQTT packets pass through.
  bool beginPublishWrite() {
    if (stagingPublish || flushingPublish) {
      ++publishPacketFailures;
      return false;
    }
    stagedBytes = 0;
    stagingError = false;
    stagingPublish = true;
    return true;
  }
  void abortPublishWrite() {
    stagingPublish = false;
    stagingError = false;
    stagedBytes = 0;
  }
  bool commitPublishWrite() {
    if (!stagingPublish || stagingError || !completePublish()) {
      if (!stagingError)
        ++publishPacketFailures;
      abortPublishWrite();
      return false;
    }
    const size_t size = stagedBytes;
    stagingPublish = false;
    flushingPublish = true;
    const size_t result = writeToDriver(publishPacket, size);
    flushingPublish = false;
    stagedBytes = 0;
    if (result != size) {
      ++publishPacketFailures;
      // A partial MQTT packet cannot be followed safely by another packet.
      stop();
      return false;
    }
    ++publishPacketWrites;
    if (size > maxPublishPacketBytes)
      maxPublishPacketBytes = static_cast<uint16_t>(size);
    return true;
  }

  size_t write(uint8_t value) override { return write(&value, 1); }
  size_t write(const uint8_t *data, size_t size) override {
    if (flushingPublish)
      return 0;
    if (stagingPublish) {
      if (stagingError)
        return 0;
      if (size > PUBLISH_PACKET_CAPACITY - stagedBytes || (!data && size)) {
        stagingError = true;
        ++publishPacketFailures;
        return 0;
      }
      if (size)
        memcpy(publishPacket + stagedBytes, data, size);
      stagedBytes += size;
      return size;
    }
    return writeToDriver(data, size);
  }
  int available() override {
    progress();
    const uint32_t began = millis();
    const int result = WiFiClient::available();
    record(Available, began);
    progress();
    return result;
  }
  int read() override {
    progress();
    const uint32_t began = millis();
    const int result = WiFiClient::read();
    if (result >= 0) {
      const uint8_t b = result;
      wire.feed(true, &b, 1, millis());
    }
    record(Read, began);
    progress();
    return result;
  }
  int read(uint8_t *data, size_t size) override {
    progress();
    const uint32_t began = millis();
    const int result = WiFiClient::read(data, size);
    if (result > 0 && static_cast<size_t>(result) <= size)
      wire.feed(true, data, result, millis());
    record(Read, began);
    progress();
    return result;
  }
  uint8_t connected() override {
    progress();
    const uint32_t began = millis();
    const uint8_t result = WiFiClient::connected();
    lastConnected = result;
    record(Connected, began);
    progress();
    return result;
  }
  void stop() override {
    abortPublishWrite();
    const uint32_t began = millis();
    WiFiClient::stop();
    record(Stop, began);
    lastConnected = 0;
    resetConnectionTrace();
  }
  void reportSlowCalls() {
    const char *names[] = {"write", "available", "read", "connected", "stop"};
    for (uint8_t i = 0; i < OperationCount; ++i) {
      if (maximumMs[i] < 500)
        continue;
      diagnostics.log("# DRIVER ms=%lu op=%s elapsed_ms=%lu",
                      static_cast<unsigned long>(millis()), names[i],
                      static_cast<unsigned long>(maximumMs[i]));
      maximumMs[i] = 0;
    }
  }

private:
  uint8_t publishPacket[PUBLISH_PACKET_CAPACITY];
  size_t stagedBytes = 0;
  bool stagingPublish = false, stagingError = false, flushingPublish = false;
  bool progressing = false;
  bool completePublish() const {
    // This pilot emits exactly one non-retained QoS-1 PUBLISH per transaction.
    if (stagedBytes < 2 || publishPacket[0] != 0x32)
      return false;
    uint32_t remaining = 0, multiplier = 1;
    size_t offset = 1;
    for (uint8_t i = 0; i < 4; ++i) {
      if (offset >= stagedBytes)
        return false;
      const uint8_t b = publishPacket[offset++];
      remaining += (b & 127) * multiplier;
      if (!(b & 128)) {
        if (remaining != stagedBytes - offset || remaining < 5)
          return false;
        const size_t topicSize =
            (static_cast<size_t>(publishPacket[offset]) << 8) |
            publishPacket[offset + 1];
        if (!topicSize || topicSize > remaining - 4)
          return false;
        const size_t id = offset + 2 + topicSize;
        return publishPacket[id] || publishPacket[id + 1];
      }
      multiplier *= 128;
    }
    return false;
  }
  size_t writeToDriver(const uint8_t *data, size_t size) {
    progress();
    const uint32_t began = millis();
    const size_t result = WiFiClient::write(data, size);
    if (result <= size)
      wire.feed(false, data, result, millis());
    record(Write, began);
    progress();
    return result;
  }
  void progress() {
    if (!onProgress || progressing)
      return;
    progressing = true;
    onProgress();
    progressing = false;
  }
  void record(Operation operation, uint32_t began) {
    const uint32_t elapsed = static_cast<uint32_t>(millis() - began);
    if (elapsed > maximumMs[operation])
      maximumMs[operation] = elapsed;
    if (elapsed > lifetimeMaximumMs[operation])
      lifetimeMaximumMs[operation] = elapsed;
  }
};
