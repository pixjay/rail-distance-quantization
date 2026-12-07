#pragma once
#include <stdint.h>
#include <stddef.h>

// Passive MQTT 3.1.1 framing observer. Only types, packet IDs, lengths, and
// clocks are retained. CONNECT credentials and PUBLISH topics/payloads are
// skipped; bytes are never retained or changed. Handles arbitrary fragments.
struct MqttWireTrace {
  struct Event {
    uint32_t ms, length;
    uint16_t id;
    uint8_t type;
    bool incoming;
  };
  Event events[8] = {};
  uint8_t next = 0, count = 0;
  uint32_t txBytes = 0, rxBytes = 0, txPublishes = 0, rxPubacks = 0,
           parseErrors = 0;
  uint32_t lastRxMs = 0, lastAckMs = 0;
  uint16_t lastPublishId = 0, lastAckId = 0;
  struct Parser {
    uint8_t state = 0, header = 0, lengthBytes = 0;
    uint32_t length = 0, remaining = 0, index = 0;
    uint16_t topicLength = 0, id = 0;
  } tx, rx;
  void feed(bool incoming, const uint8_t *bytes, size_t size, uint32_t now) {
    if (incoming) {
      rxBytes += size;
      if (size)
        lastRxMs = now;
    } else
      txBytes += size;
    Parser &p = incoming ? rx : tx;
    for (size_t i = 0; i < size; ++i) {
      const uint8_t b = bytes[i];
      if (p.state == 0) {
        p = Parser();
        p.header = b;
        p.state = 1;
        continue;
      }
      if (p.state == 1) {
        if (p.lengthBytes >= 4) {
          ++parseErrors;
          p = Parser();
          continue;
        }
        p.length |= static_cast<uint32_t>(b & 127) << (7 * p.lengthBytes++);
        if (b & 128) {
          if (p.lengthBytes == 4) {
            ++parseErrors;
            p = Parser();
          }
          continue;
        }
        p.remaining = p.length;
        p.state = 2;
        if (!p.remaining)
          complete(p, incoming, now);
        continue;
      }
      const uint8_t type = p.header >> 4;
      if (type == 3) {
        if (p.index == 0)
          p.topicLength = static_cast<uint16_t>(b) << 8;
        else if (p.index == 1)
          p.topicLength |= b;
        else if ((p.header & 6) != 0 &&
                 p.index == static_cast<uint32_t>(p.topicLength) + 2)
          p.id = static_cast<uint16_t>(b) << 8;
        else if ((p.header & 6) != 0 &&
                 p.index == static_cast<uint32_t>(p.topicLength) + 3)
          p.id |= b;
      } else if (type == 4 || type == 5 || type == 6 || type == 7 ||
                 type == 8 || type == 9 || type == 10 || type == 11) {
        if (p.index == 0)
          p.id = static_cast<uint16_t>(b) << 8;
        else if (p.index == 1)
          p.id |= b;
      }
      ++p.index;
      if (--p.remaining == 0)
        complete(p, incoming, now);
    }
  }

private:
  void complete(Parser &p, bool incoming, uint32_t now) {
    const uint8_t type = p.header >> 4;
    events[next] = {now, p.length, p.id, type, incoming};
    next = (next + 1) % 8;
    if (count < 8)
      ++count;
    if (!incoming && type == 3) {
      lastPublishId = p.id;
      ++txPublishes;
    }
    if (incoming && type == 4 && p.length == 2) {
      lastAckId = p.id;
      lastAckMs = now;
      ++rxPubacks;
    }
    p = Parser();
  }
};
