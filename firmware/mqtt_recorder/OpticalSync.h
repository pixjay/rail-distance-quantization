#pragma once
#include <stdint.h>

// Schedule in MCU milliseconds only. Actual edges carry sensor/MCU brackets.
inline uint32_t syncDeadlineMs(uint32_t index) {
  const uint16_t offsets[] = {2000, 2500, 3000, 3500, 4000, 4500};
  return (index / 6) * 10000UL + offsets[index % 6];
}
struct OpticalSyncEvent {
  uint64_t
      clocks[6]; // before-read start/end, GPIO start/end, after-read start/end
  uint32_t sequence;
  uint8_t before[4], after[4];
  bool high;
};
inline uint32_t syncTicks(const uint8_t *bytes) {
  return static_cast<uint32_t>(bytes[0]) |
         (static_cast<uint32_t>(bytes[1]) << 8) |
         (static_cast<uint32_t>(bytes[2]) << 16) |
         (static_cast<uint32_t>(bytes[3]) << 24);
}
inline void syncHex(const uint8_t *bytes, char *text) {
  const char hex[] = "0123456789abcdef";
  for (uint8_t i = 0; i < 4; ++i) {
    text[i * 2] = hex[bytes[i] >> 4];
    text[i * 2 + 1] = hex[bytes[i] & 15];
  }
  text[8] = 0;
}
