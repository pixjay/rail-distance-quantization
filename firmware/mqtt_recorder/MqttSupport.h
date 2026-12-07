#pragma once
#include <stddef.h>
#include <stdint.h>

// SAMD's newlib-nano printf does not support %llu. Preserve all 64 bits
// using decimal text, then pass that text to snprintf with %s.
inline const char *decimal64(uint64_t value, char (&buffer)[21]) {
  size_t position = sizeof(buffer) - 1;
  buffer[position] = '\0';
  do {
    buffer[--position] = static_cast<char>('0' + value % 10);
    value /= 10;
  } while (value);
  return buffer + position;
}

// Call more often than once per full 32-bit micros() wrap.
struct Clock64 {
  uint32_t previous = 0;
  uint64_t elapsed = 0;
  uint64_t update(uint32_t now) {
    elapsed += static_cast<uint32_t>(now - previous);
    previous = now;
    return elapsed;
  }
};

template <typename Bus>
bool checkedRead(Bus &bus, uint8_t address, uint8_t reg, uint8_t *output,
                 uint8_t count) {
  bus.beginTransmission(address);
  bus.write(reg);
  if (bus.endTransmission(false) != 0)
    return false;
  if (bus.requestFrom(address, count) != count) {
    while (bus.available())
      bus.read();
    return false;
  }
  for (uint8_t i = 0; i < count; ++i) {
    if (!bus.available())
      return false;
    const int value = bus.read();
    if (value < 0)
      return false;
    output[i] = static_cast<uint8_t>(value);
  }
  return true;
}
