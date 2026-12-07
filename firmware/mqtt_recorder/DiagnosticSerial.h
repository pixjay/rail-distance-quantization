#pragma once
#include <Arduino.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>

// Best effort: fixed storage, whole-line admission, one <=48-byte USB write
// per 10 ms. SAMD USB writes can still wait inside the core; no hard bound is
// claimed. DTR avoids Serial's operator bool(), which adds a 10 ms delay.
class DiagnosticSerial {
public:
  uint32_t droppedLines = 0, writeFailures = 0, maxWriteMs = 0;
  void log(const char *format, ...) {
    va_list args;
    va_start(args, format);
    enqueue(false, format, args);
    va_end(args);
  }
  void critical(const char *format, ...) {
    va_list args;
    va_start(args, format);
    enqueue(true, format, args);
    va_end(args);
  }

private:
  void enqueue(bool critical, const char *format, va_list args) {
    char line[384];
    const int n = vsnprintf(line, sizeof(line), format, args);
    const size_t reserve =
        critical ? 0 : 384; // Space for STOP/ENDED during a burst.
    if (n < 0 || static_cast<size_t>(n) >= sizeof(line) - 1 ||
        static_cast<size_t>(n) + 1 + reserve > sizeof(queue) - used) {
      ++droppedLines;
      return;
    }
    for (int i = 0; i < n; ++i)
      push(line[i]);
    push('\n');
  }

public:
  void pump() {
    const uint32_t now = millis();
    if (!used || !Serial.dtr() || static_cast<uint32_t>(now - lastPump) < 10)
      return;
    lastPump = now;
    const int space = Serial.availableForWrite();
    if (space <= 0)
      return;
    size_t n = used < 48 ? used : 48;
    if (n > static_cast<size_t>(space))
      n = space;
    if (n > sizeof(queue) - head)
      n = sizeof(queue) - head;
    const uint32_t began = millis();
    const size_t written =
        Serial.write(reinterpret_cast<const uint8_t *>(queue + head), n);
    const uint32_t elapsed = static_cast<uint32_t>(millis() - began);
    if (elapsed > maxWriteMs)
      maxWriteMs = elapsed;
    if (written > n) {
      ++writeFailures;
      head = used = 0;
      return;
    }
    if (written != n)
      ++writeFailures;
    head = (head + written) % sizeof(queue);
    used -= written;
  }
  size_t pending() const { return used; }

private:
  char queue[2048] = {};
  size_t head = 0, used = 0;
  uint32_t lastPump = 0;
  void push(char c) {
    queue[(head + used) % sizeof(queue)] = c;
    ++used;
  }
};
extern DiagnosticSerial diagnostics;
