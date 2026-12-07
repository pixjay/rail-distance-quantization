#pragma once
#include <Arduino.h>
#include <esp_timer.h>
#include "Stages.h"
namespace stageprobe {
Tracker tracker;
char line[1024];
Record printed;
inline uint64_t now() { return uint64_t(esp_timer_get_time()); }
struct Scope {
  Stage previous;
  explicit Scope(Stage value) : previous(tracker.stage) {
    tracker.mark(now(), value);
  }
  ~Scope() { tracker.mark(now(), previous); }
};
struct Publication {
  Purpose previous;
  explicit Publication(Purpose value) : previous(tracker.purpose) {
    tracker.purpose = value;
  }
  ~Publication() { tracker.purpose = previous; }
};
inline bool flush() {
  Scope scope(TraceOutput);
  if (!tracker.pop(printed))
    return false;
  auto &r = printed;
  int used = snprintf(
      line, sizeof(line), "SLOW,v1,%s,%llu,%llu,%llu,%u,%u,%u,%s,%u,%u,%llu,%u",
      r.token, (unsigned long long)r.id, (unsigned long long)r.at,
      (unsigned long long)r.elapsed, r.active ? 1 : 0, r.windows, r.bytes,
      r.kind, r.worst, r.purpose, (unsigned long long)r.worstUs,
      unsigned(Count));
  for (unsigned i = 0; i < Count && used > 0 && used < int(sizeof(line)); i++)
    used += snprintf(line + used, sizeof(line) - used, ",%llu",
                     (unsigned long long)r.span[i]);
  if (used < 0 || used >= int(sizeof(line))) {
    ++tracker.faults;
    return true;
  }
  Serial.println(line);
  return true;
}
inline void summary(const char *token) {
  Scope scope(TraceOutput);
  int used = snprintf(line, sizeof(line), "STAGES,v1,%s,%llu,%lu,%lu,%u", token,
                      (unsigned long long)tracker.loops,
                      (unsigned long)tracker.dropped,
                      (unsigned long)tracker.faults, unsigned(Count));
  for (unsigned group = 0; group < 2; group++)
    for (unsigned i = 0; i < Count && used > 0 && used < int(sizeof(line)); i++)
      used += snprintf(
          line + used, sizeof(line) - used, ",%llu",
          (unsigned long long)(group ? tracker.sums[i] : tracker.maxima[i]));
  if (used < 0 || used >= int(sizeof(line))) {
    ++tracker.faults;
    return;
  }
  Serial.println(line);
}
inline void maybeSummary(const char *token) {
  static char previous[33] = {};
  static uint64_t last = 0;
  if (!token || strlen(token) != 32)
    return;
  const auto at = now();
  if (strcmp(previous, token) != 0 || at - last >= 5000000) {
    std::memcpy(previous, token, 32);
    last = at;
    summary(token);
  }
}
inline void finish(const char *token) {
  for (unsigned i = 0; i < 8; i++)
    if (!flush())
      break;
  summary(token);
  Scope scope(TraceOutput);
  Serial.printf("STAGEEND,v1,%s,%llu,%llu,%lu,%lu\n", token,
                (unsigned long long)tracker.loops,
                (unsigned long long)tracker.slow,
                (unsigned long)tracker.dropped, (unsigned long)tracker.faults);
}
} // namespace stageprobe
