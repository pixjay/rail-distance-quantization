#include "StageRuntime.h"
#pragma once
#include <Arduino.h>
#include <esp_timer.h>
#include <esp_heap_caps.h>
#include "Recorder.h"

namespace resourceprobe {
Recorder recorder;
TaskHandle_t workerHandle = nullptr;
uint64_t parseAt = 0, featureAt = 0, setupAt = 0;
uint32_t featureUs = 0, heapBefore = 0;
bool connectedReported = false;
uint32_t activeLoops = 0, activeLoopOverruns = 0;
uint64_t maxActiveLoopUs = 0, maxAllLoopUs = 0;
inline uint64_t now() { return uint64_t(esp_timer_get_time()); }
struct LoopTrace {
  uint64_t at;
  bool active;
  explicit LoopTrace(bool value, const char *token, unsigned windows)
      : at(now()), active(value) {
    stageprobe::tracker.begin(at, value, token, windows);
  }
  ~LoopTrace() {
    const auto finish = now();
    stageprobe::tracker.end(finish);
    const auto elapsed = finish - at;
    if (elapsed > maxAllLoopUs)
      maxAllLoopUs = elapsed;
    if (active) {
      ++activeLoops;
      if (elapsed > maxActiveLoopUs)
        maxActiveLoopUs = elapsed;
      if (elapsed >= 500000)
        ++activeLoopOverruns;
    }
  }
};
inline void resetCapture() {
  stageprobe::tracker.resetCapture();
  recorder.clear();
  activeLoops = activeLoopOverruns = 0;
  maxActiveLoopUs = 0;
}
inline void emitLoops(const char *token, uint32_t windows) {
  stageprobe::Scope stage(stageprobe::TraceOutput);
  Serial.printf(
      "LOOP,v1,%s,%lu,%lu,%llu,%lu,%llu\n", token, (unsigned long)windows,
      (unsigned long)activeLoops, (unsigned long long)maxActiveLoopUs,
      (unsigned long)activeLoopOverruns, (unsigned long long)maxAllLoopUs);
  stageprobe::maybeSummary(token);
}
inline void beginPacket() {
  recorder.begin(parseAt);
  featureUs = 0;
}
inline void featureBegin() { featureAt = now(); }
inline void featureEnd() { featureUs += uint32_t(now() - featureAt); }
struct Memory {
  uint32_t free, minimum, largest, loopStack, workerStack;
};
inline Memory memory() {
  stageprobe::Scope stage(stageprobe::Memory);
  return {uint32_t(heap_caps_get_free_size(MALLOC_CAP_8BIT)),
          uint32_t(heap_caps_get_minimum_free_size(MALLOC_CAP_8BIT)),
          uint32_t(heap_caps_get_largest_free_block(MALLOC_CAP_8BIT)),
          uint32_t(uxTaskGetStackHighWaterMark(nullptr)),
          workerHandle ? uint32_t(uxTaskGetStackHighWaterMark(workerHandle))
                       : 0};
}
inline void setupBegin() {
  setupAt = now();
  heapBefore = heap_caps_get_free_size(MALLOC_CAP_8BIT);
}
inline void setupEnd(const char *asset) {
  const auto m = memory();
  Serial.printf("INIT,v1,%s,c3_train_inference_v0.1.2,%llu,%lu,%lu,%lu,%lu,%lu,"
                "cpu_mhz=%lu\n",
                asset, (unsigned long long)(now() - setupAt),
                (unsigned long)heapBefore, (unsigned long)m.free,
                (unsigned long)m.minimum, (unsigned long)m.loopStack,
                (unsigned long)m.workerStack,
                (unsigned long)getCpuFrequencyMhz());
}
inline void connected(const char *asset) {
  if (connectedReported)
    return;
  connectedReported = true;
  Serial.printf("CONNECTED,v1,%s,%llu\n", asset,
                (unsigned long long)(now() - setupAt));
}
inline void emit(const char *token, const Window &w, uint64_t end,
                 uint64_t taken, const uint32_t models[5], uint32_t formatUs,
                 uint32_t publishUs, uint64_t published) {
  stageprobe::Scope stage(stageprobe::Telemetry);
  const uint64_t traceAt = now();
  const auto m = memory();
  Serial.printf("PERF,v1,%s,%llu,%llu,%lu,%lu,%lu,%lu,%llu,%lu,%lu,%lu,%lu,%lu,"
                "%lu,%lu,%llu,%llu,%lu,%lu,%lu,%lu,%lu,%lu\n",
                token, (unsigned long long)w.start, (unsigned long long)end,
                (unsigned long)w.packet, (unsigned long)w.readUs,
                (unsigned long)w.decodeUs, (unsigned long)w.featureUs,
                (unsigned long long)(taken - w.readyAt),
                (unsigned long)models[0], (unsigned long)models[1],
                (unsigned long)models[2], (unsigned long)models[3],
                (unsigned long)models[4], (unsigned long)formatUs,
                (unsigned long)publishUs,
                (unsigned long long)(published - w.packetAt),
                (unsigned long long)(published - w.readyAt),
                (unsigned long)m.free, (unsigned long)m.minimum,
                (unsigned long)m.largest, (unsigned long)m.loopStack,
                (unsigned long)m.workerStack, (unsigned long)recorder.faults);
  // Includes the PERF memory query/format/write; excludes this TRACE line's
  // write.
  Serial.printf("TRACE,v1,%s,%llu,%llu\n", token, (unsigned long long)w.start,
                (unsigned long long)(now() - traceAt));
}
} // namespace resourceprobe
