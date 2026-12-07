#pragma once
#include <cstdint>
#include <cstring>
namespace stageprobe {
enum Stage : unsigned {
  Preflight,
  Connect,
  Parse,
  Read,
  Dispatch,
  Decode,
  Prediction,
  Model,
  Format,
  TxBegin,
  TxWrite,
  TxEnd,
  StatusSerial,
  MotorService,
  MotorSerial,
  Telemetry,
  Heartbeat,
  Delay,
  TraceOutput,
  Memory,
  Count
};
enum Purpose : unsigned {
  NoPublication,
  PredictionPublication,
  LifecyclePublication,
  MotorPublication
};
constexpr uint64_t kSlowUs = 100000;
struct Record {
  uint64_t id = 0, at = 0, elapsed = 0, span[Count] = {}, worstUs = 0;
  unsigned worst = Preflight, purpose = NoPublication, bytes = 0, windows = 0;
  bool active = false;
  char token[33] = {}, kind[13] = {};
};
class Tracker {
  Record current_, ring_[8];
  unsigned used_ = 0, head_ = 0;
  uint64_t last_ = 0, ids_ = 0;
  bool running_ = false;

public:
  Stage stage = Preflight;
  Purpose purpose = NoPublication;
  uint64_t maxima[Count] = {}, sums[Count] = {}, loops = 0, slow = 0;
  uint32_t faults = 0, dropped = 0;
  void resetCapture() {
    loops = slow = 0;
    for (unsigned i = 0; i < Count; i++)
      maxima[i] = sums[i] = 0;
  }
  void begin(uint64_t at, bool active, const char *token, unsigned windows) {
    if (running_)
      ++faults;
    current_ = Record();
    current_.id = ++ids_;
    current_.at = last_ = at;
    current_.active = active;
    current_.windows = windows;
    for (unsigned i = 0; i < 32 && token[i]; i++) {
      current_.token[i] = token[i];
    }
    std::strcpy(current_.kind, "-");
    stage = Preflight;
    purpose = NoPublication;
    running_ = true;
  }
  void mark(uint64_t at, Stage next) {
    if (unsigned(next) >= Count) {
      ++faults;
      return;
    }
    if (running_) {
      if (at < last_)
        ++faults;
      else {
        const auto elapsed = at - last_;
        current_.span[stage] += elapsed;
        if (elapsed > current_.worstUs) {
          current_.worstUs = elapsed;
          current_.worst = stage;
          current_.purpose = purpose;
        }
      }
      last_ = at;
    }
    stage = next;
  }
  void tag(unsigned bytes, const char *kind) {
    current_.bytes = bytes;
    unsigned n = 0;
    while (kind[n] && kind[n] != ',' && n < 12) {
      current_.kind[n] = kind[n];
      ++n;
    }
    current_.kind[n] = 0;
  }
  void end(uint64_t at) {
    if (!running_) {
      ++faults;
      return;
    }
    mark(at, stage);
    running_ = false;
    if (at < current_.at) {
      ++faults;
      return;
    }
    current_.elapsed = at - current_.at;
    if (current_.active) {
      ++loops;
      if (current_.elapsed >= kSlowUs)
        ++slow;
      for (unsigned i = 0; i < Count; i++) {
        sums[i] += current_.span[i];
        if (current_.span[i] > maxima[i])
          maxima[i] = current_.span[i];
      }
    }
    if (current_.elapsed >= kSlowUs) {
      if (used_ == 8) {
        ++dropped;
        return;
      }
      ring_[(head_ + used_) % 8] = current_;
      ++used_;
    }
  }
  bool pop(Record &out) {
    if (!used_)
      return false;
    out = ring_[head_];
    head_ = (head_ + 1) % 8;
    --used_;
    return true;
  }
};
} // namespace stageprobe
