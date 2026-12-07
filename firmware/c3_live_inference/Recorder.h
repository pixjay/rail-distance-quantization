#pragma once
#include <cstdint>

// Two entries match the unchanged inference::Session pending capacity.
// Durations are local C3 observations, not sensor-to-subscriber latency.
namespace resourceprobe {
struct Window {
  uint64_t generation = 0, start = 0, packetAt = 0, readyAt = 0;
  uint32_t packet = 0, readUs = 0, decodeUs = 0, featureUs = 0;
  bool used = false;
};
class Recorder {
  Window pending_[2];
  uint64_t packetAt_ = 0, readAt_ = 0, decodeAt_ = 0;
  uint32_t packet_ = 0;

public:
  uint32_t faults = 0;
  void clear() {
    for (auto &p : pending_)
      p = Window();
  }
  void begin(uint64_t now) {
    packetAt_ = readAt_ = decodeAt_ = now;
    ++packet_;
  }
  void readDone(uint64_t now) { readAt_ = now; }
  void decodeBegin(uint64_t now) { decodeAt_ = now; }
  bool queued(uint64_t generation, uint64_t start, uint64_t now) {
    for (const auto &p : pending_)
      if (p.used && p.generation == generation && p.start == start) {
        ++faults;
        return false;
      }
    for (auto &p : pending_)
      if (!p.used) {
        p = Window();
        p.used = true;
        p.generation = generation;
        p.start = start;
        p.packet = packet_;
        p.packetAt = packetAt_;
        p.readyAt = now;
        p.readUs = uint32_t(readAt_ - packetAt_);
        return true;
      }
    ++faults;
    return false;
  }
  void decodeDone(uint64_t now, uint32_t featureUs) {
    for (auto &p : pending_)
      if (p.used && p.packet == packet_) {
        p.decodeUs = uint32_t(now - decodeAt_);
        p.featureUs = featureUs;
      }
  }
  bool take(uint64_t generation, uint64_t start, Window &out) {
    for (auto &p : pending_)
      if (p.used && p.generation == generation && p.start == start) {
        out = p;
        p = Window();
        return true;
      }
    ++faults;
    return false;
  }
};
} // namespace resourceprobe
