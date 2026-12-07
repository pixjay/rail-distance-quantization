#pragma once
#include <cstdint>
#include <cstring>
#include <limits>
#include "../c3_raw_replay/RawFeatures.h"

namespace streamfeatures {
enum class Event { Accepted, Duplicate, Output, Invalid };
enum class State { Idle, Calibrating, Warming, Ready, Ended, Invalid };
enum class Fault {
  None,
  Identity,
  Clock,
  Sequence,
  Conflict,
  OldSample,
  Timestamp,
  Quality,
  Saturation,
  Capacity,
  History,
  Disconnect,
  Timeout,
  Boot
};
struct Output {
  bool valid = false;
  uint64_t generation = 0, startUs = 0, endUs = 0;
  float features[52] = {};
  uint32_t bounds[8] = {};
};
class Stream {
  struct Recent {
    uint32_t sequence, tick;
    int16_t xyz[3];
  };
  rawreplay::Sample buffer_[64];
  Recent recent_[64];
  float history_[4][13] = {}, bias_[3] = {};
  uint32_t historyLo_[4] = {}, historyHi_[4] = {};
  unsigned used_ = 0, historyCount_ = 0, recentCount_ = 0, recentNext_ = 0,
           calibrationCount_ = 0;
  uint32_t nextSequence_ = 0, previousTick_ = 0, windowLo_ = 0,
           denominator_ = 0;
  uint64_t generation_ = 0, firstTick_ = 0, tick_ = 0, startUs_ = 0;
  bool haveSample_ = false, calibrated_ = false;
  State state_ = State::Idle;
  Fault fault_ = Fault::None;
  void clearPending() {
    used_ = historyCount_ = recentCount_ = recentNext_ = 0;
    calibrated_ = false;
    calibrationCount_ = 0;
    bias_[0] = bias_[1] = bias_[2] = 0;
  }
  bool finishWindow(Output &out) {
    if (used_ < 2) {
      invalidate(Fault::History);
      return false;
    }
    for (unsigned h = 3; h > 0; h--) {
      std::memcpy(history_[h], history_[h - 1], sizeof(history_[h]));
      historyLo_[h] = historyLo_[h - 1];
      historyHi_[h] = historyHi_[h - 1];
    }
    rawreplay::Capture c = {buffer_, used_, 50000, denominator_};
    resourceprobe::featureBegin();
    const bool featureOk = rawreplay::features(c, 0, used_, bias_, history_[0]);
    resourceprobe::featureEnd();
    if (!featureOk) {
      invalidate(Fault::History);
      return false;
    }
    historyLo_[0] = windowLo_;
    historyHi_[0] = windowLo_ + used_;
    if (historyCount_ < 4)
      historyCount_++;
    if (historyCount_ == 4) {
      out.valid = true;
      out.generation = generation_;
      out.startUs = startUs_;
      out.endUs = startUs_ + 500000;
      for (unsigned h = 0; h < 4; h++) {
        std::memcpy(out.features + 13 * h, history_[h], sizeof(history_[h]));
        out.bounds[2 * h] = historyLo_[h];
        out.bounds[2 * h + 1] = historyHi_[h];
      }
      state_ = State::Ready;
    }
    used_ = 0;
    startUs_ += 500000;
    return true;
  }

public:
  State state() const { return state_; }
  Fault fault() const { return fault_; }
  unsigned calibrationCount() const { return calibrationCount_; }
  const float *bias() const { return bias_; }
  uint64_t generation() const { return generation_; }
  void invalidate(Fault reason) {
    clearPending();
    state_ = State::Invalid;
    fault_ = reason;
  }
  void disconnect() { invalidate(Fault::Disconnect); }
  bool begin(uint64_t generation, uint32_t numerator, uint32_t denominator) {
    if (!generation || generation <= generation_) {
      invalidate(Fault::Identity);
      return false;
    }
    if (numerator != 50000 || denominator < 1616 || denominator > 2381 ||
        (int(denominator) - 2000) % 3 != 0) {
      invalidate(Fault::Clock);
      return false;
    }
    clearPending();
    generation_ = generation;
    denominator_ = denominator;
    nextSequence_ = previousTick_ = 0;
    firstTick_ = tick_ = startUs_ = 0;
    haveSample_ = false;
    fault_ = Fault::None;
    state_ = State::Calibrating;
    return true;
  }
  bool end(uint64_t generation) {
    if (generation != generation_ || state_ == State::Invalid ||
        state_ == State::Idle || state_ == State::Ended) {
      invalidate(Fault::Identity);
      return false;
    }
    clearPending();
    state_ = State::Ended;
    return true;
  }
  Event push(uint64_t generation, uint32_t sequence, uint32_t tick,
             const int16_t xyz[3], Output &out, bool quality = true) {
    out.valid = false;
    if (state_ == State::Idle || state_ == State::Invalid ||
        state_ == State::Ended)
      return Event::Invalid;
    if (generation != generation_) {
      invalidate(Fault::Identity);
      return Event::Invalid;
    }
    if (!quality) {
      invalidate(Fault::Quality);
      return Event::Invalid;
    }
    for (unsigned a = 0; a < 3; a++)
      if (xyz[a] >= 32760 || xyz[a] <= -32760) {
        invalidate(Fault::Saturation);
        return Event::Invalid;
      }
    if (sequence < nextSequence_) {
      for (unsigned i = 0; i < recentCount_; i++)
        if (recent_[i].sequence == sequence) {
          if (recent_[i].tick == tick &&
              std::memcmp(recent_[i].xyz, xyz, sizeof(recent_[i].xyz)) == 0)
            return Event::Duplicate;
          invalidate(Fault::Conflict);
          return Event::Invalid;
        }
      invalidate(Fault::OldSample);
      return Event::Invalid;
    }
    if (sequence != nextSequence_ ||
        sequence == std::numeric_limits<uint32_t>::max()) {
      invalidate(Fault::Sequence);
      return Event::Invalid;
    }
    if (!haveSample_) {
      firstTick_ = tick_ = tick;
      haveSample_ = true;
    } else {
      uint32_t delta = uint32_t(tick - previousTick_);
      if (delta != 384) {
        invalidate(Fault::Timestamp);
        return Event::Invalid;
      }
      tick_ += delta;
    }
    previousTick_ = tick;
    if (tick_ > std::numeric_limits<uint64_t>::max() / 50000) {
      invalidate(Fault::Clock);
      return Event::Invalid;
    }
    Recent &recent = recent_[recentNext_];
    recent.sequence = sequence;
    recent.tick = tick;
    std::memcpy(recent.xyz, xyz, sizeof(recent.xyz));
    recentNext_ = (recentNext_ + 1) % 64;
    if (recentCount_ < 64)
      recentCount_++;
    nextSequence_++;
    uint64_t elapsed = (tick_ - firstTick_) * 50000;
    if (!calibrated_) {
      if (elapsed >= 2000000ULL * denominator_ &&
          elapsed < 7000000ULL * denominator_) {
        for (unsigned a = 0; a < 3; a++)
          bias_[a] += xyz[a];
        calibrationCount_++;
      }
      if (elapsed < 7000000ULL * denominator_)
        return Event::Accepted;
      if (calibrationCount_ < 2) {
        invalidate(Fault::History);
        return Event::Invalid;
      }
      for (unsigned a = 0; a < 3; a++)
        bias_[a] /= calibrationCount_;
      calibrated_ = true;
      state_ = State::Warming;
      uint64_t calibrationEnd = firstTick_ * 50000 + 7000000ULL * denominator_,
               width = 500000ULL * denominator_;
      startUs_ = ((calibrationEnd + width - 1) / width) * 500000;
    }
    const uint64_t time = tick_ * 50000;
    if (time < startUs_ * denominator_)
      return Event::Accepted;
    if (time >= (startUs_ + 500000) * denominator_)
      if (!finishWindow(out))
        return Event::Invalid;
    if (used_ >= 64) {
      out.valid = false;
      invalidate(Fault::Capacity);
      return Event::Invalid;
    }
    if (used_ == 0)
      windowLo_ = sequence;
    buffer_[used_].tick = tick;
    std::memcpy(buffer_[used_].xyz, xyz, sizeof(buffer_[used_].xyz));
    used_++;
    return out.valid ? Event::Output : Event::Accepted;
  }
};
} // namespace streamfeatures
