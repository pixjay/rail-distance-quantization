#pragma once
#include "NanoMqttAdapter.h"

// Single-owner transport lifecycle. Candidate timeout values, not measured
// limits.
namespace inference {
class Session {
  nanomqtt::Adapter adapter_;
  streamfeatures::Output pending_[2];
  uint32_t queuedAt_[2] = {}, started_ = 0, progress_ = 0, dataAt_ = 0,
           duration_ = 0;
  unsigned used_ = 0;
  bool connected_ = false, armed_ = false, overflow_ = false;
  static void feature(const streamfeatures::Output &value, void *context) {
    Session &s = *static_cast<Session *>(context);
    resourceprobe::recorder.queued(value.generation, value.startUs,
                                   resourceprobe::now());
    if (s.used_ == 2) {
      s.overflow_ = true;
      return;
    }
    s.pending_[s.used_] = value;
    s.queuedAt_[s.used_++] = s.receivedAt_;
  }
  uint32_t receivedAt_ = 0;
  bool running() const {
    return armed_ && adapter_.phase() != nanomqtt::Phase::Invalid &&
           adapter_.phase() != nanomqtt::Phase::Ended;
  }

public:
  static constexpr uint32_t kSetupMs = 10000, kDataGapMs = 3000,
                            kDrainMs = 15000, kOutputAgeMs = 250;
  Session(const char *data, const char *status) : adapter_(data, status) {}
  const nanomqtt::Adapter &adapter() const { return adapter_; }
  bool armed() const { return armed_; }
  unsigned pending() const { return used_; }
  void transport(bool connected) {
    if (!connected && connected_) {
      adapter_.disconnect();
      armed_ = false;
      used_ = 0;
    }
    connected_ = connected;
  }
  bool arm(uint64_t generation, const char *token, uint32_t duration,
           uint32_t now) {
    used_ = 0;
    overflow_ = false;
    armed_ = false;
    if (!connected_) {
      adapter_.disconnect();
      return false;
    }
    if (!adapter_.arm(generation, token, duration))
      return false;
    started_ = progress_ = dataAt_ = now;
    duration_ = duration;
    armed_ = true;
    return true;
  }
  void invalidate() {
    adapter_.timeout();
    armed_ = false;
    used_ = 0;
  }
  void tick(uint32_t now) {
    if (!running())
      return;
    const bool active = adapter_.phase() == nanomqtt::Phase::Active;
    if (uint32_t(now - started_) >= duration_ + kDrainMs ||
        (!active && uint32_t(now - progress_) >= kSetupMs) ||
        (active && uint32_t(now - dataAt_) >= kDataGapMs))
      invalidate();
  }
  nanomqtt::Result receive(const char *topic, const char *payload,
                           unsigned length, bool retained, uint32_t now) {
    tick(now);
    if (!connected_ || !armed_)
      return nanomqtt::Result::Ignored;
    receivedAt_ = now;
    auto before = adapter_.phase();
    auto result = adapter_.accept(topic, payload, length, retained, nullptr,
                                  feature, this);
    if (result == nanomqtt::Result::Invalid || overflow_) {
      if (overflow_)
        invalidate();
      armed_ = false;
      used_ = 0;
      return nanomqtt::Result::Invalid;
    }
    if (result == nanomqtt::Result::Control || result == nanomqtt::Result::Data)
      progress_ = now;
    if (result == nanomqtt::Result::Data ||
        (before != nanomqtt::Phase::Active &&
         adapter_.phase() == nanomqtt::Phase::Active))
      dataAt_ = now;
    return result;
  }
  bool take(streamfeatures::Output &output, uint32_t now) {
    tick(now);
    if (!connected_ || !armed_ ||
        adapter_.phase() == nanomqtt::Phase::Invalid || !used_)
      return false;
    if (uint32_t(now - queuedAt_[0]) >= kOutputAgeMs) {
      invalidate();
      return false;
    }
    output = pending_[0];
    --used_;
    if (used_) {
      pending_[0] = pending_[1];
      queuedAt_[0] = queuedAt_[1];
    }
    return true;
  }
};
} // namespace inference
