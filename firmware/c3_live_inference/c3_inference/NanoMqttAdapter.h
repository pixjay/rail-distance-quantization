#pragma once
#include <cstdint>
#include <cstring>
#include <limits>
#include <initializer_list>
#include <cstdio>
#include "StreamingFeatures.h"
namespace nanomqtt {
enum class Phase { Idle, Ready, Configured, Active, Ended, Invalid };
enum class Fault {
  None,
  State,
  Identity,
  Retained,
  Topic,
  Length,
  Format,
  DuplicateConflict,
  Sequence,
  Configuration,
  Reset,
  Fifo,
  Clock,
  Terminal,
  Disconnect,
  Timeout,
  Capacity
};
enum class Result { Control, Data, Duplicate, Ignored, Ended, Invalid };
struct Sample {
  uint32_t sequence, tick;
  int16_t xyz[3];
};
using SampleSink = void (*)(const Sample &, void *);
using FeatureSink = void (*)(const streamfeatures::Output &, void *);
class Adapter {
  struct Entry {
    char kind;
    uint32_t sequence;
    unsigned length;
    char payload[1729];
    bool used;
  };
  struct Fifo {
    int slot = -1;
    bool accel = false, timestamp = false, emitted = false, haveTick = false;
    int16_t xyz[3] = {};
    uint32_t tick = 0, lastTick = 0, words = 0, rows = 0;
    uint64_t spanTicks = 0;
  } fifo_;
  streamfeatures::Stream stream_;
  const char *dataTopic_, *statusTopic_;
  Phase phase_ = Phase::Idle;
  Fault fault_ = Fault::None;
  uint64_t generation_ = 0, lastReadEnd_ = 0, lastSyncEnd_ = 0;
  uint32_t duration_ = 0, denominator_ = 0, packets_ = 0, syncs_ = 0,
           lastSyncTick_ = 0;
  bool haveSync_ = false;
  char token_[33] = {}, scratch_[1729];
  char *fields_[80];
  unsigned fieldsCount_ = 0;
  Entry cache_[4] = {};
  unsigned cacheNext_ = 0;
  Sample staged_[48];
  streamfeatures::Output pending_[2];
  static bool number(const char *s, uint64_t &out) {
    if (!s || !*s)
      return false;
    out = 0;
    for (; *s; s++) {
      if (*s < '0' || *s > '9' ||
          out >
              (std::numeric_limits<uint64_t>::max() - unsigned(*s - '0')) / 10)
        return false;
      out = out * 10 + unsigned(*s - '0');
    }
    return true;
  }
  static bool tokenValid(const char *s) {
    if (!s || std::strlen(s) != 32)
      return false;
    for (unsigned i = 0; i < 32; i++)
      if (!((s[i] >= '0' && s[i] <= '9') || (s[i] >= 'a' && s[i] <= 'f')))
        return false;
    return true;
  }
  static int nibble(char c) {
    if (c >= '0' && c <= '9')
      return c - '0';
    if (c >= 'a' && c <= 'f')
      return c - 'a' + 10;
    return -1;
  }
  static bool bytes(const char *s, uint8_t *out, unsigned count) {
    if (std::strlen(s) != 2 * count)
      return false;
    for (unsigned i = 0; i < count; i++) {
      int a = nibble(s[2 * i]), b = nibble(s[2 * i + 1]);
      if (a < 0 || b < 0)
        return false;
      out[i] = uint8_t(a * 16 + b);
    }
    return true;
  }
  static uint32_t little(const uint8_t *p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) |
           (uint32_t(p[3]) << 24);
  }
  Result fail(Fault reason) {
    phase_ = Phase::Invalid;
    fault_ = reason;
    stream_.invalidate(streamfeatures::Fault::Quality);
    return Result::Invalid;
  }
  const char *value(const char *key) const {
    for (unsigned i = 2; i < fieldsCount_; i++) {
      const char *equal = std::strchr(fields_[i], '=');
      if (equal && unsigned(equal - fields_[i]) == std::strlen(key) &&
          std::strncmp(fields_[i], key, equal - fields_[i]) == 0)
        return equal + 1;
    }
    return nullptr;
  }
  bool eq(const char *key, const char *expected) const {
    const char *v = value(key);
    return v && std::strcmp(v, expected) == 0;
  }
  bool get(const char *key, uint64_t &v) const { return number(value(key), v); }
  bool kvValid() const {
    for (unsigned i = 2; i < fieldsCount_; i++) {
      const char *equal = std::strchr(fields_[i], '=');
      if (!equal || equal == fields_[i] || !equal[1] ||
          std::strchr(equal + 1, '='))
        return false;
      unsigned len = unsigned(equal - fields_[i]);
      for (unsigned j = 2; j < i; j++) {
        const char *other = std::strchr(fields_[j], '=');
        if (other && unsigned(other - fields_[j]) == len &&
            std::strncmp(fields_[i], fields_[j], len) == 0)
          return false;
      }
    }
    return true;
  }
  bool configuration() {
    static const char *required[][2] = {
        {"configuration_ok", "1"},
        {"profile", "DSO_DSOX_4g_fifo_candidate"},
        {"who", "0x6C"},
        {"address", "0x6A"},
        {"odr_nominal_hz", "104"},
        {"ctrl1_xl", "0x48"},
        {"ctrl2_g", "0x40"},
        {"ctrl3_c", "0x44"},
        {"ctrl7_g", "0x00"},
        {"ctrl8_xl", "0x00"},
        {"ctrl10_c", "0x20"},
        {"fifo_ctrl2", "0x00"},
        {"fifo_ctrl3", "0x04"},
        {"fifo_ctrl4", "0x46"},
        {"warmup_samples", "20"},
        {"timestamp_tick_nominal_us", "25"},
        {"timestamp_tick_numerator_us", "50000"},
        {"freq_fine_read_ok", "1"},
        {"clock_mode", "gyro_enabled_factory_trim"},
        {"raw_units", "counts"},
        {"protocol", "mqtt_fifo_v0.3"},
        {"firmware_revision", "mqtt_recorder_v0.1.12"},
        {"max_fifo_words_per_packet", "96"},
        {"mqtt_timeout_ms", "2000"},
        {"nina_firmware", "3.0.2"},
        {"fifo_start", "after_begin_ack"},
        {"fifo_stop", "batch_off_before_powerdown"},
        {"serial_diagnostics", "1"},
        {"acquisition_service", "network_progress"},
        {"buffer_slots", "8"},
        {"buffer_slot_words", "96"},
        {"acquisition_poll_ms", "5"},
        {"publish_write", "coalesced_driver_call"},
        {"publish_packet_capacity", "1728"},
        {"sync_protocol", "optical_edges_v0.1"},
        {"sync_pin", "LED_BUILTIN_D13"},
        {"sync_pattern", "triple_500ms_10s_mcu"},
        {"sync_counter_register", "0x40"},
        {"sync_counter_bytes", "4"},
        {"sync_buffer_slots", "16"},
        {"sync_max_bracket_ticks", "4096"}};
    if (!kvValid() ||
        fieldsCount_ != 2 + sizeof(required) / sizeof(required[0]) + 3)
      return false;
    for (const auto &pair : required)
      if (!eq(pair[0], pair[1]))
        return false;
    uint64_t raw, den;
    if (!get("freq_fine_raw", raw) || raw > 255 ||
        !get("timestamp_tick_denominator", den))
      return false;
    int fine = raw < 128 ? int(raw) : int(raw) - 256;
    const char *signedValue = value("freq_fine_signed");
    if (!signedValue)
      return false;
    bool negative = *signedValue == '-';
    uint64_t magnitude;
    if (!number(signedValue + (negative ? 1 : 0), magnitude) ||
        magnitude > 128 ||
        (negative ? -int(magnitude) : int(magnitude)) != fine)
      return false;
    char canonical[6];
    std::snprintf(canonical, sizeof(canonical), "%d", fine);
    if (std::strcmp(signedValue, canonical))
      return false;
    if (den != unsigned(2000 + 3 * fine))
      return false;
    denominator_ = uint32_t(den);
    return true;
  }
  bool word(Fifo &f, const uint8_t *w, unsigned &stagedCount) {
    unsigned parity = 0;
    for (unsigned i = 0; i < 8; i++)
      parity += (w[0] >> i) & 1;
    unsigned sensor = w[0] >> 3, slot = (w[0] >> 1) & 3;
    if (parity % 2 || (sensor != 2 && sensor != 4) ||
        (sensor == 4 && (w[5] != 0 || w[6] != 4)))
      return false;
    if (int(slot) != f.slot) {
      if (f.slot >= 0 && (!f.emitted || slot != unsigned((f.slot + 1) % 4)))
        return false;
      f.slot = int(slot);
      f.accel = f.timestamp = f.emitted = false;
    }
    if ((sensor == 2 && f.accel) || (sensor == 4 && f.timestamp))
      return false;
    if (sensor == 2) {
      f.accel = true;
      for (unsigned a = 0; a < 3; a++) {
        uint16_t u = uint16_t(w[1 + 2 * a]) | (uint16_t(w[2 + 2 * a]) << 8);
        f.xyz[a] = int16_t(u >= 32768 ? int32_t(u) - 65536 : u);
        if (f.xyz[a] >= 32760 || f.xyz[a] <= -32760)
          return false;
      }
    } else {
      f.timestamp = true;
      f.tick = little(w + 1);
    }
    f.words++;
    if (f.accel && f.timestamp) {
      if (f.haveTick && uint32_t(f.tick - f.lastTick) != 384)
        return false;
      if (f.haveTick)
        f.spanTicks += 384;
      if (stagedCount >= 48)
        return false;
      Sample &s = staged_[stagedCount++];
      s.sequence = f.rows++;
      s.tick = f.tick;
      std::memcpy(s.xyz, f.xyz, sizeof(s.xyz));
      f.lastTick = f.tick;
      f.haveTick = f.emitted = true;
    }
    return true;
  }
  bool terminal() const {
    if (fifo_.spanTicks * 500000ULL <
            uint64_t(duration_) * 1000 * denominator_ * 9 ||
        !kvValid() || !eq("ok", "1") || !eq("reason", "duration") ||
        !fifo_.haveTick || !fifo_.emitted || !haveSync_ || syncs_ % 2)
      return false;
    uint64_t packets, words, rows, readFaults, fifoFaults, bufferFaults,
        acquired, buffered, peak, syncEvents, syncAcquired, syncBuffered,
        syncFaults, level, temp;
    if (!get("packets", packets) || !get("fifo_words", words) ||
        !get("accel_words", rows) || !get("read_failures", readFaults) ||
        !get("fifo_faults", fifoFaults) ||
        !get("buffer_faults", bufferFaults) ||
        !get("acquired_fifo_words", acquired) ||
        !get("buffered_words", buffered) || !get("peak_buffered_words", peak) ||
        !get("sync_events", syncEvents) ||
        !get("sync_acquired", syncAcquired) ||
        !get("sync_buffered", syncBuffered) ||
        !get("sync_faults", syncFaults) || !get("sync_final_level", level))
      return false;
    for (const char *key : {"max_service_gap_us", "retained_commands",
                            "invalid_commands", "max_ack_wait_ms"})
      if (!get(key, temp))
        return false;
    return packets == packets_ && words == fifo_.words && rows == fifo_.rows &&
           !readFaults && !fifoFaults && !bufferFaults && acquired == words &&
           !buffered && peak <= 768 && peak <= acquired &&
           syncEvents == syncs_ && syncAcquired == syncs_ && !syncBuffered &&
           !syncFaults && !level;
  }

public:
  Adapter(const char *dataTopic, const char *statusTopic)
      : dataTopic_(dataTopic), statusTopic_(statusTopic) {}
  Phase phase() const { return phase_; }
  Fault fault() const { return fault_; }
  const streamfeatures::Stream &stream() const { return stream_; }
  uint32_t samples() const { return fifo_.rows; }
  uint32_t packets() const { return packets_; }
  uint32_t syncs() const { return syncs_; }
  bool arm(uint64_t generation, const char *token, uint32_t duration) {
    if (generation <= generation_ || !tokenValid(token) ||
        std::strcmp(token_, token) == 0 || duration < 1000 ||
        duration > 600000) {
      fail(Fault::Identity);
      return false;
    }
    stream_.invalidate(streamfeatures::Fault::Boot);
    generation_ = generation;
    std::memcpy(token_, token, 33);
    duration_ = duration;
    denominator_ = packets_ = syncs_ = 0;
    lastReadEnd_ = lastSyncEnd_ = 0;
    haveSync_ = false;
    fifo_ = Fifo();
    cacheNext_ = 0;
    for (auto &e : cache_)
      e.used = false;
    phase_ = Phase::Idle;
    fault_ = Fault::None;
    return true;
  }
  void disconnect() { fail(Fault::Disconnect); }
  void timeout() { fail(Fault::Timeout); }
  Result accept(const char *topic, const char *payload, unsigned length,
                bool retained, SampleSink sampleSink = nullptr,
                FeatureSink featureSink = nullptr, void *context = nullptr) {
    if (phase_ == Phase::Invalid)
      return Result::Invalid;
    if (retained)
      return fail(Fault::Retained);
    bool data = topic && std::strcmp(topic, dataTopic_) == 0,
         status = topic && std::strcmp(topic, statusTopic_) == 0;
    if (!data && !status)
      return fail(Fault::Topic);
    if (!payload || !length || length > 1728)
      return fail(Fault::Length);
    for (unsigned i = 0; i < length; i++)
      if (payload[i] < 32 || payload[i] > 126)
        return fail(Fault::Format);
    std::memcpy(scratch_, payload, length);
    scratch_[length] = 0;
    fieldsCount_ = 1;
    fields_[0] = scratch_;
    for (unsigned i = 0; i < length; i++)
      if (scratch_[i] == ',') {
        if (fieldsCount_ >= 80)
          return fail(Fault::Format);
        scratch_[i] = 0;
        fields_[fieldsCount_++] = scratch_ + i + 1;
      }
    const char *kind = fields_[0];
    if (std::strcmp(kind, "BOOT") == 0 || std::strcmp(kind, "BUSY") == 0)
      return fail(Fault::Reset);
    if (std::strcmp(kind, "INFO") == 0) {
      if (!status || fieldsCount_ != 5 || !tokenValid(fields_[1]) ||
          std::strcmp(fields_[2], "mqtt_recorder_v0.1.12"))
        return fail(Fault::Identity);
      if (std::strcmp(fields_[3], "idle") &&
          std::strcmp(fields_[3], "capture") &&
          std::strcmp(fields_[3], "drain") &&
          std::strcmp(fields_[3], "finished"))
        return fail(Fault::Format);
      if (std::strcmp(fields_[4], token_) &&
          !(phase_ != Phase::Active && std::strcmp(fields_[4], "NA") == 0))
        return fail(Fault::Identity);
      return Result::Ignored;
    }
    if (!generation_ || fieldsCount_ < 3 || std::strcmp(fields_[1], token_))
      return fail(Fault::Identity);
    char code = 0;
    uint64_t seq = 0;
    if (std::strcmp(kind, "READY") == 0)
      code = 'R';
    else if (std::strcmp(kind, "CONFIG") == 0)
      code = 'C';
    else if (std::strcmp(kind, "BEGIN") == 0)
      code = 'B';
    else if (std::strcmp(kind, "F") == 0)
      code = 'F';
    else if (std::strcmp(kind, "SYNC") == 0)
      code = 'S';
    else if (std::strcmp(kind, "END") == 0)
      code = 'E';
    else
      return fail(Fault::Format);
    if (data != (code == 'F'))
      return fail(Fault::Topic);
    if ((code == 'F' || code == 'S') &&
        (!number(fields_[2], seq) ||
         seq > std::numeric_limits<uint32_t>::max()))
      return fail(Fault::Format);
    for (const auto &e : cache_)
      if (e.used && e.kind == code && e.sequence == seq) {
        if (e.length == length && std::memcmp(e.payload, payload, length) == 0)
          return Result::Duplicate;
        return fail(Fault::DuplicateConflict);
      }
    if (phase_ == Phase::Ended)
      return fail(Fault::State);
    Result result = Result::Control;
    if (code == 'R') {
      if (phase_ != Phase::Idle || fieldsCount_ != 3 ||
          std::strcmp(fields_[2], "mqtt_recorder_v0.3"))
        return fail(Fault::State);
      phase_ = Phase::Ready;
    } else if (code == 'C') {
      if (phase_ != Phase::Ready || !configuration())
        return fail(Fault::Configuration);
      phase_ = Phase::Configured;
    } else if (code == 'B') {
      uint64_t duration;
      if (phase_ != Phase::Configured || fieldsCount_ != 3 || !kvValid() ||
          !get("duration_ms", duration) || duration != duration_ ||
          !stream_.begin(generation_, 50000, denominator_))
        return fail(Fault::State);
      phase_ = Phase::Active;
    } else if (code == 'F') {
      uint64_t begin, end;
      if (phase_ != Phase::Active || fieldsCount_ != 7 || seq != packets_)
        return fail(Fault::Sequence);
      if (!number(fields_[3], begin) || !number(fields_[4], end) ||
          begin < lastReadEnd_ || end < begin)
        return fail(Fault::Clock);
      uint8_t statusBytes[2];
      unsigned rawLength = std::strlen(fields_[6]);
      if (!bytes(fields_[5], statusBytes, 2) || (statusBytes[1] & 0x68) ||
          rawLength < 14 || rawLength > 1344 || rawLength % 14 ||
          (unsigned(statusBytes[0]) | ((statusBytes[1] & 3) << 8)) <
              rawLength / 14)
        return fail(Fault::Fifo);
      Fifo candidate = fifo_;
      unsigned count = 0, pendingCount = 0;
      for (unsigned offset = 0; offset < rawLength; offset += 14) {
        uint8_t w[7];
        char piece[15];
        std::memcpy(piece, fields_[6] + offset, 14);
        piece[14] = 0;
        if (!bytes(piece, w, 7) || !word(candidate, w, count))
          return fail(Fault::Fifo);
      }
      for (unsigned i = 0; i < count; i++) {
        streamfeatures::Output output;
        auto event = stream_.push(generation_, staged_[i].sequence,
                                  staged_[i].tick, staged_[i].xyz, output);
        if (event == streamfeatures::Event::Invalid)
          return fail(Fault::Fifo);
        if (output.valid) {
          if (pendingCount >= 2)
            return fail(Fault::Capacity);
          pending_[pendingCount++] = output;
        }
      }
      fifo_ = candidate;
      packets_++;
      lastReadEnd_ = end;
      if (sampleSink)
        for (unsigned i = 0; i < count; i++)
          sampleSink(staged_[i], context);
      if (featureSink)
        for (unsigned i = 0; i < pendingCount; i++)
          featureSink(pending_[i], context);
      result = Result::Data;
    } else if (code == 'S') {
      if (phase_ != Phase::Active || fieldsCount_ != 12 || seq != syncs_)
        return fail(Fault::Sequence);
      uint64_t level, clocks[6];
      uint8_t beforeBytes[4], afterBytes[4];
      if (!number(fields_[3], level) || level != (syncs_ % 2 ? 0u : 1u) ||
          !bytes(fields_[4], beforeBytes, 4) ||
          !bytes(fields_[5], afterBytes, 4))
        return fail(Fault::Format);
      for (unsigned i = 0; i < 6; i++)
        if (!number(fields_[6 + i], clocks[i]) ||
            (i && clocks[i] < clocks[i - 1]))
          return fail(Fault::Clock);
      uint32_t before = little(beforeBytes), after = little(afterBytes),
               delta = uint32_t(after - before),
               gap = uint32_t(before - lastSyncTick_);
      if (clocks[0] < lastSyncEnd_ || !delta || delta > 4096 ||
          (haveSync_ && (!gap || gap >= 0x80000000u)))
        return fail(Fault::Clock);
      lastSyncEnd_ = clocks[5];
      lastSyncTick_ = after;
      haveSync_ = true;
      syncs_++;
    } else if (code == 'E') {
      if (phase_ != Phase::Active || !terminal() || !stream_.end(generation_))
        return fail(Fault::Terminal);
      phase_ = Phase::Ended;
      result = Result::Ended;
    }
    Entry &e = cache_[cacheNext_];
    e.kind = code;
    e.sequence = uint32_t(seq);
    e.length = length;
    std::memcpy(e.payload, payload, length);
    e.payload[length] = 0;
    e.used = true;
    cacheNext_ = (cacheNext_ + 1) % 4;
    return result;
  }
};
} // namespace nanomqtt
