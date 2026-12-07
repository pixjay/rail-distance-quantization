#pragma once
// Bounded course control candidate; loaded timing qualification is separate. No
// network calls, allocation, logging or Arduino HAL.
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <limits.h>

namespace c3ir {
enum class Mode { Stopping, Idle, Armed, Queued, Driving, Fault };
inline const char *name(Mode mode) {
  switch (mode) {
  case Mode::Stopping:
    return "STOPPING";
  case Mode::Idle:
    return "IDLE";
  case Mode::Armed:
    return "ARMED";
  case Mode::Queued:
    return "QUEUED";
  case Mode::Driving:
    return "DRIVING";
  default:
    return "FAULT";
  }
}
// FWD means toward the leading Nano end. Operator reports the opposite mapping
// from the LEGO protocol's forward label. Revalidate if motor mounting changes.
inline uint16_t motorWord(bool forward, uint8_t step) {
  if (step < 1 || step > 7)
    return 0x400B;
  const uint8_t data = forward ? uint8_t(16 - step) : step;
  return uint16_t(0x4000 | (uint16_t(data) << 8) | (0xB ^ data));
}
// LEGO Single Output PWM, blue output B, channel 1: latch after ONE frame.
// Ordinary PWM levels have no receiver timeout. Host/worker leases still stop.
inline uint16_t singleWord(bool forward, uint8_t step) {
  if (step < 1 || step > 7)
    return 0x400B;
  const uint8_t data = forward ? uint8_t(16 - step) : step;
  return uint16_t(0x0500 | (uint16_t(data) << 4) | (0xA ^ data));
}
inline bool number(const char *text, uint32_t &value) {
  if (!*text)
    return false;
  value = 0;
  for (; *text; ++text) {
    if (*text < '0' || *text > '9')
      return false;
    const uint32_t digit = uint32_t(*text - '0');
    if (value > (UINT32_MAX - digit) / 10)
      return false;
    value = value * 10 + digit;
  }
  return true;
}
struct Controller {
  static constexpr uint32_t kJogMs = 200;
  Mode mode = Mode::Fault;
  char session[33] = {};
  uint32_t lastSeq = 0, event = 0, arms = 0, jogs = 0, probe = 0;
  const char *command = "BOOT";
  const char *reason = "uninitialized";
  const char *stopCause = "uninitialized";
  uint8_t step = 0, stops = 0;
  bool forward = true, healthy = false, single = false, driveSent = false;
  uint32_t reference = 0, wait = 0, armedAt = 0, driveAt = 0;
  uint32_t jogMs = kJogMs, operatorAt = 0, driveElapsedMs = 0;

  void initialize(uint32_t now, bool hardwareReady) {
    *this = Controller{};
    if (hardwareReady) {
      mode = Mode::Idle;
      stop(now, "boot");
    } else
      fault();
  }
  void fault() {
    mode = Mode::Fault;
    reason = "IR_fault_reset_required";
    ++event;
  }
  void stop(uint32_t now, const char *why) {
    reason = why;
    ++event;
    if (mode == Mode::Fault || mode == Mode::Stopping)
      return;
    stopCause = why;
    if (mode == Mode::Driving)
      driveElapsedMs = uint32_t(now - driveAt);
    mode = Mode::Stopping;
    stops = 0;
    reference = now;
    wait = 0;
  }
  void newSession(const char *id, uint32_t now) {
    memcpy(session, id, 32);
    session[32] = '\0';
    lastSeq = 0;
    command = "SESSION";
    healthy = false;
    stop(now, "new_session");
  }
  void message(const char *bytes, size_t length, uint32_t now) {
    if (length == 6 && memcmp(bytes, "STATUS", 6) == 0) {
      ++event;
      return;
    }
    if (length == 4 && memcmp(bytes, "STOP", 4) == 0) {
      command = "STOP";
      stop(now, "explicit_stop");
      return;
    }
    if (!length || length > 127) {
      stop(now, "malformed");
      return;
    }
    char text[128];
    memcpy(text, bytes, length);
    text[length] = '\0';
    char *fields[7] = {text};
    size_t count = 1;
    for (size_t i = 0; i < length; ++i) {
      if (text[i] < 32 || text[i] > 126) {
        stop(now, "malformed");
        return;
      }
      if (text[i] == ' ') {
        if (!i || text[i - 1] == '\0' || i + 1 == length || count == 7) {
          stop(now, "malformed");
          return;
        }
        text[i] = '\0';
        fields[count++] = text + i + 1;
      }
    }
    if (strcmp(fields[0], "PING") == 0 && count == 2) {
      uint32_t token = 0;
      if (!number(fields[1], token)) {
        stop(now, "bad_probe");
        return;
      }
      probe = token;
      ++event;
      return; // Read-only; never renew the operator lease.
    }
    const bool arm = strcmp(fields[0], "ARM") == 0 && count == 4;
    const bool jog =
        strcmp(fields[0], "JOG") == 0 && (count == 6 || count == 7);
    const bool run = strcmp(fields[0], "RUN") == 0 && count == 7;
    const bool keep = strcmp(fields[0], "KEEP") == 0 && count == 4;
    if (!arm && !jog && !run && !keep) {
      stop(now, "malformed");
      return;
    }
    uint32_t seq = 0, expires = 0;
    if (strlen(fields[1]) != 32 || !session[0] ||
        strcmp(fields[1], session) != 0 || !number(fields[2], seq) ||
        !number(fields[3], expires)) {
      stop(now, "bad_session_or_number");
      return;
    }
    const uint32_t future = uint32_t(expires - now);
    if (!healthy || !future || future > 2000 || !seq || seq <= lastSeq) {
      stop(now, "offline_expired_or_replay");
      return;
    }
    lastSeq = seq;
    if (keep && (mode == Mode::Queued || mode == Mode::Driving)) {
      operatorAt = now;
      command = "KEEP";
      reason = "operator_keep";
      ++event;
      return;
    }
    if (keep && (mode == Mode::Stopping || mode == Mode::Idle)) {
      ++event;
      return; // An in-flight heartbeat never restarts a stopped pulse.
    }
    if (arm && mode == Mode::Idle) {
      mode = Mode::Armed;
      armedAt = now;
      command = "ARM";
      reason = "armed_one_jog";
      ++arms;
      ++event;
      return;
    }
    if ((jog || run) && mode == Mode::Armed && uint32_t(now - armedAt) < 2000) {
      uint32_t level = 0, duration = kJogMs;
      if ((strcmp(fields[4], "FWD") != 0 && strcmp(fields[4], "REV") != 0) ||
          strlen(fields[5]) != 1 || !number(fields[5], level) || level < 1 ||
          level > 7) {
        stop(now, "bad_direction_or_step");
        return;
      }
      if (count == 7 && (!number(fields[6], duration) ||
                         (run ? (duration < 200 || duration > 30000)
                              : (duration != 200 && duration != 2000)))) {
        stop(now, "bad_duration");
        return;
      }
      step = uint8_t(level);
      forward = strcmp(fields[4], "FWD") == 0;
      single = run;
      driveSent = false;
      jogMs = duration;
      operatorAt = now;
      driveElapsedMs = 0;
      mode = Mode::Queued;
      reference = now;
      wait = 48;
      command = run ? "RUN" : "JOG";
      reason = "jog_queued";
      ++jogs;
      ++event;
      return;
    }
    stop(now, "invalid_state");
  }
  template <class Send> void tick(uint32_t now, bool linkHealthy, Send send) {
    const bool lost = healthy && !linkHealthy;
    healthy = linkHealthy;
    if (lost || (!healthy && (mode == Mode::Armed || mode == Mode::Queued ||
                              mode == Mode::Driving)))
      stop(now, "link_or_worker_lost");
    if (mode == Mode::Armed && uint32_t(now - armedAt) >= 2000)
      stop(now, "arm_expired");
    if ((mode == Mode::Queued || mode == Mode::Driving) &&
        uint32_t(now - operatorAt) >= 300)
      stop(now, "operator_lease_lost");
    if (mode == Mode::Queued && uint32_t(now - reference) >= 300)
      stop(now, "stale_start");
    if (mode == Mode::Driving && uint32_t(now - driveAt) >= jogMs)
      stop(now, "duration");
    if (uint32_t(now - reference) < wait)
      return;
    if (mode == Mode::Queued || mode == Mode::Driving) {
      if (mode == Mode::Queued) {
        driveAt = now;
        mode = Mode::Driving;
        reason = "driving";
        ++event;
      }
      // Never refresh RUN drive: a later manual remote STOP must stay stopped.
      // No retry if this one frame is missed; the host records an attempted
      // run.
      if (!single || !driveSent) {
        if (!send(single ? singleWord(forward, step)
                         : motorWord(forward, step))) {
          fault();
          return;
        }
        driveSent = true;
      }
      reference = now;
      wait = 80;
    } else if (mode == Mode::Stopping) {
      if (!send(0x400B)) {
        fault();
        return;
      }
      ++stops;
      reference = now;
      wait = stops <= 2 ? 80 : 128;
      ++event;
      if (stops == 5) {
        mode = Mode::Idle;
        reason = "stop_tx_done_unverified";
      }
    }
  }
};
} // namespace c3ir
