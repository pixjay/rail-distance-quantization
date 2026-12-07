#pragma once
#include "InferenceSession.h"
namespace inference {
class ArmControl {
  Session &session_;
  char boot_[33], token_[33] = {};
  uint32_t sequence_ = 0;
  static bool number(const char *s, uint32_t &n) {
    n = 0;
    if (!*s)
      return false;
    for (; *s; s++) {
      if (*s < '0' || *s > '9' || n > (UINT32_MAX - unsigned(*s - '0')) / 10)
        return false;
      n = n * 10 + unsigned(*s - '0');
    }
    return true;
  }

public:
  ArmControl(Session &session, const char *boot) : session_(session) {
    std::memcpy(boot_, boot, 33);
  }
  const char *token() const { return token_; }
  uint32_t sequence() const { return sequence_; }
  bool command(const char *payload, unsigned length, bool retained,
               uint32_t now) {
    if (retained || !payload || !length || length > 100) {
      session_.invalidate();
      return false;
    }
    char text[101];
    std::memcpy(text, payload, length);
    text[length] = 0;
    for (unsigned i = 0; i < length; i++)
      if (text[i] < 32 || text[i] > 126) {
        session_.invalidate();
        return false;
      }
    char *fields[4] = {text};
    unsigned count = 1;
    for (unsigned i = 0; i < length; i++)
      if (text[i] == ',') {
        if (count == 4) {
          session_.invalidate();
          return false;
        }
        text[i] = 0;
        fields[count++] = text + i + 1;
      }
    uint32_t sequence, duration;
    if (count != 4 || std::strcmp(fields[0], "ARM") ||
        std::strcmp(fields[1], boot_) || !number(fields[2], sequence) ||
        sequence <= sequence_ || !number(fields[3], duration) ||
        duration < 1000 || duration > 600000) {
      session_.invalidate();
      return false;
    }
    if (session_.armed() &&
        session_.adapter().phase() != nanomqtt::Phase::Ended) {
      session_.invalidate();
      return false;
    }
    // Consume sequence even if arming fails. Boot randomness + sequence
    // prevents token reuse.
    sequence_ = sequence;
    std::memcpy(token_, boot_, 24);
    std::snprintf(token_ + 24, 9, "%08lx",
                  static_cast<unsigned long>(sequence));
    return session_.arm(sequence, token_, duration, now);
  }
};
} // namespace inference
