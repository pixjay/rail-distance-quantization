#pragma once
#include <cstdint>
#include <cmath>
namespace rawreplay {
struct Sample {
  uint32_t tick;
  int16_t xyz[3];
};
struct Capture {
  const Sample *samples;
  unsigned count;
  uint32_t numerator, denominator;
};
struct Window {
  unsigned capture;
  uint32_t startUs;
};
inline bool valid(const Capture &c) {
  if (c.count < 2 || !c.numerator || !c.denominator)
    return false;
  for (unsigned i = 1; i < c.count; i++)
    if (c.samples[i].tick <= c.samples[i - 1].tick ||
        c.samples[i].tick - c.samples[i - 1].tick != 384)
      return false;
  return true;
}
inline unsigned lower(const Capture &c, uint64_t us) {
  unsigned lo = 0, hi = c.count;
  while (lo < hi) {
    unsigned mid = lo + (hi - lo) / 2;
    if (uint64_t(c.samples[mid].tick) * c.numerator < us * c.denominator)
      lo = mid + 1;
    else
      hi = mid;
  }
  return lo;
}
inline bool calibrate(const Capture &c, float bias[3], unsigned &count) {
  if (!valid(c))
    return false;
  bias[0] = bias[1] = bias[2] = 0;
  count = 0;
  for (unsigned i = 0; i < c.count; i++) {
    const uint64_t delta =
        uint64_t(c.samples[i].tick - c.samples[0].tick) * c.numerator;
    if (delta >= 2000000ULL * c.denominator &&
        delta < 7000000ULL * c.denominator) {
      for (unsigned axis = 0; axis < 3; axis++)
        bias[axis] += c.samples[i].xyz[axis];
      count++;
    }
  }
  if (count < 2 ||
      uint64_t(c.samples[c.count - 1].tick - c.samples[0].tick) * c.numerator <
          7000000ULL * c.denominator)
    return false;
  for (unsigned axis = 0; axis < 3; axis++)
    bias[axis] /= count;
  return true;
}
inline bool features(const Capture &c, unsigned lo, unsigned hi,
                     const float bias[3], float output[13]) {
  if (hi > c.count || hi <= lo + 1)
    return false;
  float mean[3] = {}, energy[3] = {}, difference[3] = {}, lag[3] = {};
  for (unsigned i = lo; i < hi; i++)
    for (unsigned a = 0; a < 3; a++)
      mean[a] += c.samples[i].xyz[a];
  for (unsigned a = 0; a < 3; a++)
    mean[a] /= hi - lo;
  for (unsigned i = lo; i < hi; i++)
    for (unsigned a = 0; a < 3; a++) {
      float centered = float(c.samples[i].xyz[a]) - mean[a];
      energy[a] += centered * centered;
      if (i + 1 < hi) {
        float next = float(c.samples[i + 1].xyz[a]) - mean[a];
        lag[a] += centered * next;
        float delta = float(c.samples[i + 1].xyz[a]) - c.samples[i].xyz[a];
        difference[a] += delta * delta;
      }
    }
  float vector = 0;
  for (unsigned a = 0; a < 3; a++) {
    output[a] = mean[a] - bias[a];
    output[3 + a] = std::sqrt(energy[a] / (hi - lo));
    output[6 + a] = std::sqrt(difference[a] / (hi - lo - 1));
    output[9 + a] = energy[a] > 0 ? lag[a] / energy[a] : 0;
    vector += output[3 + a] * output[3 + a];
  }
  output[12] = std::sqrt(vector);
  return true;
}
inline bool context(const Capture &c, uint32_t startUs, const float bias[3],
                    float out[52], unsigned bounds[8]) {
  if (c.count < 2 || startUs < 1500000 ||
      uint64_t(c.samples[0].tick) * c.numerator + 7000000ULL * c.denominator >
          uint64_t(startUs - 1500000) * c.denominator)
    return false;
  for (unsigned lag = 0; lag < 4; lag++) {
    uint64_t start = uint64_t(startUs) - lag * 500000ULL, end = start + 500000;
    if (uint64_t(c.samples[c.count - 1].tick) * c.numerator <
        end * c.denominator)
      return false;
    unsigned lo = lower(c, start), hi = lower(c, end);
    bounds[2 * lag] = lo;
    bounds[2 * lag + 1] = hi;
    if (!features(c, lo, hi, bias, out + 13 * lag))
      return false;
  }
  return true;
}
} // namespace rawreplay
