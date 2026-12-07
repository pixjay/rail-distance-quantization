#pragma once
#include <cmath>
namespace replay {
struct Model {
  const char *id;
  const float *w1, *b1, *w2, *b2, *w3, *b3;
  unsigned bits;
  float maxima[2], scales[2];
};
inline float quantize(float value, unsigned bits, float maximum, float scale) {
  if (bits == 32)
    return value;
  if (maximum == 0 || scale == 0)
    return 0;
  value = value < 0 ? 0 : (value > maximum ? maximum : value);
  const float code = value / scale, lower = std::floor(code),
              fraction = code - lower;
  // Exact ties to even, independent of the process rounding mode.
  const float rounded =
      lower +
      ((fraction > 0.5f || (fraction == 0.5f && std::fmod(lower, 2.0f) != 0))
           ? 1.0f
           : 0.0f);
  return rounded * scale;
}
inline float predict(const Model &model, const float *features,
                     const float *mean, const float *scale) {
  float input[52], h1[16], h2[16];
  for (unsigned i = 0; i < 52; i++)
    input[i] = (features[i] - mean[i]) / scale[i];
  for (unsigned j = 0; j < 16; j++) {
    float value = model.b1[j];
    for (unsigned i = 0; i < 52; i++)
      value += input[i] * model.w1[i * 16 + j];
    h1[j] = quantize(value > 0 ? value : 0, model.bits, model.maxima[0],
                     model.scales[0]);
  }
  for (unsigned j = 0; j < 16; j++) {
    float value = model.b2[j];
    for (unsigned i = 0; i < 16; i++)
      value += h1[i] * model.w2[i * 16 + j];
    h2[j] = quantize(value > 0 ? value : 0, model.bits, model.maxima[1],
                     model.scales[1]);
  }
  float result = model.b3[0];
  for (unsigned i = 0; i < 16; i++)
    result += h2[i] * model.w3[i];
  return result;
}
} // namespace replay
