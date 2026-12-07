#pragma once
// Portable conversion candidate only. Include generated model.h first.
// No transport, allocation, timing, or motor-control side effects.
inline float dense_speed(const float *features) {
  float normalized[52], hidden1[16], hidden2[16];
  for (int i = 0; i < 52; i++)
    normalized[i] = (features[i] - feature_mean[i]) / feature_scale[i];
  for (int j = 0; j < 16; j++) {
    float value = p1[j];
    for (int i = 0; i < 52; i++)
      value += normalized[i] * p0[i * 16 + j];
    hidden1[j] = value > 0 ? value : 0;
  }
  for (int j = 0; j < 16; j++) {
    float value = p3[j];
    for (int i = 0; i < 16; i++)
      value += hidden1[i] * p2[i * 16 + j];
    hidden2[j] = value > 0 ? value : 0;
  }
  float result = p5[0];
  for (int i = 0; i < 16; i++)
    result += hidden2[i] * p4[i];
  return result;
}
