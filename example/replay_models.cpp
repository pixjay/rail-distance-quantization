// Desktop adapter for the exact feature extractor, weights and model arithmetic
// from the train. Only embedded timing instrumentation is omitted.
#include <cstdint>
#include <iomanip>
#include <iostream>
namespace resourceprobe {
inline void featureBegin() {}
inline void featureEnd() {}
} // namespace resourceprobe
#include "../firmware/c3_live_inference/c3_inference/StreamingFeatures.h"
#include "../firmware/c3_live_inference/ReplayCore.h"
#include "../firmware/c3_live_inference/ModelAssets.h"

int main() {
  streamfeatures::Stream stream;
  // Captured sensor clock ratio, in microseconds per tick.
  if (!stream.begin(1, 50000, 2024))
    return 1;
  std::cout << std::setprecision(9);
  uint32_t sequence, tick;
  int16_t xyz[3];
  while (std::cin >> sequence >> tick >> xyz[0] >> xyz[1] >> xyz[2]) {
    streamfeatures::Output window;
    auto event = stream.push(1, sequence, tick, xyz, window);
    if (event == streamfeatures::Event::Invalid)
      return 1;
    if (!window.valid)
      continue;
    std::cout << window.startUs;
    for (const auto &model : models) {
      std::cout << ' '
                << replay::predict(model, window.features, featureMean,
                                   featureScale);
    }
    std::cout << '\n';
  }
  return std::cin.eof() && stream.end(1) ? 0 : 1;
}
