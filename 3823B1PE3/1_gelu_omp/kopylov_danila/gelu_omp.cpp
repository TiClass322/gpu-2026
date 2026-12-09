#include "gelu_omp.h"

#include <cmath>
#include <cstddef>
#include <omp.h>

namespace {

constexpr float C1 = -1.5957691216057308f;
constexpr float C2 = -0.07135481627260025f;

inline float GeluEval(float x) {
    const float z = x * (C1 + C2 * x * x);
    if (z > 88.0f) return 0.0f;
    if (z < -88.0f) return x;
    return x / (1.0f + std::exp(z));
}

}

std::vector<float> GeluOMP(const std::vector<float>& input) {
    if (input.empty()) {
        return {};
    }

    const std::ptrdiff_t n = static_cast<std::ptrdiff_t>(input.size());
    const std::ptrdiff_t n4 = n & ~static_cast<std::ptrdiff_t>(3);
    const float* in = input.data();
    std::vector<float> result(input.size());
    float* out = result.data();

#pragma omp parallel for schedule(static)
    for (std::ptrdiff_t i = 0; i < n4; i += 4) {
        out[i] = GeluEval(in[i]);
        out[i + 1] = GeluEval(in[i + 1]);
        out[i + 2] = GeluEval(in[i + 2]);
        out[i + 3] = GeluEval(in[i + 3]);
    }

    for (std::ptrdiff_t i = n4; i < n; ++i) {
        out[i] = GeluEval(in[i]);
    }

    return result;
}
