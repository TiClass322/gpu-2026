#include "gelu_omp.h"

#include <cmath>
#include <cstddef>

// GELU(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
//
// Используем тождество: 0.5 * (1 + tanh(z)) = 1 / (1 + exp(-2z)),
// поэтому GELU(x) = x / (1 + exp(-2z)), z = sqrt(2/pi) * (x + 0.044715 * x^3).
// Это заменяет tanh на одну exp и одно деление, что быстрее и хорошо векторизуется.

std::vector<float> GeluOMP(const std::vector<float>& input) {
    const std::size_t n = input.size();
    std::vector<float> result(n);

    const float* in = input.data();
    float* out = result.data();

    // sqrt(2/pi) * 2  (множитель -2z объединён с константой)
    const float k0 = -2.0f * 0.7978845608028654f;   // -2 * sqrt(2/pi)
    const float k1 = k0 * 0.044715f;                // -2 * sqrt(2/pi) * 0.044715

    const long long size = static_cast<long long>(n);

#pragma omp parallel for simd schedule(static)
    for (long long i = 0; i < size; ++i) {
        const float x = in[i];
        const float x2 = x * x;
        // -2z = x * (k0 + k1 * x^2)
        const float t = x * (k0 + k1 * x2);
        out[i] = x / (1.0f + std::exp(t));
    }

    return result;
}
