#include "fast_trigger/sta_lta.hpp"
#include "fast_trigger/fast_trigger_mdspan.h"

#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>

namespace fast_trigger {

namespace {

#if defined(_MSC_VER)
#define FAST_TRIGGER_RESTRICT __restrict
#elif defined(__GNUC__) || defined(__clang__)
#define FAST_TRIGGER_RESTRICT __restrict__
#else
#define FAST_TRIGGER_RESTRICT
#endif

inline size_t checked_multiply(size_t lhs, size_t rhs) {
    if (lhs == 0 || rhs == 0) {
        return 0;
    }

    constexpr size_t max_size = std::numeric_limits<size_t>::max();
    if (lhs > (max_size / rhs)) {
        throw std::length_error("Batch dimensions are too large");
    }
    return lhs * rhs;
}

// Writes the ratio of one trace into ratio. Allocates nothing and cannot throw, because the batch
// version calls it inside an OpenMP region, where an escaping exception would end the process.
inline void write_sta_lta(
    const double* FAST_TRIGGER_RESTRICT data,
    size_t n,
    size_t sta_len,
    size_t lta_len,
    double* FAST_TRIGGER_RESTRICT ratio
) noexcept {
    const double c_sta = 1.0 / static_cast<double>(sta_len);
    const double c_lta = 1.0 / static_cast<double>(lta_len);

    // Both averages start at the first sample.
    double sta = std::abs(data[0]);
    double lta = sta;

    for (size_t i = 0; i < n; ++i) {
        const double abs_val = std::abs(data[i]);
        sta = c_sta * abs_val + (1.0 - c_sta) * sta;
        lta = c_lta * abs_val + (1.0 - c_lta) * lta;

        // Avoid division by zero. The ratio is scale-invariant, so no absolute floor is applied.
        ratio[i] = (lta > 0.0) ? (sta / lta) : 0.0;
    }
}

}  // namespace

void compute_sta_lta(
    std::span<const double> data,
    size_t sta_len,
    size_t lta_len,
    double* output
) {
    const size_t n = data.size();

    if (n == 0) {
        throw std::invalid_argument("Empty input array");
    }
    if (sta_len == 0 || lta_len == 0) {
        throw std::invalid_argument("Window lengths must be > 0");
    }
    if (sta_len >= lta_len) {
        throw std::invalid_argument("STA length must be < LTA length");
    }
    if (sta_len > n || lta_len > n) {
        throw std::invalid_argument("Window lengths must not exceed trace length");
    }

    write_sta_lta(data.data(), n, sta_len, lta_len, output);
}

void compute_sta_lta_batch(
    const double* data,
    size_t n_traces,
    size_t n_samples,
    size_t sta_len,
    size_t lta_len,
    double* output
) {
    if (data == nullptr || output == nullptr) {
        throw std::invalid_argument("Input pointer must not be null");
    }
    if (n_traces == 0 || n_samples == 0) {
        throw std::invalid_argument("Batch dimensions must be > 0");
    }
    if (sta_len == 0 || lta_len == 0) {
        throw std::invalid_argument("Window lengths must be > 0");
    }
    if (sta_len >= lta_len) {
        throw std::invalid_argument("STA length must be < LTA length");
    }
    if (sta_len > n_samples || lta_len > n_samples) {
        throw std::invalid_argument("Window lengths must not exceed number of samples per trace");
    }

    const size_t total_elements = checked_multiply(n_traces, n_samples);
    if (total_elements > std::numeric_limits<std::ptrdiff_t>::max()) {
        throw std::length_error("Batch dimensions exceed supported parallel index range");
    }

    compat::matrix_view<const double> input_view(data, n_traces, n_samples);
    compat::matrix_view<double> output_view(output, n_traces, n_samples);

#if defined(FAST_TRIGGER_HAS_OPENMP)
#pragma omp parallel for
#endif
    for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(n_traces); ++i) {
        const size_t trace_idx = static_cast<size_t>(i);
        write_sta_lta(
            &input_view[trace_idx, 0], n_samples, sta_len, lta_len, &output_view[trace_idx, 0]
        );
    }
}

std::vector<double> compute_sta_lta(
    std::span<const double> data,
    size_t sta_len,
    size_t lta_len
) {
    std::vector<double> output(data.size());
    compute_sta_lta(data, sta_len, lta_len, output.data());
    return output;
}

std::vector<double> compute_sta_lta_batch(
    const double* data,
    size_t n_traces,
    size_t n_samples,
    size_t sta_len,
    size_t lta_len
) {
    std::vector<double> output(checked_multiply(n_traces, n_samples));
    compute_sta_lta_batch(data, n_traces, n_samples, sta_len, lta_len, output.data());
    return output;
}

} // namespace fast_trigger
