#include "fast_trigger/trigger.hpp"

#include <stdexcept>

namespace fast_trigger {

std::vector<TriggerWindow> trigger_onsets(
    std::span<const double> cft,
    double thr_on,
    double thr_off,
    std::size_t max_len,
    std::size_t skip
) {
    if (thr_off > thr_on) {
        throw std::invalid_argument("thr_off must be <= thr_on");
    }

    const std::size_t n = cft.size();
    std::vector<TriggerWindow> windows;

    std::size_t i = skip;
    while (i < n) {
        // Search for the opening sample
        while (i < n && !(cft[i] > thr_on)) {
            ++i;
        }
        if (i >= n) {
            break;
        }
        const std::size_t on = i;

        // Search for the closing sample, or close at the end of the trace
        std::size_t off = n - 1;
        std::size_t j = on + 1;
        while (j < n && !(cft[j] < thr_off)) {
            ++j;
        }
        if (j < n) {
            off = j;
        }

        // Force-close triggers that run longer than max_len
        if (max_len > 0 && off - on > max_len) {
            off = on + max_len;
        }

        windows.push_back({static_cast<std::int64_t>(on), static_cast<std::int64_t>(off)});

        // The next trigger can only open after this one closes
        i = off + 1;
    }

    return windows;
}

} // namespace fast_trigger
