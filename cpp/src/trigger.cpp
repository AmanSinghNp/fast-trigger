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

        // Search for the closing sample, never past the forced close at on + max_len or the end
        // of the trace. Each sample is scanned once, so the total work stays linear.
        std::size_t last = n - 1;
        if (max_len > 0 && max_len < last - on) {
            last = on + max_len;
        }
        std::size_t off = on + 1;
        while (off <= last && !(cft[off] < thr_off)) {
            ++off;
        }
        if (off > last) {
            off = last;
        }

        windows.push_back({static_cast<std::int64_t>(on), static_cast<std::int64_t>(off)});

        // The next trigger can only open after this one closes
        i = off + 1;
    }

    return windows;
}

} // namespace fast_trigger
