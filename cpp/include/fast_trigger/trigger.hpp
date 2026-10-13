#pragma once
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace fast_trigger {

/**
 * One trigger window in sample indices, both ends inclusive
 */
struct TriggerWindow {
    std::int64_t on;
    std::int64_t off;
};

/**
 * Find trigger windows in a characteristic function
 *
 * A trigger opens at the first sample above thr_on at or after skip and closes at the first
 * later sample below thr_off. A trigger still open at the end closes at the last sample. A
 * trigger longer than max_len is force-closed, and the next one can open right after it.
 *
 * @param cft Characteristic function (e.g. STA/LTA ratio)
 * @param thr_on Opening threshold
 * @param thr_off Closing threshold, must be <= thr_on
 * @param max_len Maximum trigger length in samples, 0 means unlimited
 * @param skip Samples before this index never open a trigger
 * @return Trigger windows in ascending order
 */
std::vector<TriggerWindow> trigger_onsets(
    std::span<const double> cft,
    double thr_on,
    double thr_off,
    std::size_t max_len,
    std::size_t skip
);

} // namespace fast_trigger
