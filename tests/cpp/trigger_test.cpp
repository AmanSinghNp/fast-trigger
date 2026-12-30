#include "fast_trigger/trigger.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace {

using fast_trigger::TriggerWindow;

std::vector<TriggerWindow> run(const std::vector<double>& cft, double thr_on, double thr_off,
                               std::size_t max_len = 0, std::size_t skip = 0) {
    return fast_trigger::trigger_onsets(std::span<const double>(cft), thr_on, thr_off, max_len,
                                        skip);
}

TEST(TriggerOnsets, ReturnsEmptyWhenNothingExceedsThreshold) {
    const std::vector<double> cft{0.1, 0.2, 0.3, 0.2};
    EXPECT_TRUE(run(cft, 1.0, 0.5).empty());
}

TEST(TriggerOnsets, ReturnsEmptyForEmptyInput) {
    const std::vector<double> cft;
    EXPECT_TRUE(run(cft, 1.0, 0.5).empty());
}

TEST(TriggerOnsets, OpensAboveThrOnAndClosesBelowThrOff) {
    const std::vector<double> cft{0.0, 2.0, 3.0, 0.8, 0.2, 0.0};
    const auto windows = run(cft, 1.5, 0.5);
    ASSERT_EQ(windows.size(), 1u);
    EXPECT_EQ(windows[0].on, 1);
    EXPECT_EQ(windows[0].off, 4);
}

TEST(TriggerOnsets, OpenTriggerClosesAtLastSample) {
    const std::vector<double> cft{0.0, 2.0, 3.0, 2.5};
    const auto windows = run(cft, 1.5, 0.5);
    ASSERT_EQ(windows.size(), 1u);
    EXPECT_EQ(windows[0].on, 1);
    EXPECT_EQ(windows[0].off, 3);
}

TEST(TriggerOnsets, TriggerOpeningOnLastSampleClosesOnItself) {
    const std::vector<double> cft{0.0, 0.0, 2.0};
    const auto windows = run(cft, 1.5, 0.5);
    ASSERT_EQ(windows.size(), 1u);
    EXPECT_EQ(windows[0].on, 2);
    EXPECT_EQ(windows[0].off, 2);
}

TEST(TriggerOnsets, FindsSeveralTriggersAndNextOpensAfterPreviousCloses) {
    // Values between thr_off and thr_on keep the trigger open
    const std::vector<double> cft{2.0, 0.9, 0.0, 2.0, 2.0, 0.0, 0.0, 2.0};
    const auto windows = run(cft, 1.5, 0.5);
    ASSERT_EQ(windows.size(), 3u);
    EXPECT_EQ(windows[0].on, 0);
    EXPECT_EQ(windows[0].off, 2);
    EXPECT_EQ(windows[1].on, 3);
    EXPECT_EQ(windows[1].off, 5);
    EXPECT_EQ(windows[2].on, 7);
    EXPECT_EQ(windows[2].off, 7);
}

TEST(TriggerOnsets, MaxLenForceClosesLongTrigger) {
    // The samples still above thr_on after the forced close start a new trigger
    const std::vector<double> cft{0.0, 2.0, 2.0, 2.0, 2.0, 2.0, 0.0};
    const auto windows = run(cft, 1.5, 0.5, 3);
    ASSERT_EQ(windows.size(), 2u);
    EXPECT_EQ(windows[0].on, 1);
    EXPECT_EQ(windows[0].off, 4);
    EXPECT_EQ(windows[1].on, 5);
    EXPECT_EQ(windows[1].off, 6);
}

TEST(TriggerOnsets, MaxLenOnLongRunForceClosesEveryWindow) {
    // Each window is force-closed after max_len samples, so the next one starts 11 samples later
    const std::vector<double> cft(100000, 2.0);
    const auto windows = run(cft, 1.5, 0.5, 10);
    ASSERT_EQ(windows.size(), 9091u);
    EXPECT_EQ(windows[0].on, 0);
    EXPECT_EQ(windows[0].off, 10);
    // The last window is cut short by the end of the trace
    EXPECT_EQ(windows.back().on, 99990);
    EXPECT_EQ(windows.back().off, 99999);
}

TEST(TriggerOnsets, MaxLenEqualToDurationKeepsNaturalClose) {
    const std::vector<double> cft{0.0, 2.0, 2.0, 0.0};
    const auto windows = run(cft, 1.5, 0.5, 2);
    ASSERT_EQ(windows.size(), 1u);
    EXPECT_EQ(windows[0].on, 1);
    EXPECT_EQ(windows[0].off, 3);
}

TEST(TriggerOnsets, SkipPreventsEarlyOpening) {
    const std::vector<double> cft{2.0, 2.0, 0.0, 2.0, 0.0};
    const auto windows = run(cft, 1.5, 0.5, 0, 2);
    ASSERT_EQ(windows.size(), 1u);
    EXPECT_EQ(windows[0].on, 3);
    EXPECT_EQ(windows[0].off, 4);
}

TEST(TriggerOnsets, SkipBeyondLengthYieldsNothing) {
    const std::vector<double> cft{2.0, 2.0};
    EXPECT_TRUE(run(cft, 1.5, 0.5, 0, 10).empty());
}

TEST(TriggerOnsets, RejectsThrOffAboveThrOn) {
    const std::vector<double> cft{0.0, 2.0};
    EXPECT_THROW(run(cft, 0.5, 1.5), std::invalid_argument);
}

} // namespace
