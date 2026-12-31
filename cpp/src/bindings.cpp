#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/vector.h>

#include <span>
#include <vector>

#include "fast_trigger/sta_lta.hpp"
#include "fast_trigger/trigger.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace {

inline void validate_windows(size_t sta_len, size_t lta_len) {
    if (sta_len == 0 || lta_len == 0) {
        throw nb::value_error("Window lengths must be > 0");
    }
    if (sta_len >= lta_len) {
        throw nb::value_error("STA length must be < LTA length");
    }
}

}  // namespace

NB_MODULE(_fast_trigger_impl, m) {
    m.doc() = "Fast STA/LTA implementation in C++23";

    // Both write into an array made by the caller. NumPy asks for large pages for big arrays, which
    // saves more time than the calculation takes.

    // 1D version
    m.def("compute_sta_lta",
        [](nb::ndarray<const double, nb::shape<-1>, nb::c_contig> data,
           size_t sta_len,
           size_t lta_len,
           nb::ndarray<double, nb::shape<-1>, nb::c_contig> out) {
            if (data.shape(0) == 0) {
                throw nb::value_error("Input array cannot be empty");
            }
            validate_windows(sta_len, lta_len);
            if (out.shape(0) != data.shape(0)) {
                throw nb::value_error("Output must have the shape of the input");
            }

            std::span<const double> input_span(data.data(), data.shape(0));
            nb::gil_scoped_release release;
            fast_trigger::compute_sta_lta(input_span, sta_len, lta_len, out.data());
        },
        "data"_a, "sta_len"_a, "lta_len"_a, "out"_a.noconvert(),
        "Compute STA/LTA ratio for 1D seismic trace"
    );

    // 2D batch version
    m.def("compute_sta_lta_batch",
        [](nb::ndarray<const double, nb::shape<-1, -1>, nb::c_contig> data,
           size_t sta_len,
           size_t lta_len,
           nb::ndarray<double, nb::shape<-1, -1>, nb::c_contig> out) {
            const size_t n_traces = data.shape(0);
            const size_t n_samples = data.shape(1);
            if (n_traces == 0 || n_samples == 0) {
                throw nb::value_error("Batch dimensions must be > 0");
            }
            validate_windows(sta_len, lta_len);
            if (out.shape(0) != n_traces || out.shape(1) != n_samples) {
                throw nb::value_error("Output must have the shape of the input");
            }

            nb::gil_scoped_release release;
            fast_trigger::compute_sta_lta_batch(
                data.data(), n_traces, n_samples, sta_len, lta_len, out.data()
            );
        },
        "data"_a, "sta_len"_a, "lta_len"_a, "out"_a.noconvert(),
        "Compute STA/LTA for 2D batch of traces"
    );

    // Trigger windows as an (n, 2) int64 array of [on, off] sample indices
    m.def("trigger_onsets",
        [](nb::ndarray<const double, nb::shape<-1>, nb::c_contig> cft,
           double thr_on,
           double thr_off,
           size_t max_len,
           size_t skip) -> nb::ndarray<nb::numpy, int64_t, nb::shape<-1, 2>> {
            if (!(thr_off <= thr_on)) {
                throw nb::value_error("thr_off must be <= thr_on");
            }

            std::span<const double> input_span(cft.data(), cft.shape(0));
            std::vector<fast_trigger::TriggerWindow> windows;
            {
                nb::gil_scoped_release release;
                windows = fast_trigger::trigger_onsets(input_span, thr_on, thr_off, max_len, skip);
            }

            // Own result in heap-allocated vector; ndarray points into it, capsule deletes vector
            auto* vec_ptr = new std::vector<int64_t>();
            vec_ptr->reserve(2 * windows.size());
            for (const auto& window : windows) {
                vec_ptr->push_back(window.on);
                vec_ptr->push_back(window.off);
            }
            size_t shape[2] = {windows.size(), 2};
            int64_t* data_ptr = vec_ptr->data();
            return nb::ndarray<nb::numpy, int64_t, nb::shape<-1, 2>>(
                data_ptr,
                2,
                shape,
                nb::capsule(vec_ptr, [](void* p) noexcept {
                    delete static_cast<std::vector<int64_t>*>(p);
                })
            );
        },
        "cft"_a, "thr_on"_a, "thr_off"_a, "max_len"_a, "skip"_a,
        "Find trigger windows in a characteristic function; max_len 0 means unlimited"
    );
}
