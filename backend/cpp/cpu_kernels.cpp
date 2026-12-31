#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace py = pybind11;
using Array = py::array_t<double, py::array::c_style | py::array::forcecast>;

namespace {
std::atomic<std::size_t> allocated_bytes{0};
std::atomic<std::size_t> peak_bytes{0};
std::atomic<std::size_t> tracked_buffer_bytes{0};

void observe_allocation(std::size_t size) {
    const std::size_t current = allocated_bytes.fetch_add(size) + size;
    std::size_t previous_peak = peak_bytes.load();
    while (current > previous_peak &&
           !peak_bytes.compare_exchange_weak(previous_peak, current)) {
    }
}

void configure_threads(int threads, bool parallel) {
    if (threads <= 0) {
        throw std::invalid_argument("threads must be a positive integer.");
    }
    if (!parallel && threads != 1) {
        throw std::invalid_argument("Sequential execution requires threads=1.");
    }
#ifdef _OPENMP
    omp_set_dynamic(0);
    omp_set_num_threads(parallel ? threads : 1);
#else
    if (parallel) {
        throw std::runtime_error("This extension was built without OpenMP support.");
    }
#endif
}

std::size_t parallel_threshold() {
#ifdef _OPENMP
    return 4096;
#else
    return 0;
#endif
}

Array make_output(std::vector<py::ssize_t> shape) {
    Array output(shape);
    const std::size_t bytes = static_cast<std::size_t>(output.nbytes());
    observe_allocation(bytes);
    tracked_buffer_bytes.store(bytes);
    return output;
}

const double* input_data(const Array& input) {
    return static_cast<const double*>(input.request().ptr);
}

double* output_data(Array& output) {
    return static_cast<double*>(output.request().ptr);
}

Array matmul(const Array& left, const Array& right, int threads, bool parallel) {
    configure_threads(threads, parallel);
    if (left.ndim() != 2 || right.ndim() != 2) {
        throw std::invalid_argument("matmul requires two rank-2 arrays.");
    }
    const auto rows = left.shape(0);
    const auto inner = left.shape(1);
    const auto columns = right.shape(1);
    if (inner != right.shape(0)) {
        throw std::invalid_argument("matmul inner dimensions must match.");
    }
    Array output = make_output({rows, columns});
    double* result = output_data(output);
    std::fill_n(result, static_cast<std::size_t>(rows * columns), 0.0);
    const double* a = input_data(left);
    const double* b = input_data(right);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(parallel && rows * columns >= 16)
#endif
    for (py::ssize_t row = 0; row < rows; ++row) {
        for (py::ssize_t k = 0; k < inner; ++k) {
            const double value = a[row * inner + k];
            for (py::ssize_t column = 0; column < columns; ++column) {
                result[row * columns + column] += value * b[k * columns + column];
            }
        }
    }
    return output;
}

Array binary(const Array& left, const Array& right, int threads, bool parallel,
             const std::string& operation) {
    configure_threads(threads, parallel);
    if (left.ndim() != right.ndim()) {
        throw std::invalid_argument("Inputs must have the same shape; broadcasting is not supported.");
    }
    for (py::ssize_t axis = 0; axis < left.ndim(); ++axis) {
        if (left.shape(axis) != right.shape(axis)) {
            throw std::invalid_argument("Inputs must have the same shape; broadcasting is not supported.");
        }
    }
    const auto count = static_cast<std::size_t>(left.size());
    Array output = make_output(std::vector<py::ssize_t>(left.shape(), left.shape() + left.ndim()));
    double* result = output_data(output);
    const double* a = input_data(left);
    const double* b = input_data(right);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(parallel && count >= parallel_threshold())
#endif
    for (py::ssize_t index = 0; index < left.size(); ++index) {
        if (operation == "add") {
            result[index] = a[index] + b[index];
        } else if (operation == "multiply") {
            result[index] = a[index] * b[index];
        } else {
            result[index] = a[index] - b[index];
        }
    }
    return output;
}

Array unary(const Array& input, int threads, bool parallel, bool absolute) {
    configure_threads(threads, parallel);
    const auto count = static_cast<std::size_t>(input.size());
    Array output = make_output(std::vector<py::ssize_t>(input.shape(), input.shape() + input.ndim()));
    double* result = output_data(output);
    const double* values = input_data(input);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(parallel && count >= parallel_threshold())
#endif
    for (py::ssize_t index = 0; index < input.size(); ++index) {
        result[index] = absolute ? std::abs(values[index]) : std::max(values[index], 0.0);
    }
    return output;
}

double reduce_sum(const Array& input, int threads, bool parallel) {
    configure_threads(threads, parallel);
    const double* values = input_data(input);
    const auto count = input.size();
    std::vector<double> partials(static_cast<std::size_t>(threads), 0.0);
#ifdef _OPENMP
#pragma omp parallel if(parallel && count >= static_cast<py::ssize_t>(parallel_threshold()))
#endif
    {
#ifdef _OPENMP
        const int worker = omp_get_thread_num();
#else
        const int worker = 0;
#endif
        double local = 0.0;
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (py::ssize_t index = 0; index < count; ++index) {
            local += values[index];
        }
        partials[static_cast<std::size_t>(worker)] = local;
    }
    observe_allocation(partials.size() * sizeof(double));
    double result = 0.0;
    for (const double value : partials) {
        result += value;
    }
    return result;
}

py::dict memory_snapshot() {
    py::dict result;
    result["current_bytes"] = tracked_buffer_bytes.load();
    result["peak_bytes"] = peak_bytes.load();
    return result;
}

void reset_peak_memory() {
    peak_bytes.store(allocated_bytes.load());
}
} // namespace

PYBIND11_MODULE(autofuse_cpu, module) {
    module.doc() = "Deterministic C++20 CPU kernels with optional OpenMP parallelism.";
    module.def("matmul", &matmul, py::arg("left"), py::arg("right"), py::arg("threads") = 1,
               py::arg("parallel") = false);
    module.def("add", [](const Array& a, const Array& b, int threads, bool parallel) {
        return binary(a, b, threads, parallel, "add");
    }, py::arg("left"), py::arg("right"), py::arg("threads") = 1, py::arg("parallel") = false);
    module.def("subtract", [](const Array& a, const Array& b, int threads, bool parallel) {
        return binary(a, b, threads, parallel, "subtract");
    }, py::arg("left"), py::arg("right"), py::arg("threads") = 1, py::arg("parallel") = false);
    module.def("multiply", [](const Array& a, const Array& b, int threads, bool parallel) {
        return binary(a, b, threads, parallel, "multiply");
    }, py::arg("left"), py::arg("right"), py::arg("threads") = 1, py::arg("parallel") = false);
    module.def("relu", [](const Array& input, int threads, bool parallel) {
        return unary(input, threads, parallel, false);
    }, py::arg("input"), py::arg("threads") = 1, py::arg("parallel") = false);
    module.def("absolute", [](const Array& input, int threads, bool parallel) {
        return unary(input, threads, parallel, true);
    }, py::arg("input"), py::arg("threads") = 1, py::arg("parallel") = false);
    module.def("reduce_sum", &reduce_sum, py::arg("input"), py::arg("threads") = 1,
               py::arg("parallel") = false);
    module.def("memory_usage", &memory_snapshot);
    module.def("reset_peak_memory", &reset_peak_memory);
    module.def("openmp_enabled", []() {
#ifdef _OPENMP
        return true;
#else
        return false;
#endif
    });
    module.def("max_threads", []() {
#ifdef _OPENMP
        return omp_get_max_threads();
#else
        return 1;
#endif
    });
}
