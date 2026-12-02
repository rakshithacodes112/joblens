#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "brute_force.hpp"
#include "hnsw_index.hpp"
#include "simd_ops.hpp"

namespace py = pybind11;

namespace {

using FloatArray = py::array_t<float, py::array::c_style | py::array::forcecast>;
using Int64Array = py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>;

void validate_vector_1d(const FloatArray& arr, std::size_t expected_dim) {
    if (arr.ndim() != 1) {
        throw std::invalid_argument("Expected a 1D float32 array");
    }
    if (static_cast<std::size_t>(arr.shape(0)) != expected_dim) {
        throw std::invalid_argument("Vector dimension mismatch: expected " +
                                    std::to_string(expected_dim) + ", got " +
                                    std::to_string(arr.shape(0)));
    }
    const float* ptr = arr.data();
    for (std::size_t i = 0; i < expected_dim; ++i) {
        if (!std::isfinite(ptr[i])) {
            throw std::invalid_argument("Input vector contains NaN or Inf");
        }
    }
}

void validate_matrix_2d(const FloatArray& arr, std::size_t expected_dim) {
    if (arr.ndim() != 2) {
        throw std::invalid_argument("Expected a 2D float32 array");
    }
    if (static_cast<std::size_t>(arr.shape(1)) != expected_dim) {
        throw std::invalid_argument("Matrix column dimension mismatch: expected " +
                                    std::to_string(expected_dim) + ", got " +
                                    std::to_string(arr.shape(1)));
    }
    const std::size_t total = static_cast<std::size_t>(arr.size());
    const float* ptr = arr.data();
    for (std::size_t i = 0; i < total; ++i) {
        if (!std::isfinite(ptr[i])) {
            throw std::invalid_argument("Input matrix contains NaN or Inf");
        }
    }
}

py::list to_py_results(const std::vector<joblens::SearchResult>& results) {
    py::list out;
    for (const auto& r : results) {
        out.append(py::make_tuple(r.id, r.score));
    }
    return out;
}

py::list to_py_batch_results(const std::vector<std::vector<joblens::SearchResult>>& batch) {
    py::list out;
    for (const auto& row : batch) {
        out.append(to_py_results(row));
    }
    return out;
}

}  // namespace

PYBIND11_MODULE(_core, m) {
    m.doc() = "JobLens C++17 vector search core (SIMD BruteForce + HNSW with int8 quantization, in-graph filtering, and GIL-released multi-threaded batch search)";

    m.def("simd_backend", &joblens::simd_backend_name,
          "Return the active compiled SIMD instruction set backend (AVX2+FMA, ARM-NEON, or Scalar).");

    py::class_<joblens::BruteForceIndex>(m, "BruteForceIndex")
        .def(py::init<std::size_t, const std::string&>(),
             py::arg("dim"),
             py::arg("quantization") = "fp32")
        .def_property_readonly("dim", &joblens::BruteForceIndex::dim)
        .def_property_readonly("size", &joblens::BruteForceIndex::size)
        .def_property_readonly("active_count", &joblens::BruteForceIndex::active_count)
        .def_property_readonly("quantization", &joblens::BruteForceIndex::quantization)
        .def("memory_bytes", &joblens::BruteForceIndex::memory_bytes)
        .def("add", [](joblens::BruteForceIndex& self, std::int64_t id, FloatArray vec) {
            validate_vector_1d(vec, self.dim());
            const float* ptr = vec.data();
            py::gil_scoped_release release;
            self.add(id, ptr);
        }, py::arg("id"), py::arg("vector"))
        .def("add_batch", [](joblens::BruteForceIndex& self, Int64Array ids, FloatArray mat) {
            if (ids.ndim() != 1) {
                throw std::invalid_argument("ids must be a 1D int64 array");
            }
            validate_matrix_2d(mat, self.dim());
            if (ids.shape(0) != mat.shape(0)) {
                throw std::invalid_argument("ids length must match matrix row count");
            }
            const std::int64_t* id_ptr = ids.data();
            const float* mat_ptr = mat.data();
            const std::size_t n = static_cast<std::size_t>(ids.shape(0));
            py::gil_scoped_release release;
            self.add_batch(id_ptr, mat_ptr, n);
        }, py::arg("ids"), py::arg("vectors"))
        .def("mark_deleted", &joblens::BruteForceIndex::mark_deleted, py::arg("id"))
        .def("search", [](const joblens::BruteForceIndex& self, FloatArray query, std::size_t k) {
            validate_vector_1d(query, self.dim());
            if (k == 0) throw std::invalid_argument("k must be > 0");
            const float* ptr = query.data();
            std::vector<joblens::SearchResult> res;
            {
                py::gil_scoped_release release;
                res = self.search(ptr, k);
            }
            return to_py_results(res);
        }, py::arg("query"), py::arg("k") = 10)
        .def("search_filtered", [](const joblens::BruteForceIndex& self, FloatArray query, std::size_t k,
                                   const std::vector<std::int64_t>& allowed_ids) {
            validate_vector_1d(query, self.dim());
            if (k == 0) throw std::invalid_argument("k must be > 0");
            const float* ptr = query.data();
            std::vector<joblens::SearchResult> res;
            {
                py::gil_scoped_release release;
                res = self.search_filtered(ptr, k, allowed_ids);
            }
            return to_py_results(res);
        }, py::arg("query"), py::arg("k"), py::arg("allowed_ids"))
        .def("search_batch", [](const joblens::BruteForceIndex& self, FloatArray queries, std::size_t k,
                                std::size_t num_threads) {
            validate_matrix_2d(queries, self.dim());
            if (k == 0) throw std::invalid_argument("k must be > 0");
            const float* ptr = queries.data();
            const std::size_t n = static_cast<std::size_t>(queries.shape(0));
            std::vector<std::vector<joblens::SearchResult>> res;
            {
                py::gil_scoped_release release;
                res = self.search_batch(ptr, n, k, num_threads);
            }
            return to_py_batch_results(res);
        }, py::arg("queries"), py::arg("k") = 10, py::arg("num_threads") = 0)
        .def("save", [](const joblens::BruteForceIndex& self, const std::string& path) {
            py::gil_scoped_release release;
            self.save(path);
        }, py::arg("path"))
        .def_static("load", [](const std::string& path) {
            py::gil_scoped_release release;
            return joblens::BruteForceIndex::load(path);
        }, py::arg("path"));

    py::class_<joblens::HNSWIndex>(m, "HNSWIndex")
        .def(py::init<std::size_t, std::size_t, std::size_t, std::size_t, bool, const std::string&, std::uint64_t>(),
             py::arg("dim"),
             py::arg("m") = 16,
             py::arg("ef_construction") = 200,
             py::arg("ef_search") = 64,
             py::arg("use_heuristic") = true,
             py::arg("quantization") = "fp32",
             py::arg("seed") = 42)
        .def_property_readonly("dim", &joblens::HNSWIndex::dim)
        .def_property_readonly("size", &joblens::HNSWIndex::size)
        .def_property_readonly("active_count", &joblens::HNSWIndex::active_count)
        .def_property("ef_search", &joblens::HNSWIndex::ef_search, &joblens::HNSWIndex::set_ef_search)
        .def("memory_bytes", &joblens::HNSWIndex::memory_bytes)
        .def("add", [](joblens::HNSWIndex& self, std::int64_t id, FloatArray vec) {
            validate_vector_1d(vec, self.dim());
            const float* ptr = vec.data();
            py::gil_scoped_release release;
            self.add(id, ptr);
        }, py::arg("id"), py::arg("vector"))
        .def("add_batch", [](joblens::HNSWIndex& self, Int64Array ids, FloatArray mat) {
            if (ids.ndim() != 1) {
                throw std::invalid_argument("ids must be a 1D int64 array");
            }
            validate_matrix_2d(mat, self.dim());
            if (ids.shape(0) != mat.shape(0)) {
                throw std::invalid_argument("ids length must match matrix row count");
            }
            const std::int64_t* id_ptr = ids.data();
            const float* mat_ptr = mat.data();
            const std::size_t n = static_cast<std::size_t>(ids.shape(0));
            py::gil_scoped_release release;
            self.add_batch(id_ptr, mat_ptr, n);
        }, py::arg("ids"), py::arg("vectors"))
        .def("mark_deleted", &joblens::HNSWIndex::mark_deleted, py::arg("id"))
        .def("is_deleted", &joblens::HNSWIndex::is_deleted, py::arg("id"))
        .def("search", [](const joblens::HNSWIndex& self, FloatArray query, std::size_t k, std::size_t ef_override) {
            validate_vector_1d(query, self.dim());
            if (k == 0) throw std::invalid_argument("k must be > 0");
            const float* ptr = query.data();
            std::vector<joblens::SearchResult> res;
            {
                py::gil_scoped_release release;
                res = self.search(ptr, k, ef_override);
            }
            return to_py_results(res);
        }, py::arg("query"), py::arg("k") = 10, py::arg("ef_override") = 0)
        .def("search_filtered", [](const joblens::HNSWIndex& self, FloatArray query, std::size_t k,
                                   const std::vector<std::int64_t>& allowed_ids, std::size_t ef_override) {
            validate_vector_1d(query, self.dim());
            if (k == 0) throw std::invalid_argument("k must be > 0");
            const float* ptr = query.data();
            std::vector<joblens::SearchResult> res;
            {
                py::gil_scoped_release release;
                res = self.search_filtered(ptr, k, allowed_ids, ef_override);
            }
            return to_py_results(res);
        }, py::arg("query"), py::arg("k"), py::arg("allowed_ids"), py::arg("ef_override") = 0)
        .def("search_post_filtered", [](const joblens::HNSWIndex& self, FloatArray query, std::size_t k,
                                        const std::vector<std::int64_t>& allowed_ids, std::size_t oversample,
                                        std::size_t ef_override) {
            validate_vector_1d(query, self.dim());
            if (k == 0) throw std::invalid_argument("k must be > 0");
            const float* ptr = query.data();
            std::vector<joblens::SearchResult> res;
            {
                py::gil_scoped_release release;
                res = self.search_post_filtered(ptr, k, allowed_ids, oversample, ef_override);
            }
            return to_py_results(res);
        }, py::arg("query"), py::arg("k"), py::arg("allowed_ids"), py::arg("oversample") = 4,
           py::arg("ef_override") = 0)
        .def("search_batch", [](const joblens::HNSWIndex& self, FloatArray queries, std::size_t k,
                                std::size_t ef_override, std::size_t num_threads) {
            validate_matrix_2d(queries, self.dim());
            if (k == 0) throw std::invalid_argument("k must be > 0");
            const float* ptr = queries.data();
            const std::size_t n = static_cast<std::size_t>(queries.shape(0));
            std::vector<std::vector<joblens::SearchResult>> res;
            {
                py::gil_scoped_release release;
                res = self.search_batch(ptr, n, k, ef_override, num_threads);
            }
            return to_py_batch_results(res);
        }, py::arg("queries"), py::arg("k") = 10, py::arg("ef_override") = 0, py::arg("num_threads") = 0)
        .def("stats", [](const joblens::HNSWIndex& self) {
            auto s = self.stats();
            py::dict d;
            d["total_nodes"] = s.total_nodes;
            d["active_nodes"] = s.active_nodes;
            d["deleted_nodes"] = s.deleted_nodes;
            d["max_level"] = s.max_level;
            d["dim"] = s.dim;
            d["m"] = s.m;
            d["ef_construction"] = s.ef_construction;
            d["ef_search"] = s.ef_search;
            d["use_heuristic"] = s.use_heuristic;
            d["quantization"] = s.quantization;
            d["simd_backend"] = s.simd_backend;
            d["memory_bytes"] = s.memory_bytes;
            d["avg_layer0_degree"] = s.avg_layer0_degree;
            return d;
        })
        .def("save", [](const joblens::HNSWIndex& self, const std::string& path) {
            py::gil_scoped_release release;
            self.save(path);
        }, py::arg("path"))
        .def_static("load", [](const std::string& path) {
            py::gil_scoped_release release;
            return joblens::HNSWIndex::load(path);
        }, py::arg("path"));
}
