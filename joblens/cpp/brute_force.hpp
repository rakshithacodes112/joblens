#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <queue>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "vector_store.hpp"

namespace joblens {

struct SearchResult {
    std::int64_t id;
    float score;  // Cosine similarity in [-1, 1]
};

class BruteForceIndex {
public:
    explicit BruteForceIndex(std::size_t dim, const std::string& quantization = "fp32")
        : store_(dim, parse_quantization(quantization)) {}

    std::size_t dim() const noexcept { return store_.dim(); }
    std::size_t size() const noexcept { return store_.size(); }
    std::size_t active_count() const noexcept { return active_count_; }
    std::string quantization() const { return quantization_name(store_.quantization()); }

    void reserve(std::size_t capacity) {
        store_.reserve(capacity);
        internal_to_external_.reserve(capacity);
        deleted_.reserve(capacity);
    }

    void add(std::int64_t external_id, const float* vec) {
        auto it = external_to_internal_.find(external_id);
        if (it != external_to_internal_.end()) {
            // Soft-delete previous entry and append new version
            std::uint32_t old_idx = it->second;
            if (!deleted_[old_idx]) {
                deleted_[old_idx] = 1;
                --active_count_;
            }
        }
        std::uint32_t idx = store_.append(vec);
        internal_to_external_.push_back(external_id);
        deleted_.push_back(0);
        external_to_internal_[external_id] = idx;
        ++active_count_;
    }

    void add_batch(const std::int64_t* ids, const float* mat, std::size_t n) {
        reserve(store_.size() + n);
        std::size_t d = store_.dim();
        for (std::size_t i = 0; i < n; ++i) {
            add(ids[i], mat + i * d);
        }
    }

    bool mark_deleted(std::int64_t external_id) {
        auto it = external_to_internal_.find(external_id);
        if (it == external_to_internal_.end()) {
            return false;
        }
        std::uint32_t idx = it->second;
        if (deleted_[idx]) {
            return false;
        }
        deleted_[idx] = 1;
        --active_count_;
        return true;
    }

    std::vector<SearchResult> search(const float* query_vec, std::size_t k) const {
        if (k == 0 || active_count_ == 0) {
            return {};
        }
        PreparedQuery q = store_.prepare_query(query_vec);
        using DistId = std::pair<float, std::uint32_t>;
        std::priority_queue<DistId> top_k;  // max-heap on distance

        const std::size_t n = store_.size();
        for (std::uint32_t i = 0; i < n; ++i) {
            if (deleted_[i]) continue;
            float dist = store_.distance(i, q);
            if (top_k.size() < k) {
                top_k.emplace(dist, i);
            } else if (dist < top_k.top().first) {
                top_k.pop();
                top_k.emplace(dist, i);
            }
        }

        return finalize_results(top_k);
    }

    std::vector<SearchResult> search_filtered(
        const float* query_vec,
        std::size_t k,
        const std::vector<std::int64_t>& allowed_ids) const {
        if (k == 0 || active_count_ == 0 || allowed_ids.empty()) {
            return {};
        }
        PreparedQuery q = store_.prepare_query(query_vec);
        using DistId = std::pair<float, std::uint32_t>;
        std::priority_queue<DistId> top_k;

        for (std::int64_t ext_id : allowed_ids) {
            auto it = external_to_internal_.find(ext_id);
            if (it == external_to_internal_.end()) continue;
            std::uint32_t idx = it->second;
            if (deleted_[idx]) continue;
            float dist = store_.distance(idx, q);
            if (top_k.size() < k) {
                top_k.emplace(dist, idx);
            } else if (dist < top_k.top().first) {
                top_k.pop();
                top_k.emplace(dist, idx);
            }
        }

        return finalize_results(top_k);
    }

    std::vector<std::vector<SearchResult>> search_batch(
        const float* queries,
        std::size_t num_queries,
        std::size_t k,
        std::size_t num_threads = 0) const {
        std::vector<std::vector<SearchResult>> outputs(num_queries);
        if (num_queries == 0 || k == 0 || active_count_ == 0) {
            return outputs;
        }
        if (num_threads == 0) {
            num_threads = std::max<std::size_t>(1, std::thread::hardware_concurrency());
        }
        num_threads = std::min(num_threads, num_queries);
        const std::size_t d = store_.dim();

        if (num_threads <= 1) {
            for (std::size_t i = 0; i < num_queries; ++i) {
                outputs[i] = search(queries + i * d, k);
            }
            return outputs;
        }

        std::vector<std::thread> workers;
        workers.reserve(num_threads);
        for (std::size_t t = 0; t < num_threads; ++t) {
            std::size_t start = (num_queries * t) / num_threads;
            std::size_t end = (num_queries * (t + 1)) / num_threads;
            workers.emplace_back([this, queries, d, k, start, end, &outputs]() {
                for (std::size_t i = start; i < end; ++i) {
                    outputs[i] = search(queries + i * d, k);
                }
            });
        }
        for (auto& w : workers) {
            w.join();
        }
        return outputs;
    }

    std::size_t memory_bytes() const noexcept {
        return store_.memory_bytes()
             + internal_to_external_.size() * sizeof(std::int64_t)
             + deleted_.size() * sizeof(std::uint8_t);
    }

    void save(const std::string& path) const {
        std::ofstream os(path, std::ios::binary);
        if (!os) {
            throw std::runtime_error("Failed to open file for writing: " + path);
        }
        const char magic[4] = {'J', 'B', 'B', 'F'};
        const std::uint8_t version = 1;
        os.write(magic, 4);
        os.write(reinterpret_cast<const char*>(&version), sizeof(version));
        store_.serialize(os);
        std::uint64_t n = internal_to_external_.size();
        os.write(reinterpret_cast<const char*>(&n), sizeof(n));
        if (n > 0) {
            os.write(reinterpret_cast<const char*>(internal_to_external_.data()),
                     static_cast<std::streamsize>(n * sizeof(std::int64_t)));
            os.write(reinterpret_cast<const char*>(deleted_.data()),
                     static_cast<std::streamsize>(n * sizeof(std::uint8_t)));
        }
    }

    static BruteForceIndex load(const std::string& path) {
        std::ifstream is(path, std::ios::binary);
        if (!is) {
            throw std::runtime_error("Failed to open file for reading: " + path);
        }
        char magic[4] = {};
        std::uint8_t version = 0;
        is.read(magic, 4);
        is.read(reinterpret_cast<char*>(&version), sizeof(version));
        if (!is || magic[0] != 'J' || magic[1] != 'B' || magic[2] != 'B' || magic[3] != 'F' || version != 1) {
            throw std::runtime_error("Invalid BruteForceIndex file format");
        }
        BruteForceIndex index(1);
        index.store_.deserialize(is);
        std::uint64_t n = 0;
        is.read(reinterpret_cast<char*>(&n), sizeof(n));
        index.internal_to_external_.resize(n);
        index.deleted_.resize(n);
        if (n > 0) {
            is.read(reinterpret_cast<char*>(index.internal_to_external_.data()),
                    static_cast<std::streamsize>(n * sizeof(std::int64_t)));
            is.read(reinterpret_cast<char*>(index.deleted_.data()),
                    static_cast<std::streamsize>(n * sizeof(std::uint8_t)));
        }
        if (!is) {
            throw std::runtime_error("Corrupted BruteForceIndex payload");
        }
        index.active_count_ = 0;
        for (std::uint32_t i = 0; i < n; ++i) {
            if (!index.deleted_[i]) {
                index.external_to_internal_[index.internal_to_external_[i]] = i;
                ++index.active_count_;
            }
        }
        return index;
    }

private:
    std::vector<SearchResult> finalize_results(
        std::priority_queue<std::pair<float, std::uint32_t>>& top_k) const {
        std::vector<SearchResult> results;
        results.reserve(top_k.size());
        while (!top_k.empty()) {
            auto [dist, idx] = top_k.top();
            top_k.pop();
            results.push_back(SearchResult{internal_to_external_[idx], 1.0f - dist});
        }
        std::reverse(results.begin(), results.end());
        return results;
    }

    VectorStore store_;
    std::vector<std::int64_t> internal_to_external_;
    std::vector<std::uint8_t> deleted_;
    std::unordered_map<std::int64_t, std::uint32_t> external_to_internal_;
    std::size_t active_count_ = 0;
};

}  // namespace joblens
