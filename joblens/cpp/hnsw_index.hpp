#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <limits>
#include <queue>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "brute_force.hpp"
#include "vector_store.hpp"

namespace joblens {

struct HNSWStats {
    std::size_t total_nodes = 0;
    std::size_t active_nodes = 0;
    std::size_t deleted_nodes = 0;
    int max_level = -1;
    std::size_t dim = 0;
    std::size_t m = 0;
    std::size_t ef_construction = 0;
    std::size_t ef_search = 0;
    bool use_heuristic = true;
    std::string quantization;
    std::string simd_backend;
    std::size_t memory_bytes = 0;
    double avg_layer0_degree = 0.0;
};

/**
 * Reusable generation-stamped visited bitset.
 * Eliminates std::unordered_set hashing overhead and heap allocations during search.
 */
class VisitedTracker {
public:
    explicit VisitedTracker(std::size_t size) : marks_(size, 0), gen_(1) {}

    void reset(std::size_t required_size) {
        if (marks_.size() < required_size) {
            // Amortized geometric growth prevents O(N^2) reallocations during add_batch
            std::size_t next_cap = std::max(required_size, marks_.size() * 2);
            marks_.assign(next_cap, 0);
            gen_ = 1;
            return;
        }
        ++gen_;
        if (gen_ == 0) {
            std::fill(marks_.begin(), marks_.end(), 0);
            gen_ = 1;
        }
    }

    bool visit(std::uint32_t node) noexcept {
        if (marks_[node] == gen_) {
            return false;
        }
        marks_[node] = gen_;
        return true;
    }

private:
    std::vector<std::uint32_t> marks_;
    std::uint32_t gen_ = 1;
};

/**
 * Custom C++17 Hierarchical Navigable Small World (HNSW) vector index.
 *
 * Features:
 * - SIMD-accelerated cosine distance (AVX2+FMA / ARM NEON / Scalar fallback)
 * - Optional symmetric INT8 scalar quantization (~4x vector memory reduction)
 * - Malkov & Yashunin Algorithm 4 diversity heuristic (toggleable to demonstrate clustered-data recall impact)
 * - In-graph metadata filtered search with adaptive ef expansion and exact-subset fallback
 * - Soft deletes (tombstones) without breaking graph connectivity
 * - Multi-threaded batch search (designed to run with Python GIL released)
 * - Compact binary serialization (save/load)
 */
class HNSWIndex {
public:
    HNSWIndex(
        std::size_t dim,
        std::size_t m = 16,
        std::size_t ef_construction = 200,
        std::size_t ef_search = 64,
        bool use_heuristic = true,
        const std::string& quantization = "fp32",
        std::uint64_t seed = 42)
        : store_(dim, parse_quantization(quantization)),
          m_(m),
          m0_(m * 2),
          ef_construction_(ef_construction),
          ef_search_(ef_search),
          use_heuristic_(use_heuristic),
          level_mult_(1.0 / std::log(static_cast<double>(std::max<std::size_t>(m, 2)))),
          rng_(seed) {
        if (m_ < 2) {
            throw std::invalid_argument("HNSW parameter M must be >= 2");
        }
        if (ef_construction_ == 0 || ef_search_ == 0) {
            throw std::invalid_argument("ef_construction and ef_search must be > 0");
        }
    }

    std::size_t dim() const noexcept { return store_.dim(); }
    std::size_t size() const noexcept { return store_.size(); }
    std::size_t active_count() const noexcept { return active_count_; }
    std::size_t ef_search() const noexcept { return ef_search_; }
    void set_ef_search(std::size_t ef) {
        if (ef == 0) throw std::invalid_argument("ef_search must be > 0");
        ef_search_ = ef;
    }

    void reserve(std::size_t capacity) {
        store_.reserve(capacity);
        internal_to_external_.reserve(capacity);
        deleted_.reserve(capacity);
        node_levels_.reserve(capacity);
        links_.reserve(capacity);
    }

    void add(std::int64_t external_id, const float* vec) {
        auto existing = external_to_internal_.find(external_id);
        if (existing != external_to_internal_.end()) {
            std::uint32_t old_idx = existing->second;
            if (!deleted_[old_idx]) {
                deleted_[old_idx] = 1;
                --active_count_;
            }
        }

        const std::uint32_t new_id = store_.append(vec);
        const int level = sample_level();

        internal_to_external_.push_back(external_id);
        deleted_.push_back(0);
        node_levels_.push_back(level);
        links_.emplace_back(static_cast<std::size_t>(level) + 1);
        for (int l = 0; l <= level; ++l) {
            links_[new_id][l].reserve(max_links_for_level(l) + 1);
        }

        external_to_internal_[external_id] = new_id;
        ++active_count_;

        if (max_level_ < 0) {
            entry_point_ = new_id;
            max_level_ = level;
            return;
        }

        std::uint32_t curr_obj = entry_point_;
        float curr_dist = store_.distance_pair(new_id, curr_obj);

        // Phase 1: Greedy descent from top layer down to level + 1
        for (int l = max_level_; l > level; --l) {
            bool changed = true;
            while (changed) {
                changed = false;
                for (std::uint32_t nb : links_[curr_obj][l]) {
                    float d = store_.distance_pair(new_id, nb);
                    if (d < curr_dist) {
                        curr_dist = d;
                        curr_obj = nb;
                        changed = true;
                    }
                }
            }
        }

        // Phase 2: Search & link layers min(level, max_level_) down to 0
        const int top_connect_level = std::min(level, max_level_);
        for (int l = top_connect_level; l >= 0; --l) {
            auto candidates = search_layer_internal(new_id, curr_obj, ef_construction_, l, build_visited_);
            if (!candidates.empty()) {
                curr_obj = candidates.front().second;
            }
            const std::size_t max_conn = max_links_for_level(l);
            auto neighbors = select_neighbors(new_id, candidates, max_conn);
            links_[new_id][l] = neighbors;

            // Add bidirectional edges and prune overflowing neighbor lists
            for (std::uint32_t nb : neighbors) {
                auto& nb_links = links_[nb][l];
                if (std::find(nb_links.begin(), nb_links.end(), new_id) == nb_links.end()) {
                    nb_links.push_back(new_id);
                }
                if (nb_links.size() > max_conn) {
                    std::vector<DistNode> nb_cands;
                    nb_cands.reserve(nb_links.size());
                    for (std::uint32_t other : nb_links) {
                        nb_cands.emplace_back(store_.distance_pair(nb, other), other);
                    }
                    std::sort(nb_cands.begin(), nb_cands.end());
                    nb_links = select_neighbors(nb, nb_cands, max_conn);
                }
            }
        }

        if (level > max_level_) {
            entry_point_ = new_id;
            max_level_ = level;
        }
    }

    void add_batch(const std::int64_t* ids, const float* mat, std::size_t n) {
        reserve(store_.size() + n);
        const std::size_t d = store_.dim();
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

    bool is_deleted(std::int64_t external_id) const {
        auto it = external_to_internal_.find(external_id);
        if (it == external_to_internal_.end()) {
            return true;
        }
        return deleted_[it->second] != 0;
    }

    std::vector<SearchResult> search(
        const float* query_vec,
        std::size_t k,
        std::size_t ef_override = 0) const {
        if (k == 0 || active_count_ == 0 || max_level_ < 0) {
            return {};
        }
        thread_local VisitedTracker visited(0);
        return search_with_tracker(query_vec, k, ef_override, nullptr, visited);
    }

    /**
     * In-graph metadata-filtered HNSW search.
     *
     * Traverses through all graph nodes (preserving connectivity across filter boundaries)
     * while restricting the top-k result set to nodes present in `allowed_ids`.
     * Uses adaptive ef expansion for low-selectivity filters and an exact scan over the
     * allowed subset if selectivity is extremely tiny or graph results are under-filled.
     */
    std::vector<SearchResult> search_filtered(
        const float* query_vec,
        std::size_t k,
        const std::vector<std::int64_t>& allowed_ids,
        std::size_t ef_override = 0) const {
        if (k == 0 || active_count_ == 0 || max_level_ < 0 || allowed_ids.empty()) {
            return {};
        }

        const std::size_t total = store_.size();
        std::vector<std::uint8_t> allowed_mask(total, 0);
        std::vector<std::uint32_t> allowed_internal;
        allowed_internal.reserve(allowed_ids.size());

        for (std::int64_t ext_id : allowed_ids) {
            auto it = external_to_internal_.find(ext_id);
            if (it == external_to_internal_.end()) continue;
            std::uint32_t idx = it->second;
            if (!deleted_[idx] && !allowed_mask[idx]) {
                allowed_mask[idx] = 1;
                allowed_internal.push_back(idx);
            }
        }

        if (allowed_internal.empty()) {
            return {};
        }

        const double selectivity = static_cast<double>(allowed_internal.size())
                                 / static_cast<double>(std::max<std::size_t>(active_count_, 1));

        // If the allowed subset is very small (e.g. <= 2% selectivity or <= 256 items),
        // an exact SIMD scan over only the allowed internal IDs is both faster and 100% recall.
        if (allowed_internal.size() <= 256 || selectivity <= 0.02) {
            return exact_scan_subset(query_vec, k, allowed_internal);
        }

        const std::size_t base_ef = std::max(k, ef_override > 0 ? ef_override : ef_search_);
        const std::size_t adaptive_ef = std::min<std::size_t>(
            total,
            std::max<std::size_t>(
                base_ef,
                static_cast<std::size_t>(std::ceil(static_cast<double>(base_ef) / std::max(selectivity, 0.05)))));

        thread_local VisitedTracker visited(0);
        auto results = search_with_tracker(query_vec, k, adaptive_ef, &allowed_mask, visited);

        // Guarantee full top-k recall if graph traversal fell short on a disconnected filter island
        if (results.size() < std::min(k, allowed_internal.size())) {
            return exact_scan_subset(query_vec, k, allowed_internal);
        }
        return results;
    }

    /**
     * Naive post-filtering baseline for benchmarking comparison against `search_filtered`.
     * Runs an unfiltered top-(k * oversample) search, then discards non-matching IDs.
     */
    std::vector<SearchResult> search_post_filtered(
        const float* query_vec,
        std::size_t k,
        const std::vector<std::int64_t>& allowed_ids,
        std::size_t oversample = 4,
        std::size_t ef_override = 0) const {
        if (k == 0 || active_count_ == 0 || max_level_ < 0 || allowed_ids.empty()) {
            return {};
        }
        std::vector<std::uint8_t> allowed_mask(store_.size(), 0);
        for (std::int64_t ext_id : allowed_ids) {
            auto it = external_to_internal_.find(ext_id);
            if (it != external_to_internal_.end() && !deleted_[it->second]) {
                allowed_mask[it->second] = 1;
            }
        }
        const std::size_t fetch_k = std::min(active_count_, k * std::max<std::size_t>(1, oversample));
        auto raw = search(query_vec, fetch_k, ef_override);
        std::vector<SearchResult> filtered;
        filtered.reserve(k);
        for (const auto& r : raw) {
            auto it = external_to_internal_.find(r.id);
            if (it != external_to_internal_.end() && allowed_mask[it->second]) {
                filtered.push_back(r);
                if (filtered.size() == k) break;
            }
        }
        return filtered;
    }

    std::vector<std::vector<SearchResult>> search_batch(
        const float* queries,
        std::size_t num_queries,
        std::size_t k,
        std::size_t ef_override = 0,
        std::size_t num_threads = 0) const {
        std::vector<std::vector<SearchResult>> outputs(num_queries);
        if (num_queries == 0 || k == 0 || active_count_ == 0 || max_level_ < 0) {
            return outputs;
        }
        if (num_threads == 0) {
            num_threads = std::max<std::size_t>(1, std::thread::hardware_concurrency());
        }
        num_threads = std::min(num_threads, num_queries);
        const std::size_t d = store_.dim();

        if (num_threads <= 1) {
            VisitedTracker visited(store_.size());
            for (std::size_t i = 0; i < num_queries; ++i) {
                outputs[i] = search_with_tracker(queries + i * d, k, ef_override, nullptr, visited);
            }
            return outputs;
        }

        std::vector<std::thread> workers;
        workers.reserve(num_threads);
        for (std::size_t t = 0; t < num_threads; ++t) {
            std::size_t start = (num_queries * t) / num_threads;
            std::size_t end = (num_queries * (t + 1)) / num_threads;
            workers.emplace_back([this, queries, d, k, ef_override, start, end, &outputs]() {
                VisitedTracker visited(store_.size());
                for (std::size_t i = start; i < end; ++i) {
                    outputs[i] = search_with_tracker(queries + i * d, k, ef_override, nullptr, visited);
                }
            });
        }
        for (auto& w : workers) {
            w.join();
        }
        return outputs;
    }

    std::size_t memory_bytes() const noexcept {
        std::size_t bytes = store_.memory_bytes()
                          + internal_to_external_.size() * sizeof(std::int64_t)
                          + deleted_.size() * sizeof(std::uint8_t)
                          + node_levels_.size() * sizeof(int);
        for (const auto& layers : links_) {
            bytes += layers.capacity() * sizeof(std::vector<std::uint32_t>);
            for (const auto& adj : layers) {
                bytes += adj.capacity() * sizeof(std::uint32_t);
            }
        }
        return bytes;
    }

    HNSWStats stats() const {
        HNSWStats s;
        s.total_nodes = store_.size();
        s.active_nodes = active_count_;
        s.deleted_nodes = store_.size() - active_count_;
        s.max_level = max_level_;
        s.dim = store_.dim();
        s.m = m_;
        s.ef_construction = ef_construction_;
        s.ef_search = ef_search_;
        s.use_heuristic = use_heuristic_;
        s.quantization = quantization_name(store_.quantization());
        s.simd_backend = simd_backend_name();
        s.memory_bytes = memory_bytes();
        if (!links_.empty()) {
            std::size_t sum_deg = 0;
            for (const auto& layers : links_) {
                if (!layers.empty()) {
                    sum_deg += layers[0].size();
                }
            }
            s.avg_layer0_degree = static_cast<double>(sum_deg) / static_cast<double>(links_.size());
        }
        return s;
    }

    void save(const std::string& path) const {
        std::ofstream os(path, std::ios::binary);
        if (!os) {
            throw std::runtime_error("Failed to open file for writing: " + path);
        }
        const char magic[4] = {'J', 'B', 'L', 'N'};
        const std::uint8_t version = 1;
        os.write(magic, 4);
        os.write(reinterpret_cast<const char*>(&version), sizeof(version));

        std::uint64_t m64 = m_;
        std::uint64_t efc64 = ef_construction_;
        std::uint64_t efs64 = ef_search_;
        std::uint8_t heur = use_heuristic_ ? 1 : 0;
        std::int32_t max_lvl = max_level_;
        std::uint32_t ep = entry_point_;
        os.write(reinterpret_cast<const char*>(&m64), sizeof(m64));
        os.write(reinterpret_cast<const char*>(&efc64), sizeof(efc64));
        os.write(reinterpret_cast<const char*>(&efs64), sizeof(efs64));
        os.write(reinterpret_cast<const char*>(&heur), sizeof(heur));
        os.write(reinterpret_cast<const char*>(&max_lvl), sizeof(max_lvl));
        os.write(reinterpret_cast<const char*>(&ep), sizeof(ep));

        store_.serialize(os);

        std::uint64_t n = internal_to_external_.size();
        os.write(reinterpret_cast<const char*>(&n), sizeof(n));
        if (n > 0) {
            os.write(reinterpret_cast<const char*>(internal_to_external_.data()),
                     static_cast<std::streamsize>(n * sizeof(std::int64_t)));
            os.write(reinterpret_cast<const char*>(deleted_.data()),
                     static_cast<std::streamsize>(n * sizeof(std::uint8_t)));
            os.write(reinterpret_cast<const char*>(node_levels_.data()),
                     static_cast<std::streamsize>(n * sizeof(int)));
            for (std::uint64_t i = 0; i < n; ++i) {
                std::uint32_t num_layers = static_cast<std::uint32_t>(links_[i].size());
                os.write(reinterpret_cast<const char*>(&num_layers), sizeof(num_layers));
                for (std::uint32_t l = 0; l < num_layers; ++l) {
                    std::uint32_t deg = static_cast<std::uint32_t>(links_[i][l].size());
                    os.write(reinterpret_cast<const char*>(&deg), sizeof(deg));
                    if (deg > 0) {
                        os.write(reinterpret_cast<const char*>(links_[i][l].data()),
                                 static_cast<std::streamsize>(deg * sizeof(std::uint32_t)));
                    }
                }
            }
        }
    }

    static HNSWIndex load(const std::string& path) {
        std::ifstream is(path, std::ios::binary);
        if (!is) {
            throw std::runtime_error("Failed to open file for reading: " + path);
        }
        char magic[4] = {};
        std::uint8_t version = 0;
        is.read(magic, 4);
        is.read(reinterpret_cast<char*>(&version), sizeof(version));
        if (!is || magic[0] != 'J' || magic[1] != 'B' || magic[2] != 'L' || magic[3] != 'N' || version != 1) {
            throw std::runtime_error("Invalid HNSWIndex file format");
        }

        std::uint64_t m64 = 0, efc64 = 0, efs64 = 0;
        std::uint8_t heur = 1;
        std::int32_t max_lvl = -1;
        std::uint32_t ep = 0;
        is.read(reinterpret_cast<char*>(&m64), sizeof(m64));
        is.read(reinterpret_cast<char*>(&efc64), sizeof(efc64));
        is.read(reinterpret_cast<char*>(&efs64), sizeof(efs64));
        is.read(reinterpret_cast<char*>(&heur), sizeof(heur));
        is.read(reinterpret_cast<char*>(&max_lvl), sizeof(max_lvl));
        is.read(reinterpret_cast<char*>(&ep), sizeof(ep));

        HNSWIndex index(1, static_cast<std::size_t>(m64), static_cast<std::size_t>(efc64),
                        static_cast<std::size_t>(efs64), heur != 0);
        index.max_level_ = max_lvl;
        index.entry_point_ = ep;
        index.store_.deserialize(is);

        std::uint64_t n = 0;
        is.read(reinterpret_cast<char*>(&n), sizeof(n));
        index.internal_to_external_.resize(n);
        index.deleted_.resize(n);
        index.node_levels_.resize(n);
        index.links_.resize(n);

        if (n > 0) {
            is.read(reinterpret_cast<char*>(index.internal_to_external_.data()),
                    static_cast<std::streamsize>(n * sizeof(std::int64_t)));
            is.read(reinterpret_cast<char*>(index.deleted_.data()),
                    static_cast<std::streamsize>(n * sizeof(std::uint8_t)));
            is.read(reinterpret_cast<char*>(index.node_levels_.data()),
                    static_cast<std::streamsize>(n * sizeof(int)));
            for (std::uint64_t i = 0; i < n; ++i) {
                std::uint32_t num_layers = 0;
                is.read(reinterpret_cast<char*>(&num_layers), sizeof(num_layers));
                index.links_[i].resize(num_layers);
                for (std::uint32_t l = 0; l < num_layers; ++l) {
                    std::uint32_t deg = 0;
                    is.read(reinterpret_cast<char*>(&deg), sizeof(deg));
                    index.links_[i][l].resize(deg);
                    if (deg > 0) {
                        is.read(reinterpret_cast<char*>(index.links_[i][l].data()),
                                static_cast<std::streamsize>(deg * sizeof(std::uint32_t)));
                    }
                }
            }
        }
        if (!is) {
            throw std::runtime_error("Corrupted HNSWIndex payload");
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
    using DistNode = std::pair<float, std::uint32_t>;

    std::size_t max_links_for_level(int level) const noexcept {
        return level == 0 ? m0_ : m_;
    }

    int sample_level() {
        std::uniform_real_distribution<double> dist(1e-9, 1.0);
        double u = dist(rng_);
        return static_cast<int>(-std::log(u) * level_mult_);
    }

    // Search a single layer during graph construction (distance computed against existing node `query_id`)
    std::vector<DistNode> search_layer_internal(
        std::uint32_t query_id,
        std::uint32_t entry_id,
        std::size_t ef,
        int level,
        VisitedTracker& visited) const {
        visited.reset(store_.size());
        visited.visit(entry_id);

        float entry_dist = store_.distance_pair(query_id, entry_id);
        std::priority_queue<DistNode, std::vector<DistNode>, std::greater<DistNode>> candidates;
        std::priority_queue<DistNode> results;  // max-heap by distance

        candidates.emplace(entry_dist, entry_id);
        results.emplace(entry_dist, entry_id);

        while (!candidates.empty()) {
            auto [c_dist, c_node] = candidates.top();
            candidates.pop();

            if (c_dist > results.top().first && results.size() >= ef) {
                break;
            }

            for (std::uint32_t nb : links_[c_node][level]) {
                if (!visited.visit(nb)) continue;
                float d = store_.distance_pair(query_id, nb);
                if (results.size() < ef || d < results.top().first) {
                    candidates.emplace(d, nb);
                    results.emplace(d, nb);
                    if (results.size() > ef) {
                        results.pop();
                    }
                }
            }
        }

        std::vector<DistNode> ordered;
        ordered.reserve(results.size());
        while (!results.empty()) {
            ordered.push_back(results.top());
            results.pop();
        }
        std::reverse(ordered.begin(), ordered.end());
        return ordered;
    }

    // Algorithm 3 (naive closest-M) vs. Algorithm 4 (diversity heuristic with pruned fallback)
    std::vector<std::uint32_t> select_neighbors(
        std::uint32_t base_id,
        const std::vector<DistNode>& sorted_candidates,
        std::size_t max_conn) const {
        std::vector<std::uint32_t> selected;
        selected.reserve(max_conn);

        if (!use_heuristic_) {
            for (const auto& [dist, node] : sorted_candidates) {
                if (node == base_id) continue;
                selected.push_back(node);
                if (selected.size() == max_conn) break;
            }
            return selected;
        }

        // Algorithm 4: Diversity heuristic (prevents isolated cluster bottlenecks)
        std::vector<DistNode> discarded;
        discarded.reserve(sorted_candidates.size());

        for (const auto& [dist_to_base, cand] : sorted_candidates) {
            if (cand == base_id) continue;
            bool good = true;
            for (std::uint32_t chosen : selected) {
                if (store_.distance_pair(cand, chosen) < dist_to_base) {
                    good = false;
                    break;
                }
            }
            if (good) {
                selected.push_back(cand);
                if (selected.size() == max_conn) break;
            } else {
                discarded.emplace_back(dist_to_base, cand);
            }
        }

        // keepPrunedConnections = true: backfill to preserve degree and graph connectivity
        for (const auto& [dist_to_base, cand] : discarded) {
            if (selected.size() >= max_conn) break;
            selected.push_back(cand);
        }
        return selected;
    }

    std::vector<SearchResult> search_with_tracker(
        const float* query_vec,
        std::size_t k,
        std::size_t ef_override,
        const std::vector<std::uint8_t>* allowed_mask,
        VisitedTracker& visited) const {
        PreparedQuery q = store_.prepare_query(query_vec);

        std::uint32_t curr_obj = entry_point_;
        float curr_dist = store_.distance(curr_obj, q);

        // Greedy descent on upper layers (levels max_level_ .. 1)
        for (int l = max_level_; l > 0; --l) {
            bool changed = true;
            while (changed) {
                changed = false;
                for (std::uint32_t nb : links_[curr_obj][l]) {
                    float d = store_.distance(nb, q);
                    if (d < curr_dist) {
                        curr_dist = d;
                        curr_obj = nb;
                        changed = true;
                    }
                }
            }
        }

        // Layer-0 beam search with optional predicate mask
        const std::size_t ef = std::max(k, ef_override > 0 ? ef_override : ef_search_);
        visited.reset(store_.size());
        visited.visit(curr_obj);

        std::priority_queue<DistNode, std::vector<DistNode>, std::greater<DistNode>> candidates;
        std::priority_queue<DistNode> valid_results;  // max-heap on distance of predicate-valid nodes

        candidates.emplace(curr_dist, curr_obj);
        auto is_valid = [&](std::uint32_t node) noexcept -> bool {
            if (deleted_[node]) return false;
            if (allowed_mask != nullptr && (*allowed_mask)[node] == 0) return false;
            return true;
        };

        if (is_valid(curr_obj)) {
            valid_results.emplace(curr_dist, curr_obj);
        }

        // Track worst distance among all explored top-ef nodes so traversal doesn't stall when
        // the initial region has few predicate-matching nodes.
        std::priority_queue<float> explore_bound;
        explore_bound.push(curr_dist);

        while (!candidates.empty()) {
            auto [c_dist, c_node] = candidates.top();
            candidates.pop();

            if (valid_results.size() >= ef && c_dist > valid_results.top().first) {
                break;
            }
            if (valid_results.size() < ef && explore_bound.size() >= ef && c_dist > explore_bound.top()) {
                // Keep exploring up to 2x ef budget when filtered matches are sparse
                if (explore_bound.size() >= ef * 2) {
                    break;
                }
            }

            for (std::uint32_t nb : links_[c_node][0]) {
                if (!visited.visit(nb)) continue;
                float d = store_.distance(nb, q);

                const bool should_expand =
                    (valid_results.size() < ef)
                        ? (explore_bound.size() < ef * 2 || d < explore_bound.top())
                        : (d < valid_results.top().first);

                if (should_expand) {
                    candidates.emplace(d, nb);
                    explore_bound.push(d);
                    if (explore_bound.size() > ef * 2) {
                        explore_bound.pop();
                    }
                    if (is_valid(nb)) {
                        if (valid_results.size() < ef) {
                            valid_results.emplace(d, nb);
                        } else if (d < valid_results.top().first) {
                            valid_results.pop();
                            valid_results.emplace(d, nb);
                        }
                    }
                }
            }
        }

        while (valid_results.size() > k) {
            valid_results.pop();
        }
        std::vector<SearchResult> results;
        results.reserve(valid_results.size());
        while (!valid_results.empty()) {
            auto [dist, idx] = valid_results.top();
            valid_results.pop();
            results.push_back(SearchResult{internal_to_external_[idx], 1.0f - dist});
        }
        std::reverse(results.begin(), results.end());
        return results;
    }

    std::vector<SearchResult> exact_scan_subset(
        const float* query_vec,
        std::size_t k,
        const std::vector<std::uint32_t>& subset) const {
        PreparedQuery q = store_.prepare_query(query_vec);
        std::priority_queue<DistNode> top_k;
        for (std::uint32_t idx : subset) {
            float d = store_.distance(idx, q);
            if (top_k.size() < k) {
                top_k.emplace(d, idx);
            } else if (d < top_k.top().first) {
                top_k.pop();
                top_k.emplace(d, idx);
            }
        }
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
    std::size_t m_ = 16;
    std::size_t m0_ = 32;
    std::size_t ef_construction_ = 200;
    std::size_t ef_search_ = 64;
    bool use_heuristic_ = true;
    double level_mult_ = 1.0;
    std::mt19937_64 rng_;

    int max_level_ = -1;
    std::uint32_t entry_point_ = 0;

    std::vector<std::int64_t> internal_to_external_;
    std::vector<std::uint8_t> deleted_;
    std::vector<int> node_levels_;
    std::vector<std::vector<std::vector<std::uint32_t>>> links_;
    std::unordered_map<std::int64_t, std::uint32_t> external_to_internal_;
    std::size_t active_count_ = 0;
    VisitedTracker build_visited_{0};
};

}  // namespace joblens
