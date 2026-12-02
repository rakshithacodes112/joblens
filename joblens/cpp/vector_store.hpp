#pragma once

#include <cstddef>
#include <cstdint>
#include <istream>
#include <ostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "simd_ops.hpp"

namespace joblens {

enum class Quantization : std::uint8_t {
    FP32 = 0,
    INT8 = 1,
};

inline Quantization parse_quantization(const std::string& mode) {
    if (mode == "fp32" || mode == "FP32" || mode == "float32") {
        return Quantization::FP32;
    }
    if (mode == "int8" || mode == "INT8" || mode == "sq8") {
        return Quantization::INT8;
    }
    throw std::invalid_argument("Unsupported quantization mode: '" + mode + "' (expected 'fp32' or 'int8')");
}

inline std::string quantization_name(Quantization q) {
    return q == Quantization::INT8 ? "int8" : "fp32";
}

struct PreparedQuery {
    std::vector<float> fp32;
    std::vector<std::int8_t> i8;
    float i8_scale = 0.0f;
};

class VectorStore {
public:
    VectorStore() = default;

    VectorStore(std::size_t dim, Quantization quant) : dim_(dim), quant_(quant) {
        if (dim_ == 0) {
            throw std::invalid_argument("Vector dimension must be > 0");
        }
    }

    std::size_t dim() const noexcept { return dim_; }
    Quantization quantization() const noexcept { return quant_; }
    std::size_t size() const noexcept { return count_; }

    void reserve(std::size_t capacity) {
        if (quant_ == Quantization::FP32) {
            fp32_data_.reserve(capacity * dim_);
        } else {
            i8_data_.reserve(capacity * dim_);
            i8_scales_.reserve(capacity);
        }
    }

    PreparedQuery prepare_query(const float* raw_vec) const {
        PreparedQuery q;
        q.fp32.resize(dim_);
        normalize_vector(raw_vec, q.fp32.data(), dim_);
        if (quant_ == Quantization::INT8) {
            q.i8.resize(dim_);
            quantize_i8(q.fp32.data(), q.i8.data(), q.i8_scale, dim_);
        }
        return q;
    }

    std::uint32_t append(const float* raw_vec) {
        std::vector<float> norm(dim_);
        normalize_vector(raw_vec, norm.data(), dim_);

        if (quant_ == Quantization::FP32) {
            fp32_data_.insert(fp32_data_.end(), norm.begin(), norm.end());
        } else {
            std::size_t offset = i8_data_.size();
            i8_data_.resize(offset + dim_);
            float scale = 0.0f;
            quantize_i8(norm.data(), i8_data_.data() + offset, scale, dim_);
            i8_scales_.push_back(scale);
        }
        return static_cast<std::uint32_t>(count_++);
    }

    float distance(std::uint32_t idx, const PreparedQuery& q) const noexcept {
        if (quant_ == Quantization::FP32) {
            const float* v = fp32_data_.data() + static_cast<std::size_t>(idx) * dim_;
            return clamp_cosine_distance(dot_f32(v, q.fp32.data(), dim_));
        }
        const std::int8_t* v = i8_data_.data() + static_cast<std::size_t>(idx) * dim_;
        float sim = static_cast<float>(dot_i8(v, q.i8.data(), dim_)) * (i8_scales_[idx] * q.i8_scale);
        return clamp_cosine_distance(sim);
    }

    float distance_pair(std::uint32_t a, std::uint32_t b) const noexcept {
        if (quant_ == Quantization::FP32) {
            const float* va = fp32_data_.data() + static_cast<std::size_t>(a) * dim_;
            const float* vb = fp32_data_.data() + static_cast<std::size_t>(b) * dim_;
            return clamp_cosine_distance(dot_f32(va, vb, dim_));
        }
        const std::int8_t* va = i8_data_.data() + static_cast<std::size_t>(a) * dim_;
        const std::int8_t* vb = i8_data_.data() + static_cast<std::size_t>(b) * dim_;
        float sim = static_cast<float>(dot_i8(va, vb, dim_)) * (i8_scales_[a] * i8_scales_[b]);
        return clamp_cosine_distance(sim);
    }

    std::size_t memory_bytes() const noexcept {
        return fp32_data_.size() * sizeof(float)
             + i8_data_.size() * sizeof(std::int8_t)
             + i8_scales_.size() * sizeof(float);
    }

    void serialize(std::ostream& os) const {
        std::uint64_t dim64 = dim_;
        std::uint64_t count64 = count_;
        std::uint8_t qbyte = static_cast<std::uint8_t>(quant_);
        os.write(reinterpret_cast<const char*>(&dim64), sizeof(dim64));
        os.write(reinterpret_cast<const char*>(&count64), sizeof(count64));
        os.write(reinterpret_cast<const char*>(&qbyte), sizeof(qbyte));
        if (quant_ == Quantization::FP32) {
            if (!fp32_data_.empty()) {
                os.write(reinterpret_cast<const char*>(fp32_data_.data()),
                         static_cast<std::streamsize>(fp32_data_.size() * sizeof(float)));
            }
        } else {
            if (!i8_data_.empty()) {
                os.write(reinterpret_cast<const char*>(i8_data_.data()),
                         static_cast<std::streamsize>(i8_data_.size() * sizeof(std::int8_t)));
                os.write(reinterpret_cast<const char*>(i8_scales_.data()),
                         static_cast<std::streamsize>(i8_scales_.size() * sizeof(float)));
            }
        }
    }

    void deserialize(std::istream& is) {
        std::uint64_t dim64 = 0, count64 = 0;
        std::uint8_t qbyte = 0;
        is.read(reinterpret_cast<char*>(&dim64), sizeof(dim64));
        is.read(reinterpret_cast<char*>(&count64), sizeof(count64));
        is.read(reinterpret_cast<char*>(&qbyte), sizeof(qbyte));
        if (!is) {
            throw std::runtime_error("Corrupted vector store header");
        }
        dim_ = static_cast<std::size_t>(dim64);
        count_ = static_cast<std::size_t>(count64);
        quant_ = static_cast<Quantization>(qbyte);
        fp32_data_.clear();
        i8_data_.clear();
        i8_scales_.clear();

        if (quant_ == Quantization::FP32) {
            fp32_data_.resize(count_ * dim_);
            if (!fp32_data_.empty()) {
                is.read(reinterpret_cast<char*>(fp32_data_.data()),
                        static_cast<std::streamsize>(fp32_data_.size() * sizeof(float)));
            }
        } else if (quant_ == Quantization::INT8) {
            i8_data_.resize(count_ * dim_);
            i8_scales_.resize(count_);
            if (!i8_data_.empty()) {
                is.read(reinterpret_cast<char*>(i8_data_.data()),
                        static_cast<std::streamsize>(i8_data_.size() * sizeof(std::int8_t)));
                is.read(reinterpret_cast<char*>(i8_scales_.data()),
                        static_cast<std::streamsize>(i8_scales_.size() * sizeof(float)));
            }
        } else {
            throw std::runtime_error("Unknown quantization type in serialized store");
        }
        if (!is) {
            throw std::runtime_error("Corrupted vector store payload");
        }
    }

private:
    std::size_t dim_ = 0;
    std::size_t count_ = 0;
    Quantization quant_ = Quantization::FP32;
    std::vector<float> fp32_data_;
    std::vector<std::int8_t> i8_data_;
    std::vector<float> i8_scales_;
};

}  // namespace joblens
