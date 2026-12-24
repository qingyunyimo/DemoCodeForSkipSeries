#pragma once

#include <cblas.h>
#include <immintrin.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <eigen3/Eigen/Dense>
#include <stdexcept>
#include <string>
#include <vector>

namespace pipeann {

enum class PCAProjMode {
  EIGEN_FULL,   // Original baseline: Eigen FP64 full D x D + per-query mean subtraction
  EIGEN_TRUNC,  // Eigen FP64 truncated D x out_dim + per-query mean subtraction
  BLAS_FULL,    // CBLAS/MKL FP32 full D x D + fused precomputed bias (-mean * P)
  BLAS_TRUNC,   // CBLAS/MKL FP32 truncated D x out_dim + fused precomputed bias
  SIMD_TRUNC,   // AVX-512 (or scalar fallback) FP32 strip-blocked FMA D x out_dim + fused bias
  BF16_TRUNC    // BF16-stored P_sub (half cache footprint) with AVX-512 FMA D x out_dim + fused bias
};

inline PCAProjMode parse_pca_proj_mode(const std::string &value) {
  if (value == "eigen-full") return PCAProjMode::EIGEN_FULL;
  if (value == "eigen-trunc") return PCAProjMode::EIGEN_TRUNC;
  if (value == "blas-full") return PCAProjMode::BLAS_FULL;
  if (value == "blas-trunc") return PCAProjMode::BLAS_TRUNC;
  if (value == "simd-trunc") return PCAProjMode::SIMD_TRUNC;
  if (value == "bf16-trunc") return PCAProjMode::BF16_TRUNC;
  throw std::invalid_argument(
      "pca-mode must be one of: eigen-full, eigen-trunc, blas-full, blas-trunc, simd-trunc, bf16-trunc");
}

inline const char *pca_proj_mode_name(PCAProjMode mode) {
  switch (mode) {
    case PCAProjMode::EIGEN_FULL: return "eigen-full";
    case PCAProjMode::EIGEN_TRUNC: return "eigen-trunc";
    case PCAProjMode::BLAS_FULL: return "blas-full";
    case PCAProjMode::BLAS_TRUNC: return "blas-trunc";
    case PCAProjMode::SIMD_TRUNC: return "simd-trunc";
    case PCAProjMode::BF16_TRUNC: return "bf16-trunc";
  }
  return "unknown";
}

inline bool pca_proj_mode_is_truncated(PCAProjMode mode) {
  return mode == PCAProjMode::EIGEN_TRUNC || mode == PCAProjMode::BLAS_TRUNC ||
         mode == PCAProjMode::SIMD_TRUNC || mode == PCAProjMode::BF16_TRUNC;
}

class PCAProjector {
 public:
  PCAProjector() = default;
  ~PCAProjector() { release(); }

  PCAProjector(const PCAProjector &) = delete;
  PCAProjector &operator=(const PCAProjector &) = delete;

  // Initializes the projector from raw row-major projection matrix P (in_dim x proj_cols)
  // and mean vector (length in_dim). out_dim is the requested output dimension (<= proj_cols).
  void init(PCAProjMode mode, const float *full_proj, size_t in_dim, size_t proj_cols,
            const float *mean, size_t target_out_dim) {
    release();
    if (full_proj == nullptr || mean == nullptr || in_dim == 0 || proj_cols == 0) {
      throw std::invalid_argument("invalid PCA projection inputs");
    }
    if (target_out_dim == 0 || target_out_dim > proj_cols) {
      throw std::invalid_argument("target PCA output dimension out of range");
    }

    mode_ = mode;
    in_dim_ = in_dim;
    out_dim_ = pca_proj_mode_is_truncated(mode) ? target_out_dim : proj_cols;
    padded_out_dim_ = (out_dim_ + 15) & ~static_cast<size_t>(15);

    mean_.assign(mean, mean + in_dim_);

    // Row-major (in_dim_ x out_dim_) FP32 projection submatrix for BLAS and Eigen paths.
    proj_rm_.resize(in_dim_ * out_dim_);
    for (size_t r = 0; r < in_dim_; ++r) {
      std::memcpy(proj_rm_.data() + r * out_dim_, full_proj + r * proj_cols, out_dim_ * sizeof(float));
    }

    // Precompute fused bias b = -mean * P_sub in FP64 for numerical accuracy.
    bias_ = alloc_aligned<float>(padded_out_dim_);
    std::memset(bias_, 0, padded_out_dim_ * sizeof(float));
    for (size_t c = 0; c < out_dim_; ++c) {
      double acc = 0.0;
      for (size_t r = 0; r < in_dim_; ++r) {
        acc += static_cast<double>(mean_[r]) * static_cast<double>(proj_rm_[r * out_dim_ + c]);
      }
      bias_[c] = static_cast<float>(-acc);
    }

    if (mode_ == PCAProjMode::EIGEN_FULL || mode_ == PCAProjMode::EIGEN_TRUNC) {
      eigen_proj_.resize(static_cast<Eigen::Index>(in_dim_), static_cast<Eigen::Index>(out_dim_));
      for (size_t r = 0; r < in_dim_; ++r) {
        for (size_t c = 0; c < out_dim_; ++c) {
          eigen_proj_(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(c)) =
              static_cast<double>(proj_rm_[r * out_dim_ + c]);
        }
      }
    }

    if (mode_ == PCAProjMode::SIMD_TRUNC) {
      // Pack into contiguous 128-column strips: strip s holds columns [s*128, s*128 + strip_w).
      // Within each strip, row r is contiguous, so outer-product broadcast FMA streams linearly
      // through L2 cache while keeping all strip accumulators in ZMM registers.
      packed_f32_ = alloc_aligned<float>(in_dim_ * padded_out_dim_);
      std::memset(packed_f32_, 0, in_dim_ * padded_out_dim_ * sizeof(float));
      for (size_t c0 = 0; c0 < padded_out_dim_; c0 += kStripWidth) {
        const size_t strip_w = std::min(kStripWidth, padded_out_dim_ - c0);
        const size_t valid_w = (c0 < out_dim_) ? std::min(strip_w, out_dim_ - c0) : 0;
        float *dst = packed_f32_ + c0 * in_dim_;
        for (size_t r = 0; r < in_dim_; ++r) {
          if (valid_w > 0) {
            std::memcpy(dst + r * strip_w, proj_rm_.data() + r * out_dim_ + c0, valid_w * sizeof(float));
          }
        }
      }
    }

    if (mode_ == PCAProjMode::BF16_TRUNC) {
      packed_bf16_ = alloc_aligned<uint16_t>(in_dim_ * padded_out_dim_);
      std::memset(packed_bf16_, 0, in_dim_ * padded_out_dim_ * sizeof(uint16_t));
      for (size_t c0 = 0; c0 < padded_out_dim_; c0 += kStripWidth) {
        const size_t strip_w = std::min(kStripWidth, padded_out_dim_ - c0);
        const size_t valid_w = (c0 < out_dim_) ? std::min(strip_w, out_dim_ - c0) : 0;
        uint16_t *dst = packed_bf16_ + c0 * in_dim_;
        for (size_t r = 0; r < in_dim_; ++r) {
          for (size_t j = 0; j < valid_w; ++j) {
            dst[r * strip_w + j] = float_to_bf16(proj_rm_[r * out_dim_ + c0 + j]);
          }
        }
      }
    }
  }

  PCAProjMode mode() const { return mode_; }
  size_t input_dim() const { return in_dim_; }
  size_t output_dim() const { return out_dim_; }

  size_t matrix_bytes() const {
    switch (mode_) {
      case PCAProjMode::EIGEN_FULL:
      case PCAProjMode::EIGEN_TRUNC:
        return in_dim_ * out_dim_ * sizeof(double);
      case PCAProjMode::BLAS_FULL:
      case PCAProjMode::BLAS_TRUNC:
        return in_dim_ * out_dim_ * sizeof(float);
      case PCAProjMode::SIMD_TRUNC:
        return in_dim_ * padded_out_dim_ * sizeof(float);
      case PCAProjMode::BF16_TRUNC:
        return in_dim_ * padded_out_dim_ * sizeof(uint16_t);
    }
    return 0;
  }

  // Project a single raw query vector (length in_dim_) into out (length out_dim_).
  void project_one(const float *query, float *out) const {
    switch (mode_) {
      case PCAProjMode::EIGEN_FULL:
      case PCAProjMode::EIGEN_TRUNC: {
        Eigen::RowVectorXd q(static_cast<Eigen::Index>(in_dim_));
        for (size_t d = 0; d < in_dim_; ++d) {
          q(static_cast<Eigen::Index>(d)) = static_cast<double>(query[d] - mean_[d]);
        }
        Eigen::RowVectorXd res = q * eigen_proj_;
        for (size_t c = 0; c < out_dim_; ++c) {
          out[c] = static_cast<float>(res(static_cast<Eigen::Index>(c)));
        }
        return;
      }
      case PCAProjMode::BLAS_FULL:
      case PCAProjMode::BLAS_TRUNC: {
        std::memcpy(out, bias_, out_dim_ * sizeof(float));
        cblas_sgemv(CblasRowMajor, CblasTrans, static_cast<int>(in_dim_), static_cast<int>(out_dim_),
                    1.0f, proj_rm_.data(), static_cast<int>(out_dim_), query, 1, 1.0f, out, 1);
        return;
      }
      case PCAProjMode::SIMD_TRUNC:
        project_one_simd_f32(query, out);
        return;
      case PCAProjMode::BF16_TRUNC:
        project_one_simd_bf16(query, out);
        return;
    }
  }

  // Project a batch of n_queries raw queries (n_queries x in_dim_) into out (n_queries x out_dim_).
  void project_batch(const float *queries, size_t n_queries, float *out) const {
    if (n_queries == 0) return;
    switch (mode_) {
      case PCAProjMode::EIGEN_FULL:
      case PCAProjMode::EIGEN_TRUNC: {
        Eigen::MatrixXd A(static_cast<Eigen::Index>(n_queries), static_cast<Eigen::Index>(in_dim_));
        for (size_t i = 0; i < n_queries; ++i) {
          const float *q = queries + i * in_dim_;
          for (size_t d = 0; d < in_dim_; ++d) {
            A(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(d)) =
                static_cast<double>(q[d] - mean_[d]);
          }
        }
        Eigen::MatrixXd C = A * eigen_proj_;
        for (size_t i = 0; i < n_queries; ++i) {
          float *dst = out + i * out_dim_;
          for (size_t c = 0; c < out_dim_; ++c) {
            dst[c] = static_cast<float>(C(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(c)));
          }
        }
        return;
      }
      case PCAProjMode::BLAS_FULL:
      case PCAProjMode::BLAS_TRUNC: {
        for (size_t i = 0; i < n_queries; ++i) {
          std::memcpy(out + i * out_dim_, bias_, out_dim_ * sizeof(float));
        }
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, static_cast<int>(n_queries),
                    static_cast<int>(out_dim_), static_cast<int>(in_dim_), 1.0f, queries,
                    static_cast<int>(in_dim_), proj_rm_.data(), static_cast<int>(out_dim_), 1.0f,
                    out, static_cast<int>(out_dim_));
        return;
      }
      case PCAProjMode::SIMD_TRUNC: {
        for (size_t i = 0; i < n_queries; ++i) {
          project_one_simd_f32(queries + i * in_dim_, out + i * out_dim_);
        }
        return;
      }
      case PCAProjMode::BF16_TRUNC: {
        for (size_t i = 0; i < n_queries; ++i) {
          project_one_simd_bf16(queries + i * in_dim_, out + i * out_dim_);
        }
        return;
      }
    }
  }

 private:
  static constexpr size_t kStripWidth = 128;

  template<typename ElemT>
  static ElemT *alloc_aligned(size_t count) {
    const size_t bytes = ((count * sizeof(ElemT) + 63) / 64) * 64;
    void *ptr = std::aligned_alloc(64, std::max<size_t>(bytes, 64));
    if (ptr == nullptr) throw std::bad_alloc();
    return static_cast<ElemT *>(ptr);
  }

  static inline uint16_t float_to_bf16(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7fffu + lsb;
    return static_cast<uint16_t>(bits >> 16);
  }

  void release() {
    if (bias_ != nullptr) {
      std::free(bias_);
      bias_ = nullptr;
    }
    if (packed_f32_ != nullptr) {
      std::free(packed_f32_);
      packed_f32_ = nullptr;
    }
    if (packed_bf16_ != nullptr) {
      std::free(packed_bf16_);
      packed_bf16_ = nullptr;
    }
  }

  void project_one_simd_f32(const float *q, float *out) const {
#if defined(__AVX512F__)
    alignas(64) float tail_buf[kStripWidth];
    for (size_t c0 = 0; c0 < padded_out_dim_; c0 += kStripWidth) {
      const size_t strip_w = std::min(kStripWidth, padded_out_dim_ - c0);
      const float *strip_ptr = packed_f32_ + c0 * in_dim_;
      const float *b = bias_ + c0;

      if (strip_w == 128) {
        __m512 a0 = _mm512_load_ps(b + 0);
        __m512 a1 = _mm512_load_ps(b + 16);
        __m512 a2 = _mm512_load_ps(b + 32);
        __m512 a3 = _mm512_load_ps(b + 48);
        __m512 a4 = _mm512_load_ps(b + 64);
        __m512 a5 = _mm512_load_ps(b + 80);
        __m512 a6 = _mm512_load_ps(b + 96);
        __m512 a7 = _mm512_load_ps(b + 112);

        const float *row = strip_ptr;
        for (size_t r = 0; r < in_dim_; ++r, row += 128) {
          const __m512 vq = _mm512_set1_ps(q[r]);
          a0 = _mm512_fmadd_ps(vq, _mm512_load_ps(row + 0), a0);
          a1 = _mm512_fmadd_ps(vq, _mm512_load_ps(row + 16), a1);
          a2 = _mm512_fmadd_ps(vq, _mm512_load_ps(row + 32), a2);
          a3 = _mm512_fmadd_ps(vq, _mm512_load_ps(row + 48), a3);
          a4 = _mm512_fmadd_ps(vq, _mm512_load_ps(row + 64), a4);
          a5 = _mm512_fmadd_ps(vq, _mm512_load_ps(row + 80), a5);
          a6 = _mm512_fmadd_ps(vq, _mm512_load_ps(row + 96), a6);
          a7 = _mm512_fmadd_ps(vq, _mm512_load_ps(row + 112), a7);
        }

        if (c0 + 128 <= out_dim_) {
          _mm512_storeu_ps(out + c0 + 0, a0);
          _mm512_storeu_ps(out + c0 + 16, a1);
          _mm512_storeu_ps(out + c0 + 32, a2);
          _mm512_storeu_ps(out + c0 + 48, a3);
          _mm512_storeu_ps(out + c0 + 64, a4);
          _mm512_storeu_ps(out + c0 + 80, a5);
          _mm512_storeu_ps(out + c0 + 96, a6);
          _mm512_storeu_ps(out + c0 + 112, a7);
        } else {
          _mm512_store_ps(tail_buf + 0, a0);
          _mm512_store_ps(tail_buf + 16, a1);
          _mm512_store_ps(tail_buf + 32, a2);
          _mm512_store_ps(tail_buf + 48, a3);
          _mm512_store_ps(tail_buf + 64, a4);
          _mm512_store_ps(tail_buf + 80, a5);
          _mm512_store_ps(tail_buf + 96, a6);
          _mm512_store_ps(tail_buf + 112, a7);
          std::memcpy(out + c0, tail_buf, (out_dim_ - c0) * sizeof(float));
        }
      } else {
        const size_t nvecs = strip_w / 16;
        __m512 acc[8];
        for (size_t v = 0; v < nvecs; ++v) {
          acc[v] = _mm512_load_ps(b + v * 16);
        }
        const float *row = strip_ptr;
        for (size_t r = 0; r < in_dim_; ++r, row += strip_w) {
          const __m512 vq = _mm512_set1_ps(q[r]);
          for (size_t v = 0; v < nvecs; ++v) {
            acc[v] = _mm512_fmadd_ps(vq, _mm512_load_ps(row + v * 16), acc[v]);
          }
        }
        for (size_t v = 0; v < nvecs; ++v) {
          _mm512_store_ps(tail_buf + v * 16, acc[v]);
        }
        std::memcpy(out + c0, tail_buf, (out_dim_ - c0) * sizeof(float));
      }
    }
#else
    std::memcpy(out, bias_, out_dim_ * sizeof(float));
    for (size_t r = 0; r < in_dim_; ++r) {
      const float qr = q[r];
      const float *row = proj_rm_.data() + r * out_dim_;
      for (size_t c = 0; c < out_dim_; ++c) {
        out[c] += qr * row[c];
      }
    }
#endif
  }

  void project_one_simd_bf16(const float *q, float *out) const {
#if defined(__AVX512F__)
    auto load_bf16_16 = [](const uint16_t *p) -> __m512 {
      const __m256i raw = _mm256_load_si256(reinterpret_cast<const __m256i *>(p));
      return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(raw), 16));
    };

    alignas(64) float tail_buf[kStripWidth];
    for (size_t c0 = 0; c0 < padded_out_dim_; c0 += kStripWidth) {
      const size_t strip_w = std::min(kStripWidth, padded_out_dim_ - c0);
      const uint16_t *strip_ptr = packed_bf16_ + c0 * in_dim_;
      const float *b = bias_ + c0;

      if (strip_w == 128) {
        __m512 a0 = _mm512_load_ps(b + 0);
        __m512 a1 = _mm512_load_ps(b + 16);
        __m512 a2 = _mm512_load_ps(b + 32);
        __m512 a3 = _mm512_load_ps(b + 48);
        __m512 a4 = _mm512_load_ps(b + 64);
        __m512 a5 = _mm512_load_ps(b + 80);
        __m512 a6 = _mm512_load_ps(b + 96);
        __m512 a7 = _mm512_load_ps(b + 112);

        const uint16_t *row = strip_ptr;
        for (size_t r = 0; r < in_dim_; ++r, row += 128) {
          const __m512 vq = _mm512_set1_ps(q[r]);
          a0 = _mm512_fmadd_ps(vq, load_bf16_16(row + 0), a0);
          a1 = _mm512_fmadd_ps(vq, load_bf16_16(row + 16), a1);
          a2 = _mm512_fmadd_ps(vq, load_bf16_16(row + 32), a2);
          a3 = _mm512_fmadd_ps(vq, load_bf16_16(row + 48), a3);
          a4 = _mm512_fmadd_ps(vq, load_bf16_16(row + 64), a4);
          a5 = _mm512_fmadd_ps(vq, load_bf16_16(row + 80), a5);
          a6 = _mm512_fmadd_ps(vq, load_bf16_16(row + 96), a6);
          a7 = _mm512_fmadd_ps(vq, load_bf16_16(row + 112), a7);
        }

        if (c0 + 128 <= out_dim_) {
          _mm512_storeu_ps(out + c0 + 0, a0);
          _mm512_storeu_ps(out + c0 + 16, a1);
          _mm512_storeu_ps(out + c0 + 32, a2);
          _mm512_storeu_ps(out + c0 + 48, a3);
          _mm512_storeu_ps(out + c0 + 64, a4);
          _mm512_storeu_ps(out + c0 + 80, a5);
          _mm512_storeu_ps(out + c0 + 96, a6);
          _mm512_storeu_ps(out + c0 + 112, a7);
        } else {
          _mm512_store_ps(tail_buf + 0, a0);
          _mm512_store_ps(tail_buf + 16, a1);
          _mm512_store_ps(tail_buf + 32, a2);
          _mm512_store_ps(tail_buf + 48, a3);
          _mm512_store_ps(tail_buf + 64, a4);
          _mm512_store_ps(tail_buf + 80, a5);
          _mm512_store_ps(tail_buf + 96, a6);
          _mm512_store_ps(tail_buf + 112, a7);
          std::memcpy(out + c0, tail_buf, (out_dim_ - c0) * sizeof(float));
        }
      } else {
        const size_t nvecs = strip_w / 16;
        __m512 acc[8];
        for (size_t v = 0; v < nvecs; ++v) {
          acc[v] = _mm512_load_ps(b + v * 16);
        }
        const uint16_t *row = strip_ptr;
        for (size_t r = 0; r < in_dim_; ++r, row += strip_w) {
          const __m512 vq = _mm512_set1_ps(q[r]);
          for (size_t v = 0; v < nvecs; ++v) {
            acc[v] = _mm512_fmadd_ps(vq, load_bf16_16(row + v * 16), acc[v]);
          }
        }
        for (size_t v = 0; v < nvecs; ++v) {
          _mm512_store_ps(tail_buf + v * 16, acc[v]);
        }
        std::memcpy(out + c0, tail_buf, (out_dim_ - c0) * sizeof(float));
      }
    }
#else
    std::memcpy(out, bias_, out_dim_ * sizeof(float));
    for (size_t r = 0; r < in_dim_; ++r) {
      const float qr = q[r];
      const uint16_t *row = packed_bf16_ + r * padded_out_dim_;
      for (size_t c = 0; c < out_dim_; ++c) {
        uint32_t bits = static_cast<uint32_t>(row[c]) << 16;
        float w = 0.0f;
        std::memcpy(&w, &bits, sizeof(w));
        out[c] += qr * w;
      }
    }
#endif
  }

  PCAProjMode mode_ = PCAProjMode::SIMD_TRUNC;
  size_t in_dim_ = 0;
  size_t out_dim_ = 0;
  size_t padded_out_dim_ = 0;
  std::vector<float> mean_;
  std::vector<float> proj_rm_;
  Eigen::MatrixXd eigen_proj_;
  float *bias_ = nullptr;
  float *packed_f32_ = nullptr;
  uint16_t *packed_bf16_ = nullptr;
};

}  // namespace pipeann
