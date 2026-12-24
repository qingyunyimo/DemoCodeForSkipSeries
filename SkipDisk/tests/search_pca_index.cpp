#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "aux_utils.h"
#include "linux_aligned_file_reader.h"
#include "nbr/dummy_nbr.h"
#include "nbr/pq_nbr.h"
#include "ssd_index.h"
#include "utils.h"
#include "utils/pca_projector.h"

namespace {

SearchMode parse_mode(const std::string &value) {
  if (value == "disk") return SearchMode::PCA_DISK_SEARCH;
  if (value == "memory") return SearchMode::PCA_MEMORY_SEARCH;
  if (value == "pq-memory") return SearchMode::PCA_PQ_MEMORY_SEARCH;
  throw std::invalid_argument("mode must be disk, memory, or pq-memory");
}

std::string join_path(const std::string &dir, const std::string &name) {
  if (dir.empty() || dir.back() == '/') return dir + name;
  return dir + "/" + name;
}

std::vector<uint64_t> parse_l_values(const std::vector<std::string> &args, size_t first, uint64_t k) {
  std::vector<uint64_t> values;
  for (size_t i = first; i < args.size(); ++i) {
    std::stringstream fields(args[i]);
    std::string field;
    while (std::getline(fields, field, ',')) {
      if (field.empty()) continue;
      size_t parsed = 0;
      const uint64_t value = std::stoull(field, &parsed);
      if (parsed != field.size() || value < k) {
        throw std::invalid_argument("every L must be an integer greater than or equal to K");
      }
      values.push_back(value);
    }
  }
  if (values.empty()) throw std::invalid_argument("at least one L value is required");
  return values;
}

void print_usage(const char *program) {
  std::cerr
      << "Usage: " << program
      << " [--pca-mode <eigen-full|eigen-trunc|blas-full|blas-trunc|simd-trunc|bf16-trunc>]"
         " [--online-pca]"
         " <disk|memory|pq-memory> <index_prefix> <query.bin> <pca_dir>"
         " <truth.bin|-> <base.bin|-> <K> <beam_width> <loader_threads> <L1[,L2,...]> [L3 ...]\n";
}

int run_search(int argc, char **argv) {
  pipeann::PCAProjMode pca_mode = pipeann::PCAProjMode::SIMD_TRUNC;
  bool online_pca = false;
  std::vector<std::string> positional;
  positional.reserve(static_cast<size_t>(argc));

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "-h" || arg == "--help") {
      print_usage(argv[0]);
      return 0;
    }
    if (arg == "--pca-mode") {
      if (i + 1 >= argc) throw std::invalid_argument("--pca-mode requires a value");
      pca_mode = pipeann::parse_pca_proj_mode(argv[++i]);
      continue;
    }
    if (arg.rfind("--pca-mode=", 0) == 0) {
      pca_mode = pipeann::parse_pca_proj_mode(arg.substr(std::strlen("--pca-mode=")));
      continue;
    }
    if (arg == "--online-pca") {
      online_pca = true;
      continue;
    }
    positional.push_back(arg);
  }

  if (positional.size() < 10) {
    print_usage(argv[0]);
    return 2;
  }

  const SearchMode mode = parse_mode(positional[0]);
  const std::string index_prefix = positional[1];
  const std::string query_path = positional[2];
  const std::string pca_dir = positional[3];
  const std::string truth_path = positional[4];
  const std::string base_path = positional[5];
  const uint64_t k = std::stoull(positional[6]);
  const uint64_t beam_width = std::stoull(positional[7]);
  const uint32_t loader_threads = static_cast<uint32_t>(std::stoul(positional[8]));
  const std::vector<uint64_t> l_values = parse_l_values(positional, 9, k);

  if (k == 0 || beam_width == 0 || loader_threads == 0) {
    throw std::invalid_argument("K, beam_width, and loader_threads must be positive");
  }
  if (mode != SearchMode::PCA_DISK_SEARCH && base_path == "-") {
    throw std::invalid_argument("memory modes require base.bin instead of -");
  }

  float *queries = nullptr;
  size_t query_count = 0;
  size_t query_dim = 0;
  pipeann::load_bin<float>(query_path, queries, query_count, query_dim);

  float *proj_raw = nullptr;
  size_t proj_rows = 0;
  size_t proj_cols = 0;
  pipeann::load_bin<float>(join_path(pca_dir, "3.bin"), proj_raw, proj_rows, proj_cols);

  float *mean = nullptr;
  size_t mean_count = 0;
  size_t mean_dim = 0;
  pipeann::load_bin<float>(join_path(pca_dir, "pcamean.bin"), mean, mean_count, mean_dim);
  if (mean_count != 1 || mean_dim != query_dim || proj_rows != query_dim) {
    delete[] queries;
    delete[] proj_raw;
    delete[] mean;
    throw std::runtime_error("query, PCA mean, or projection dimensions do not match");
  }

  unsigned *truth_ids = nullptr;
  float *truth_dists = nullptr;
  uint32_t *truth_tags = nullptr;
  size_t truth_count = 0;
  size_t truth_dim = 0;
  const bool calculate_recall = truth_path != "-";
  if (calculate_recall) {
    pipeann::load_truthset(truth_path, truth_ids, truth_dists, truth_count, truth_dim, &truth_tags);
    if (truth_count != query_count) {
      throw std::runtime_error("query and truth-set counts do not match");
    }
  }

  std::shared_ptr<AlignedFileReader> reader = std::make_shared<LinuxAlignedFileReader>();
  std::unique_ptr<pipeann::AbstractNeighbor<float>> neighbor;
  if (mode == SearchMode::PCA_PQ_MEMORY_SEARCH) {
    neighbor = std::make_unique<pipeann::PQNeighbor<float>>();
  } else {
    neighbor = std::make_unique<pipeann::DummyNeighbor<float>>();
  }
  pipeann::SSDIndex<float> index(pipeann::Metric::L2, reader, neighbor.get(), true);

  const int load_result = mode == SearchMode::PCA_PQ_MEMORY_SEARCH
                              ? index.load_pca_pq_index(index_prefix.c_str(), loader_threads)
                              : index.load_pca_index(index_prefix.c_str(), loader_threads);
  if (load_result != 0) return load_result;
  if (mode != SearchMode::PCA_DISK_SEARCH && index.load_base_vectors(base_path) != 0) return 1;

  // Disk mode stores full rotated PCA vectors on SSD and therefore requires all query_dim
  // projected dimensions; memory and pq-memory modes only need the first navi_dim_ dimensions.
  const size_t target_out_dim =
      (mode == SearchMode::PCA_DISK_SEARCH) ? query_dim : static_cast<size_t>(index.navi_dim_);
  if (mode == SearchMode::PCA_DISK_SEARCH && pipeann::pca_proj_mode_is_truncated(pca_mode)) {
    std::cout << "[PCA] Note: disk mode requires full " << query_dim
              << " projected dims for SSD reranking; running "
              << pipeann::pca_proj_mode_name(pca_mode) << " with out_dim=" << target_out_dim << ".\n";
  }

  pipeann::PCAProjector projector;
  projector.init(pca_mode, proj_raw, query_dim, proj_cols, mean, target_out_dim);
  delete[] proj_raw;
  delete[] mean;

  const size_t pca_out_dim = projector.output_dim();
  std::vector<float> transformed_queries(query_count * pca_out_dim);

  // Measure both batch projection time and single-query online projection time.
  const auto batch_t0 = std::chrono::steady_clock::now();
  projector.project_batch(queries, query_count, transformed_queries.data());
  const double batch_us =
      std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - batch_t0).count() /
      static_cast<double>(query_count);

  std::vector<float> single_buf(pca_out_dim);
  const auto online_t0 = std::chrono::steady_clock::now();
  for (size_t i = 0; i < query_count; ++i) {
    projector.project_one(queries + i * query_dim, single_buf.data());
  }
  const double online_us =
      std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - online_t0).count() /
      static_cast<double>(query_count);

  std::cout << std::fixed << std::setprecision(2)
            << "[PCA] mode=" << pipeann::pca_proj_mode_name(pca_mode)
            << " in_dim=" << query_dim << " out_dim=" << pca_out_dim
            << " mat_KB=" << (static_cast<double>(projector.matrix_bytes()) / 1024.0)
            << " batch_proj_us/q=" << batch_us
            << " online_proj_us/q=" << online_us
            << " timing=" << (online_pca ? "online-included" : "search-only") << '\n';

  std::cout << std::fixed << std::setprecision(2)
            << std::setw(8) << "L" << std::setw(14) << "QPS" << std::setw(16) << "AvgLat(us)"
            << std::setw(14) << "MeanHops" << std::setw(12) << "MeanIOs";
  if (calculate_recall) std::cout << std::setw(14) << ("Recall@" + std::to_string(k));
  std::cout << '\n';

  std::vector<float> online_pca_query(pca_out_dim);
  for (const uint64_t l : l_values) {
    std::vector<uint32_t> result_ids(query_count * k);
    std::vector<float> result_dists(query_count * k);
    std::vector<pipeann::QueryStats> stats(query_count);
    const auto start = std::chrono::steady_clock::now();

    if (mode == SearchMode::PCA_DISK_SEARCH) {
      for (int64_t i = 0; i < static_cast<int64_t>(query_count); ++i) {
        const float *pca_q = transformed_queries.data() + i * pca_out_dim;
        if (online_pca) {
          projector.project_one(queries + i * query_dim, online_pca_query.data());
          pca_q = online_pca_query.data();
        }
        index.skipdisk_pca_search(pca_q, k, l, result_ids.data() + i * k,
                                  result_dists.data() + i * k, beam_width, stats.data() + i);
      }
    } else if (mode == SearchMode::PCA_MEMORY_SEARCH) {
      for (int64_t i = 0; i < static_cast<int64_t>(query_count); ++i) {
        const float *pca_q = transformed_queries.data() + i * pca_out_dim;
        if (online_pca) {
          projector.project_one(queries + i * query_dim, online_pca_query.data());
          pca_q = online_pca_query.data();
        }
        index.pca_memory_search(queries + i * query_dim, pca_q, pca_out_dim, k, l,
                                result_ids.data() + i * k, result_dists.data() + i * k,
                                stats.data() + i);
      }
    } else {
      for (int64_t i = 0; i < static_cast<int64_t>(query_count); ++i) {
        const float *pca_q = transformed_queries.data() + i * pca_out_dim;
        if (online_pca) {
          projector.project_one(queries + i * query_dim, online_pca_query.data());
          pca_q = online_pca_query.data();
        }
        index.pca_pq_memory_search(queries + i * query_dim, pca_q, pca_out_dim, k, l,
                                   result_ids.data() + i * k, result_dists.data() + i * k,
                                   stats.data() + i);
      }
    }

    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    const double avg_latency = seconds * 1000000.0 / static_cast<double>(query_count);
    const float mean_hops = static_cast<float>(pipeann::get_mean_stats(
        stats.data(), query_count, [](const pipeann::QueryStats &s) { return s.n_hops; }));
    const float mean_ios = static_cast<float>(pipeann::get_mean_stats(
        stats.data(), query_count, [](const pipeann::QueryStats &s) { return s.n_ios; }));

    std::cout << std::setw(8) << l << std::setw(14) << (query_count / seconds)
              << std::setw(16) << avg_latency << std::setw(14) << mean_hops
              << std::setw(12) << mean_ios;
    if (calculate_recall) {
      const float recall = static_cast<float>(pipeann::calculate_recall(
          static_cast<uint32_t>(query_count), truth_ids, truth_dists,
          static_cast<uint32_t>(truth_dim), result_ids.data(), static_cast<uint32_t>(k),
          static_cast<uint32_t>(k)));
      std::cout << std::setw(14) << recall;
    }
    std::cout << '\n';
  }

  delete[] queries;
  delete[] truth_ids;
  delete[] truth_dists;
  delete[] truth_tags;
  return 0;
}

}  // namespace

int main(int argc, char **argv) {
  try {
    return run_search(argc, argv);
  } catch (const std::exception &error) {
    std::cerr << "Error: " << error.what() << '\n';
    return 1;
  }
}
