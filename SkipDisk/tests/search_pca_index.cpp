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
#include "utils/matrix.h"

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

std::vector<uint64_t> parse_l_values(int argc, char **argv, int first, uint64_t k) {
  std::vector<uint64_t> values;
  for (int i = first; i < argc; ++i) {
    std::stringstream fields(argv[i]);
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

int run_search(int argc, char **argv) {
  if (argc < 11) {
    std::cerr
        << "Usage: " << argv[0]
        << " <disk|memory|pq-memory> <index_prefix> <query.bin> <pca_dir>"
           " <truth.bin|-> <base.bin|-> <K> <beam_width> <loader_threads> <L1[,L2,...]> [L3 ...]\n";
    return 2;
  }

  const SearchMode mode = parse_mode(argv[1]);
  const std::string index_prefix = argv[2];
  const std::string query_path = argv[3];
  const std::string pca_dir = argv[4];
  const std::string truth_path = argv[5];
  const std::string base_path = argv[6];
  const uint64_t k = std::stoull(argv[7]);
  const uint64_t beam_width = std::stoull(argv[8]);
  const uint32_t loader_threads = static_cast<uint32_t>(std::stoul(argv[9]));
  const std::vector<uint64_t> l_values = parse_l_values(argc, argv, 10, k);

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

  Matrix<float> transformed_queries(const_cast<char *>(query_path.c_str()));
  Matrix<float> projection(const_cast<char *>(join_path(pca_dir, "3.bin").c_str()));
  float *mean = nullptr;
  size_t mean_count = 0;
  size_t mean_dim = 0;
  pipeann::load_bin<float>(join_path(pca_dir, "pcamean.bin"), mean, mean_count, mean_dim);
  if (mean_count != 1 || mean_dim != query_dim || transformed_queries.d != query_dim ||
      projection.n != query_dim) {
    delete[] queries;
    delete[] mean;
    throw std::runtime_error("query, PCA mean, or projection dimensions do not match");
  }
  for (size_t i = 0; i < transformed_queries.n; ++i) {
    for (size_t d = 0; d < transformed_queries.d; ++d) {
      transformed_queries.data[i * transformed_queries.d + d] -= mean[d];
    }
  }
  transformed_queries = mul(transformed_queries, projection);
  delete[] mean;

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

  std::cout << std::fixed << std::setprecision(2)
            << std::setw(8) << "L" << std::setw(14) << "QPS" << std::setw(16) << "AvgLat(us)"
            << std::setw(14) << "MeanHops" << std::setw(12) << "MeanIOs";
  if (calculate_recall) std::cout << std::setw(14) << ("Recall@" + std::to_string(k));
  std::cout << '\n';

  for (const uint64_t l : l_values) {
    std::vector<uint32_t> result_ids(query_count * k);
    std::vector<float> result_dists(query_count * k);
    std::vector<pipeann::QueryStats> stats(query_count);
    const auto start = std::chrono::steady_clock::now();

    if (mode == SearchMode::PCA_DISK_SEARCH) {
      for (int64_t i = 0; i < static_cast<int64_t>(query_count); ++i) {
        index.skipdisk_pca_search(transformed_queries.data + i * transformed_queries.d, k, l,
                                  result_ids.data() + i * k, result_dists.data() + i * k,
                                  beam_width, stats.data() + i);
      }
    } else if (mode == SearchMode::PCA_MEMORY_SEARCH) {
      for (int64_t i = 0; i < static_cast<int64_t>(query_count); ++i) {
        index.pca_memory_search(queries + i * query_dim,
                                transformed_queries.data + i * transformed_queries.d,
                                transformed_queries.d, k, l, result_ids.data() + i * k,
                                result_dists.data() + i * k, stats.data() + i);
      }
    } else {
      for (int64_t i = 0; i < static_cast<int64_t>(query_count); ++i) {
        index.pca_pq_memory_search(queries + i * query_dim,
                                   transformed_queries.data + i * transformed_queries.d,
                                   transformed_queries.d, k, l, result_ids.data() + i * k,
                                   result_dists.data() + i * k, stats.data() + i);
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
