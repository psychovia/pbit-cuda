// Automatic choice of threads per spin (p) and threads per block (B):
// minimize the predicted sweep time, or use the legacy wave count.
#pragma once
#include <algorithm>
#include <cstdio>
#include <vector>
#include "pbit_simulation.cuh"

template<CouplingLayout layout>
UpdateKernel get_update_kernel(int p) {
    if (p <= 32) return get_single_warp_kernel<layout>(p);
    switch (p) {
        case 64: return update_pbit_multiwarp<64, 0, layout>;
        case 128: return update_pbit_multiwarp<128, 0, layout>;
        case 256: return update_pbit_multiwarp<256, 0, layout>;
        case 512: return update_pbit_multiwarp<512, 0, layout>;
        case 1024: return update_pbit_multiwarp<1024, 0, layout>;
        default: return nullptr;
    }
}

struct LaunchConfig {
    UpdateKernel kernel = nullptr;
    int threads = 0;                 // B: threads per block
    int threads_per_spin = 0;        // p: threads per spin
    int sm_count = 0;                // S: number of SMs
    int resident_blocks_per_sm = 0;  // R: blocks one SM can hold at once
    long long waves_per_sweep = 0;   // sum_c W_c
    double sm_time = 0.0;           // Legacy tie-break: sum_c n_SM / p.
    double predicted_sweep_us = 0.0;
};

int ceil_div(long long n, long long d) {
    return (n + d - 1) / d;
}

// Eq. (1): G_c = ceil(n_c * p / B)
int color_blocks(const LaunchConfig& config, int n_spins) {
    return ceil_div(1LL * n_spins * config.threads_per_spin, config.threads);
}

// Eq. (3): W_c = ceil(G_c / (S*R))
int color_waves(const LaunchConfig& config, int n_blocks) {
    return ceil_div(n_blocks, config.sm_count * config.resident_blocks_per_sm);
}

// Total nonzeros per color, counted from the packed representation.
std::vector<double> color_mean_degrees(const std::vector<std::vector<int>>& color_nodes,
                                       const HostGraph& graph, CouplingLayout layout) {
    const auto& sparse = graph.sparse;
    int n = static_cast<int>(graph.m.size());
    std::vector<double> degrees;
    degrees.reserve(color_nodes.size());
    for (const auto& nodes : color_nodes) {
        size_t count = 0;
        if (layout == CouplingLayout::CSR) {
            for (int i : nodes) count += sparse.row_offsets[i + 1] - sparse.row_offsets[i];
        } else if (layout == CouplingLayout::ELL) {
            for (int i : nodes) {
                for (int slot = 0; slot < sparse.ell_width; ++slot) {
                    if (sparse.columns[size_t(slot) * n + i] < 0) break;
                    ++count;
                }
            }
        } else {
            count = size_t(n) * nodes.size();
        }
        degrees.push_back(nodes.empty() ? 0.0 : double(count) / nodes.size());
    }
    return degrees;
}

// Eq. (11), in microseconds. Spin-state reads are assumed to hit cache.
double predict_color_us(const BenchmarkOptions& opt, double bandwidth, int ell_width,
                        int n_spins, int n_sm, double degree, int p, int waves, int resident) {
    double bytes_per_spin = degree * sizeof(float) + sizeof(float) + sizeof(int);
    if (opt.layout != CouplingLayout::Dense) bytes_per_spin += degree * sizeof(int);
    if (opt.layout == CouplingLayout::CSR) bytes_per_spin += 2 * sizeof(size_t);
    if (opt.layout == CouplingLayout::ELL) {
        // Each lane can inspect one padding index before it stops.
        bytes_per_spin += std::min(double(p), ell_width - degree) * sizeof(int);
    }

    // The paper's p-fold gain assumes contiguous reads within a row. Cap it
    // at the useful row width for CSR. ELL's slots are strided within a row.
    double read_speedup = opt.layout == CouplingLayout::ELL ? 1.0
        : std::min(double(std::min(p, 32)), std::max(1.0, degree));
    double mem_us = 1e6 * n_spins * bytes_per_spin / bandwidth;
    double sm_us = 1e6 * n_sm * degree / (read_speedup * opt.model_rho);
    return std::max(mem_us, sm_us) + waves * opt.model_tail_us / resident + opt.model_sync_us;
}

LaunchConfig choose_launch(const std::vector<std::vector<int>>& color_nodes,
                           const HostGraph& graph, const BenchmarkOptions& opt) {
    bool use_time = opt.selection == "time";
    CouplingLayout layout = opt.layout;
    int device = 0;
    cudaDeviceProp prop{};
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaGetDeviceProperties(&prop, device) != cudaSuccess) return {};

    double bandwidth = 0.0;
    std::vector<double> degrees;
    if (use_time) {
        int memory_clock_khz = 0;
        if (cudaDeviceGetAttribute(&memory_clock_khz, cudaDevAttrMemoryClockRate, device) != cudaSuccess ||
            memory_clock_khz <= 0 || prop.memoryBusWidth <= 0) {
            fprintf(stderr, "Cannot query GPU memory bandwidth for --selection time\n");
            return {};
        }
        bandwidth = 2.0 * memory_clock_khz * 1000.0 * (prop.memoryBusWidth / 8.0)
                    * opt.model_bandwidth_efficiency;
        degrees = color_mean_degrees(color_nodes, graph, layout);
    }

    LaunchConfig best;
    // The timing derivation covers at most one warp. Explicit multiwarp
    // requests still work, with the modeled read speedup capped at 32.
    int max_p = use_time && opt.threads_per_spin == 0 ? 32 : 1024;
    for (int p = 1; p <= max_p; p *= 2) {
        if (opt.whole_warps_only == "on" && p < 32) continue;
        if (opt.threads_per_spin > 0 && p != opt.threads_per_spin) continue;

        UpdateKernel kernel;
        if (layout == CouplingLayout::CSR) kernel = get_update_kernel<CouplingLayout::CSR>(p);
        else if (layout == CouplingLayout::ELL) kernel = get_update_kernel<CouplingLayout::ELL>(p);
        else kernel = get_update_kernel<CouplingLayout::Dense>(p);
        cudaFuncAttributes attr{};
        if (cudaFuncGetAttributes(&attr, kernel) != cudaSuccess) continue;
        int max_threads = std::min(prop.maxThreadsPerBlock, attr.maxThreadsPerBlock);

        // auto mode searches powers of two; --threads tries just that one block size
        std::vector<int> block_sizes;
        if (opt.threads > 0) block_sizes.push_back(opt.threads);
        else for (int B = p; B <= max_threads; B *= 2) block_sizes.push_back(B);

        for (int B : block_sizes) {
            if (B > max_threads || B % p != 0) continue;

            // Eq. (2): ask CUDA how many blocks of this kernel fit on one SM
            int resident = 0;
            if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, kernel, B, 0) != cudaSuccess ||
                resident == 0) continue;

            LaunchConfig config;
            config.kernel = kernel;
            config.threads = B;
            config.threads_per_spin = p;
            config.sm_count = prop.multiProcessorCount;
            config.resident_blocks_per_sm = resident;

            for (size_t c = 0; c < color_nodes.size(); ++c) {
                int n_spins = static_cast<int>(color_nodes[c].size());
                if (n_spins == 0) continue;
                int n_blocks = color_blocks(config, n_spins);
                int waves = color_waves(config, n_blocks);
                config.waves_per_sweep += waves;

                // Eq. (6): spins assigned to the busiest SM in this color.
                int n_sm = std::min(n_spins, ceil_div(n_blocks, config.sm_count) * (B / p));
                config.sm_time += double(n_sm) / p;
                if (use_time) {
                    config.predicted_sweep_us += predict_color_us(opt, bandwidth, graph.sparse.ell_width,
                                                                  n_spins, n_sm, degrees[c], p, waves, resident);
                }
            }

            bool better = !best.kernel;
            if (best.kernel && use_time && config.predicted_sweep_us != best.predicted_sweep_us) {
                better = config.predicted_sweep_us < best.predicted_sweep_us;
            } else if (best.kernel) {
                better = config.waves_per_sweep < best.waves_per_sweep
                    || (config.waves_per_sweep == best.waves_per_sweep && config.sm_time < best.sm_time)
                    || (config.waves_per_sweep == best.waves_per_sweep && config.sm_time == best.sm_time
                        && config.threads < best.threads);
            }
            if (better) best = config;
        }
    }
    return best;
}

void print_launch_json(const LaunchConfig& config,
                       const std::vector<std::vector<int>>& color_nodes,
                       const BenchmarkOptions& opt) {
    printf(",\"selection\":\"%s\"", opt.selection.c_str());
    if (opt.selection == "time") {
        printf(",\"predicted_sweep_us\":%.9f", config.predicted_sweep_us);
    }
    printf(",\"block_size\":%d,\"threads_per_spin\":%d,\"sm_count\":%d,"
           "\"resident_blocks_per_sm\":%d,\"waves_per_sweep\":%lld,"
           "\"color_launches\":[",
           config.threads, config.threads_per_spin, config.sm_count,
           config.resident_blocks_per_sm, config.waves_per_sweep);
    for (size_t c = 0; c < color_nodes.size(); c++) {
        int n_spins = color_nodes[c].size();
        int n_blocks = color_blocks(config, n_spins);
        printf("%s{\"spins\":%d,\"blocks\":%d,\"waves\":%d}",
               c == 0 ? "" : ",", n_spins, n_blocks, color_waves(config, n_blocks));
    }
    printf("]");
}
