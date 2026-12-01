// p-bit update kernels.
//   update_pbit                   : original one thread per spin
//   update_pbit_execution<p>      : p <= 32 threads per spin, inside one warp
//   update_pbit_multiwarp<p>      : p > 32 threads per spin, across warps
// cache_policy only changes how J is read: 0 = plain load, 1 = __ldg, 2 = __ldcg.
#pragma once
#include "pbit_rng.cuh"

enum class CouplingLayout { Dense, CSR, ELL };

// Sparse indexing metadata. The J argument still points to the coupling values.
struct SparseIndex {
    const size_t* row_offsets = nullptr;  // CSR only
    const int* columns = nullptr;         // ELL padding uses -1
    int ell_width = 0;
};

// Every update kernel has the same arguments, so one function-pointer type covers all of them:
// (m, J, h, states, color_nodes, n_nodes_in_color, n_pbits, beta, sparse_index)
using UpdateKernel = void (*)(int*, const float*, const float*, RngState*,
                              const int*, int, int, float, SparseIndex);

__global__ void update_pbit(int* m, const float* J, const float* h,
                            curandState* states, const int* color_nodes,
                            int n_nodes_in_color, int n_pbits, float beta,
                            SparseIndex = {}) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_nodes_in_color) return;

    int i = color_nodes[tid];
    float I = h[i];
    for (int j = 0; j < n_pbits; j++) {
        I += J[i * n_pbits + j] * m[j];
    }

    float r = curand_uniform(&states[i]);
    float value = tanhf(beta * I) - (1.0f - 2.0f * r);
    m[i] = (value >= 0.0f) ? 1 : -1;
}


// Only J reads change; spins must always observe preceding color updates.
template<int cache_policy>
__device__ float read_coupling(const float* address) {
    if constexpr (cache_policy == 1) return __ldg(address);
    else if constexpr (cache_policy == 2) return __ldcg(address);
    else return *address;
}

// Each lane processes every p-th stored entry in the row.
template<CouplingLayout layout, int p, int cache_policy>
__device__ float coupling_sum(const float* J, SparseIndex index, const int* m,
                              int i, int n, int lane, float sum = 0.0f) {
    if constexpr (layout == CouplingLayout::CSR) {
        for (size_t k = index.row_offsets[i] + lane; k < index.row_offsets[i + 1]; k += p) {
            sum += read_coupling<cache_policy>(J + k) * m[index.columns[k]];
        }
    } else if constexpr (layout == CouplingLayout::ELL) {
        for (int slot = lane; slot < index.ell_width; slot += p) {
            size_t k = size_t(slot) * n + i;
            int j = index.columns[k];
            if (j < 0) break;  // Padding is at the end of each row.
            sum += read_coupling<cache_policy>(J + k) * m[j];
        }
    } else {
        for (int j = lane; j < n; j += p) {
            sum += read_coupling<cache_policy>(J + size_t(i) * n + j) * m[j];
        }
    }
    return sum;
}

// p = 1: one thread sums the whole row
template<int cache_policy = 0>
__device__ float thread_local_field(const float* J, const float* h, const int* m, int i, int n) {
    return coupling_sum<CouplingLayout::Dense, 1, cache_policy>(J, {}, m, i, n, 0, h[i]);
}

// p = 32: one warp sums the row, then shuffle-reduces
template<int cache_policy = 0, CouplingLayout layout = CouplingLayout::Dense>
__device__ float warp_local_field(const float* J, const float* h, const int* m, int i, int n,
                                  SparseIndex index = {}) {
    int lane = threadIdx.x % 32;
    float partial = coupling_sum<layout, 32, cache_policy>(J, index, m, i, n, lane);
    for (int offset = 16; offset > 0; offset /= 2) {
        partial += __shfl_down_sync(0xffffffff, partial, offset);
    }
    return h[i] + partial;
}

// 1 < p < 32: p lanes inside one warp share the row
template<int threads_per_spin, int cache_policy = 0, CouplingLayout layout = CouplingLayout::Dense>
__device__ float subwarp_local_field(const float* J, const float* h, const int* m,
                                     int i, int n, SparseIndex index) {
    int warp_lane = threadIdx.x % 32;
    int lane = warp_lane % threads_per_spin;
    unsigned mask = ((1u << threads_per_spin) - 1u) << (warp_lane - lane);
    float partial = coupling_sum<layout, threads_per_spin, cache_policy>(J, index, m, i, n, lane);
    for (int offset = threads_per_spin / 2; offset > 0; offset /= 2) {
        partial += __shfl_down_sync(mask, partial, offset, threads_per_spin);
    }
    return h[i] + partial;
}

// p <= 32: each spin lives inside one warp
template<int threads_per_spin, int cache_policy = 0, CouplingLayout layout = CouplingLayout::Dense>
__global__ void update_pbit_execution(int* m, const float* J, const float* h,
                                      RngState* states, const int* color_nodes,
                                      int n_nodes_in_color, int n_pbits, float beta,
                                      SparseIndex index) {
    int spin_in_color = blockIdx.x * (blockDim.x / threads_per_spin) + threadIdx.x / threads_per_spin;
    if (spin_in_color >= n_nodes_in_color) return;
    int i = color_nodes[spin_in_color];
    float I;
    if constexpr (threads_per_spin == 1) {
        I = coupling_sum<layout, 1, cache_policy>(J, index, m, i, n_pbits, 0, h[i]);
    } else if constexpr (threads_per_spin == 32) {
        I = warp_local_field<cache_policy, layout>(J, h, m, i, n_pbits, index);
    } else {
        I = subwarp_local_field<threads_per_spin, cache_policy, layout>(J, h, m, i, n_pbits, index);
    }

    if (threadIdx.x % threads_per_spin == 0) {
        float r = curand_uniform(&states[i]);
        float value = tanhf(beta * I) - (1.0f - 2.0f * r);
        m[i] = (value >= 0.0f) ? 1 : -1;
    }
}

// p > 32: reduce within each warp, then across that spin's warp sums
template<int threads_per_spin, int cache_policy = 0, CouplingLayout layout = CouplingLayout::Dense>
__global__ void update_pbit_multiwarp(int* m, const float* J, const float* h,
                                      RngState* states, const int* color_nodes,
                                      int n_nodes_in_color, int n_pbits, float beta,
                                      SparseIndex index) {
    __shared__ float warp_sums[32];  // At most 32 warps in a block.
    constexpr int warps_per_spin = threads_per_spin / 32;
    int thread = threadIdx.x;
    int warp = thread / 32;
    int lane = thread % 32;
    int lane_in_spin = thread % threads_per_spin;
    int spin_in_color = blockIdx.x * (blockDim.x / threads_per_spin) + thread / threads_per_spin;
    bool active = spin_in_color < n_nodes_in_color;
    int i = active ? color_nodes[spin_in_color] : 0;

    float partial = 0.0f;
    if (active) {
        partial = coupling_sum<layout, threads_per_spin, cache_policy>(
            J, index, m, i, n_pbits, lane_in_spin);
    }
    for (int offset = 16; offset > 0; offset /= 2) {
        partial += __shfl_down_sync(0xffffffff, partial, offset);
    }
    if (lane == 0) warp_sums[warp] = partial;
    // The last block can contain inactive groups, which must also reach this barrier.
    __syncthreads();

    if (active && warp % warps_per_spin == 0) {
        partial = lane < warps_per_spin ? warp_sums[warp + lane] : 0.0f;
        for (int offset = warps_per_spin / 2; offset > 0; offset /= 2) {
            partial += __shfl_down_sync(0xffffffff, partial, offset);
        }
        if (lane == 0) {
            float r = curand_uniform(&states[i]);
            float value = tanhf(beta * (h[i] + partial)) - (1.0f - 2.0f * r);
            m[i] = (value >= 0.0f) ? 1 : -1;
        }
    }
}

template<CouplingLayout layout, int cache_policy = 0>
UpdateKernel get_single_warp_kernel(int p) {
    switch (p) {
        case 1: return update_pbit_execution<1, cache_policy, layout>;
        case 2: return update_pbit_execution<2, cache_policy, layout>;
        case 4: return update_pbit_execution<4, cache_policy, layout>;
        case 8: return update_pbit_execution<8, cache_policy, layout>;
        case 16: return update_pbit_execution<16, cache_policy, layout>;
        case 32: return update_pbit_execution<32, cache_policy, layout>;
        default: return nullptr;
    }
}
