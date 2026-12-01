// Shared benchmark flow for the runtime-configurable benchmarks:
// options -> load J/h -> coloring -> copy to GPU -> run NT sweeps -> report / save.
// Each benchmark only decides which kernel to use, threads per block, and threads per spin.
#pragma once
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include "pbit_rng.cuh"
#include "pbit_kernels.cuh"
#include "pbit_coloring.cuh"


// runtime parameters, filled from "--option value" pairs
struct BenchmarkOptions {
    std::string data_path;
    CouplingLayout layout = CouplingLayout::Dense;
    std::string coloring_algorithm = "ldf";
    std::string history_mode = "on";
    std::string output_path;
    std::string launch_mode = "normal";
    std::string cache_policy = "default";
    std::string history_output;
    std::string whole_warps_only = "off";
    std::string selection = "time";
    double model_rho = 1e9;      // Couplings per second per SM at p=1.
    double model_tail_us = 0.2;
    double model_sync_us = 0.0;
    double model_bandwidth_efficiency = 0.8;
    int threads_per_spin = 1;
    int n_pbits = 0;
    int NT = 1000;
    int threads = 64;
    int rng_threads = 128;
    unsigned long seed = 1234;
    float beta = 1.0f;
};

double parse_model_number(const char* name, const char* value) {
    char* end = nullptr;
    double number = std::strtod(value, &end);
    if (end == value || *end != '\0' || !std::isfinite(number) || number < 0) {
        fprintf(stderr, "Invalid %s value '%s'\n", name, value);
        std::exit(EXIT_FAILURE);
    }
    return number;
}

void parse_options(int argc, char** argv, BenchmarkOptions& opt) {
    for (int a = 1; a < argc; a += 2) {
        std::string option = argv[a];
        if (a + 1 >= argc) {
            fprintf(stderr, "Missing value for %s\n", argv[a]);
            std::exit(EXIT_FAILURE);
        }
        const char* value = argv[a + 1];
        if (option == "--data") opt.data_path = value;
        else if (option == "--n") opt.n_pbits = atoi(value);
        else if (option == "--sweeps") opt.NT = atoi(value);
        else if (option == "--threads") opt.threads = atoi(value);
        else if (option == "--rng-threads") opt.rng_threads = atoi(value);
        else if (option == "--seed") opt.seed = strtoul(value, nullptr, 10);
        else if (option == "--beta") opt.beta = atof(value);
        else if (option == "--coloring") opt.coloring_algorithm = value;
        else if (option == "--history") opt.history_mode = value;
        else if (option == "--final") opt.output_path = value;
        else if (option == "--launch") opt.launch_mode = value;
        else if (option == "--layout") {
            std::string layout = value;
            if (layout == "dense") opt.layout = CouplingLayout::Dense;
            else if (layout == "csr") opt.layout = CouplingLayout::CSR;
            else if (layout == "ell" || layout == "ellpack") opt.layout = CouplingLayout::ELL;
            else {
                fprintf(stderr, "Unknown --layout '%s' (use dense, csr, or ell)\n", value);
                std::exit(EXIT_FAILURE);
            }
        }
        else if (option == "--cache") opt.cache_policy = value;
        else if (option == "--threads-per-spin") opt.threads_per_spin = atoi(value);
        else if (option == "--selection") opt.selection = value;
        else if (option == "--model-rho") opt.model_rho = parse_model_number(argv[a], value);
        else if (option == "--model-tail-us") opt.model_tail_us = parse_model_number(argv[a], value);
        else if (option == "--model-sync-us") opt.model_sync_us = parse_model_number(argv[a], value);
        else if (option == "--model-bandwidth-efficiency") opt.model_bandwidth_efficiency = parse_model_number(argv[a], value);
        else if (option == "--whole-warps-only") opt.whole_warps_only = value;
        else if (option == "--history-output") opt.history_output = value;
    }
}


struct SparseCouplings {
    std::vector<float> values;
    std::vector<int> columns;
    std::vector<size_t> row_offsets;
    int ell_width = 0;
};

// Convert once on the CPU after coloring. Preserve each row's original column order.
SparseCouplings pack_couplings(const std::vector<float>& J, int n, CouplingLayout layout) {
    SparseCouplings packed;
    if (layout == CouplingLayout::Dense) return packed;

    if (layout == CouplingLayout::CSR) {
        packed.row_offsets.push_back(0);

        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                float value = J[size_t(i) * n + j];
                if (value == 0.0f) continue;
                packed.values.push_back(value);
                packed.columns.push_back(j);
            }

            packed.row_offsets.push_back(packed.values.size());
        }
    } else {
        // ELLPACK
        for (int i = 0; i < n; ++i) {
            int count = 0;
            for (int j = 0; j < n; ++j) {
                if (J[size_t(i) * n + j] != 0.0f) ++count;
            }
            if (count > packed.ell_width) packed.ell_width = count;
        }

        size_t slots = size_t(n) * packed.ell_width;
        packed.values.resize(slots, 0.0f);
        packed.columns.resize(slots, -1);

        for (int i = 0; i < n; ++i) {
            int slot = 0;
            for (int j = 0; j < n; ++j) {
                float value = J[size_t(i) * n + j];
                if (value == 0.0f) continue;
                size_t k = size_t(slot++) * n + i;
                packed.values[k] = value;
                packed.columns[k] = j;
            }
        }

    }

    return packed;
}

// host graph: float32 J matrix followed by h vector; every spin starts at -1
struct HostGraph {
    std::vector<float> J;
    SparseCouplings sparse;
    std::vector<float> h;
    std::vector<int> m;
};

HostGraph load_graph(const std::string& path, int n_pbits) {
    HostGraph graph;
    graph.J.resize(size_t(n_pbits) * n_pbits);
    graph.h.resize(n_pbits);
    graph.m.assign(n_pbits, -1);

    FILE* file = fopen(path.c_str(), "rb");
    fread(graph.J.data(), sizeof(float), graph.J.size(), file);
    fread(graph.h.data(), sizeof(float), graph.h.size(), file);
    fclose(file);
    return graph;
}


double prepare_couplings(HostGraph& graph, CouplingLayout layout) {
    if (layout == CouplingLayout::Dense) return 0.0;
    auto start = std::chrono::steady_clock::now();
    graph.sparse = pack_couplings(graph.J, graph.m.size(), layout);
    std::vector<float>().swap(graph.J);
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

// everything the sweeps need on the GPU
struct DeviceGraph {
    float* J = nullptr;
    size_t* row_offsets = nullptr;
    int* columns = nullptr;
    int ell_width = 0;
    float* h = nullptr;
    int* m = nullptr;
    int* history = nullptr;  // NT x n_pbits, only with --history on
    RngState* states = nullptr;
    std::vector<int*> color_nodes;
};

DeviceGraph allocate_device(const BenchmarkOptions& opt, const HostGraph& graph,
                            const std::vector<std::vector<int>>& color_nodes) {
    int n = opt.n_pbits;
    DeviceGraph d;
    const auto& values = opt.layout == CouplingLayout::Dense ? graph.J : graph.sparse.values;
    if (!values.empty()) cudaMalloc(&d.J, values.size() * sizeof(float));
    if (!graph.sparse.row_offsets.empty()) {
        cudaMalloc(&d.row_offsets, graph.sparse.row_offsets.size() * sizeof(size_t));
    }
    if (!graph.sparse.columns.empty()) {
        cudaMalloc(&d.columns, graph.sparse.columns.size() * sizeof(int));
    }
    d.ell_width = graph.sparse.ell_width;
    cudaMalloc(&d.h, n * sizeof(float));
    cudaMalloc(&d.m, n * sizeof(int));
    cudaMalloc(&d.states, n * sizeof(RngState));
    if (opt.history_mode == "on") {
        cudaMalloc(&d.history, size_t(opt.NT) * n * sizeof(int));
    }

    d.color_nodes.resize(color_nodes.size(), nullptr);
    for (size_t c = 0; c < color_nodes.size(); c++) {
        cudaMalloc(&d.color_nodes[c], color_nodes[c].size() * sizeof(int));
    }
    return d;
}

// copy host -> device once, before any sweep; returns the transfer time in ms
double copy_to_device(const HostGraph& graph, const std::vector<std::vector<int>>& color_nodes,
                      DeviceGraph& d) {
    cudaDeviceSynchronize();
    auto start = std::chrono::steady_clock::now();
    const auto& values = graph.J.empty() ? graph.sparse.values : graph.J;
    if (!values.empty()) {
        cudaMemcpy(d.J, values.data(), values.size() * sizeof(float), cudaMemcpyHostToDevice);
    }
    if (!graph.sparse.row_offsets.empty()) {
        cudaMemcpy(d.row_offsets, graph.sparse.row_offsets.data(),
                   graph.sparse.row_offsets.size() * sizeof(size_t), cudaMemcpyHostToDevice);
    }
    if (!graph.sparse.columns.empty()) {
        cudaMemcpy(d.columns, graph.sparse.columns.data(),
                   graph.sparse.columns.size() * sizeof(int), cudaMemcpyHostToDevice);
    }
    cudaMemcpy(d.h, graph.h.data(), graph.h.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d.m, graph.m.data(), graph.m.size() * sizeof(int), cudaMemcpyHostToDevice);
    for (size_t c = 0; c < color_nodes.size(); c++) {
        cudaMemcpy(d.color_nodes[c], color_nodes[c].data(),
                   color_nodes[c].size() * sizeof(int), cudaMemcpyHostToDevice);
    }
    cudaDeviceSynchronize();
    auto end = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(end - start).count();
}

void free_device(DeviceGraph& d) {
    for (int* ptr : d.color_nodes) cudaFree(ptr);
    cudaFree(d.J);
    cudaFree(d.row_offsets);
    cudaFree(d.columns);
    cudaFree(d.h);
    cudaFree(d.m);
    cudaFree(d.states);
    cudaFree(d.history);
}


struct SimulationTimes {
    float simulation_ms = 0.0f;
    double graph_setup_ms = 0.0;
};

// Put all NT sweeps into the stream queue: for each sweep, one kernel launch per color,
// colors in order, then (with --history on) copy the spins into the history buffer.
// Launches are asynchronous: this function returns before the GPU finishes.
// The GPU runs everything on one stream in order, so each color sees the previous colors' updates.
void enqueue_sweeps(const BenchmarkOptions& opt, DeviceGraph& d,
                    const std::vector<std::vector<int>>& color_nodes,
                    UpdateKernel kernel, int threads, int threads_per_spin,
                    cudaStream_t stream) {
    int n_pbits = opt.n_pbits;
    int spins_per_block = threads / threads_per_spin;
    SparseIndex index{d.row_offsets, d.columns, d.ell_width};

    for (int i = 0; i < opt.NT; i++) {
        for (int c = 0; c < static_cast<int>(color_nodes.size()); c++) {
            int count = static_cast<int>(color_nodes[c].size());
            if (count == 0) continue;
            int blocks = (count + spins_per_block - 1) / spins_per_block;
            kernel<<<blocks, threads, 0, stream>>>(d.m, d.J, d.h, d.states, d.color_nodes[c],
                                                   count, n_pbits, opt.beta, index);
        }
        if (opt.history_mode == "on") {
            cudaMemcpyAsync(d.history + size_t(i) * n_pbits, d.m, n_pbits * sizeof(int),
                            cudaMemcpyDeviceToDevice, stream);
        }
    }
}

// Run NT sweeps with the given kernel, threads per block, and threads per spin, and time them.
// "normal" mode: enqueue_sweeps launches every kernel directly inside the timed region.
// "graph" mode: enqueue_sweeps is first recorded into a CUDA Graph (nothing runs yet),
//               then the whole graph is launched once inside the timed region.
SimulationTimes run_simulation(const BenchmarkOptions& opt, DeviceGraph& d,
                               const std::vector<std::vector<int>>& color_nodes,
                               UpdateKernel kernel, int threads, int threads_per_spin) {
    int n_pbits = opt.n_pbits;
    SimulationTimes times;

    cudaStream_t stream;
    cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);

    // initialize RNG separately from simulation timing
    int rng_blocks = (n_pbits + opt.rng_threads - 1) / opt.rng_threads;
    init_rng<<<rng_blocks, opt.rng_threads, 0, stream>>>(d.states, opt.seed, n_pbits);
    cudaDeviceSynchronize();

    // Capture all sweeps before timing; capture and instantiation do not execute updates.
    cudaGraph_t graph;
    cudaGraphExec_t graph_exec;
    if (opt.launch_mode == "graph") {
        auto graph_start = std::chrono::steady_clock::now();
        cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
        enqueue_sweeps(opt, d, color_nodes, kernel, threads, threads_per_spin, stream);
        cudaStreamEndCapture(stream, &graph);
        cudaGraphInstantiate(&graph_exec, graph, 0);
        cudaGraphUpload(graph_exec, stream);
        cudaStreamSynchronize(stream);
        times.graph_setup_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - graph_start).count();
    }


    // record simulation time on the same stream as every update/copy
    cudaEvent_t sim_start, sim_end;
    cudaEventCreate(&sim_start);
    cudaEventCreate(&sim_end);
    cudaEventRecord(sim_start, stream);


    if (opt.launch_mode == "graph") {
        cudaGraphLaunch(graph_exec, stream);
    } else {
        enqueue_sweeps(opt, d, color_nodes, kernel, threads, threads_per_spin, stream);
    }


    cudaEventRecord(sim_end, stream);
    cudaEventSynchronize(sim_end);
    cudaEventElapsedTime(&times.simulation_ms, sim_start, sim_end);
    cudaEventDestroy(sim_start);
    cudaEventDestroy(sim_end);


    if (opt.launch_mode == "graph") {
        cudaGraphExecDestroy(graph_exec);
        cudaGraphDestroy(graph);
    }
    cudaStreamDestroy(stream);
    return times;
}


// Print the common JSON fields without the closing brace, so a benchmark can append its own.
// The executable reports its build options, so CSV metadata follows the actual binary.
void print_result_json(const BenchmarkOptions& opt, int n_colors, double coloring_ms,
                       double transfer_ms, const SimulationTimes& times, double packing_ms) {
    const char* layout = "dense";
    if (opt.layout == CouplingLayout::CSR) layout = "csr";
    if (opt.layout == CouplingLayout::ELL) layout = "ell";
    printf("{\"num_pbits\":%d,\"num_colors\":%d,"
           "\"coloring_ms\":%.9f,\"transfer_ms\":%.9f,"
           "\"simulation_ms\":%.9f,\"time_per_sweep_ms\":%.9f,"
           "\"layout\":\"%s\",\"packing_ms\":%.9f,"
           "\"graph_setup_ms\":%.9f,\"math_mode\":\"%s\","
           "\"rng_algorithm\":\"%s\",\"register_cap\":%d",
           opt.n_pbits, n_colors, coloring_ms, transfer_ms,
           times.simulation_ms, times.simulation_ms / opt.NT, layout, packing_ms,
           times.graph_setup_ms,
           EXEC_MATH, EXEC_RNG_NAME, EXEC_REGISTER_CAP);
}

// optionally save the whole history (binary) and the final spins (text)
void save_outputs(const BenchmarkOptions& opt, const DeviceGraph& d, HostGraph& graph) {
    int n_pbits = opt.n_pbits;
    if (!opt.history_output.empty()) {
        std::vector<int> h_history(size_t(opt.NT) * n_pbits);
        cudaMemcpy(h_history.data(), d.history, h_history.size() * sizeof(int), cudaMemcpyDeviceToHost);
        FILE* output = fopen(opt.history_output.c_str(), "wb");
        fwrite(h_history.data(), sizeof(int), h_history.size(), output);
        fclose(output);
    }

    if (!opt.output_path.empty()) {
        cudaMemcpy(graph.m.data(), d.m, n_pbits * sizeof(int), cudaMemcpyDeviceToHost);
        FILE* output = fopen(opt.output_path.c_str(), "w");
        for (int i = 0; i < n_pbits; i++) {
            fprintf(output, "%d\n", graph.m[i]);
        }
        fclose(output);
    }
}
