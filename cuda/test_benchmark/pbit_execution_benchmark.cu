// Runtime-configurable benchmark with fixed threads per block and threads per spin.
#include "../pbit_simulation.cuh"

template<CouplingLayout layout>
UpdateKernel choose_kernel(int p, const std::string& cache) {
    if (cache == "ldg") return get_single_warp_kernel<layout, 1>(p);
    if (cache == "cg") return get_single_warp_kernel<layout, 2>(p);
    return get_single_warp_kernel<layout>(p);
}

int main(int argc, char** argv) {
    BenchmarkOptions opt;
    parse_options(argc, argv, opt);

    int p = opt.threads_per_spin;
    UpdateKernel kernel;
    if (opt.layout == CouplingLayout::CSR) kernel = choose_kernel<CouplingLayout::CSR>(p, opt.cache_policy);
    else if (opt.layout == CouplingLayout::ELL) kernel = choose_kernel<CouplingLayout::ELL>(p, opt.cache_policy);
    else {
        kernel = choose_kernel<CouplingLayout::Dense>(p, opt.cache_policy);
#if EXEC_RNG == 0
        if (p == 1 && opt.cache_policy == "default") kernel = update_pbit;
#endif
    }
    if (!kernel || opt.threads <= 0 || opt.threads > 1024 || opt.threads % p != 0) {
        fprintf(stderr, "Use --threads-per-spin 1, 2, 4, 8, 16, or 32 and a block size divisible by it\n");
        return EXIT_FAILURE;
    }

    HostGraph graph = load_graph(opt.data_path, opt.n_pbits);

    // record coloring time
    auto coloring_start = std::chrono::steady_clock::now();
    std::vector<std::vector<int>> color_nodes =
        color_graph(opt.coloring_algorithm, graph.J.data(), opt.n_pbits);
    auto coloring_end = std::chrono::steady_clock::now();
    double coloring_ms = std::chrono::duration<double, std::milli>(
        coloring_end - coloring_start).count();
    int n_colors = static_cast<int>(color_nodes.size());

    double packing_ms = prepare_couplings(graph, opt.layout);
    DeviceGraph d = allocate_device(opt, graph, color_nodes);
    double transfer_ms = copy_to_device(graph, color_nodes, d);

    SimulationTimes times = run_simulation(opt, d, color_nodes,
                                           kernel, opt.threads, opt.threads_per_spin);

    print_result_json(opt, n_colors, coloring_ms, transfer_ms, times, packing_ms);
    puts("}");

    save_outputs(opt, d, graph);
    free_device(d);
    return 0;
}
