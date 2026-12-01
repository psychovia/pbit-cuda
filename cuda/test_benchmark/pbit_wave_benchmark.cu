// Graph-colored p-bit benchmark with automatic CUDA launch selection.
// Choose threads per spin (p) and block size (B) using the sweep timing model.
// --threads 0 / --threads-per-spin 0 mean "search"; a positive value locks that one.
#include "../pbit_launch.cuh"


int main(int argc, char** argv) {
    BenchmarkOptions opt;
    opt.threads = 0;
    opt.threads_per_spin = 0;
    parse_options(argc, argv, opt);

    if (opt.selection != "time" && opt.selection != "waves") {
        fprintf(stderr, "Use --selection time or waves\n");
        return EXIT_FAILURE;
    }
    if (opt.model_rho <= 0 || opt.model_bandwidth_efficiency <= 0 ||
        opt.model_bandwidth_efficiency > 1) {
        fprintf(stderr, "Use --model-rho > 0 and --model-bandwidth-efficiency in (0, 1]\n");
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
    LaunchConfig launch = choose_launch(color_nodes, graph, opt);
    if (!launch.kernel) {
        fprintf(stderr, "No valid launch configuration for the requested block size and threads per spin\n");
        return EXIT_FAILURE;
    }

    DeviceGraph d = allocate_device(opt, graph, color_nodes);
    double transfer_ms = copy_to_device(graph, color_nodes, d);

    SimulationTimes times = run_simulation(opt, d, color_nodes,
                                           launch.kernel, launch.threads, launch.threads_per_spin);

    print_result_json(opt, n_colors, coloring_ms, transfer_ms, times, packing_ms);
    print_launch_json(launch, color_nodes, opt);
    puts("}");

    save_outputs(opt, d, graph);
    free_device(d);
    return 0;
}
