#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
#include <vector>

#include "mcsim/api.h"
#include "mcsim/constants.hpp"

__global__ void kernel_fill_actions(int8_t* disc, float* aim, int32_t num_envs, int32_t step) {
    const int32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int32_t total = num_envs * 2;
    if (tid >= total) return;

    int8_t* d = disc + static_cast<size_t>(tid) * mcsim::mc::DISCRETE_ACTION_DIM;
    float*  a = aim  + static_cast<size_t>(tid) * mcsim::mc::AIM_ACTION_DIM;

    const uint32_t h = static_cast<uint32_t>(tid * 2654435761u ^ step * 2246822519u);
    d[0] = 1;                                    // W
    d[1] = static_cast<int8_t>((h & 3u) == 0 ? 1 : ((h & 3u) == 1 ? -1 : 0)); // Strafe
    d[2] = static_cast<int8_t>((h >> 4) & 1u);   // Jump
    d[3] = 1;                                    // Sprint
    d[4] = 0;                                    // Sneak
    d[5] = static_cast<int8_t>((step % 13) == 0 ? 1 : 0); // Timed sword swings
    d[6] = 0;
    d[7] = -1;

    a[0] = static_cast<float>((int32_t)((h >> 8) & 31u) - 16) * 0.25f;
    a[1] = 0.0f;
}

static void run_bench(int32_t num_envs, int32_t num_steps) {
    MCSimConfigC cfg{};
    mcsim_default_config(&cfg);
    MCSimHandle* sim = mcsim_create(num_envs, &cfg, 0);
    if (!sim) {
        std::printf("Failed to create simulator for %d envs\n", num_envs);
        return;
    }

    int8_t*  d_disc  = nullptr;
    float*   d_aim   = nullptr;
    float*   d_obs   = nullptr;
    float*   d_dealt = nullptr;
    float*   d_taken = nullptr;
    uint8_t* d_flags = nullptr;
    uint8_t* d_dones = nullptr;

    const size_t np = static_cast<size_t>(num_envs) * 2;
    cudaMalloc(&d_disc,  np * mcsim::mc::DISCRETE_ACTION_DIM * sizeof(int8_t));
    cudaMalloc(&d_aim,   np * mcsim::mc::AIM_ACTION_DIM * sizeof(float));
    cudaMalloc(&d_obs,   np * mcsim::mc::OBS_DIM * sizeof(float));
    cudaMalloc(&d_dealt, np * sizeof(float));
    cudaMalloc(&d_taken, np * sizeof(float));
    cudaMalloc(&d_flags, np * sizeof(uint8_t));
    cudaMalloc(&d_dones, static_cast<size_t>(num_envs) * sizeof(uint8_t));

    // Pre-populate realistic combat actions on GPU
    const int blocks = static_cast<int>((np + 255) / 256);
    kernel_fill_actions<<<blocks, 256>>>(d_disc, d_aim, num_envs, 0);
    cudaDeviceSynchronize();

    // Warmup
    for (int i = 0; i < 20; ++i) {
        mcsim_step_gpu(sim, d_disc, d_aim, d_obs, d_dealt, d_taken, d_flags, d_dones);
    }
    mcsim_sync(sim);

    cudaEvent_t t0, t1;
    cudaEventCreate(&t0);
    cudaEventCreate(&t1);

    // Benchmark 1: Full step + obs + combat telemetry (exact RL rollout workload)
    cudaEventRecord(t0);
    for (int s = 0; s < num_steps; ++s) {
        mcsim_step_gpu(sim, d_disc, d_aim, d_obs, d_dealt, d_taken, d_flags, d_dones);
    }
    cudaEventRecord(t1);
    cudaEventSynchronize(t1);

    float ms_full = 0.0f;
    cudaEventElapsedTime(&ms_full, t0, t1);

    // Benchmark 2: Pure physics step (no obs extraction, e.g. tick-skip / frame-skip)
    cudaEventRecord(t0);
    for (int s = 0; s < num_steps; ++s) {
        mcsim_step_gpu(sim, d_disc, d_aim, nullptr, d_dealt, d_taken, d_flags, d_dones);
    }
    cudaEventRecord(t1);
    cudaEventSynchronize(t1);

    float ms_phys = 0.0f;
    cudaEventElapsedTime(&ms_phys, t0, t1);

    const double total_env_steps = static_cast<double>(num_envs) * static_cast<double>(num_steps);
    const double sps_full        = total_env_steps / (ms_full * 1e-3);
    const double sps_phys        = total_env_steps / (ms_phys * 1e-3);
    const double player_sps_full = sps_full * 2.0;

    std::printf("envs=%7d | Full+Obs: %9.2fM env-steps/s (%9.2fM player-steps/s, %7.2fx 20TPS) | Phys-only: %9.2fM env-steps/s\n",
                num_envs,
                sps_full / 1e6,
                player_sps_full / 1e6,
                sps_full / 20.0,
                sps_phys / 1e6);

    cudaEventDestroy(t0);
    cudaEventDestroy(t1);
    cudaFree(d_disc);
    cudaFree(d_aim);
    cudaFree(d_obs);
    cudaFree(d_dealt);
    cudaFree(d_taken);
    cudaFree(d_flags);
    cudaFree(d_dones);
    mcsim_destroy(sim);
}

int main() {
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    std::printf("MCSim CUDA Benchmark on %s (SM %d.%d, %d SMs, %.1f GB VRAM)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0));
    std::printf("Precision: FP%d | Obs Dim: %d | Kit: MC 26.4 Diamond Sword + Diamond Armor\n\n",
                static_cast<int>(sizeof(mcsim::real_t) * 8), mcsim::mc::OBS_DIM);

    run_bench(1024,   2000);
    run_bench(4096,   2000);
    run_bench(16384,  1000);
    run_bench(65536,  500);
    run_bench(131072, 300);
    run_bench(262144, 200);
    return 0;
}
