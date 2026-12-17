#include "mccuda/api.h"
#include "mccuda/constants.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <chrono>

static void bench_batch(int num_envs, int steps) {
    MCCudaConfig cfg = mccuda_default_config();
    cfg.num_base_worlds = 16;
    cfg.initial_mobs = 12;

    auto t_w0 = std::chrono::high_resolution_clock::now();
    MCCudaHandle* sim = mccuda_create(num_envs, &cfg, 0);
    auto t_w1 = std::chrono::high_resolution_clock::now();
    double wg_ms = std::chrono::duration<double, std::milli>(t_w1 - t_w0).count();

    int16_t* d_disc = nullptr;
    float*   d_aim  = nullptr;
    float*   d_pobs = nullptr;
    int16_t* d_vobs = nullptr;
    float*   d_eobs = nullptr;
    float*   d_rew  = nullptr;
    uint8_t* d_done = nullptr;

    cudaMalloc(&d_disc, sizeof(int16_t) * static_cast<size_t>(num_envs) * mccuda::mc::ACTION_DISC_DIM);
    cudaMalloc(&d_aim,  sizeof(float)   * static_cast<size_t>(num_envs) * mccuda::mc::ACTION_AIM_DIM);
    cudaMalloc(&d_pobs, sizeof(float)   * static_cast<size_t>(num_envs) * mccuda::mc::OBS_PLAYER_DIM);
    cudaMalloc(&d_vobs, sizeof(int16_t) * static_cast<size_t>(num_envs) * mccuda::mc::OBS_VOXEL_COUNT);
    cudaMalloc(&d_eobs, sizeof(float)   * static_cast<size_t>(num_envs) * mccuda::mc::OBS_NEAREST_ENTITIES * mccuda::mc::OBS_ENTITY_FEAT_DIM);
    cudaMalloc(&d_rew,  sizeof(float)   * num_envs);
    cudaMalloc(&d_done, sizeof(uint8_t) * num_envs);

    // Active gameplay actions: forward + sprint + jump + attack/mine + slight turning
    std::vector<int16_t> h_disc(static_cast<size_t>(num_envs) * mccuda::mc::ACTION_DISC_DIM, 0);
    std::vector<float>   h_aim(static_cast<size_t>(num_envs) * mccuda::mc::ACTION_AIM_DIM, 0.0f);
    for (int i = 0; i < num_envs; ++i) {
        h_disc[i * 10 + 0] = 1;  // forward
        h_disc[i * 10 + 2] = (i % 4 == 0) ? 1 : 0; // jump
        h_disc[i * 10 + 3] = 1;  // sprint
        h_disc[i * 10 + 5] = (i % 2 == 0) ? 1 : 0; // attack/mine
        h_disc[i * 10 + 7] = -1; // keep slot
        h_disc[i * 10 + 8] = -1; // no craft
        h_aim[i * 2 + 0]   = 1.5f;
    }
    cudaMemcpy(d_disc, h_disc.data(), h_disc.size() * sizeof(int16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_aim,  h_aim.data(),  h_aim.size()  * sizeof(float),   cudaMemcpyHostToDevice);

    mccuda_reset_gpu(sim, 263ULL, d_pobs, d_vobs, d_eobs);
    mccuda_sync(sim);

    // Warmup
    for (int s = 0; s < 10; ++s) {
        mccuda_step_gpu(sim, d_disc, d_aim, d_pobs, d_vobs, d_eobs, d_rew, d_done);
    }
    mccuda_sync(sim);

    // Benchmark 1: Full Step + Player(64) + Voxel(11x9x11) + Entities(16x12) Observations
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int s = 0; s < steps; ++s) {
        mccuda_step_gpu(sim, d_disc, d_aim, d_pobs, d_vobs, d_eobs, d_rew, d_done);
    }
    mccuda_sync(sim);
    auto t1 = std::chrono::high_resolution_clock::now();
    double sec_full = std::chrono::duration<double>(t1 - t0).count();
    double sps_full = (static_cast<double>(num_envs) * steps) / sec_full;

    // Benchmark 2: Physics + Mobs + World Step Only (Tick-Skip, no 1089-voxel obs readback)
    auto t2 = std::chrono::high_resolution_clock::now();
    for (int s = 0; s < steps; ++s) {
        mccuda_step_gpu(sim, d_disc, d_aim, d_pobs, nullptr, d_eobs, d_rew, d_done);
    }
    mccuda_sync(sim);
    auto t3 = std::chrono::high_resolution_clock::now();
    double sec_novox = std::chrono::duration<double>(t3 - t2).count();
    double sps_novox = (static_cast<double>(num_envs) * steps) / sec_novox;

    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    double used_mb = static_cast<double>(total_b - free_b) / (1024.0 * 1024.0);

    printf("| %6d | %8.1f ms | %10.2f k/s (%6.0fx RT) | %10.2f k/s (%6.0fx RT) | %6.0f MB |\n",
           num_envs, wg_ms,
           sps_full / 1e3, sps_full / 20.0,
           sps_novox / 1e3, sps_novox / 20.0,
           used_mb);

    cudaFree(d_disc); cudaFree(d_aim);
    cudaFree(d_pobs); cudaFree(d_vobs); cudaFree(d_eobs);
    cudaFree(d_rew);  cudaFree(d_done);
    mccuda_destroy(sim);
}

int main() {
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    printf("==========================================================================================\n");
    printf("Minecraft 26.3 CUDA-Port Benchmark — %s (%.1f GB VRAM)\n",
           prop.name, static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0));
    printf("Registries: %d blocks, %d items, %d entities, %d crafting recipes\n",
           mccuda_num_blocks(), mccuda_num_items(), mccuda_num_entities(), mccuda_num_recipes());
    printf("World: 16x (64x96x64) CoW base worlds + 2048-entry sparse delta/env + 12 active mobs/env\n");
    printf("==========================================================================================\n");
    printf("|  Envs  | Init+WGen   | Full Step + 11x9x11 Voxels  | Step + Player/Entity Obs    |   VRAM    |\n");
    printf("|--------|-------------|-----------------------------|-----------------------------|-----------|\n");

    bench_batch(128,  200);
    bench_batch(512,  200);
    bench_batch(1024, 200);
    bench_batch(2048, 200);
    bench_batch(4096, 200);

    printf("==========================================================================================\n");
    return 0;
}
