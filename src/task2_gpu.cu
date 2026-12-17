#define OMPI_SKIP_MPICXX 1
#include <mpi.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <climits>
#include "common.h"

struct Slab {
    int first, nx, N;
    long sy, sx, size;
};

struct Timings {
    double init, init_kernel, first, steps, d2h, h2d, d2d, exchange, check, finish;
};

static void cuda_check(cudaError_t status, const char* operation) {
    if (status == cudaSuccess) return;
    fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
    MPI_Abort(MPI_COMM_WORLD, 1);
    abort();
}
#define CUDA(call) cuda_check((call), #call)

static void finish_kernel() {
    CUDA(cudaGetLastError());
    CUDA(cudaDeviceSynchronize());
}

__global__ void init_layers(Slab g, const double* x, const double* y, const double* z,
                            double* u0, double* u1) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    const int j = blockIdx.y * blockDim.y + threadIdx.y;
    const int i = blockIdx.z;
    if (j > g.N || k > g.N) return;
    const long p = i * g.sx + j * g.sy + k;
    u0[p] = i == 0 || i > g.nx ? 0.0 : x[g.first + i - 1] * y[j] * z[k];
    u1[p] = 0.0;
}

__global__ void update(Slab g, double c0, double previous, double cx, double cy, double cz,
                       const double* __restrict__ u, double* __restrict__ w) {
    const int k = 1 + blockIdx.x * blockDim.x + threadIdx.x;
    const int j = 1 + blockIdx.y * blockDim.y + threadIdx.y;
    const int i = 1 + blockIdx.z;
    if (j >= g.N || k >= g.N) return;
    const long p = i * g.sx + j * g.sy + k;
    w[p] = c0 * u[p] + previous * w[p] + cx * (u[p - g.sx] + u[p + g.sx]) +
           cy * (u[p - g.sy] + u[p + g.sy]) + cz * (u[p - 1] + u[p + 1]);
}

// Максимум неотрицательных double через порядок их битовых представлений.
// Каждая нить отправляет в глобальный atomicMax только свой локальный максимум.
__global__ void max_error(Slab g, const double* x, const double* y, const double* z,
                          double ct, const double* u, unsigned long long* result) {
    double maximum = 0.0;
    for (long p = blockIdx.x * blockDim.x + threadIdx.x; p < (g.nx + 2L) * g.sx;
         p += blockDim.x * gridDim.x) {
        const int i = p / g.sx;
        const int j = (p % g.sx) / g.sy;
        const int k = p % g.sy;
        if (i == 0 || i > g.nx || j == 0 || j == g.N || k == 0 || k == g.N) continue;
        const double exact = x[g.first + i - 1] * y[j] * ct * z[k];
        const double error = fabs(u[p] - exact);
        maximum = isfinite(error) ? fmax(maximum, error) : CUDART_INF;
    }
    atomicMax(result, static_cast<unsigned long long>(__double_as_longlong(maximum)));
}

static void exchange_ghosts(Slab g, double* u, double* host, int rank, int ranks, Timings& t) {
    const size_t bytes = g.sx * sizeof(double);
    double start = wall_time();
    if (ranks == 1) {
        CUDA(cudaMemcpy(u, u + g.nx * g.sx, bytes, cudaMemcpyDeviceToDevice));
        CUDA(cudaMemcpy(u + (g.nx + 1L) * g.sx, u + g.sx, bytes, cudaMemcpyDeviceToDevice));
        CUDA(cudaDeviceSynchronize());
        t.d2d += wall_time() - start;
        return;
    }

    double* send_lower = host;
    double* send_upper = host + g.sx;
    double* recv_lower = host + 2 * g.sx;
    double* recv_upper = host + 3 * g.sx;
    CUDA(cudaMemcpy(send_lower, u + g.sx, bytes, cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(send_upper, u + g.nx * g.sx, bytes, cudaMemcpyDeviceToHost));
    t.d2h += wall_time() - start;

    start = wall_time();
    const int lower = (rank + ranks - 1) % ranks, upper = (rank + 1) % ranks;
    const int count = static_cast<int>(g.sx);
    MPI_Sendrecv(send_lower, count, MPI_DOUBLE, lower, 0,
                 recv_upper, count, MPI_DOUBLE, upper, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    MPI_Sendrecv(send_upper, count, MPI_DOUBLE, upper, 1,
                 recv_lower, count, MPI_DOUBLE, lower, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    t.exchange += wall_time() - start;

    start = wall_time();
    CUDA(cudaMemcpy(u, recv_lower, bytes, cudaMemcpyHostToDevice));
    CUDA(cudaMemcpy(u + (g.nx + 1L) * g.sx, recv_upper, bytes, cudaMemcpyHostToDevice));
    CUDA(cudaDeviceSynchronize());
    t.h2d += wall_time() - start;
}

static void require(bool condition, const char* message, int rank) {
    if (condition) return;
    fprintf(stderr, "rank %d: %s\n", rank, message);
    MPI_Abort(MPI_COMM_WORLD, 1);
    abort();
}

int main(int argc, char** argv) {
    const double program_start = wall_time();
    const Params p = parse_args(argc, argv, false);
    MPI_Init(&argc, &argv);
    int rank, ranks;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    require(isfinite(p.Lx) && isfinite(p.Ly) && isfinite(p.Lz) && isfinite(p.T) &&
            p.Lx > 0 && p.Ly > 0 && p.Lz > 0 && p.check >= 0 && p.check <= 2 &&
            p.N >= ranks && p.N <= 65533, "invalid dimensions or parameters", rank);

    MPI_Comm local;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &local);
    int local_rank, local_size, devices;
    MPI_Comm_rank(local, &local_rank);
    MPI_Comm_size(local, &local_size);
    CUDA(cudaGetDeviceCount(&devices));
    const int device = devices == 1 ? 0 : local_rank;
    require(device < devices, "one GPU per local MPI rank is required", rank);
    // LSF may expose either all allocated GPU devices or one different GPU per rank.
    const int id_size = 32;
    char bus[id_size] = {};
    CUDA(cudaDeviceGetPCIBusId(bus, id_size, device));
    char* ids = new char[id_size * local_size];
    MPI_Allgather(bus, id_size, MPI_CHAR, ids, id_size, MPI_CHAR, local);
    for (int i = 0; i < local_rank; ++i)
        require(strcmp(bus, ids + i * id_size) != 0, "two local ranks selected the same GPU", rank);
    delete[] ids;
    MPI_Comm_free(&local);
    CUDA(cudaSetDevice(device));

    const Grid g = make_grid(p);
    const int base = p.N / ranks, rest = p.N % ranks;
    Slab s = {1 + rank * base + std::min(rank, rest), base + (rank < rest),
              p.N, g.sy, g.sx, 0};
    s.size = (s.nx + 2L) * s.sx;
    require(s.sx <= INT_MAX, "MPI plane exceeds the count limit", rank);

    cudaDeviceProp gpu;
    CUDA(cudaGetDeviceProperties(&gpu, device));
    printf("GPU rank=%d device=%d pci=%s name=\"%s\" nx=%d layer_bytes=%zu total_bytes=%zu\n",
           rank, device, bus, gpu.name, s.nx, 2 * s.size * sizeof(double),
           static_cast<size_t>(gpu.totalGlobalMem));
    if (rank == 0) print_header("gpu", p, g, 1);

    Timings time = {};
    Analytic an(p, g);
    double *u0, *u1, *x, *y, *z, *host = NULL;
    unsigned long long* error = NULL;
    CUDA(cudaMalloc(&u0, s.size * sizeof(double)));
    CUDA(cudaMalloc(&u1, s.size * sizeof(double)));
    CUDA(cudaMalloc(&x, g.nx * sizeof(double)));
    CUDA(cudaMalloc(&y, g.ny * sizeof(double)));
    CUDA(cudaMalloc(&z, g.nz * sizeof(double)));
    if (ranks > 1) CUDA(cudaMallocHost(&host, 4 * s.sx * sizeof(double)));
    if (p.check) CUDA(cudaMalloc(&error, sizeof(*error)));
    time.init = wall_time() - program_start;

    MPI_Barrier(MPI_COMM_WORLD);
    const double solve_start = wall_time();
    double start = wall_time();
    CUDA(cudaMemcpy(x, an.X, g.nx * sizeof(double), cudaMemcpyHostToDevice));
    CUDA(cudaMemcpy(y, an.Y, g.ny * sizeof(double), cudaMemcpyHostToDevice));
    CUDA(cudaMemcpy(z, an.Z, g.nz * sizeof(double), cudaMemcpyHostToDevice));
    CUDA(cudaDeviceSynchronize());
    time.h2d += wall_time() - start;

    const dim3 threads(32, 4);
    const dim3 init_grid((p.N + 32) / 32, (p.N + 4) / 4, s.nx + 2);
    const dim3 work_grid((p.N + 30) / 32, (p.N + 2) / 4, s.nx);
    start = wall_time();
    init_layers<<<init_grid, threads>>>(s, x, y, z, u0, u1);
    finish_kernel();
    time.init_kernel = wall_time() - start;

    double* cur = u0;
    double* prev = u1;
    double final_err = 0, largest_err = 0;
    for (int n = 1; n <= p.K; ++n) {
        exchange_ghosts(s, cur, host, rank, ranks, time);
        const double tau2 = g.tau * g.tau * (n == 1 ? 0.5 : 1.0);
        const double cx = tau2 / (g.hx * g.hx), cy = tau2 / (g.hy * g.hy), cz = tau2 / (g.hz * g.hz);
        const double c0 = (n == 1 ? 1.0 : 2.0) - 2.0 * (cx + cy + cz);
        start = wall_time();
        update<<<work_grid, threads>>>(s, c0, n == 1 ? 0.0 : -1.0, cx, cy, cz, cur, prev);
        finish_kernel();
        (n == 1 ? time.first : time.steps) += wall_time() - start;
        std::swap(cur, prev);
        if (p.check) {
            start = wall_time();
            CUDA(cudaMemset(error, 0, sizeof(*error)));
            max_error<<<512, 128>>>(s, x, y, z, an.time_factor(g, n), cur, error);
            CUDA(cudaGetLastError());
            double local_err;
            CUDA(cudaMemcpy(&local_err, error, sizeof(local_err), cudaMemcpyDeviceToHost));
            MPI_Reduce(&local_err, &final_err, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
            if (rank == 0) {
                largest_err = fmax(largest_err, final_err);
                if (p.check == 2) printf("n=%d t=%.6e err=%.6e\n", n, n * g.tau, final_err);
            }
            time.check += wall_time() - start;
        }
    }

    const double solve_time = wall_time() - solve_start - time.check;
    start = wall_time();
    if (error) CUDA(cudaFree(error));
    if (host) CUDA(cudaFreeHost(host));
    CUDA(cudaFree(z));
    CUDA(cudaFree(y));
    CUDA(cudaFree(x));
    CUDA(cudaFree(u1));
    CUDA(cudaFree(u0));
    time.finish = wall_time() - start;
    const double phases[] = {time.init + solve_time + time.finish, solve_time, time.init,
        time.init_kernel, time.first, time.steps, time.d2h, time.h2d, time.d2d,
        time.exchange, time.check, time.finish};
    double max_time[sizeof(phases) / sizeof(*phases)];
    MPI_Reduce(phases, max_time, sizeof(phases) / sizeof(*phases), MPI_DOUBLE,
               MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Finalize();
    if (rank == 0) {
        double mx = 0, my = 0, mz = 0;
        for (int i = 1; i <= p.N; ++i) mx = fmax(mx, fabs(an.X[i]));
        for (int j = 1; j < p.N; ++j) my = fmax(my, fabs(an.Y[j]));
        for (int k = 1; k < p.N; ++k) mz = fmax(mz, fabs(an.Z[k]));
        const double umax = mx * my * mz * fabs(an.time_factor(g, p.K));
        print_result("gpu", p, 1, max_time[1], largest_err, final_err, umax ? final_err / umax : 0);
        printf("PROFILE ranks=%d total=%.9f solve=%.9f init=%.9f init_kernel=%.9f first=%.9f "
               "steps=%.9f d2h=%.9f h2d=%.9f d2d=%.9f exchange=%.9f check=%.9f finish=%.9f\n",
               ranks, max_time[0], max_time[1], max_time[2], max_time[3], max_time[4], max_time[5],
               max_time[6], max_time[7], max_time[8], max_time[9], max_time[10], max_time[11]);
    }
}
