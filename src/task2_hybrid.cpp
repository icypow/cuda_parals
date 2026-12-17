#include <mpi.h>
#include <omp.h>

#include <algorithm>
#include <memory>
#include <utility>

#include "common.h"
#include "cpu_profile.h"

struct Block {
    int start[3], length[3];
    long sx, sy;
    size_t size;

    long idx(int i, int j, int k) const { return i * sx + j * sy + k; }
};

static Block make_block(const int nodes[3], const int dims[3], const int coords[3]) {
    Block b;
    for (int axis = 0; axis < 3; ++axis) {
        const int base = nodes[axis] / dims[axis];
        const int remainder = nodes[axis] % dims[axis];
        const int coord = coords[axis];
        b.length[axis] = base + (coord < remainder);
        b.start[axis] = 1 + coord * base + std::min(coord, remainder);
    }
    b.sy = b.length[2] + 2L;
    b.sx = (b.length[1] + 2L) * b.sy;
    b.size = (b.length[0] + 2UL) * b.sx;
    return b;
}

class Halo {
public:
    Halo(MPI_Comm cart, const Block& b, const int dims[3]) : cart(cart), b(b) {
        int full[3] = {b.length[0] + 2, b.length[1] + 2, b.length[2] + 2};
        int origin[3] = {0, 0, 0};
        for (int axis = 0; axis < 3; ++axis) {
            face[axis] = MPI_DATATYPE_NULL;
            if (dims[axis] == 1) continue;
            MPI_Cart_shift(cart, axis, 1, &lower[axis], &upper[axis]);
            int shape[3] = {b.length[0], b.length[1], b.length[2]};
            shape[axis] = 1;
            MPI_Type_create_subarray(3, full, shape, origin, MPI_ORDER_C, MPI_DOUBLE, &face[axis]);
            MPI_Type_commit(&face[axis]);
        }
    }

    ~Halo() {
        for (MPI_Datatype& type : face)
            if (type != MPI_DATATYPE_NULL) MPI_Type_free(&type);
    }

    void exchange(double* u) const {
        if (face[0] == MPI_DATATYPE_NULL) {
            PHASE(ghosts);
            const size_t bytes = b.sx * sizeof(double);
            memcpy(u, u + b.length[0] * b.sx, bytes);
            memcpy(u + (b.length[0] + 1) * b.sx, u + b.sx, bytes);
        }

        PHASE(exchange);
        const long strides[3] = {b.sx, b.sy, 1};
        double* const first = u + b.idx(1, 1, 1);
        MPI_Request requests[12];
        int count = 0;
        for (int axis = 0; axis < 3; ++axis) {
            if (face[axis] == MPI_DATATYPE_NULL) continue;
            const long stride = strides[axis];
            double* const last = first + (b.length[axis] - 1) * stride;
            // Разные метки направлений нужны, когда оба соседа по x совпадают.
            const int down = 2 * axis, up = down + 1;
            MPI_Irecv(first - stride, 1, face[axis], lower[axis], up, cart, &requests[count++]);
            MPI_Irecv(last + stride, 1, face[axis], upper[axis], down, cart, &requests[count++]);
            MPI_Isend(first, 1, face[axis], lower[axis], down, cart, &requests[count++]);
            MPI_Isend(last, 1, face[axis], upper[axis], up, cart, &requests[count++]);
        }
        if (count) MPI_Waitall(count, requests, MPI_STATUSES_IGNORE);
    }

private:
    MPI_Comm cart;
    const Block& b;
    int lower[3], upper[3];
    MPI_Datatype face[3];
};

// Заполняем u^0, второй буфер и теневые грани.
static void init_layers(const Block& b, const Analytic& an, double* u0, double* u1) {
    PHASE(init_loop);
    const int nx = b.length[0], ny = b.length[1], nz = b.length[2];
#pragma omp parallel for collapse(2) schedule(static)
    for (int i = 0; i <= nx + 1; ++i)
        for (int j = 0; j <= ny + 1; ++j) {
            const long row = b.idx(i, j, 0);
            std::fill_n(u1 + row, nz + 2, 0.0);
            if (i == 0 || i == nx + 1 || j == 0 || j == ny + 1) {
                std::fill_n(u0 + row, nz + 2, 0.0);
                continue;
            }
            const double xy = an.X[b.start[0] + i - 1] * an.Y[b.start[1] + j - 1];
            u0[row] = u0[row + nz + 1] = 0.0;
            for (int k = 1; k <= nz; ++k)
                u0[row + k] = xy * an.Z[b.start[2] + k - 1];
        }
}

// w = a*u + previous*w + tau2*Lap_h(u) на собственных узлах блока.
static void update(const Grid& g, const Block& b, double a, double previous, double tau2,
                   const double* __restrict__ u, double* __restrict__ w) {
#ifdef TASK2_PROFILE
    MeasurePhase compute(profile.value[a == 1.0 ? CpuProfile::first : CpuProfile::steps]);
#endif
    const double cx = tau2 / (g.hx * g.hx), cy = tau2 / (g.hy * g.hy), cz = tau2 / (g.hz * g.hz);
    const double c0 = a - 2.0 * (cx + cy + cz);
    const long sx = b.sx, sy = b.sy;
    const int nx = b.length[0], ny = b.length[1], nz = b.length[2];
#pragma omp parallel for collapse(2) schedule(static)
    for (int i = 1; i <= nx; ++i)
        for (int j = 1; j <= ny; ++j) {
            const long row = b.idx(i, j, 0);
            for (int k = 1; k <= nz; ++k) {
                const long p = row + k;
                w[p] = c0 * u[p] + previous * w[p] + cx * (u[p - sx] + u[p + sx]) +
                       cy * (u[p - sy] + u[p + sy]) + cz * (u[p - 1] + u[p + 1]);
            }
        }
}

static double max_error(const Block& b, const Analytic& an, double ct, const double* u) {
    const int nx = b.length[0], ny = b.length[1], nz = b.length[2];
    double err = 0.0;
#pragma omp parallel for collapse(2) schedule(static) reduction(max : err)
    for (int i = 1; i <= nx; ++i)
        for (int j = 1; j <= ny; ++j) {
            const long row = b.idx(i, j, 0);
            const double exy = an.X[b.start[0] + i - 1] * an.Y[b.start[1] + j - 1] * ct;
            for (int k = 1; k <= nz; ++k) {
                const double d = fabs(u[row + k] - exy * an.Z[b.start[2] + k - 1]);
                if (d > err) err = d;
            }
        }
    return err;
}

static void solve(const Params& p, const Block& b, MPI_Comm cart, const int dims[3],
                  int rank, int ranks, int threads) {
    const Grid g = make_grid(p);
    Analytic an(p, g);
    const Halo halo(cart, b, dims);
    std::unique_ptr<double[]> u0(new double[b.size]);
    std::unique_ptr<double[]> u1(new double[b.size]);
    if (rank == 0) {
        print_header("hybrid", p, g, threads);
        printf("ranks=%d process_grid=%dx%dx%d\n", ranks, dims[0], dims[1], dims[2]);
    }

    MPI_Barrier(cart);
    const double start = wall_time();
    PROFILE(profile.value[CpuProfile::init] = start - profile.start;)
    double check_time = 0.0, max_err = 0.0, final_err = 0.0;
    init_layers(b, an, u0.get(), u1.get());
    double* cur = u0.get();
    double* prev = u1.get();
    const double tau2 = g.tau * g.tau;
    for (int n = 1; n <= p.K; ++n) {
        halo.exchange(cur);
        if (n == 1)
            update(g, b, 1.0, 0.0, 0.5 * tau2, cur, prev);
        else
            update(g, b, 2.0, -1.0, tau2, cur, prev);
        std::swap(cur, prev);

        if (p.check) {
            const double t = wall_time();
            const double error = max_error(b, an, an.time_factor(g, n), cur);
            MPI_Reduce(&error, &final_err, 1, MPI_DOUBLE, MPI_MAX, 0, cart);
            if (rank == 0) {
                max_err = std::max(max_err, final_err);
                if (p.check == 2) printf("n=%d t=%.6e err=%.6e\n", n, n * g.tau, final_err);
            }
            check_time += wall_time() - t;
        }
    }
    const double local_time = wall_time() - start - check_time;
    PROFILE(profile.value[CpuProfile::solve] = local_time;
            profile.value[CpuProfile::check] = check_time;)
    double elapsed = 0.0;
    MPI_Reduce(&local_time, &elapsed, 1, MPI_DOUBLE, MPI_MAX, 0, cart);

    if (rank == 0) {
        double relative_err = 0.0;
        if (p.check) {
            double mx = 0.0, my = 0.0, mz = 0.0;
            for (int i = 1; i <= g.N; ++i) mx = fmax(mx, fabs(an.X[i]));
            for (int j = 1; j < g.N; ++j) my = fmax(my, fabs(an.Y[j]));
            for (int k = 1; k < g.N; ++k) mz = fmax(mz, fabs(an.Z[k]));
            const double umax = mx * my * mz * fabs(an.time_factor(g, p.K));
            if (umax > 0.0) relative_err = final_err / umax;
        }
        print_result("hybrid", p, threads, elapsed, max_err, final_err, relative_err);
    }
    {
        PHASE(finish);
        u0.reset();
        u1.reset();
    }
}

int main(int argc, char** argv) {
    const Params p = parse_args(argc, argv, true);
    omp_set_dynamic(0);
    if (p.threads > 0) omp_set_num_threads(p.threads);
    const int threads = omp_get_max_threads();

    int provided, rank, ranks;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    if (provided < MPI_THREAD_FUNNELED) {
        if (rank == 0) fprintf(stderr, "MPI thread support is insufficient\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
    if (!std::isfinite(p.Lx) || !std::isfinite(p.Ly) || !std::isfinite(p.Lz) ||
        !std::isfinite(p.T) || p.Lx <= 0.0 || p.Ly <= 0.0 || p.Lz <= 0.0 ||
        p.threads < 0 || p.check < 0 || p.check > 2) {
        if (rank == 0) fprintf(stderr, "Invalid lengths, time, thread count or check mode\n");
        MPI_Finalize();
        return 1;
    }

    const int nodes[3] = {p.N, p.N - 1, p.N - 1};
    int dims[3] = {0, 0, 0};
    MPI_Dims_create(ranks, 3, dims);
    if (dims[0] > nodes[0] || dims[1] > nodes[1] || dims[2] > nodes[2]) {
        if (rank == 0)
            fprintf(stderr, "Process grid %dx%dx%d has empty blocks for N=%d\n",
                    dims[0], dims[1], dims[2], p.N);
        MPI_Finalize();
        return 1;
    }

    int periods[3] = {1, 0, 0};
    MPI_Comm cart;
    MPI_Cart_create(MPI_COMM_WORLD, 3, dims, periods, 0, &cart);
    int coords[3];
    MPI_Cart_coords(cart, rank, 3, coords);
    const Block block = make_block(nodes, dims, coords);
    solve(p, block, cart, dims, rank, ranks, threads);
    PROFILE(profile.value[CpuProfile::total] = profile.value[CpuProfile::init] +
                profile.value[CpuProfile::solve] + profile.value[CpuProfile::finish];
            double maxima[CpuProfile::count];
            MPI_Reduce(profile.value, maxima, CpuProfile::count, MPI_DOUBLE, MPI_MAX, 0, cart);
            if (rank == 0) profile.print(maxima);)
    MPI_Comm_free(&cart);
    MPI_Finalize();
    return 0;
}
