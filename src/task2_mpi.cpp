#include <mpi.h>

#include <algorithm>
#include <memory>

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

struct Halo {
    int lower[3], upper[3];
    MPI_Datatype face[3];
};

static Halo make_halo(const Block& b, MPI_Comm cart, const int dims[3]) {
    Halo halo{};
    int full[3] = {b.length[0] + 2, b.length[1] + 2, b.length[2] + 2};
    int origin[3] = {0, 0, 0};
    for (int axis = 0; axis < 3; ++axis) {
        halo.face[axis] = MPI_DATATYPE_NULL;
        if (dims[axis] == 1) continue;
        MPI_Cart_shift(cart, axis, 1, &halo.lower[axis], &halo.upper[axis]);
        int shape[3] = {b.length[0], b.length[1], b.length[2]};
        shape[axis] = 1;
        MPI_Type_create_subarray(3, full, shape, origin, MPI_ORDER_C, MPI_DOUBLE, &halo.face[axis]);
        MPI_Type_commit(&halo.face[axis]);
    }
    return halo;
}

// Обновляем теневые грани текущего слоя перед вычислением нового.
static void update_ghosts(const Block& b, const Halo& halo, MPI_Comm cart, double* u) {
    if (halo.face[0] == MPI_DATATYPE_NULL) {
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
        if (halo.face[axis] == MPI_DATATYPE_NULL) continue;
        const long stride = strides[axis];
        double* const last = first + (b.length[axis] - 1) * stride;
        // Разные метки направлений нужны, когда оба соседа по x совпадают.
        const int down = 2 * axis, up = down + 1;
        MPI_Irecv(first - stride, 1, halo.face[axis], halo.lower[axis], up, cart, &requests[count++]);
        MPI_Irecv(last + stride, 1, halo.face[axis], halo.upper[axis], down, cart, &requests[count++]);
        MPI_Isend(first, 1, halo.face[axis], halo.lower[axis], down, cart, &requests[count++]);
        MPI_Isend(last, 1, halo.face[axis], halo.upper[axis], up, cart, &requests[count++]);
    }
    if (count) MPI_Waitall(count, requests, MPI_STATUSES_IGNORE);
}

// Заполняем u^0, второй буфер и теневые грани.
static void init_layers(const Block& b, const Analytic& an, double* u0, double* u1) {
    PHASE(init_loop);
    const int nx = b.length[0], ny = b.length[1], nz = b.length[2];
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

// Максимум |u - u_точн| на слое, собранный на процессе 0.
static double max_error(const Block& b, const Analytic& an, double ct, const double* u,
                        MPI_Comm cart) {
    const int nx = b.length[0], ny = b.length[1], nz = b.length[2];
    double err = 0.0;
    for (int i = 1; i <= nx; ++i)
        for (int j = 1; j <= ny; ++j) {
            const long row = b.idx(i, j, 0);
            const double exy = an.X[b.start[0] + i - 1] * an.Y[b.start[1] + j - 1] * ct;
            for (int k = 1; k <= nz; ++k) {
                const double d = fabs(u[row + k] - exy * an.Z[b.start[2] + k - 1]);
                if (d > err) err = d;
            }
        }
    double global_err = 0.0;
    MPI_Reduce(&err, &global_err, 1, MPI_DOUBLE, MPI_MAX, 0, cart);
    return global_err;
}

int main(int argc, char** argv) {
    const Params p = parse_args(argc, argv, false);

    MPI_Init(&argc, &argv);
    int rank, ranks;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    if (!std::isfinite(p.Lx) || !std::isfinite(p.Ly) || !std::isfinite(p.Lz) ||
        !std::isfinite(p.T) || p.Lx <= 0.0 || p.Ly <= 0.0 || p.Lz <= 0.0 ||
        p.check < 0 || p.check > 2) {
        if (rank == 0) fprintf(stderr, "Invalid lengths, time or check mode\n");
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
    Halo halo = make_halo(block, cart, dims);

    const Grid g = make_grid(p);
    if (rank == 0) {
        print_header("mpi", p, g, 1);
        printf("ranks=%d process_grid=%dx%dx%d\n", ranks, dims[0], dims[1], dims[2]);
    }

    Analytic an(p, g);
    std::unique_ptr<double[]> u0(new double[block.size]);
    std::unique_ptr<double[]> u1(new double[block.size]);

    MPI_Barrier(cart);
    const double t_start = wall_time();
    PROFILE(profile.value[CpuProfile::init] = t_start - profile.start;)
    double t_check = 0.0;  // Время подсчёта погрешности вычитается из замера.
    double err = 0.0, max_err = 0.0;

    init_layers(block, an, u0.get(), u1.get());
    // Первый слой по формуле второго порядка u1 = u0 + tau^2/2 * Lap_h(phi).
    const double tau2 = g.tau * g.tau;
    update_ghosts(block, halo, cart, u0.get());
    update(g, block, 1.0, 0.0, 0.5 * tau2, u0.get(), u1.get());
    if (p.check) {
        const double t0 = wall_time();
        err = max_err = max_error(block, an, an.time_factor(g, 1), u1.get(), cart);
        if (rank == 0 && p.check == 2) printf("n=%d t=%.6e err=%.6e\n", 1, g.tau, err);
        t_check += wall_time() - t0;
    }

    // Слои 2..K: новый слой записывается на место предыдущего.
    double *prev = u0.get(), *cur = u1.get();
    for (int n = 1; n < p.K; ++n) {
        update_ghosts(block, halo, cart, cur);
        update(g, block, 2.0, -1.0, tau2, cur, prev);
        if (p.check) {
            const double t0 = wall_time();
            err = max_error(block, an, an.time_factor(g, n + 1), prev, cart);
            if (err > max_err) max_err = err;
            if (rank == 0 && p.check == 2)
                printf("n=%d t=%.6e err=%.6e\n", n + 1, (n + 1) * g.tau, err);
            t_check += wall_time() - t0;
        }
        double* tmp = prev;
        prev = cur;
        cur = tmp;
    }

    const double local_time = wall_time() - t_start - t_check;
    PROFILE(profile.value[CpuProfile::solve] = local_time;
            profile.value[CpuProfile::check] = t_check;)
    double elapsed = 0.0;
    MPI_Reduce(&local_time, &elapsed, 1, MPI_DOUBLE, MPI_MAX, 0, cart);

    if (rank == 0) {
        // Относительная погрешность на последнем слое.
        double relative_err = 0.0;
        if (p.check) {
            double mx = 0.0, my = 0.0, mz = 0.0;
            for (int i = 1; i <= g.N; ++i) mx = fmax(mx, fabs(an.X[i]));
            for (int j = 1; j < g.N; ++j) my = fmax(my, fabs(an.Y[j]));
            for (int k = 1; k < g.N; ++k) mz = fmax(mz, fabs(an.Z[k]));
            const double umax = mx * my * mz * fabs(an.time_factor(g, p.K));
            if (umax > 0.0) relative_err = err / umax;
        }
        print_result("mpi", p, 1, elapsed, max_err, err, relative_err);
    }

    {
        PHASE(finish);
        u0.reset();
        u1.reset();
        for (MPI_Datatype& face : halo.face)
            if (face != MPI_DATATYPE_NULL) MPI_Type_free(&face);
    }
    PROFILE(profile.value[CpuProfile::total] = profile.value[CpuProfile::init] +
                profile.value[CpuProfile::solve] + profile.value[CpuProfile::finish];
            double maxima[CpuProfile::count];
            MPI_Reduce(profile.value, maxima, CpuProfile::count, MPI_DOUBLE, MPI_MAX, 0, cart);
            if (rank == 0) profile.print(maxima);)
    MPI_Comm_free(&cart);
    MPI_Finalize();
    return 0;
}
