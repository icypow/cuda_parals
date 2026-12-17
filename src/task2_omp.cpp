#include <omp.h>
#include "common.h"
#include "cpu_profile.h"

// Периодическое условие по x: теневые плоскости u_0 = u_N, u_{N+1} = u_1 (строки копируются параллельно).
static void update_ghosts(const Grid& g, double* u) {
    PHASE(ghosts);
    const size_t row = (size_t)g.nz * sizeof(double);
#pragma omp parallel for schedule(static)
    for (int j = 0; j < g.ny; ++j) {
        memcpy(u + g.idx(0, j, 0), u + g.idx(g.N, j, 0), row);
        memcpy(u + g.idx(g.N + 1, j, 0), u + g.idx(1, j, 0), row);
    }
}

// u0 = phi, u1 = 0 на плоскостях i = 1..N (граничные узлы по y, z остаются нулевыми всегда);
// теневые плоскости u1 заполняет update() на каждом шаге.
// Параллельная инициализация
static void init_layers(const Grid& g, const Analytic& an, double* u0, double* u1) {
    {
        PHASE(init_loop);
#pragma omp parallel for schedule(static)
        for (int i = 1; i <= g.N; ++i)
            for (int j = 0; j < g.ny; ++j)
                for (int k = 0; k < g.nz; ++k) {
                    const long p = g.idx(i, j, k);
                    u0[p] = an.X[i] * an.Y[j] * an.Z[k];
                    u1[p] = 0.0;
                }
    }
    update_ghosts(g, u0);
}

// Шаг схемы во внутренних узлах (i = 1..N, j,k = 1..N-1):  w = a*u + b*w + tau^2 * Lap_h(u).
//   обычный шаг (n >= 1): w хранит u^{n-1} и получает u^{n+1}:  a = 2, b = -1;
//   первый шаг  (n = 0):  w = u^1 (нули), a = 1, b = 0, tau^2 -> tau^2/2:  u1 = u0 + tau^2/2 Lap_h u0.
static void update(const Grid& g, double a, double b, double tau2, const double* __restrict__ u,
                   double* __restrict__ w) {
    const long sx = g.sx, sy = g.sy;
    const double cx = tau2 / (g.hx * g.hx), cy = tau2 / (g.hy * g.hy), cz = tau2 / (g.hz * g.hz);
    const double c0 = a - 2.0 * (cx + cy + cz);
    const int N = g.N;
    {
#ifdef TASK2_PROFILE
        MeasurePhase compute(profile.value[a == 1.0 ? CpuProfile::first : CpuProfile::steps]);
#endif
#pragma omp parallel for schedule(static)
        for (int i = 1; i <= N; ++i)
            for (int j = 1; j < N; ++j) {
                const long base = g.idx(i, j, 0);
                for (int k = 1; k < N; ++k) {
                    const long p = base + k;
                    w[p] = c0 * u[p] + b * w[p] + cx * (u[p - sx] + u[p + sx]) +
                           cy * (u[p - sy] + u[p + sy]) + cz * (u[p - 1] + u[p + 1]);
                }
            }
    }
    update_ghosts(g, w);
}

// Максимум |u - u_точн| на слое, u_точн = X(x_i) * Y(y_j) * Z(z_k) * ct
static double max_error(const Grid& g, const Analytic& an, double ct, const double* u) {
    const int N = g.N;
    double err = 0.0;
    // у каждой нити своя копия err
#pragma omp parallel for schedule(static) reduction(max : err)
    for (int i = 1; i <= N; ++i)
        for (int j = 1; j < N; ++j) {
            const long base = g.idx(i, j, 0);
            const double exy = an.X[i] * an.Y[j] * ct;
            for (int k = 1; k < N; ++k) {
                const double d = fabs(u[base + k] - exy * an.Z[k]);
                if (d > err) err = d;
            }
        }
    return err;
}

int main(int argc, char** argv) {
    const Params p = parse_args(argc, argv, true);
    if (p.threads > 0) omp_set_num_threads(p.threads);
    const int threads = omp_get_max_threads();
    const Grid g = make_grid(p);
    print_header("omp", p, g, threads);

    Analytic an(p, g);
    // не заполняем, только выделяем память
    double* u0 = new double[g.size];
    double* u1 = new double[g.size];

    const double t_start = wall_time();
    PROFILE(profile.value[CpuProfile::init] = t_start - profile.start;)
    double t_check = 0.0;  // время подсчёта погрешности - вычитается из замера
    double err = 0.0, max_err = 0.0;

    init_layers(g, an, u0, u1);
    // 1 слой по формуле второго порядка u1 = u0 + tau^2/2 * Lap_h(phi)
    update(g, 1.0, 0.0, 0.5 * g.tau * g.tau, u0, u1);
    if (p.check) {
        const double t0 = wall_time();
        err = max_err = max_error(g, an, an.time_factor(g, 1), u1);
        if (p.check == 2) printf("n=%d t=%.6e err=%.6e\n", 1, g.tau, err);
        t_check += wall_time() - t0;
    }

    // Слои 2..K в двух массивах: u^{n+1} пишется на место u^{n-1}. Строка с u^{n-1} к моменту записи уже в кэше
    double *prev = u0, *cur = u1;
    for (int n = 1; n < p.K; ++n) {
        update(g, 2.0, -1.0, g.tau * g.tau, cur, prev);  // новый слой - в prev
        if (p.check) {
            const double t0 = wall_time();
            err = max_error(g, an, an.time_factor(g, n + 1), prev);
            if (err > max_err) max_err = err;
            if (p.check == 2) printf("n=%d t=%.6e err=%.6e\n", n + 1, (n + 1) * g.tau, err);
            t_check += wall_time() - t0;
        }
        double* tmp = prev;
        prev = cur;
        cur = tmp;
    }

    const double elapsed = wall_time() - t_start - t_check;

    // Относительная погрешность
    double mx = 0, my = 0, mz = 0;
    for (int i = 0; i < g.nx; ++i) mx = fmax(mx, fabs(an.X[i]));
    for (int j = 0; j < g.ny; ++j) my = fmax(my, fabs(an.Y[j]));
    for (int k = 0; k < g.nz; ++k) mz = fmax(mz, fabs(an.Z[k]));
    const double umax = mx * my * mz * fabs(an.time_factor(g, p.K));
    print_result("omp", p, threads, elapsed, max_err, err, umax > 0 ? err / umax : 0.0);

    {
        PHASE(finish);
        delete[] u0;
        delete[] u1;
    }
    PROFILE(profile.value[CpuProfile::solve] = elapsed;
            profile.value[CpuProfile::check] = t_check;
            profile.value[CpuProfile::total] = profile.value[CpuProfile::init] + elapsed +
                profile.value[CpuProfile::finish];
            profile.print(profile.value);)
    return 0;
}
