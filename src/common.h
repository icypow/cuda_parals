#ifndef TASK2_COMMON_H
#define TASK2_COMMON_H

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <time.h>

static const double PI = acos(-1.0);

struct Params {
    int N;              // число интервалов сетки по каждой оси
    double Lx, Ly, Lz;  // размеры области
    double T;           // конечное время
    int K;              // число шагов по времени
    int threads;        // число нитей OpenMP (0 = из OMP_NUM_THREADS)
    int check;          // погрешность: 0 - не считать, 1 - максимум, 2 - ещё и печать по слоям
};

// Расположение сетки в памяти
struct Grid {
    int N, nx, ny, nz;
    double hx, hy, hz, tau, at;
    long sx, sy;        // шаги по i и j в одномерном массиве
    size_t size;        // общее число узлов вместе с теневыми

    long idx(int i, int j, int k) const { return i * sx + j * sy + k; }
};

// Принимает число или pi
static double parse_length(const char* s) {
    if (!strcmp(s, "pi") || !strcmp(s, "PI") || !strcmp(s, "Pi")) return PI;
    return atof(s);
}

static Params parse_args(int argc, char** argv, bool with_threads) {
    const int nreq = with_threads ? 8 : 7;
    if (argc < nreq) {
        fprintf(stderr, "Usage: %s N Lx Ly Lz T K%s [check]\n", argv[0],
                with_threads ? " threads" : "");
        exit(1);
    }
    Params p;
    p.N = atoi(argv[1]);
    p.Lx = parse_length(argv[2]);
    p.Ly = parse_length(argv[3]);
    p.Lz = parse_length(argv[4]);
    p.T = atof(argv[5]);
    p.K = atoi(argv[6]);
    int a = 7;
    p.threads = with_threads ? atoi(argv[a++]) : 1;
    p.check = (argc > a) ? atoi(argv[a]) : 1;
    if (p.N < 2 || p.K < 2 || p.T <= 0) {
        fprintf(stderr, "Invalid parameters\n");
        exit(1);
    }
    return p;
}

static Grid make_grid(const Params& p) {
    Grid g;
    g.N = p.N;
    g.nx = p.N + 2;
    g.ny = p.N + 1;
    g.nz = p.N + 1;
    g.hx = p.Lx / p.N;
    g.hy = p.Ly / p.N;
    g.hz = p.Lz / p.N;
    g.tau = p.T / p.K;
    g.at = PI * sqrt(4.0 / (p.Lx * p.Lx) + 1.0 / (p.Ly * p.Ly) + 1.0 / (p.Lz * p.Lz));
    g.sy = g.nz;
    g.sx = (long)g.ny * g.nz;
    g.size = (size_t)g.nx * g.ny * g.nz;
    return g;
}

// Точное решение - произведение функций одной переменной: u = X(x_i) * Y(y_j) * Z(z_k) * cos(a_t t + 2pi).
// Множители считаются заранее.
struct Analytic {
    double *X, *Y, *Z;

    explicit Analytic(const Params& p, const Grid& g) {
        X = new double[g.nx];
        Y = new double[g.ny];
        Z = new double[g.nz];
        for (int i = 0; i < g.nx; ++i) X[i] = sin(2.0 * PI * i * g.hx / p.Lx);
        for (int j = 0; j < g.ny; ++j) Y[j] = sin(PI * j * g.hy / p.Ly);
        for (int k = 0; k < g.nz; ++k) Z[k] = sin(PI * k * g.hz / p.Lz);
        // На границе ровно ноль (sin(pi) даёт ~1e-16)
        Y[0] = Y[g.N] = 0.0;
        Z[0] = Z[g.N] = 0.0;
    }
    ~Analytic() {
        delete[] X;
        delete[] Y;
        delete[] Z;
    }
    double time_factor(const Grid& g, int n) const { return cos(g.at * n * g.tau + 2.0 * PI); }
};

// Время в секундах
static double wall_time() {
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

static void print_header(const char* mode, const Params& p, const Grid& g, int threads) {
    const double courant =
        g.tau * sqrt(1.0 / (g.hx * g.hx) + 1.0 / (g.hy * g.hy) + 1.0 / (g.hz * g.hz));
    printf("task2 variant 5 (x: periodic, y,z: Dirichlet), mode=%s threads=%d\n", mode, threads);
    printf("N=%d Lx=%.6f Ly=%.6f Lz=%.6f T=%g K=%d tau=%.6e courant=%.4f\n", p.N, p.Lx, p.Ly,
           p.Lz, p.T, p.K, g.tau, courant);
    if (courant > 1.0)
        printf("WARNING: stability condition tau*sqrt(1/hx^2+1/hy^2+1/hz^2) <= 1 is violated\n");
}

static void print_result(const char* mode, const Params& p, int threads, double time,
                         double max_err, double final_err, double final_rel_err) {
    printf("RESULT mode=%s threads=%d N=%d L=%.6f time=%.6f", mode, threads, p.N, p.Lx, time);
    if (p.check)
        printf(" max_err=%.6e final_err=%.6e final_rel_err=%.6e", max_err, final_err, final_rel_err);
    printf("\n");
}

#endif
