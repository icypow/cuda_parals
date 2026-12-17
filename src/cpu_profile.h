#ifndef TASK2_CPU_PROFILE_H
#define TASK2_CPU_PROFILE_H

#ifdef TASK2_PROFILE
#include "common.h"

struct CpuProfile {
    enum Phase { total, solve, init, init_loop, first, steps, ghosts, exchange, check, finish, count };
    double value[count] = {};
    double start = wall_time();

    void print(const double* v) const {
        printf("PROFILE total=%.9f solve=%.9f init=%.9f init_kernel=%.9f first=%.9f "
               "steps=%.9f d2h=0 h2d=0 d2d=0 ghosts=%.9f exchange=%.9f check=%.9f finish=%.9f\n",
               v[total], v[solve], v[init], v[init_loop], v[first], v[steps],
               v[ghosts], v[exchange], v[check], v[finish]);
    }
};

struct MeasurePhase {
    double& elapsed;
    double start;
    explicit MeasurePhase(double& elapsed) : elapsed(elapsed), start(wall_time()) {}
    ~MeasurePhase() { elapsed += wall_time() - start; }
};

static CpuProfile profile;
#define PHASE(name) MeasurePhase measure_##name(profile.value[CpuProfile::name])
#define PROFILE(code) code
#else
#define PHASE(name) ((void)0)
#define PROFILE(code)
#endif

#endif
