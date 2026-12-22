////////////////////////////////////////////////////////////////////////////////
//  Copyright (c) 2026 Cooper Gray
//
//  This application is free software, meaning you can redistribute it and/or
//  modify it under the terms of the Apache License Version 2.0. See `LICENSE`
//  for details. You may obtain a copy of the License at
//  http://www.apache.org/licenses/LICENSE-2.0

#include <curand_kernel.h>

constexpr int MAX_SSA_SPECIES = 32;
constexpr int MAX_SSA_REACTIONS = 64;
constexpr int MAX_SSA_EVENTS = 16;

extern "C" __device__
void user_rates(float* a, float t, const int* x, const float* par);

extern "C" __device__
void user_events(float* e, float t, const int* x, const float* par);

__device__ __forceinline__
static float propensities(
    const float t,
    const int nx,
    const int nr,
    const int* x,
    const int* alpha,
    const float* par,
    float* a)
{
    user_rates(a, t, x, par);

    float a0 = 0.0f;
    for (int i = 0; i < nr; i++)
    {
        for (int m = 0; m < nx; m++)
        {
            if (const int alpha_im = alpha[i * nx + m]; alpha_im > 0)
            {
                if (x[m] < alpha_im)
                {
                    a[i] = 0.0f;
                    break;
                }
                for (int k = x[m] - alpha_im + 1; k <= x[m]; k++)
                {
                    a[i] *= static_cast<float>(k);
                }
            }
        }
        a0 += a[i];
    }
    return a0;
}

__device__ __forceinline__
static bool check_events(
    const int ne,
    const int nx,
    const size_t n_systems,
    const size_t sample,
    const float t,
    const int* x,
    const float* par,
    const int* terminal,
    bool* fired,
    float* t_events,
    int* y_events)
{
    if (ne == 0)
    {
        return false;
    }

    float e[MAX_SSA_EVENTS];
    user_events(e, t, x, par);

    bool stop = false;
    for (int k = 0; k < ne; k++)
    {
        if (!fired[k] && e[k] != 0.0f)
        {
            fired[k] = true;
            const size_t record = k * n_systems + sample;
            t_events[record] = t;
            for (int i = 0; i < nx; i++)
            {
                y_events[record * nx + i] = x[i];
            }
            stop = stop || terminal[k];
        }
    }
    return stop;
}

extern "C" __global__
void ssa_kernel(
    const int n_runs,
    const int nx,
    const int nr,
    const int n_par,
    const int ne,
    const int n_points,
    const unsigned long long seed,
    const float* t_eval,
    const int* y0,
    const int* reactants,
    const int* products,
    const float* params,
    const int* terminal,
    int* y,
    float* t_events,
    int* y_events)
{

    const size_t first = static_cast<size_t>(blockIdx.x) * blockDim.x;
    const size_t sample = first + threadIdx.x;
    const size_t n_systems = static_cast<size_t>(gridDim.x) * blockDim.x;
    const size_t set = first / n_runs;

    extern __shared__ int s_mem[];
    int* s_alpha = s_mem;
    int* s_trans = s_alpha + nr * nx;
    auto* s_par = reinterpret_cast<float*>(s_trans + nr * nx);

    for (int i = static_cast<int>(threadIdx.x); i < nr * nx; i += static_cast<int>(blockDim.x))
    {
        const int alpha = reactants[set * nr * nx + i];
        s_alpha[i] = alpha;
        s_trans[i] = products[set * nr * nx + i] - alpha;
    }
    for (int i = static_cast<int>(threadIdx.x); i < n_par; i += static_cast<int>(blockDim.x))
    {
        s_par[i] = params[set * n_par + i];
    }
    __syncthreads();

    curandStatePhilox4_32_10_t state;
    curand_init(seed, sample, 0, &state);

    int x[MAX_SSA_SPECIES];
    for (int i = 0; i < nx; i++)
    {
        x[i] = y0[set * nx + i];
    }
    float t = t_eval[0];
    const float t_end = t_eval[n_points - 1];

    int* path = y + sample * nx * n_points;
    int saved = 0;

    bool fired[MAX_SSA_EVENTS];
    for (int k = 0; k < ne; k++)
    {
        fired[k] = false;
        const size_t record = k * n_systems + sample;
        t_events[record] = __int_as_float(0x7fc00000);
        for (int i = 0; i < nx; i++)
        {
            y_events[record * nx + i] = x[i];
        }
    }

    bool stop = check_events(ne, nx, n_systems, sample, t, x, s_par, terminal, fired, t_events, y_events);

    while (!stop)
    {
        float a[MAX_SSA_REACTIONS];
        const float a0 = propensities(t, nx, nr, x, s_alpha, s_par, a);
        if (a0 <= 0.0f)
        {
            break;
        }

        const float r1 = curand_uniform(&state);
        const float r2 = curand_uniform(&state);

        const float t_next = t + logf(1.0f / r1) / a0;

        int j = 0;
        for (float sum_a = a[0]; sum_a < r2 * a0 && j < nr - 1;)
        {
            j++;
            sum_a += a[j];
        }

        while (saved < n_points && t_eval[saved] < t_next)
        {
            for (int i = 0; i < nx; i++)
            {
                path[i * n_points + saved] = x[i];
            }
            saved++;
        }

        if (t_next >= t_end)
        {
            break;
        }

        for (int i = 0; i < nx; i++)
        {
            x[i] += s_trans[j * nx + i];
        }
        t = t_next;

        stop = check_events(ne, nx, n_systems, sample, t, x, s_par, terminal, fired, t_events, y_events);
    }

    while (saved < n_points)
    {
        for (int i = 0; i < nx; i++)
        {
            path[i * n_points + saved] = x[i];
        }
        saved++;
    }
}

__device__
static int get_index(const int* points, const int n_states, const int nx, const int* y)
{
    int lo = 0;
    int hi = n_states - 1;
    while (lo <= hi)
    {
        const int mid = lo + (hi - lo) / 2;
        const int* p = points + static_cast<size_t>(mid) * nx;

        int cmp = 0;
        for (int m = 0; m < nx && cmp == 0; m++)
        {
            cmp = (p[m] > y[m]) - (p[m] < y[m]);
        }

        if (cmp == 0)
        {
            return mid;
        }
        if (cmp < 0)
        {
            lo = mid + 1;
        }
        else
        {
            hi = mid - 1;
        }
    }
    return -1;
}

extern "C" __global__
void fsp_kernel(
    const int n_reactions,
    const int n_reactants,
    const int n_events,
    const int n_states,
    const int* d_reactants,
    const int* d_products,
    const int* d_points,
    float* d_s,
    float* d_T_val,
    int* d_T_col,
    int* d_T_row)
{
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for (int i = index; i < n_states; i += stride)
    {
        float a[MAX_SSA_REACTIONS];
        const float a0 = propensities(0, n_reactants, n_reactions, d_points + i * n_reactants, d_reactants, nullptr, a);

        int cols[MAX_SSA_REACTIONS + 1];
        float vals[MAX_SSA_REACTIONS + 1];
        cols[0] = i;
        vals[0] = -a0;
        int nnz = 1;

        for (int j = 0; j < n_reactions; j++)
        {
            if (a[j] == 0.0f)
            {
                continue;
            }

            int new_point[MAX_SSA_SPECIES];
            for (int k = 0; k < n_reactants; k++)
            {
                new_point[k] = d_points[i * n_reactants + k] - d_reactants[j * n_reactants + k] + d_products[j * n_reactants + k];
            }
            int new_point_idx = get_index(d_points, n_states, n_reactants, new_point);

            float e[MAX_SSA_EVENTS];
            user_events(e, 0.0f, new_point, nullptr);

            int event = -1;
            for (int k = 0; k < n_events; k++)
            {
                if (e[k] != 0.0f)
                {
                    event = k;
                    break;
                }
            }

            if (event >= 0)
            {
                d_s[event * n_states + i] += a[j];
            }
            else if (new_point_idx >= 0)
            {
                int k = 0;
                while (k < nnz && cols[k] != new_point_idx)
                {
                    k++;
                }
                if (k == nnz)
                {
                    cols[nnz] = new_point_idx;
                    vals[nnz] = 0.0f;
                    nnz++;
                }
                vals[k] += a[j];
            }
        }

        for (int k = 0; k < nnz; k++)
        {
            d_T_col[i * (n_reactions + 1) + k] = cols[k];
            d_T_val[i * (n_reactions + 1) + k] = vals[k];
        }

        d_T_row[i + 1] = nnz;
    }
}
