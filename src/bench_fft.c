#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <Accelerate/Accelerate.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static void bench_size(int log2n) {
    int N = 1 << log2n;
    int total = N * N;
    FFTSetup setup = vDSP_create_fftsetup(log2n, FFT_RADIX2);
    if (!setup) {
        fprintf(stderr, "Failed to create FFT setup\n");
        return;
    }

    float *re = aligned_alloc(64, total * sizeof(float));
    float *im = aligned_alloc(64, total * sizeof(float));
    float *kre = aligned_alloc(64, total * sizeof(float));
    float *kim = aligned_alloc(64, total * sizeof(float));
    for (int i = 0; i < total; i++) {
        re[i] = sinf(i * 0.01f);
        im[i] = 0.0f;
        kre[i] = cosf(i * 0.02f);
        kim[i] = 0.0f;
    }

    DSPSplitComplex buf = { re, im };
    DSPSplitComplex kbuf = { kre, kim };
    vDSP_fft2d_zip(setup, &kbuf, 1, 0, log2n, log2n, FFT_FORWARD);

    int iters = 200;
    double t0 = now_sec();
    float scale = 1.0f / (float)total;
    for (int it = 0; it < iters; it++) {
        memset(im, 0, total * sizeof(float));
        vDSP_fft2d_zip(setup, &buf, 1, 0, log2n, log2n, FFT_FORWARD);
        vDSP_zvmul(&buf, 1, &kbuf, 1, &buf, 1, total, 1);
        vDSP_fft2d_zip(setup, &buf, 1, 0, log2n, log2n, FFT_INVERSE);
        vDSP_vsmul(re, 1, &scale, re, 1, total);
    }
    double dt = now_sec() - t0;
    printf("N=%dx%d: %d 2D convolutions in %.3f s (%.3f ms/conv, checksum=%.4f)\n",
           N, N, iters, dt, (dt / iters) * 1000.0, re[0]);

    vDSP_destroy_fftsetup(setup);
    free(re); free(im); free(kre); free(kim);
}

int main(void) {
    bench_size(7); // 128x128
    bench_size(8); // 256x256
    return 0;
}
