/* gemv.c - same hot loop as gemv.xl, plain C, same gcc flags. */
#include <stdio.h>

#define M 896
#define K 896
#define R 2000

static float x[K], w[M][K], y[M];

int main(void) {
  for (int k = 0; k < K; k++) x[k] = (float)(k % 7) * 0.5f - 1.5f;
  for (int m = 0; m < M; m++) {
    for (int k = 0; k < K; k++) w[m][k] = (float)((m * K + k) % 13) * 0.25f - 1.5f;
    y[m] = 0.0f;
  }
  for (int r = 0; r < R; r++) {
    for (int m = 0; m < M; m++) {
      float acc = 0.0f;
      for (int k = 0; k < K; k++) acc += x[k] * w[m][k];
      y[m] += acc;
    }
  }
  float s = 0.0f;
  for (int m = 0; m < M; m++) s += y[m];
  printf("%g\n", s);
  return 0;
}

