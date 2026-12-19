// ULP gate for the certified activation polynomials (core/xeno_act_certified.h).
// Every approximation must stay inside its proved Bernstein-hull bound on a dense grid.
#include <math.h>
#include <stdio.h>

#include "xeno_act_certified.h"

static int check(const char *name, double (*approx)(double), double (*ref)(double),
                 double lo, double hi, double bound) {
    const int n = 200000;
    double worst = 0.0, at = 0.0;
    for (int i = 0; i <= n; i++) {
        double x = lo + (hi - lo) * i / n;
        double e = fabs(approx(x) - ref(x));
        if (e > worst) {
            worst = e;
            at = x;
        }
    }
    // allowance: the double evaluation itself rounds at ~1e-16 relative
    int ok = worst <= bound * 1.001 + 1e-15;
    printf("%-6s max|err| = %.3e at x = %+.4f  (certified %.3e)  %s\n",
           name, worst, at, bound, ok ? "OK" : "FAIL");
    return ok;
}

static double gelu_ref(double x) { return 0.5 * x * (1.0 + erf(x * 0.7071067811865476)); }
static double silu_ref(double x) { return x / (1.0 + exp(-x)); }

int main(void) {
    int ok = 1;
    ok &= check("exp", xen_act_exp, exp, -4.0, 4.0, XEN_ACT_EXP_BOUND);
    ok &= check("erf", xen_act_erf, erf, 0.0, 2.0, XEN_ACT_ERF_BOUND);
    ok &= check("gelu", xen_act_gelu, gelu_ref, -2.8284271247461903, 2.8284271247461903,
                XEN_ACT_GELU_BOUND);
    ok &= check("silu", xen_act_silu, silu_ref, -4.0, 4.0, XEN_ACT_SILU_BOUND);
    printf(ok ? "ALL CERTIFIED BOUNDS HOLD\n" : "BOUND VIOLATION\n");
    return ok ? 0 : 1;
}
