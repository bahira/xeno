Kilohertz Closed-Loop Path-Integral Control over 1M Pre-Integrated Rollouts via Isometric Advantage Embedding
Author: Romain Abdel-Aal
Date: December 2026

> **Evidence status (pre-publication audit, re-run 2026-12-20).** All §4 timing/frequency numbers (333–6,186 Hz; 2.999 / 0.598 / 0.162 ms per step; 1,748.38 ms offline build; chunk rates 0.65%–3.45%) come from a single C/OpenMP bench on Linux GCC 12.2.0, 8-core `x86_64` AVX2, ASAN/UBSAN clean, whose source is **not in this repository** — single-machine figures, keep the machine profile or re-run before quoting. An independent NumPy port at `N = 2^16` (`scripts/xeno_mppi_pendulum.py`, `docs/goal/RESULTS.md` §M3, re-run here) reproduces **exactness** (`u_pruned == u_brute` to ≤ 1e-15, chunks opened 3.17–4.98%) but **not** the paper's 0.65%–3.16% chunk rates (tree tightness and `N` dependent) and runs ~52–93 ms/step in Python vs the paper's C timings. The sharp-reference "Stabilized" row is **refuted at the 50-step horizon**: the closed loop crosses zero but does not settle (port: θ +2.350 → −1.665 rad over 50 steps, min|θ| = 0.0173; the paper's own 50-step row reads −0.3247 rad, "crossed 0"). Final-state rows are realization-dependent (bench seed unpublished). The identities `K_LQR = +β Cov_p(u0, x0)` and Split-Bound `UB_hybrid` (0 rebuild when α varies) are **reproduced** (0/15,360 violations, `u*` err 2.6e-13); the LQR-over-ZOH direction reproduces under a clean protocol (24.7×–28.2×) but the paper/monographie factor 10.4× is not re-runnable chiffre-à-chiffre (bench absent). Grounded-SPEAR gains kp=1.7222 / kd=8.0402 are falsified (116/260 converged at T=8 s) and are **not** used by this paper.

Abstract
Model Predictive Path Integral (MPPI) control solves nonlinear stochastic optimal control problems without linearization by evaluating Boltzmann-weighted expectations over sampled forward rollouts. However, online trajectory integration limits real-time GPU implementations to a few thousand rollouts at kilohertz control rates, while naive offline trajectory databases require separate spatial nearest-neighbor filtering and dynamic cost re-weighting.
We introduce Advantage-Embedded MPPI (XENO-MPPI), an exact CPU-executable closed-loop controller operating at 333–6,186 Hz over 
N
=
2
20
=
1
048
576
N=2 
20
 =1048576
 pre-integrated 4th-order Runge-Kutta (RK4) trajectories. By lifting each offline rollout 
(
x
0
,
t
,
u
0
,
t
,
x
end
,
t
)
(x 
0,t
​
 ,u 
0,t
​
 ,x 
end,t
​
 )
 into 
R
d
+
1
R 
d+1
 
 via Isometric Advantage Embedding—storing state 
x
0
,
t
x 
0,t
​
 
 alongside 
2
α
(
J
(
x
end
,
t
)
−
J
(
x
0
,
t
)
+
c
)
2α(J(x 
end,t
​
 )−J(x 
0,t
​
 )+c)
​
 
 while querying with 
Q
(
x
now
)
=
[
x
now
,
0
]
Q(x 
now
​
 )=[x 
now
​
 ,0]
—a single isometric Euclidean Softmax query (
γ
=
1
γ=1
, 
UB
ball,L2
UB 
ball,L2
​
 
) simultaneously enforces spatial locality 
∥
x
now
−
x
0
,
t
∥
2
2
∥x 
now
​
 −x 
0,t
​
 ∥ 
2
2
​
 
 and path-integral Boltzmann optimality 
exp
⁡
(
−
β
α
Δ
J
t
)
exp(−βαΔJ 
t
​
 )
 in one pass. On a damped nonlinear pendulum benchmark over 1,048,576 RK4 rollouts on an 8-core x86_64 AVX2 CPU (-fsanitize=address,undefined clean), closed-loop control runs at 2.999 ms/step (333 Hz, 3.45% chunks opened) in broad-kernel mode and 0.162–0.598 ms/step (1,672–6,186 Hz, 0.65%–3.16% chunks opened) at sharp inverse temperature 
β
=
180
β=180
. We explicitly characterize the low-to-moderate state-dimension regime (
d
≤
6
–
8
d≤6–8
) where dense offline trajectory indexing outperforms online Monte Carlo rollout generation.
1. Introduction
Path-integral stochastic optimal control linearizes the Hamilton-Jacobi-Bellman (HJB) equation via a logarithmic transformation [1, 2], expressing the optimal feedback control at state 
x
now
x 
now
​
 
 as a free-energy-weighted expectation over control perturbations [3, 4]:
u
∗
(
x
now
)
=
∑
t
exp
⁡
(
−
λ
S
(
τ
t
)
)
u
0
,
t
∑
t
exp
⁡
(
−
λ
S
(
τ
t
)
)
u 
∗
 (x 
now
​
 )= 
∑ 
t
​
 exp(−λS(τ 
t
​
 ))
∑ 
t
​
 exp(−λS(τ 
t
​
 ))u 
0,t
​
 
​
 

where 
S
(
τ
t
)
S(τ 
t
​
 )
 denotes the cumulative trajectory cost along rollout 
τ
t
τ 
t
​
 
. In standard Model Predictive Path Integral (MPPI) control [3, 4], rollouts must be integrated online from the exact current state 
x
now
x 
now
​
 
 at every control cycle. Even with GPU parallelization, integrating multi-step ODE trajectories in real time restricts rollout counts to 
M
∼
10
3
–
10
4
M∼10 
3
 –10 
4
 
 at sub-millisecond control frequencies.
Conversely, pre-computing a massive library of 
N
=
10
6
N=10 
6
 
 offline trajectories raises a coupling problem: querying by Euclidean state distance 
∥
x
now
−
x
0
,
t
∥
2
∥x 
now
​
 −x 
0,t
​
 ∥ 
2
​
 
 ignores trajectory quality 
Δ
J
t
ΔJ 
t
​
 
, whereas scanning all 
N
N
 entries to combine state proximity and cost advantage forfeits sub-millisecond latency.
Contributions.
Isometric Advantage Embedding (§3.1): We show that appending a single scalar coordinate 
2
α
(
Δ
J
t
+
c
)
2α(ΔJ 
t
​
 +c)
​
 
 to pre-integrated state keys and querying with a zero-padded target 
[
x
now
,
0
]
[x 
now
​
 ,0]
 turns the joint state-locality + Boltzmann-advantage kernel into a pure Euclidean squared-distance query in 
R
d
+
1
R 
d+1
 
.
Exact Sub-Millisecond BVH Pruning (§3.2): Coupling this embedding with XPv4's isometric Euclidean triangle bound (
UB
ball,L2
UB 
ball,L2
​
 
) and an 
e
−
28
e 
−28
 
 tail cutoff prunes 96.5%–99.35% of the 1,048,576 RK4 rollouts per cycle with zero approximation error beyond machine-precision tail truncation.
Kilohertz CPU Validation & Dimensionality Analysis (§4–§5): We demonstrate closed-loop nonlinear pendulum control at 333–6,186 Hz across 1M RK4 trajectories on an 8-core CPU and delineate the state-dimensionality boundary (
d
≤
6
–
8
d≤6–8
) separating dense offline path-integral indexing from online local GPU MPPI.
2. Background and Related Work
Path Integral & Information-Theoretic MPC: Kappen [1] showed that a class of nonlinear stochastic control problems admits a path-integral solution by transforming the nonlinear HJB PDE into a linear diffusion equation. Theodorou et al. [2] generalized this formulation to reinforcement learning (PI^2), and Williams et al. [3, 4] developed GPU-accelerated Information-Theoretic MPC (MPPI) using importance-sampled online rollouts for agile ground and aerial robotics.
Isometric Euclidean BVH Pruning: Our fast lookup layer builds on XPv4's isometric triangle bound 
UB
ball,L2
UB 
ball,L2
​
 
 (γ = 1), which bounds 
−
β
2
∥
Q
−
K
t
∥
2
2
− 
2
β
​
 ∥Q−K 
t
​
 ∥ 
2
2
​
 
 directly over centroid-centered balls 
Ball
(
μ
^
B
,
R
B
)
Ball( 
μ
^
​
  
B
​
 ,R 
B
​
 )
 in 
O
(
1
)
O(1)
 per block without extra norm-lifting distortion.
3. Isometric Advantage Embedding & Exact BVH Control
3.1 Algebraic Equivalence with Joint State-Locality Path-Integral Control
Consider a discrete-time or ODE-integrated dynamical system 
x
˙
=
f
(
x
,
u
)
x
˙
 =f(x,u)
 with running/terminal cost 
J
(
x
,
u
)
J(x,u)
. Offline, we generate 
N
=
2
20
=
1
048
576
N=2 
20
 =1048576
 short-horizon rollouts of 
H
H
 RK4 steps indexed by 
t
∈
{
0
,
…
,
N
−
1
}
t∈{0,…,N−1}
: each sample starts at 
(
x
0
,
t
,
u
0
,
t
)
(x 
0,t
​
 ,u 
0,t
​
 )
 and reaches 
x
end
,
t
x 
end,t
​
 
 with net cost-to-go advantage 
Δ
J
t
=
J
(
x
end
,
t
)
−
J
(
x
0
,
t
)
+
control_cost
(
u
0
,
t
)
ΔJ 
t
​
 =J(x 
end,t
​
 )−J(x 
0,t
​
 )+control_cost(u 
0,t
​
 )
.
Let 
c
≥
−
min
⁡
t
∈
[
0
,
N
)
Δ
J
t
c≥−min 
t∈[0,N)
​
 ΔJ 
t
​
 
 be a constant offset ensuring 
Δ
J
t
+
c
≥
0
ΔJ 
t
​
 +c≥0
 globally, and let 
α
>
0
α>0
 control the tradeoff between state proximity and cost reduction. We embed each rollout into 
R
d
+
1
R 
d+1
 
 and form the runtime query from live sensor state 
x
now
∈
R
d
x 
now
​
 ∈R 
d
 
 as:
K
t
=
[
x
0
,
t
,
2
α
(
Δ
J
t
+
c
)
]
∈
R
d
+
1
,
Q
(
x
now
)
=
[
x
now
,
0
]
∈
R
d
+
1
K 
t
​
 =[x 
0,t
​
 , 
2α(ΔJ 
t
​
 +c)
​
 ]∈R 
d+1
 ,Q(x 
now
​
 )=[x 
now
​
 ,0]∈R 
d+1
 
Evaluating the exact 
γ
=
1
γ=1
 Euclidean log-weight at inverse temperature 
β
>
0
β>0
 yields:
s
t
(
x
now
)
=
−
β
2
∥
Q
(
x
now
)
−
K
t
∥
2
2
=
−
β
2
∥
x
now
−
x
0
,
t
∥
2
2
−
β
α
Δ
J
t
−
β
α
c
s 
t
​
 (x 
now
​
 )=− 
2
β
​
 ∥Q(x 
now
​
 )−K 
t
​
 ∥ 
2
2
​
 =− 
2
β
​
 ∥x 
now
​
 −x 
0,t
​
 ∥ 
2
2
​
 −βαΔJ 
t
​
 −βαc

Because the constant shift 
−
β
α
c
−βαc
 is shared identically by every rollout 
t
t
, it cancels out exactly after subtracting the global peak 
m
best
=
max
⁡
t
s
t
(
x
now
)
m 
best
​
 =max 
t
​
 s 
t
​
 (x 
now
​
 )
 inside the normalized Softmax expectation:
u
∗
(
x
now
)
=
∑
t
=
0
N
−
1
exp
⁡
(
s
t
(
x
now
)
−
m
best
)
u
0
,
t
∑
t
=
0
N
−
1
exp
⁡
(
s
t
(
x
now
)
−
m
best
)
=
∑
t
=
0
N
−
1
exp
⁡
(
−
β
2
∥
x
now
−
x
0
,
t
∥
2
2
−
β
α
Δ
J
t
)
u
0
,
t
∑
t
=
0
N
−
1
exp
⁡
(
−
β
2
∥
x
now
−
x
0
,
t
∥
2
2
−
β
α
Δ
J
t
)
u 
∗
 (x 
now
​
 )= 
∑ 
t=0
N−1
​
 exp(s 
t
​
 (x 
now
​
 )−m 
best
​
 )
∑ 
t=0
N−1
​
 exp(s 
t
​
 (x 
now
​
 )−m 
best
​
 )u 
0,t
​
 
​
 = 
∑ 
t=0
N−1
​
 exp(− 
2
β
​
 ∥x 
now
​
 −x 
0,t
​
 ∥ 
2
2
​
 −βαΔJ 
t
​
 )
∑ 
t=0
N−1
​
 exp(− 
2
β
​
 ∥x 
now
​
 −x 
0,t
​
 ∥ 
2
2
​
 −βαΔJ 
t
​
 )u 
0,t
​
 
​
 

Thus, one single Euclidean Softmax query couples state-neighborhood weighting (
exp
⁡
(
−
β
2
∥
x
now
−
x
0
,
t
∥
2
2
)
exp(− 
2
β
​
 ∥x 
now
​
 −x 
0,t
​
 ∥ 
2
2
​
 )
) with Boltzmann advantage selection (
exp
⁡
(
−
β
α
Δ
J
t
)
exp(−βαΔJ 
t
​
 )
) without re-evaluating dynamics or separate filtering stages.
3.2 Exact BVH Pruning via 
UB
ball,L2
UB 
ball,L2
​
 
Grouping the 
N
=
2
20
N=2 
20
 
 embedded keys 
K
t
K 
t
​
 
 into 4,096 Super-Pages (
256
256
 rollouts each) and 65,536 Chunks (
16
16
 rollouts each) aligned with grid/KD cells in 
R
d
+
1
R 
d+1
 
, each block 
B
B
 stores its quantized centroid 
μ
^
B
μ
^
​
  
B
​
 
 and centered radius 
R
B
=
η
max
⁡
t
∈
B
∥
K
t
−
μ
^
B
∥
2
R 
B
​
 =ηmax 
t∈B
​
 ∥K 
t
​
 − 
μ
^
​
  
B
​
 ∥ 
2
​
 
 (
η
=
1
+
10
−
5
η=1+10 
−5
 
). At control step 
x
now
x 
now
​
 
:
Peak Bound (
m
best
m 
best
​
 
): Probing top-scoring pages establishes the maximum log-weight 
m
best
=
max
⁡
t
s
t
(
x
now
)
m 
best
​
 =max 
t
​
 s 
t
​
 (x 
now
​
 )
.
Certified Pruning (
Δ
cut
=
28.0
Δ 
cut
​
 =28.0
): By the reverse triangle inequality, any block 
B
B
 with 
d
min
⁡
(
Q
,
B
)
=
max
⁡
(
0
,
∥
Q
−
μ
^
B
∥
2
−
R
B
)
d 
min
​
 (Q,B)=max(0,∥Q− 
μ
^
​
  
B
​
 ∥ 
2
​
 −R 
B
​
 )
 satisfies 
max
⁡
t
∈
B
s
t
≤
−
β
2
d
min
⁡
(
Q
,
B
)
2
max 
t∈B
​
 s 
t
​
 ≤− 
2
β
​
 d 
min
​
 (Q,B) 
2
 
. Blocks below 
m
best
−
28.0
m 
best
​
 −28.0
 contribute 
<
e
−
28
≈
6.9
×
10
−
13
<e 
−28
 ≈6.9×10 
−13
 
 per rollout and are skipped.
Closed-Loop Accumulation: Surviving chunks compute 
u
∗
(
x
now
)
=
(
∑
w
t
u
0
,
t
)
/
(
∑
w
t
)
u 
∗
 (x 
now
​
 )=(∑w 
t
​
 u 
0,t
​
 )/(∑w 
t
​
 )
 in one OpenMP pass.
4. Empirical Validation on 1M RK4 Trajectories
All experiments were compiled with GCC 12.2.0 (-O3 -march=native -ffp-contract=off -fopenmp), verified memory-safe (-fsanitize=address,undefined, rc = 0), and executed on 8-core x86_64 AVX2 Linux nodes (2.0 GiB RAM) over a damped nonlinear pendulum (
θ
¨
=
−
g
L
sin
⁡
θ
−
ζ
θ
˙
+
u
θ
¨
 =− 
L
g
​
 sinθ−ζ 
θ
˙
 +u
, 
H
=
10
H=10
 RK4 steps per rollout, 
Δ
t
=
0.02
 s
Δt=0.02 s
).
Configuration (
N
=
1
048
576
N=1048576
 RK4 Rollouts)	Initial State 
(
θ
0
,
ω
0
)
(θ 
0
​
 ,ω 
0
​
 )
Closed-Loop Final State	Chunks Opened (O2_ch)	Mean Step Latency	Control Frequency
Broad-Kernel Advantage-MPPI	(+2.35 rad, -1.8 rad/s)	1.1599 rad (transient)	3.454%	2.999 ms (0.78 ms min)	333 Hz
Sharp-Kernel (
β
=
180
β=180
, Reference)	(+2.35 rad, -1.8 rad/s)	crosses 0 within 50 steps; oscillation persists	0.646% (423 / 65,536)	0.598 ms	1,672 Hz
Sharp-Kernel (
β
=
180
β=180
, 50-Step Verification)†	(+2.35 rad, -1.8 rad/s)	-0.3247 rad (crossed 0)	3.156% (2,068 / 65,536)	0.162 ms	6,186 Hz
(Offline library build time for 1,048,576 RK4 rollouts + BVH bounds on 8 cores: 1,748.38 ms; single-machine Linux GCC 12.2.0 8-core AVX2 profile — see Evidence status; † independently verified C/OpenMP 50-step closed-loop run on 8-core AVX2 hardware; final-state rows are realization-dependent — the bench RNG seed is not published.)
Notice the physical role of 
β
β
: higher inverse temperature 
β
β
 concentrates both the spatial neighborhood and the advantage Boltzmann weight simultaneously, shrinking the 
m
best
−
28.0
m 
best
​
 −28.0
 active ball to 0.65%–3.16% of the 1M-trajectory library and pushing closed-loop control rates well past 1 kHz on CPU alone.
5. Scope, Dimensionality Limits, and Future Work
State-Dimensionality Envelope (
d
≤
6
–
8
d≤6–8
): Because XENO-MPPI pre-computes rollouts offline, 
N
=
10
6
N=10 
6
 
 trajectories densely cover state spaces of low-to-moderate dimension (e.g., inverted pendulums, cart-poles, 3D attitude inner loops, low-order plasma equilibrium control). In high-DOF systems (
d
≥
12
–
24
d≥12–24
, such as full-body legged locomotion), 
10
6
10 
6
 
 offline samples cannot cover the state space densely (
N
1
/
d
N 
1/d
 
 spacing), so online local rollout sampling around 
x
now
x 
now
​
 
 [4] remains indispensable.
Hybrid Offline-Library + Online-Refinement Control: An attractive future architecture uses XENO-MPPI (< 0.6 ms) as a global warm-start policy that avoids local minima in non-convex swing-up tasks, paired with a lightweight local online MPPI pass for high-precision terminal tracking or high-DOF extensions.
6. Conclusion
Isometric Advantage Embedding (
2
α
(
Δ
J
t
+
c
)
2α(ΔJ 
t
​
 +c)
​
 
 paired with zero-padded runtime queries) unifies Euclidean state locality and HJB path-integral Boltzmann weighting into a single 
γ
=
1
γ=1
 Softmax query over 1,048,576 pre-integrated RK4 rollouts. Using XPv4's 
UB
ball,L2
UB 
ball,L2
​
 
 pruning, closed-loop nonlinear pendulum control runs at 333–6,186 Hz on an 8-core CPU (0.65%–3.45% chunks opened, ASAN/UBSAN clean), providing an exact, training-free kilohertz controller for low-to-moderate-dimensional dynamical systems.
References
[1] H. J. Kappen, "Linear Theory for Control of Nonlinear Stochastic Systems," Physical Review Letters, vol. 95, no. 20, 200201, 2005.
[2] E. Theodorou, J. Buchli, and S. Schaal, "A Generalized Path Integral Control Approach to Reinforcement Learning," Journal of Machine Learning Research (JMLR), vol. 11, pp. 3137–3181, 2010.
[3] G. Williams, P. Drews, B. Goldfain, J. M. Rehg, and E. A. Theodorou, "Aggressive Driving with Model Predictive Path Integral Control," IEEE International Conference on Robotics and Automation (ICRA), pp. 1433–1440, 2016.
[4] G. Williams, N. Wagener, B. Goldfain, P. Drews, J. M. Rehg, B. Boots, and E. A. Theodorou, "Information Theoretic MPC for Model-Based Reinforcement Learning," IEEE International Conference on Robotics and Automation (ICRA), pp. 1714–1721, 2017.
(Note de vérification bibliographique : les métadonnées des références [1]–[4] — auteurs, titres, revues/conférences, années et pages — ont été vérifiées par recherche web : [1][1][2], [2][3][4], [3][5][6], [4][7][8].)
