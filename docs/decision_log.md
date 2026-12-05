# Decision log

Each entry records a design decision, the alternatives considered, and why this one won.

### D1. Exact ZOH, not Euler or RK4 on the plant
A sampled controller holds its force constant between samples, so the exact discrete plant is one
matrix exponential. Euler would add $O(T_s)$ errors at the nm scale; RK4 would be slower and still
approximate. Nonlinear (friction) plants use `solve_ivp` per sample, and a validation check
compares both paths.

### D2. Own discrete LQR / Kalman / margins; python-control only for validation
The controllers need features python-control does not expose together: a current-estimator Kalman
filter driven by the *applied* force, integral augmentation, conditional anti-windup and a
reference state. Implementing DARE-based design is short. python-control (`dlqr`, `margin`) then
serves as an independent check, to $3\times10^{-15}$ and $10^{-8}$ respectively.

### D3. Every controller exposes `linear_ss()`
Margins and closed-loop poles are computed from a state-space model of the controller, not from a
separate transfer-function design. A test asserts that the model reproduces the time-domain code
exactly, so the analysis always describes the controller that actually runs.

### D4. Interval-averaged feedforward
Alternatives were point samples at $t_k$ (a $v\,T_s/2$ lag), the midpoint (second-order accurate but
misses impulses) and the interval average (exact for the force impulse, captures the snap
impulses). The average won; it is the right thing for a held force.

### D5. Add a septic move instead of hiding the quintic problem
The manual specifies a quintic. On the flexible stage, quintic + snap feedforward does not converge
as $T_s$ shrinks. The quintic stays the default for the manual's rigid benchmarks; the flexible
configs use the septic. Both are reported.

### D6. Loop-transfer recovery on by default
Plain LQG gave a 0.73 dB gain margin on the flexible stage. LTR with $w_u = 1\ \mathrm{N}^2$ restores
about 20 dB, costs about 1 nm of nominal tracking and makes the loop *more* robust to stiffness
error than the notch. The option `w_input = 0` reproduces the plain design.

### D7. Report gain margins both ways
With integral action, loops are conditionally stable: reducing the gain also destabilises them.
Reporting only the classic margin would hide this, so the gain-reduction margin is a separate
number.

### D8. Common random numbers in the Monte Carlo
Every controller runs on the same perturbed plants, noise sequences and delays. The improvement is
then a paired quantity per trial, which needs far fewer trials for a given confidence and makes
worst cases comparable.

### D9. Uncompensated delay in the Monte Carlo, compensated option elsewhere
The manual treats delay as an uncertainty (0–3 samples), so the controller cannot know it. That is
what the Monte Carlo does, and it dominates the residual error. A known delay can be compensated
(`delay_compensation`), which removes the $-v\,d\,T_s$ bias. Both are shown.

### D10. Twin through the exposure kernel, not by re-imaging per sample
Re-imaging hundreds of shifted masks would cost hundreds of SOCS images. Shifting the aerial image
is exact for a stage error (the optics move rigidly relative to the wafer) and costs one FFT pair
for any number of samples. The resist is applied once, after dose accumulation, as in reality.

### D11. Keep the manual's gains on the saturating step
Re-tuning to make the 1 mm step pass would hide the most instructive result: integral action plus
saturation overshoots even with anti-windup. The benchmark is reported as specified.
