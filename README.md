# Wafer-Stage Motion Control

**Nanometre positioning of a lithography wafer stage, from Newton's law to the printed image.**
Model rigid, flexible and coupled stages. Design PID, feedforward, notch and LQG controllers,
then break them with model error, sensor noise and delay. Finally, see what the remaining
error does to a 193 nm aerial image.

[![CI](https://github.com/CommonCapital/Wafer-Stage-Motion-Control/actions/workflows/ci.yml/badge.svg)](https://github.com/CommonCapital/Wafer-Stage-Motion-Control/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![Tests](https://img.shields.io/badge/tests-75%20unit%20%2B%207%20browser-brightgreen)
![Validation](https://img.shields.io/badge/validation-19%2F19%20checks-brightgreen)

![Overview](docs/images/hero.png)

*(a) A 10 mm move in 100 ms on a 5 kg stage. (b) Model-based feedforward cuts the tracking
error from 234 µm to 0.8 nm RMS. (c) On the flexible stage a notch (or loop-transfer-recovered
LQG) keeps the loop gain below 1 at the 178 Hz mode. (d) The improvement survives 100 Monte Carlo
trials with ±20 % mass and damping error, sensor noise and delay. (e) The stage error while one
point on the wafer is exposed. (f) That error blurs the aerial image of 100 nm lines exactly as
Gaussian-blur theory predicts.*

This is the fourth project in a series on semiconductor manufacturing physics:

| Project | What it does |
|---|---|
| [Optical Diffraction Simulator](https://github.com/CommonCapital/Optical-Diffraction-Simulator) | scalar diffraction, Fresnel/Fraunhofer propagation, apertures and lenses |
| [FDTD Electromagnetic Solver](https://github.com/CommonCapital/FDTD-Electromagnetic-Solver) | full-wave Maxwell solver for mask and nanophotonic structures |
| [Computational Lithography Simulator](https://github.com/CommonCapital/Computational-Lithography-Simulator) | partially coherent imaging, resist, OPC and inverse lithography |
| [**Wafer-Stage Motion Control**](https://github.com/CommonCapital/Wafer-Stage-Motion-Control) (this repository) | the mechatronics that put the wafer under that image, and the digital twin connecting the two |

---

## Contents

- [What it does](#what-it-does)
- [Headline results](#headline-results)
- [Quick start](#quick-start)
- [The interactive lab](#the-interactive-lab)
- [Models and mathematics](#models-and-mathematics)
- [Results](#results)
- [Validation](#validation)
- [Limitations and honest notes](#limitations-and-honest-notes)
- [Project layout, CLI and configs](#project-layout-cli-and-configs)
- [Contributing, citation and licence](#contributing-citation-and-licence)

---

## What it does

A lithography scanner exposes a wafer while it moves at up to hundreds of mm/s. Any position
error during the few milliseconds a point spends under the exposure slit shifts or blurs the
printed pattern. This library builds that control problem from scratch and measures everything
honestly:

| Area | What is implemented |
|---|---|
| **Plants** | rigid mass–damper(–spring); smoothed Coulomb friction (`solve_ivp`); flexible two-mass stage with a non-collocated sensor (178 Hz mode); two axes with force cross-talk |
| **Sampling** | exact zero-order hold (matrix exponential) at Ts = 0.1 ms; actuator saturation; sensor noise, quantisation and delay; force disturbances |
| **References** | step, quintic (minimum jerk, as in the manual), septic (continuous jerk), constant-velocity scan, sinusoid; analytic derivatives up to the 4th; ZV / ZVD input shapers |
| **Controllers** | pole-placement PD; PID with conditional or back-calculation anti-windup; rigid and flexible ("snap") feedforward; pre-warped Tustin notch; discrete LQR / LQI with a Kalman estimator and loop-transfer recovery; static decoupling |
| **Analysis** | RMS / peak error, 2 % settling, overshoot, force RMS / peak, saturation; gain (increase *and* reduction), phase, modulus and delay margins; closed-loop poles with delay |
| **Robustness** | seeded Monte Carlo with common random numbers (mass and damping ±20 %, noise 0–100 nm, delay 0–3 samples); one-at-a-time sweeps |
| **Digital twin** | stage error during exposure → dose-weighted shifted images (exact Fourier shift) → contrast, CD, NILS and EPE from the [Computational Lithography Simulator](https://github.com/CommonCapital/Computational-Lithography-Simulator) |
| **Tooling** | CLI, YAML configs, HDF5 / CSV / JSON outputs with provenance, 19-check validation suite, Streamlit lab, 75 unit tests and 7 browser tests |

## Headline results

All numbers are measured by `experiments/run_studies.py` and the Monte Carlo configs, and can be
reproduced with `make results`. The plant is the manual's: m = 5 kg, b = 20 N·s/m, Ts = 0.1 ms,
force limit ±50 N.

| Question | Answer |
|---|---|
| Manual benchmark: 1 mm step, PD at 20 Hz, ζ = 0.8 | settles (2 %) in **30.8 ms** with **1.21 %** overshoot, but saturates: Kp · 1 mm = 79 N > 50 N |
| Does integral action survive saturation? | PID overshoot **27.3 %** with no anti-windup, **22.0 %** with conditional integration, **25.2 %** with back-calculation; all miss the 5 % target on this step |
| How much does feedforward help on a 10 mm, 100 ms move? | RMS error **234 µm → 0.78 nm** (PD → PD+FF), a 99.9997 % improvement; peak force 30.6 N |
| …with ±20 % mass and damping error, 0–100 nm noise and 0–3 samples of delay? | median improvement **84.5 %** (worst trial **61.1 %**) over 100 paired trials; 100 % of trials meet the ≥ 30 % target |
| Flexible stage without a notch? | PD is **unstable** (spectral radius 1.0073); with a notch: GM 13.0 dB, PM 57.4° |
| LQG on the flexible stage? | plain Kalman filter: GM **0.73 dB** (the LQR margins are gone); with loop-transfer recovery: GM **20.8 dB**, PM 57° |
| Flexible stage, 10 mm septic move with snap feedforward | **0.59 nm** RMS (PD+FF), 1.8 nm (LQI+FF); rigid-body feedforward alone: 562 nm |
| Two axes with 5 % cross-talk | peak y error **18 µm → 0.73 nm** with static decoupling |
| Litho twin: 5 mN force noise at 0.1 m/s | MSD **3.2 nm**, image contrast −0.4 %, CD error −0.006 nm; 50 mN → MSD 31 nm, the 100 nm space no longer resolves (PD+FF) |

The manual's acceptance targets, checked across every experiment:

| Target | Result |
|---|---|
| Overshoot < 5 % | ✅ on all moves and all 200 Monte Carlo trials of each controller (worst 3.76 %, PD); ❌ for PID and LQI on the saturating 1 mm step (18.6–27.3 %), and for PD at 1.5× mass in the sweep (5.03 %) |
| No actuator-limit violations | ✅ on every quintic/septic move and in all Monte Carlo trials; ❌ on the 1 mm step (the manual's own gains ask for 79 N) and at 2× mass |
| ≥ 30 % RMS improvement with feedforward or advanced control | ✅ nominal (> 99.99 %) and in 100 % of Monte Carlo trials (worst 58.6 %, flexible stage); ❌ for feedback-only alternatives: PID is 13 % *worse* than PD, LQI is 13 % better |

## Quick start

```bash
git clone https://github.com/CommonCapital/Wafer-Stage-Motion-Control.git
cd Wafer-Stage-Motion-Control
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,twin]"     # 'twin' adds the Computational Lithography Simulator

waferstage validate                                       # 19 checks, ~2 s
waferstage compare --config configs/benchmark_step.yaml   # the manual's benchmark
waferstage compare --config configs/tracking.yaml         # feedback vs feedforward
waferstage montecarlo --config configs/montecarlo.yaml    # 100 trials x 4 controllers, ~20 s
waferstage twin --config configs/twin.yaml                # stage error -> image -> CD
streamlit run app/streamlit_app.py                        # the interactive lab
```

From Python:

```python
from waferstage import RigidPlant, Quintic, SimConfig, make_controller, simulate, summarize

plant = RigidPlant(m=5.0, b=20.0)
ctrl = make_controller("PD+FF", plant, Ts=1e-4, u_max=50.0, f_n=20, zeta=0.8)
res = simulate(plant.scaled(mass=1.1), ctrl, Quintic(L=10e-3, T=0.1), SimConfig(t_end=0.2))
print(summarize(res)["rms_error_move"])  # 2.3e-5 m: a 10 % mass error costs ~23 um
```

## The interactive lab

`streamlit run app/streamlit_app.py` opens a lab with eight tabs. The sidebar sets the plant
(rigid or flexible), the controller design, the mismatch between the model and the "true" plant,
noise, delay, the force limit and the sample time. Every tab updates live.

| Step and saturation | Tracking and feedforward |
|---|---|
| ![step](docs/images/app_step.png) | ![tracking](docs/images/app_tracking.png) |
| **Flexible mode and loop shape** | **Monte Carlo robustness** |
| ![flexible](docs/images/app_flexible.png) | ![montecarlo](docs/images/app_montecarlo.png) |
| **Lithography digital twin** | **Validation** |
| ![twin](docs/images/app_twin.png) | ![validation](docs/images/app_validation.png) |

The front end is tested three ways: Streamlit `AppTest` (7 tests run headlessly in `pytest`), Playwright
browser tests (`pytest -m e2e`, 7 tests that click through every tab in a real browser and save
the screenshots above), and by hand.

---

## Models and mathematics

### 1. Rigid stage and exact sampling

The manual's plant is a mass with viscous damping (and optionally a spring), driven by the motor
force $u$ and a disturbance $d$:

```math
m\ddot{x} + b\dot{x} + kx = u + d,\qquad
\dot{z} = A z + B u + E d,\quad
A = \begin{bmatrix} 0 & 1 \\ -k/m & -b/m \end{bmatrix},\;
B = E = \begin{bmatrix} 0 \\ 1/m \end{bmatrix}.
```

The controller updates every $T_s = 0.1$ ms and holds its force constant in between (zero-order
hold). The sampled plant is then **exact**. It is computed with one matrix exponential (Van Loan):

```math
\exp\left(\begin{bmatrix} A & B \\ 0 & 0 \end{bmatrix} T_s\right)
= \begin{bmatrix} A_d & B_d \\ 0 & I \end{bmatrix},
\qquad A_d = e^{A T_s},\quad B_d = \int_0^{T_s} e^{A\tau}\,d\tau\;B .
```

Nonlinear plants, for example smoothed Coulomb friction $F_c \tanh(\dot x / v_\varepsilon)$, are integrated with
`solve_ivp` (DOP853) over each sample. On linear plants the two methods agree to $3\times 10^{-15}$ m.

### 2. Flexible two-mass stage

The motor (mass $m_1 = 4$ kg) drives the wafer table ($m_2 = 1$ kg) through a stiffness
$k_f = 10^6$ N/m and damper $b_f = 40$ N·s/m. The position sensor sits on the wafer table, the
**non-collocated** side:

```math
\begin{aligned}
m_1\ddot x_1 &= u - k_f(x_1 - x_2) - b_f(\dot x_1 - \dot x_2) - b_1\dot x_1,\\
m_2\ddot x_2 &= k_f(x_1 - x_2) + b_f(\dot x_1 - \dot x_2) - b_2\dot x_2 + d,\qquad y = x_2 .
\end{aligned}
```

```math
f_{\mathrm{res}} = \frac{1}{2\pi}\sqrt{\frac{k_f(m_1+m_2)}{m_1 m_2}} = 177.9\ \mathrm{Hz},
\qquad
f_{\mathrm{anti}} = \frac{1}{2\pi}\sqrt{\frac{k_f}{m_2}} = 159.2\ \mathrm{Hz}\ \text{(motor side)} .
```

Seen from the wafer table, the transfer function falls as $1/s^4$ above the resonance and its phase
drops by a further 180°. A PD loop that is fine on a rigid mass becomes unstable here.

Two coupled axes use $u_{\mathrm{applied}} = K_c\,u_{\mathrm{cmd}}$ with cross-talk
$K_c = \begin{bmatrix} 1 & \epsilon \\ \epsilon & 1 \end{bmatrix}$. Static decoupling applies
$K_c^{-1}$ to the controller output.

### 3. Reference trajectories

The manual's rest-to-rest **quintic** is the minimum-jerk move. Its velocity, acceleration and
position are continuous, but its jerk jumps at both ends:

```math
r(t) = L\left(10\tau^3 - 15\tau^4 + 6\tau^5\right),\quad \tau = t/T,\qquad
\dot r_{\max} = \frac{15L}{8T},\quad \ddot r_{\max} = \frac{10L}{\sqrt{3}\,T^2},\quad
\dddot r(0^+) = \frac{60L}{T^3}.
```

The **septic** move also starts and ends with zero jerk, which matters for the flexible stage
(section 5):

```math
r(t) = L\left(35\tau^4 - 84\tau^5 + 70\tau^6 - 20\tau^7\right),\qquad \dot r_{\max} = \frac{35L}{16T}.
```

The **scan** ramps the velocity with the quintic shape, $v(t) = v_{\mathrm{scan}}\,p(t/T_{\mathrm{acc}})$,
holds $v_{\mathrm{scan}}$ during exposure and ramps down. Its position is the exact integral,
$\int_0^\tau p = \tfrac{5}{2}\tau^4 - 3\tau^5 + \tau^6$. The shortest ramp whose rigid-body force stays below 80 % of the limit is
$T_{\mathrm{acc}} = \tfrac{15}{8}\,v_{\mathrm{scan}}\,m / (0.8\,u_{\max})$.

**Input shapers** convolve the reference with impulses that cancel a mode
$(\omega, \zeta)$, with $\omega_d = \omega\sqrt{1-\zeta^2}$ and $K = e^{-\zeta\pi/\sqrt{1-\zeta^2}}$:

```math
\mathrm{ZV}:\ \left[\frac{1}{1+K},\ \frac{K}{1+K}\right]\ \text{at}\ \left[0,\ \frac{\pi}{\omega_d}\right],
\qquad
\mathrm{ZVD}:\ \left[\frac{1}{D},\ \frac{2K}{D},\ \frac{K^2}{D}\right]\ \text{at}\ \left[0,\ \frac{\pi}{\omega_d},\ \frac{2\pi}{\omega_d}\right],\ D = (1+K)^2 .
```

### 4. PD / PID by pole placement

Matching $m s^2 + (b + K_d)s + (k + K_p)$ to $m(s^2 + 2\zeta\omega_n s + \omega_n^2)$ gives the manual's gains
(here $\omega_n = 2\pi\cdot 20$ rad/s and $\zeta = 0.8$):

```math
K_p = m\omega_n^2 - k = 78\,957\ \mathrm{N/m},\qquad
K_d = 2\zeta m\omega_n - b = 985.3\ \mathrm{N\,s/m},\qquad
K_i = 2\pi f_i K_p\ (f_i = 4\ \mathrm{Hz}) .
```

The discrete controller, with $e_k = r_k - y_k$:

```math
u_k = K_p e_k + I_k + D_k + u_{\mathrm{ff},k},\qquad
D_k = a D_{k-1} + (1-a)K_d\left(\bar{\dot r}_k - \frac{y_k - y_{k-1}}{T_s}\right),\quad a = e^{-2\pi f_c T_s},
```

The derivative acts on the measured velocity, low-pass filtered at $f_c = 1$ kHz, against the
reference velocity averaged over the same interval, $\bar{\dot r}_k$ (Simpson's rule). This
average matters at the nanometre level: the backward difference is the average velocity over the
last sample, not the velocity at $t_k$. Comparing it with $\dot r(t_k)$ instead leaves a
$K_d\ddot r\,T_s/2$ force error.

**Anti-windup.** *Conditional integration* freezes $I$ while the actuator is saturated and the
error would push it further. *Back-calculation* bleeds the excess back into the integrator:
$I_{k+1} = I_k + T_s\left[K_i e_k + (u_{\mathrm{sat}} - u_{\mathrm{cmd}})/T_t\right]$.

### 5. Feedforward: rigid and flexible ("snap")

The inverse of the rigid model supplies the force *before* an error appears:

```math
u_{\mathrm{ff}} = m\ddot r + b\dot r + kr .
```

A force held over $[t_k, t_{k+1})$ should equal the **interval average** of the ideal continuous
force, not its value at $t_k$. Using $t_k$ makes the stage lag by about $v\,T_s/2$. Averages of
derivatives are exact differences:

```math
\overline{r^{(n)}}_k = \frac{r^{(n-1)}(t_{k+1}) - r^{(n-1)}(t_k)}{T_s}.
```

For the flexible stage, the coupling must carry $g = m_2\ddot r + b_2\dot r$ for the wafer table
to follow $r$. The deflection $\delta = x_1 - x_2$ solves $k_f\delta + b_f\dot\delta = g$. To first
order in $b_f/k_f$, $\delta = g/k_f - b_f\dot g/k_f^2$, and the motor force is

```math
u_{\mathrm{ff}} = (m_1 + m_2)\ddot r + (b_1 + b_2)\dot r + m_1\ddot\delta + b_1\dot\delta,
\qquad
\ddot\delta \approx \frac{m_2 r^{(4)} + b_2 r^{(3)}}{k_f} - \frac{b_f\,(m_2 r^{(5)} + b_2 r^{(4)})}{k_f^2}.
```

The leading term $m_1 m_2 r^{(4)}/k_f$ uses the fourth derivative, the snap. For a quintic, $r^{(3)}$
jumps at both ends, so $r^{(4)}$ contains Dirac impulses. Exact tracking then needs an impulsive
motor force, which the sampled actuator can only approximate with a one-sample pulse of
$m_1 m_2 \cdot 60L/(k_f T^3 T_s)$: 14 N at $T = 0.12$ s. The pulse grows as $T_s$ shrinks, until it
saturates. A jerk-continuous septic move removes the impulses (see [results](#flexible-stage)).

### 6. Notch filter

A notch on the feedback path removes loop gain at the resonance:

```math
N(s) = \frac{s^2 + 2\zeta_z\omega_0 s + \omega_0^2}{s^2 + 2\zeta_p\omega_0 s + \omega_0^2},
\qquad |N(j\omega_0)| = \frac{\zeta_z}{\zeta_p} = 0.04 .
```

It is discretised with the Tustin transform pre-warped at $\omega_0$,
$s \to \frac{\omega_0}{\tan(\omega_0 T_s/2)}\frac{z-1}{z+1}$, so the discrete notch sits exactly at
178 Hz.

### 7. LQR / LQI with a Kalman estimator

The discrete LQR minimises $J = \sum_k (x_k - x_{\mathrm{ref},k})^\top Q(x_k - x_{\mathrm{ref},k}) + u_k^\top R u_k$.
The gain comes from the discrete algebraic Riccati equation:

```math
P = A_d^\top P A_d - A_d^\top P B_d\,(R + B_d^\top P B_d)^{-1} B_d^\top P A_d + Q,\qquad
K = (R + B_d^\top P B_d)^{-1} B_d^\top P A_d .
```

LQI adds an integral state, $\xi_{k+1} = \xi_k + T_s(r_k - y_k)$. The weights follow a bandwidth
rule: for $m\ddot x = u$, the choice $Q = \mathrm{diag}(m^2\omega_n^4, 0)$ with $R = 1$ places a
Butterworth pole pair at $\omega_n$. The integral weight is $q\,(\omega_n/4)^2$.

A steady-state Kalman filter (current-estimator form) supplies $\hat x$. Its covariance solves the
dual Riccati equation:

```math
\hat x_{k|k} = \hat x_{k|k-1} + L\,(y_k - C\hat x_{k|k-1}),\qquad
L = P_e C^\top (C P_e C^\top + V)^{-1},\qquad
W = E\,w_F\,E^\top + w_u\,B_d B_d^\top .
```

Feeding the estimator the *applied* (saturated) force prevents observer windup. The reference
state $x_{\mathrm{ref}}$ includes the flexible deflection,
$x_{1,\mathrm{ref}} = r + \delta$ and $\dot x_{1,\mathrm{ref}} = \dot r + \dot\delta$. Without it, the
large motor-velocity gain fights the ≈ 1 mm/s of extra motor velocity during a scan ramp, which
cost 2 µm of tracking before this was fixed.

**Loop-transfer recovery.** Continuous-time LQR state feedback has guaranteed margins: at least
60° phase and infinite gain-increase margin, and a fast-sampled discrete LQR keeps similar margins. A Kalman filter in the loop can erase them (Doyle, 1978). The
fictitious actuator noise $w_u B_d B_d^\top$ makes the estimator trust the measurement in the
directions the controller acts in, which recovers the margins (see [results](#flexible-stage)).

### 8. Stability margins with delay

Every controller exposes its linear part $y \to u$ as a state-space model. A test checks that this
model reproduces the time-domain code to $10^{-15}$. The loop broken at the plant input is

```math
L(e^{j\omega T_s}) = -K(e^{j\omega T_s})\,e^{-j\omega d T_s}\,P(e^{j\omega T_s}),
\qquad
\mathrm{MM} = \min_\omega |1 + L|,\qquad
\tau_{\mathrm{dm}} = \frac{\mathrm{PM}}{\omega_c} .
```

Gain margins are reported both ways: an *increase* to instability, and for conditionally stable
loops with integral action, a *reduction* to instability. Closed-loop stability always comes from
the eigenvalues of the full sampled loop, delay states included.

### 9. Sensor delay

With an unknown $d$-sample measurement delay, the controller compares $r(t_k)$ with $y(t_k - dT_s)$. At constant
velocity, the stage settles where these agree:

```math
\mathrm{MA} = r - y = -\,v\,d\,T_s \qquad (-10\ \mu\mathrm{m}\ \text{per sample at}\ 0.1\ \mathrm{m/s}) .
```

If the delay is known, compare against the delayed reference $r(t_k - dT_s)$ and keep the
feedforward on time. The bias then disappears (measured: $-10.18$ µm → $-0.22$ nm).

### 10. Metrics and Monte Carlo

- RMS and peak error during the move and after it (residual vibration).
- 2 % settling time: the last time $|r_{\mathrm{final}} - y| > 0.02|L|$.
- Overshoot: $\max(y - r_{\mathrm{final}})/L$, sign-aware.
- Force RMS and peak, saturated fraction, and limit violations (commanded force beyond the limit).

The Monte Carlo draws each trial independently: mass factor $\mathcal{U}(0.8, 1.2)$, damping factor
$\mathcal{U}(0.8, 1.2)$, noise RMS $\mathcal{U}(0, 100\ \mathrm{nm})$ and delay uniform on
$\lbrace 0, 1, 2, 3 \rbrace$ samples. Controllers are designed on the nominal model. Every
controller sees the **same** trials (common random numbers), so improvements are paired:
$1 - \mathrm{RMS}_i/\mathrm{RMS}_{i,\mathrm{PD}}$ per trial.

### 11. Lithography digital twin

A point on the wafer is exposed for $\tau = w_{\mathrm{slit}}/v_{\mathrm{scan}}$, 20 ms for a 2 mm slit at 0.1 m/s.
During that time the stage error $\delta(t)$ moves the projected image relative to the wafer. With a
constant dose rate, the dose-weighted image is

```math
I_{\mathrm{eff}}(x, y) = \sum_t w_t\, I(x - \delta x_t,\ y - \delta y_t),
\qquad
\hat I_{\mathrm{eff}}(\mathbf{f}) = \hat I(\mathbf{f}) \cdot \sum_t w_t\, e^{-2\pi i (f_x \delta x_t + f_y \delta y_t)} .
```

This is exact for any sub-pixel shift on the periodic simulation tile. The resist threshold
applies only after the dose has accumulated. The error splits into two classical statistics:

```math
\mathrm{MA} = \frac{1}{N}\sum_t \delta_t\ \ (\text{overlay shift}),\qquad
\mathrm{MSD} = \sqrt{\frac{1}{N}\sum_t (\delta_t - \mathrm{MA})^2}\ \ (\text{blur}) .
```

For Gaussian jitter of standard deviation $\sigma$, a sinusoidal image of period $p$ keeps a fraction
$e^{-2\pi^2\sigma^2/p^2}$ of its modulation. The 100 nm lines-and-spaces image (193 nm, NA 0.85) is
nearly one harmonic, so the simulated contrast should follow this curve.

---

## Results

### Benchmark step (the manual's 1 mm test)

![benchmark](docs/images/benchmark_step.png)

| Controller | 2 % settling | Overshoot | Peak force | Time saturated |
|---|---|---|---|---|
| PD (20 Hz, ζ = 0.8) | 30.8 ms | **1.21 %** | 50 N (limit) | 1.0 % |
| PID, no anti-windup | 102.9 ms | 27.3 % | 50 N | 1.1 % |
| PID, conditional integration | 99.3 ms | 22.0 % | 50 N | 1.0 % |
| PID, back-calculation | 101.5 ms | 25.2 % | 50 N | 1.1 % |
| LQI | 91.6 ms | 18.6 % | 50 N | 1.5 % |

The manual's gains ask for $K_p \cdot 1\,\mathrm{mm} = 79$ N at $t = 0$, so **every controller
saturates** on this step. PD still meets the 5 % overshoot target. Integral action does not: even
with anti-windup, the integrator charges during the transient (the error is large, not only
saturated) and the overshoot is 18–27 %. A 0.1 mm step that does not saturate gives 1.22 %
overshoot, against 1.52 % for the ideal continuous 2nd-order design; the 1 kHz derivative filter
and sampling account for the difference. For steps, the right tool is a smooth reference plus
feedforward, below.

### Tracking: feedback vs feedforward

![tracking](docs/images/tracking.png)

10 mm quintic in 100 ms on the rigid stage (peak acceleration 5.8 m/s², peak force 30.6 N):

| Controller | RMS error (move) | Peak error | Overshoot | Peak force | PM / GM | vs PD |
|---|---|---|---|---|---|---|
| PD | 234 µm | 352 µm | 2.97 % | 34.6 N | 68.1° / 39.9 dB | – |
| PID | 264 µm | 431 µm | 3.58 % | 36.0 N | 66.5° / 39.9 dB | **−13.1 %** |
| LQI | 203 µm | 320 µm | 2.33 % | 36.3 N | 62.4° / 37.4 dB | +13.1 % |
| PD+FF | **0.78 nm** | 1.46 nm | 0.00002 % | 30.6 N | 68.1° / 39.9 dB | +99.9997 % |
| PID+FF | 0.90 nm | 1.40 nm | 0.00001 % | 30.6 N | 66.5° / 39.9 dB | +99.9996 % |
| LQR+FF | 2.10 nm | 3.57 nm | 0.00004 % | 30.6 N | 64.7° / 38.8 dB | +99.9991 % |
| LQI+FF | 2.11 nm | 4.28 nm | 0.00004 % | 30.6 N | 62.4° / 37.4 dB | +99.9991 % |

Feedback alone is limited by its 20 Hz bandwidth. Feedforward supplies the force the move needs,
and with an exact model the remaining error is set only by the zero-order hold. Integral action
*hurts* tracking here: it adds phase lag and nothing to fight, because there is no constant
disturbance.

### Flexible stage

![flexible bode](docs/images/flexible_bode.png)

| Loop (flexible stage) | Stable | Gain margin | Phase margin | Modulus margin |
|---|---|---|---|---|
| PD, no notch | ❌ (ρ = 1.0073) | – | – | – |
| PD + notch at 178 Hz | ✅ | 13.0 dB | 57.4° | 0.74 |
| PID + notch | ✅ | 13.0 dB (−18.7 dB reduction) | 56.3° | 0.74 |
| LQR + Kalman, no LTR | ✅ | **0.73 dB** | 56.7° | **0.08** |
| LQR + Kalman + LTR ($w_u = 1\ \mathrm{N}^2$) | ✅ | **20.8 dB** | 57.0° | 0.85 |
| LQI + Kalman + LTR | ✅ | 19.5 dB (−19.1 dB) | 53.4° | 0.83 |

The plain LQG design is nominally stable, but a 9 % gain increase destabilises it: its sensitivity
peaks at 12 near 80 Hz. Loop-transfer recovery fixes this at almost no cost in tracking.

**Notch robustness.** If the true stiffness is off, the resonance moves away from the notch:

| $k_f$ / nominal | 0.6 | 0.8 | 0.9 | 1.0 | 1.1 | 1.2 | 1.5 |
|---|---|---|---|---|---|---|---|
| resonance [Hz] | 137.8 | 159.2 | 168.8 | 177.9 | 186.6 | 194.9 | 217.9 |
| PD + notch: GM [dB] | ❌ unstable | 6.6 | 9.9 | 13.0 | 9.1 | 5.4 | ❌ unstable |
| LQR + LTR: GM [dB] | ❌ unstable | 5.7 | 10.0 | 20.8 | 18.8 | 16.9 | 11.1 |

**Moves and feedforward on the flexible stage** (10 mm in 120 ms, PD + notch + feedforward):

![flexible moves](docs/images/flexible_moves.png)

| Move and feedforward | RMS error (move) | Residual peak after the move | Peak force |
|---|---|---|---|
| quintic, rigid FF | 428 nm | 767 nm | 21.4 N |
| quintic + ZV shaper, rigid FF | 413 nm | 518 nm | 21.4 N |
| quintic + ZVD shaper, rigid FF | 402 nm | 507 nm | 21.4 N |
| quintic, snap FF | 1.1 nm | 44 nm | 21.5 N |
| septic, rigid FF | 562 nm | 568 nm | 27.9 N |
| **septic, snap FF** | **0.59 nm** | **0.79 nm** | 27.9 N |

Three lessons, two of them negative:

1. **Input shaping barely helps here** (−3 to −6 % RMS, −33 % residual). Most of the error is the
   quasi-static spring deflection $m_2\ddot r/k_f$ under acceleration, not ringing, and only the
   flexible feedforward removes it.
2. **Snap feedforward on a quintic does not converge as the sample time shrinks.** It needs the
   impulses described in section 5. The peak error goes 44 nm → 32 nm → 344 nm as $T_s$ goes
   0.1 → 0.05 → 0.02 ms, and at 0.02 ms the 70 N pulse saturates the actuator.
3. **Septic move + snap feedforward** converges: 0.88 → 0.29 → 0.14 nm peak at the same three
   sample times. Real scanners use jerk-limited (4th-order) set-points for the same reason.

### Robustness: 100-trial Monte Carlo

![montecarlo](docs/images/montecarlo.png)

Rigid stage, 10 mm quintic, 100 trials, seed 2024 (`configs/montecarlo.yaml`):

| Controller | Stable | Overshoot mean / worst | Limit violations | RMS error median / p95 / worst | Improvement vs PD median / worst | Trials ≥ 30 % |
|---|---|---|---|---|---|---|
| PD | 100 % | 2.93 % / 3.76 % | 0 | 221 / 271 / 284 µm | – | – |
| PID+FF | 100 % | 0.21 % / 0.61 % | 0 | 39.7 / 54.2 / 65.3 µm | 82.1 % / 64.9 % | 100 % |
| PD+FF | 100 % | 0.13 % / 0.64 % | 0 | 36.3 / 54.0 / 67.4 µm | 84.5 % / 61.1 % | 100 % |
| LQI+FF | 100 % | 0.14 % / 0.37 % | 0 | 34.7 / 47.9 / 57.7 µm | **84.6 % / 70.5 %** | 100 % |

Flexible stage, septic move (`configs/montecarlo_flexible.yaml`): all controllers are stable in
100 % of trials. PD+FF improves on PD by a median of 83.6 % (worst 58.6 %), LQI+FF by 82.1 %
(worst 66.3 %). Worst overshoot is 2.9 % (PD).

Even with feedforward, the error grows from 0.8 nm to 36 µm under uncertainty. The one-at-a-time
sweeps show why. Each sample of *unknown* delay costs 12.6 µm RMS (the $v\,d\,T_s$ lag of section
9), and a 20 % mass error costs about 47 µm. Noise barely matters: 100 nm of sensor noise adds 11 nm.

![sweeps](docs/images/sweeps.png)

The sweeps also find where the targets break. At **1.5× mass**, PD overshoots by 5.03 % and
commands more than 50 N. At **2× mass**, every controller saturates and overshoots by 10–21 %.

### Two coupled axes

![two axis](docs/images/two_axis.png)

| Case (x: 10 mm, y: −5 mm at once, 5 % cross-talk) | Peak error x | Peak error y |
|---|---|---|
| PD+FF, no decoupling | 9.8 µm | 18.1 µm |
| PD+FF + static decoupling $K_c^{-1}$ | **1.46 nm** | **0.73 nm** |
| LQI+FF (coupling inside the model) | 4.3 nm | 2.2 nm |

### Lithography digital twin

![twin images](docs/images/twin_images.png)

The flexible two-axis stage scans a 2 mm slit with realistic disturbances: 0.2 nm sensor noise and
5 mN of white force noise per axis. The exposure-window error then goes through the 100 nm
lines-and-spaces image of the
[Computational Lithography Simulator](https://github.com/CommonCapital/Computational-Lithography-Simulator):

Values from `configs/twin.yaml` (noise seed 0). The force-noise study below uses seed 1 and gives
MSD 3.2 nm at 0.1 m/s: with a 20 ms window, MSD varies by about a factor of two between noise
realisations.

| Scan speed | Controller | MA x | MSD x | MSD y | Contrast | CD error |
|---|---|---|---|---|---|---|
| 0.05 m/s | PD+FF | 4.6 nm | 5.5 nm | 3.0 nm | 0.580 | −0.017 nm |
| 0.10 m/s | PD+FF | 4.1 nm | 5.8 nm | 2.6 nm | 0.580 | −0.019 nm |
| 0.30 m/s | PD+FF | −3.6 nm | 6.1 nm | 3.2 nm | 0.579 | −0.021 nm |
| 0.10 m/s | LQI+FF | 4.9 nm | 6.5 nm | 2.8 nm | 0.576 | −0.024 nm |

![twin metrics](docs/images/twin_metrics.png)

- **Jitter → contrast follows theory.** The simulated contrast tracks $e^{-2\pi^2\sigma^2/p^2}$
  within 0.012 from σ = 0 to 50 nm (panel f of the overview).
- **Force noise → MSD is linear.** 2, 5, 10, 20, 50 mN give MSD 1.6, 3.2, 6.2, 12.3, 30.7 nm (PD+FF).
  At 50 mN the 100 nm space no longer resolves for PD+FF and has a 0.38 nm CD error for LQI+FF.
- **MA and MSD do different damage.** A pure shift (MA) moves edges, so the EPE of a 2D contact
  pattern rises 15.6 → 18.1 nm at MA = 10 nm, while CD and contrast stay put. Blur (MSD) lowers
  contrast and NILS; a 10 nm MSD shifts EPE by only 0.75 nm.
- **Speed barely matters at this noise level.** The exposure is shorter at high speed but the
  ramp is harsher, so MSD stays at 4–6 nm from 0.05 to 0.3 m/s.

---

## Validation

`waferstage validate` (and the Validation tab) runs 19 checks against closed forms and
python-control:

| Check | Against | Measured | Tolerance |
|---|---|---|---|
| Exact ZOH discretisation | `scipy.signal.cont2discrete`, two-mass plant | 0 | 1e-12 |
| Rigid free response | closed form $x_0 + v_0\frac{m}{b}(1 - e^{-bt/m})$ | 5.3e-14 | 1e-12 |
| Spring–mass–damper step | closed form (ζ = 0.032) | 7.3e-14 | 1e-11 |
| `solve_ivp` vs ZOH, closed loop | DOP853 at rtol 1e-10 | 2.8e-15 | 1e-9 |
| Friction plant with $F_c = 0$ | linear ZOH | 2.9e-15 | 1e-9 |
| PD closed-loop poles | design poles; first-order convergence in $T_s$ | 8.9e-3 | 5e-2 |
| PD step | analytic 2nd-order response | 4.4e-3 | 2e-2 |
| Integral action | residual under a 5 N step disturbance | 1.6e-14 | 1e-6 |
| Quintic trajectory | boundary conditions, peak values, finite differences | 4.6e-10 | 1e-8 |
| Scan trajectory | $\dot x = v$, $\dot v = a$, $v = v_{\mathrm{scan}}$ in the window | 1.3e-9 | 1e-5 |
| Two-mass resonance | closed-form mode frequency | 6.7e-16 | 1e-12 |
| Notch filter | unit gain at DC / Nyquist, depth $\zeta_z/\zeta_p$, DF-II = state space | 7.2e-15 | 1e-9 |
| Input shapers | residual vibration at the design mode | 5.9e-17 | 1e-12 |
| Discrete LQR | Riccati residual and `control.dlqr` | 3.1e-15 | 1e-6 |
| Kalman covariance | simulated error variance vs DARE covariance | 5.2e-3 | 3e-2 |
| Stability margins | `control.margin` | 9.5e-9 | 1e-3 |
| PID linear model | its own time-domain implementation | 2.4e-15 | 1e-12 |
| LQI linear model | its own time-domain implementation | 3.5e-16 | 1e-10 |
| Two-axis decoupling | y excursion with decoupling | 6.6e-17 | 1e-12 |

The test suite (`pytest`, 75 tests) adds checks on:
- every damping regime of the spring–mass–damper;
- septic and quintic derivatives up to the fourth;
- notch implementation = state space;
- the LQ bandwidth rule (Butterworth poles);
- loop-transfer recovery;
- anti-windup;
- feedforward under mass error;
- delay compensation ($-v\,d\,T_s$ to 5 %);
- the exact integer-pixel shift of the exposure kernel;
- the Gaussian blur factor on a sinusoid;
- the jitter → contrast law through the lithography model;
- the CLI and every shipped config.

## Limitations and honest notes

- **Educational models.** Real stages have 6 degrees of freedom, many flexible modes, amplifier
  dynamics, interferometer or encoder nonlinearity, thermal drift and floor vibration. Here there is
  one mode per axis and a linear actuator.
- **The manual's step benchmark saturates** with its own gains. The repository reports this instead
  of re-tuning the gains to pass.
- **The LQG estimator does not model sensor delay.** In the twin the delay is set to 0; delay is
  studied in the Monte Carlo, where it is *unknown* and uncompensated by design. Augmenting the
  Kalman model with delay states is the obvious next step.
- **Feedforward is the whole story on tracking.** Under ±20 % mass error, the "advanced" LQI+FF
  beats PD+FF by only 4 % RMS (median). The feedforward model, not the feedback law, sets the
  error.
- **The flexible feedforward is first order in $b_f/k_f$** and needs a smooth (septic) set-point.
  On a quintic it leaves 44 nm of residual vibration at 0.1 ms sampling.
- **The twin is a sensitivity study, not a scanner model.** It uses one slit position, a constant
  dose rate, no slit profile and no focus or z/tilt errors, with the Computational Lithography
  Simulator's scalar 193 nm imaging.

A longer discussion is in [docs/report.md](docs/report.md); the design decisions and their
alternatives are in [docs/decision_log.md](docs/decision_log.md). For a guided tour, see
[notebooks/stage_walkthrough.ipynb](notebooks/stage_walkthrough.ipynb).

## Project layout, CLI and configs

```
waferstage/
  plants.py        rigid, friction, two-mass, two-axis plants; exact ZOH; closed forms
  trajectory.py    step, quintic, septic, scan, sinusoid; ZV / ZVD shapers
  controllers.py   PD / PID (+ notch, anti-windup, feedforward), LQR / LQI + Kalman (+ LTR)
  simulate.py      sampled-data loop: noise, quantisation, delay, saturation, disturbances
  lti.py           discrete state space, loop interconnection, margins, closed-loop poles
  metrics.py       RMS / peak, settling, overshoot, force, saturation
  montecarlo.py    seeded trials (common random numbers) and sweeps
  twin.py          exposure kernel, MA / MSD, scan scenario, lithography coupling
  model.py         plants / controllers / references from dictionaries (configs, app)
  runner.py        simulate / compare / Monte Carlo / twin runs with outputs
  validation.py    the 19 checks
  cli.py, io.py, plotting.py
app/streamlit_app.py      the interactive lab
configs/                  benchmark_step, tracking, flexible, two_axis, montecarlo(_flexible), twin
experiments/run_studies.py   every README table
docs/                     report, decision log, figure script, images
notebooks/                walkthrough
tests/                    unit, physics, CLI, AppTest; tests/e2e: Playwright
```

| Command | Does |
|---|---|
| `waferstage simulate --config C` | one controller → `trace.h5`, `summary.json`, `response.png` |
| `waferstage compare --config C` | all `compare.controllers` → `comparison.csv`, `comparison.png`, `loops.png` |
| `waferstage montecarlo --config C [--trials N]` | `trials.csv`, `aggregate.csv`, `sweeps.csv`, figures |
| `waferstage twin --config C` | `scan.csv`, `jitter.csv`, figures |
| `waferstage validate` / `info` | validation suite / versions and hardware |

Each run writes its configuration, git commit, seed, package versions and hardware next to the
results (`summary.json`). The `make` targets are `test`, `e2e`, `validate`, `studies`,
`montecarlo`, `results`, `figures`, `app`, `lint` and `build`.

## Contributing, citation and licence

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) and the
[Code of Conduct](CODE_OF_CONDUCT.md). Report security issues as described in
[SECURITY.md](SECURITY.md). If you use this work, please cite it using [CITATION.cff](CITATION.cff).

MIT License © 2026 CommonCapital. See [LICENSE](LICENSE).
# Wafer-Stage-Motion-Control
