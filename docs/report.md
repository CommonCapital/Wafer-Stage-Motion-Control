# Technical report: wafer-stage motion control

This report explains how the numbers in the README were produced and what they do and do not
show. Commands that regenerate everything:

```bash
python experiments/run_studies.py                              # results/studies/
waferstage montecarlo --config configs/montecarlo.yaml         # results/montecarlo/
waferstage montecarlo --config configs/montecarlo_flexible.yaml
waferstage twin --config configs/twin.yaml                     # results/twin/
python docs/make_figures.py                                    # docs/images/
```

## 1. Problem statement (from the manual)

- Plant $m\ddot x + b\dot x + kx = u + d$, with $m = 5$ kg, $b = 20$ N·s/m and $k = 0$.
- Sampling $T_s = 0.1$ ms, force limit ±50 N, a 1 mm step benchmark.
- PD designed at $f_n = 20$ Hz with $\zeta = 0.8$.
- Then trajectory generation, feedforward, a flexible mode, advanced control (LQR/LQI with a
  Kalman filter), two axes, a 100-trial Monte Carlo and a lithography digital twin.
- Acceptance: overshoot < 5 %, no actuator-limit violations, ≥ 30 % RMS improvement from
  feedforward or advanced control.

## 2. Simulation fidelity

**Exact discretisation.** Linear plants advance with the exact ZOH matrices, so the only
approximation in a linear closed loop is the controller itself. A closed-loop run integrated with
DOP853 at rtol $10^{-10}$ agrees with the ZOH run to $2.8\times10^{-15}$ m. A nonlinear plant (friction) uses
`solve_ivp` per sample.

**Sample-time conventions** matter at the nanometre level. Three were found and fixed during
development, and each is now pinned by a test:

| Convention | Wrong choice | Effect |
|---|---|---|
| Feedforward time | force evaluated at $t_k$ and held | stage lags by $v\,T_s/2$ (≈ 9 µm at 0.19 m/s) |
| Derivative reference | $\dot r(t_k)$ vs the backward-difference velocity | force error $K_d\,\ddot r\,T_s/2$ ≈ 0.3 N, ~µm error |
| Flexible feedforward | point samples of $r^{(4)}$ | misses the snap impulses at the ends of a quintic |

The fix in each case is to use interval averages. The feedforward uses the averages over the
coming sample, $\overline{r^{(n)}} = \Delta r^{(n-1)}/T_s$. The derivative uses the average of
$\dot r$ over the past sample (Simpson's rule).

**LQG reference state.** The first LQR+FF implementation regulated the estimate towards
$x_{\mathrm{ref}} = [r + m_2\ddot r/k_f,\ \dot r,\ r,\ \dot r]$. Its motor-velocity entry ignored $\dot\delta = m_2 r^{(3)}/k_f$,
about 1.4 mm/s during a scan ramp. With a motor-velocity gain of 704 N·s/m, that injected about
1 N of spurious feedback and left µm errors (MA −2.6 µm in the scan). The full quasi-static
reference state, including the $b_f$ correction, brings LQR+FF to the same nm level as PD+FF.

**Riccati conditioning.** Covariances in m² are $\sim10^{-18}$. With some weightings the generalised
Schur reordering inside `scipy.linalg.solve_discrete_are` fails. Normalising $W$ and $V$ by the sensor
variance leaves the gain unchanged and removes the failure.

## 3. Findings

### 3.1 The benchmark step saturates by design

$K_p \cdot 1\,\mathrm{mm} = 79$ N exceeds the 50 N limit at $t = 0$. We keep the manual's gains and
report the consequences rather than re-tune them:
- PD still meets the overshoot target (1.21 %).
- PID and LQI do not (18–27 %), even with anti-windup. Conditional integration helps most
  (22.0 % vs 27.3 % without anti-windup).

Integral action winds up in the transient, which is large even where the actuator is not
saturated. A smooth set-point plus feedforward avoids the problem entirely.

### 3.2 Feedforward dominates tracking

On the nominal plant, feedforward lowers the RMS tracking error by five orders of magnitude
(234 µm → 0.78 nm). Under the manual's uncertainty (±20 % mass and damping, 0–100 nm noise, 0–3
samples of delay) the paired improvement is a median 84.5 %, worst 61 %. The remaining 36 µm
median error has two dominant sources, separated by the one-at-a-time sweeps:

| Source | Cost |
|---|---|
| unknown delay | 12.6 µm RMS per sample: a pure $v\,d\,T_s$ lag that feedback cannot see |
| mass error | ≈ 47 µm RMS at +20 % |
| sensor noise | ≈ 11 nm at 100 nm RMS (filtered by the 20 Hz loop) |

LQI+FF is only 4 % better than PD+FF in the median: the feedforward model, not the feedback law,
sets the error.

### 3.3 Flexible stage: notch, LTR and the set-point

- **Non-collocated PD.** Without a notch, PD on the flexible stage is unstable (ρ = 1.0073). With a
  notch it has GM 13 dB and stays stable for stiffness errors of −20 % to +20 %. It becomes
  unstable at −40 % and +50 %.
- **LQG.** LQR + Kalman is nominally stable with a 0.73 dB gain margin, the textbook loss of LQG
  robustness. A fictitious actuator noise (loop-transfer recovery) restores 20.8 dB. The LTR
  design is also more robust to stiffness errors than the notch (stable at +50 %).
- **Set-point.** Rigid-body feedforward leaves ≈ 0.4–0.6 µm of error, mostly the quasi-static
  spring deflection. ZV/ZVD shapers only remove ringing, so they gain 3–6 %.
- **Snap feedforward.** On a quintic, the snap feedforward needs impulses: the error does not
  converge with $T_s$ and saturates at 0.02 ms. On a septic it converges (0.88 → 0.14 nm peak).

### 3.4 Two axes

Five percent force cross-talk turns a nanometre stage into an 18 µm one, unless the controller
applies the inverse nominal coupling (0.73 nm). LQG with the coupling in its model reaches 2.2 nm
without an explicit decoupler.

### 3.5 Digital twin

The exposure kernel turns a stage-error trace into an image exactly. On the periodic tile, an
integer-pixel shift reproduces `np.roll` to $10^{-12}$. Image contrast under Gaussian jitter
follows the analytic first-harmonic factor $e^{-2\pi^2\sigma^2/p^2}$ within 0.012 up to σ = 50 nm.

With realistic noise (0.2 nm sensor, 5 mN force), MSD is 3–6 nm and the 100 nm CD moves by
< 0.03 nm. The image only degrades badly at tens of mN, where MSD exceeds 30 nm. MA (a shift)
and MSD (blur) affect different metrics: MA moves edges (EPE +2.6 nm at MA = 10 nm), while MSD
lowers contrast and NILS.

## 4. Threats to validity

- **One mode per axis.** Real stages have many modes, plus amplifier, sensor and thermal dynamics.
  Margins here are optimistic.
- **Unmodelled delay in LQG.** The Kalman model has no delay states. The Monte Carlo includes
  delay as an unknown, so this is tested, but a delay-augmented estimator would do better.
- **Twin simplifications.** A constant dose rate, one exposure position and a top-hat slit; no
  focus, z or tilt errors.
- **Statistics.** Monte Carlo results are for one seed (2024) with 100 trials. The p95 and worst
  case are sample statistics, not bounds. Paired comparisons (common random numbers) make the
  improvement estimates much tighter than unpaired ones would be.
