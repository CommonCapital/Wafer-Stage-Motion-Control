# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [1.0.0] - 2026-12-05

### Added
- Plants: rigid mass-damper(-spring), smoothed Coulomb friction (integrated with
  `solve_ivp`), flexible two-mass stage with non-collocated sensing, and two coupled
  axes with a force cross-talk matrix; exact zero-order-hold discretisation.
- References with analytic derivatives up to the fourth: step, quintic (minimum jerk),
  septic (continuous jerk), constant-velocity scan, sinusoid; ZV and ZVD input shapers.
- Controllers: pole-placement PD, PID with conditional or back-calculation anti-windup
  and a filtered derivative on the reference velocity; rigid and flexible ("snap")
  feedforward evaluated as interval averages; pre-warped Tustin notch filters;
  discrete LQR/LQI with a steady-state Kalman estimator and loop-transfer recovery;
  static decoupling for two axes.
- Sampled-data simulator with sensor noise, quantisation, delay (optionally
  compensated), force disturbances and actuator saturation.
- Metrics (RMS / peak error, 2 % settling, overshoot, force, saturation), stability
  margins (gain increase and reduction, phase, modulus, delay) and closed-loop poles
  with delay.
- Seeded Monte Carlo with common random numbers and one-at-a-time sweeps.
- Lithography digital twin: exposure kernel for the time-averaged image, MA / MSD,
  contrast, CD, NILS and EPE through the Computational Lithography Simulator.
- 19-check validation suite (closed forms and python-control); CLI (`waferstage
  simulate | compare | montecarlo | twin | validate | info`); studies script; README
  figures.
- Streamlit lab with step, tracking, loop-shape, robustness, two-axis, litho-twin,
  validation and theory tabs; AppTest and Playwright browser tests.
- Walkthrough notebook, technical report and decision log.
