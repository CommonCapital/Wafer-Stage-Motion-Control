"""Wafer-stage motion control: plant models, PID / feedforward / LQG controllers,
sampled-data simulation, robustness analysis and a lithography digital twin.

Repository: https://github.com/CommonCapital/Wafer-Stage-Motion-Control
The digital twin uses the Computational Lithography Simulator:
https://github.com/CommonCapital/Computational-Lithography-Simulator

Public API::

    from waferstage import RigidPlant, TwoMassPlant, TwoAxisPlant
    from waferstage import Quintic, Scan, Step, Shaper, Shaped
    from waferstage import PID, LQG, Notch, make_controller, simulate, SimConfig, summarize
"""

from . import lti, metrics, montecarlo, trajectory, twin
from .controllers import LQG, PID, MultiAxisPID, Notch, design_pd
from .metrics import summarize
from .model import CONTROLLERS, make_controller
from .plants import FrictionPlant, RigidPlant, TwoAxisPlant, TwoMassPlant
from .simulate import Disturbance, SimConfig, SimResult, simulate
from .trajectory import Quintic, Scan, Septic, Shaped, Shaper, Sinusoid, Step

__version__ = "1.0.0"
__all__ = [
    "CONTROLLERS",
    "LQG",
    "PID",
    "Disturbance",
    "FrictionPlant",
    "MultiAxisPID",
    "Notch",
    "Quintic",
    "RigidPlant",
    "Scan",
    "Septic",
    "Shaped",
    "Shaper",
    "SimConfig",
    "SimResult",
    "Sinusoid",
    "Step",
    "TwoAxisPlant",
    "TwoMassPlant",
    "design_pd",
    "lti",
    "make_controller",
    "metrics",
    "montecarlo",
    "simulate",
    "summarize",
    "trajectory",
    "twin",
]
