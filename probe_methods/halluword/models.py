"""Shared registry; architectures live in individual method directories."""
from methods.linear.model import LinearProbe
from methods.mm.model import MassMeanProbe
from methods.saplma.model import SAPLMAProbe
from methods.mlp.model import MLP
from methods.bigru.model import Probe
from methods.hal.model import HalLocalizer
from methods.cps.model import Conv1DProbe
from methods.lyapunov.model import LyapunovProbe
MODELS={'linear':LinearProbe,'mm':MassMeanProbe,'saplma':SAPLMAProbe,'mlp':MLP,'bigru':Probe,'hal':HalLocalizer,'cps':Conv1DProbe,'lyapunov':LyapunovProbe}
