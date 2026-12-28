"""STGBD-Net five-frame model; native output is logits."""
from .STGBDNet import STGBDNet
from .TGDM import TGDM

STDecNet = STGBDNet
__all__ = ["STGBDNet", "TGDM", "STDecNet"]
