"""Code for the VisualJevOptionBias training-free visual readout.

The paper studies a typed decision over a supplied option set, read from the
next-token distribution in one prefill. This release contains the readout, the
vision-language backend, and the dataset/experiment drivers used for the
reported visual experiments; the self-distilled path is not used here and is omitted.
"""
from anyjev.decider import Decider
from anyjev.question import Question
from anyjev.result import Decision, DecisionSet, LevelError
from anyjev.state import VisualState

__all__ = ["Question", "Decision", "DecisionSet", "Decider", "LevelError", "VisualState"]
__version__ = "0.3.0"
