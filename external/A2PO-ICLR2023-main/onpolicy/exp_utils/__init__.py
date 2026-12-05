"""Lazy experiment-logger import; pure config parsing needs no logger runtime."""
__all__ = ["SacredAimExperiment"]

def __getattr__(name):
    if name == "SacredAimExperiment":
        from .experiment import SacredAimExperiment
        return SacredAimExperiment
    raise AttributeError(name)
