"""Stage 2 — Graph optimization passes and the pass manager."""
from .constant_folding import constant_folding
from .cse import cse
from .dce import dce
from .fold_batchnorm import fold_batchnorm
from .fusion import fusion
from .pass_manager import DEFAULT_PIPELINE, PassManager

__all__ = ["DEFAULT_PIPELINE", "PassManager", "constant_folding", "cse", "dce", "fold_batchnorm", "fusion"]
