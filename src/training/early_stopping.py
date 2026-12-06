import copy
from typing import Any, Dict, Optional

from torch import nn


class EarlyStopping:
    """
    Monitor a validation metric and stop training when it stops improving.
    """

    def __init__(
        self,
        patience: int = 5,
        min_delta: float = 0.0,
        monitor: str = "val_loss",
        mode: Optional[str] = None,
        restore_best_weights: bool = True,
        best_score: Optional[float] = None,
        counter: int = 0,
    ) -> None:
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.monitor = str(monitor).strip()
        if mode is None:
            lowered = self.monitor.lower()
            self.mode = (
                "max"
                if any(token in lowered for token in ("acc", "psnr", "ssim", "bleu", "rouge"))
                else "min"
            )
        else:
            self.mode = str(mode).strip().lower()
        if self.mode not in ("min", "max"):
            raise ValueError(
                f"Unsupported EarlyStopping mode '{self.mode}'. Expected 'min' or 'max'."
            )

        self.restore_best_weights = bool(restore_best_weights)
        self.best_score: Optional[float] = best_score
        self.counter: int = int(counter)
        self.early_stop: bool = False
        self.best_state_dict: Optional[Dict[str, Any]] = None

    def is_improvement(self, score: float) -> bool:
        if self.best_score is None:
            return True
        if self.mode == "min":
            return score < (self.best_score - self.min_delta)
        return score > (self.best_score + self.min_delta)

    def step(self, score: float, model: Optional[nn.Module] = None) -> bool:
        """
        Update early stopping state with `score`.
        Returns True if `score` is a new best, False otherwise.
        """
        if self.is_improvement(score):
            self.best_score = float(score)
            self.counter = 0
            if model is not None and self.restore_best_weights:
                self.best_state_dict = copy.deepcopy(model.state_dict())
            return True

        self.counter += 1
        if self.counter >= self.patience:
            self.early_stop = True
        return False

    def state_dict(self) -> Dict[str, Any]:
        return {
            "patience": self.patience,
            "min_delta": self.min_delta,
            "monitor": self.monitor,
            "mode": self.mode,
            "restore_best_weights": self.restore_best_weights,
            "best_score": self.best_score,
            "counter": self.counter,
            "early_stop": self.early_stop,
            "best_state_dict": self.best_state_dict,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.best_score = state.get("best_score", self.best_score)
        self.counter = int(state.get("counter", self.counter))
        self.early_stop = bool(state.get("early_stop", False))
        if "best_state_dict" in state and state["best_state_dict"] is not None:
            self.best_state_dict = state["best_state_dict"]
