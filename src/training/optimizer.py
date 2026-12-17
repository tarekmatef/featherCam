from typing import Any, Dict, List, Tuple, Type, Union

from omegaconf import DictConfig
from torch import nn
from torch.optim import SGD, Adam, AdamW, Optimizer, RMSprop


HEAD_PARAM_PREFIXES: Tuple[str, ...] = ("head.", "fc.", "classifier.", "decoder.")


def _split_param_groups(
    model: nn.Module,
    lr: float,
    backbone_lr: float,
) -> List[Dict[str, Any]]:
    """Split trainable parameters into backbone and classification head groups."""
    head_params, backbone_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith(HEAD_PARAM_PREFIXES):
            head_params.append(param)
        else:
            backbone_params.append(param)

    params: List[Dict[str, Any]] = []
    if backbone_params:
        params.append({"params": backbone_params, "lr": backbone_lr})
    if head_params:
        params.append({"params": head_params, "lr": lr})
    return params


class OptimizerFactory:
    """
    Factory to instantiate PyTorch optimizers from a configuration dict/object.
    You can change the default optimizer settings from cli by appending training.{paramname}=value
    """

    _OPTIMIZERS: Dict[str, Type[Optimizer]] = {
        "adam": Adam,
        "adamw": AdamW,
        "sgd": SGD,
        "rmsprop": RMSprop,
    }

    @classmethod
    def available_optimizers(cls) -> List[str]:
        """Return registered optimizer names."""
        return list(cls._OPTIMIZERS.keys())

    @classmethod
    def register(cls, name: str, optimizer_cls: Type[Optimizer]) -> None:
        """Register an optimizer class under `name`."""
        cls._OPTIMIZERS[name.strip().lower()] = optimizer_cls

    @classmethod
    def create_optimizer(
        cls,
        model: nn.Module,
        cfg: Union[Dict[str, Any], DictConfig],
    ) -> Optimizer:
        """Creates an optimizer for a model based on `cfg`."""
        opt_name = str(cfg.get("optimizer", "none")).strip().lower()
        if opt_name not in cls._OPTIMIZERS:
            raise ValueError(
                f"Unsupported optimizer: '{opt_name}'. "
                f"Supported options are: {list(cls._OPTIMIZERS.keys())}"
            )

        lr = float(cfg.get("lr", 1e-3))
        raw_backbone_lr = cfg.get("backbone_lr")
        backbone_lr = float(raw_backbone_lr) if raw_backbone_lr is not None else 1e-5
        weight_decay = float(cfg.get("weight_decay", 1e-2))
        params = _split_param_groups(model, lr=lr, backbone_lr=backbone_lr)

        optim_cls = cls._OPTIMIZERS[opt_name]
        if opt_name in ("adam", "adamw"):
            betas = tuple(cfg.get("betas", (0.9, 0.999)))
            eps = float(cfg.get("eps", 1e-8))
            return optim_cls(params, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)

        return optim_cls(params, lr=lr, weight_decay=weight_decay)
