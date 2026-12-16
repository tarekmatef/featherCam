import inspect
from typing import Any, Callable, Dict, List, Union

from omegaconf import DictConfig
from torch import nn

from src.config_utils import get_section

from .customcnn import FeatherCam, FeatherNext, MockFeatherCam


def _build_custom_cnn(
    cfg: Union[Dict[str, Any], DictConfig, None] = None,
) -> nn.Module:
    """Build `FeatherNext` using optional architecture hyperparameters from `cfg.model`."""
    model_cfg = get_section(cfg, "model")
    kwargs: Dict[str, Any] = {}
    if model_cfg.get("num_blocks") is not None:
        kwargs["num_blocks"] = list(model_cfg["num_blocks"])
    if model_cfg.get("cardinality") is not None:
        kwargs["cardinality"] = int(model_cfg["cardinality"])
    elif model_cfg.get("groups") is not None:
        kwargs["cardinality"] = int(model_cfg["groups"])
    if model_cfg.get("base_width") is not None:
        kwargs["base_width"] = int(model_cfg["base_width"])
    if model_cfg.get("base_channels") is not None:
        kwargs["base_channels"] = int(model_cfg["base_channels"])
    if model_cfg.get("num_classes") is not None:
        kwargs["num_classes"] = int(model_cfg["num_classes"])
    if model_cfg.get("group_dropout") is not None:
        kwargs["group_dropout"] = float(model_cfg["group_dropout"])
    if model_cfg.get("head_dropout") is not None:
        kwargs["head_dropout"] = float(model_cfg["head_dropout"])
    return FeatherNext(**kwargs)


def _build_convnext() -> nn.Module:
    """Lazily import `timm` and instantiate the pretrained ConvNeXt-Base model."""
    try:
        import timm
    except ImportError as exc:
        raise ImportError(
            "timm is required for model_name='convnext'. Install it with `pip install timm`."
        ) from exc

    return timm.create_model(
        "convnext_base.fb_in22k_ft_in1k_384",
        pretrained=True,
        num_classes=200,
    )


class ModelFactory:
    """
    Factory to instantiate PyTorch NN from configuration.
    """

    _MODELS: Dict[str, Callable[..., nn.Module]] = {
        "custom_cnn": _build_custom_cnn,
        "convnext": _build_convnext,
        "mock": MockFeatherCam,
    }

    @classmethod
    def available_models(cls) -> List[str]:
        """Return registered model names."""
        return list(cls._MODELS.keys())

    @classmethod
    def register(cls, name: str, builder: Callable[..., nn.Module]) -> None:
        """Register a model builder under `name`."""
        cls._MODELS[name.strip().lower()] = builder

    @classmethod
    def create_model(
        cls,
        cfg: Union[Dict[str, Any], DictConfig],
    ) -> nn.Module:
        model_name = str(cfg.get("model_name", "custom_cnn")).strip().lower()

        if model_name not in cls._MODELS:
            raise ValueError(
                f"Unsupported model: '{model_name}'. "
                f"Supported options are: {list(cls._MODELS.keys())}"
            )

        builder = cls._MODELS[model_name]
        params = inspect.signature(builder).parameters
        if "cfg" in params:
            return builder(cfg)
        return builder()
