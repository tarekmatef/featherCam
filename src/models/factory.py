from typing import Any, Callable, Dict, List, Union

from omegaconf import DictConfig
from torch import nn

from .customcnn import FeatherCam, FeatherNext, MockFeatherCam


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

    _MODELS: Dict[str, Callable[[], nn.Module]] = {
        "custom_cnn": FeatherNext,
        "convnext": _build_convnext,
        "mock": MockFeatherCam,
    }

    @classmethod
    def available_models(cls) -> List[str]:
        """Return registered model names."""
        return list(cls._MODELS.keys())

    @classmethod
    def register(cls, name: str, builder: Callable[[], nn.Module]) -> None:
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

        return cls._MODELS[model_name]()
