from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from positronixlab.template.template_base import (
        ParameterType,
        TemplateAtlas,
        TemplateBase,
        TemplateCNN,
        TemplateDL,
        TemplateFC,
    )
    from positronixlab.template.template_covertype import TemplateCovertype
    from positronixlab.template.template_factory import (
        TemplateFactory,
        TemplateVariantFactory,
    )
    from positronixlab.template.template_fmnist import (
        TemplateFMnistCNN,
        TemplateFMnistFC,
    )
    from positronixlab.template.template_higgs import TemplateHiggs
    from positronixlab.template.template_mnist import TemplateMnistCNN, TemplateMnistFC
    from positronixlab.template.template_sota import (
        TemplateAtlasV2,
        TemplateSotaAddMul,
        TemplateSotaCVR,
        TemplateSotaSynEval,
    )
    from positronixlab.template.template_variant import (
        TemplateVariant,
        TemplateVariantList,
    )

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "ParameterType": ("positronixlab.template.template_base", "ParameterType"),
    "TemplateAtlas": ("positronixlab.template.template_base", "TemplateAtlas"),
    "TemplateAtlasV2": ("positronixlab.template.template_sota", "TemplateAtlasV2"),
    "TemplateBase": ("positronixlab.template.template_base", "TemplateBase"),
    "TemplateCNN": ("positronixlab.template.template_base", "TemplateCNN"),
    "TemplateCovertype": ("positronixlab.template.template_covertype", "TemplateCovertype"),
    "TemplateDL": ("positronixlab.template.template_base", "TemplateDL"),
    "TemplateFC": ("positronixlab.template.template_base", "TemplateFC"),
    "TemplateFMnistCNN": ("positronixlab.template.template_fmnist", "TemplateFMnistCNN"),
    "TemplateFMnistFC": ("positronixlab.template.template_fmnist", "TemplateFMnistFC"),
    "TemplateFactory": ("positronixlab.template.template_factory", "TemplateFactory"),
    "TemplateHiggs": ("positronixlab.template.template_higgs", "TemplateHiggs"),
    "TemplateMnistCNN": ("positronixlab.template.template_mnist", "TemplateMnistCNN"),
    "TemplateMnistFC": ("positronixlab.template.template_mnist", "TemplateMnistFC"),
    "TemplateSotaAddMul": ("positronixlab.template.template_sota", "TemplateSotaAddMul"),
    "TemplateSotaCVR": ("positronixlab.template.template_sota", "TemplateSotaCVR"),
    "TemplateSotaSynEval": ("positronixlab.template.template_sota", "TemplateSotaSynEval"),
    "TemplateVariant": ("positronixlab.template.template_variant", "TemplateVariant"),
    "TemplateVariantFactory": ("positronixlab.template.template_factory", "TemplateVariantFactory"),
    "TemplateVariantList": ("positronixlab.template.template_variant", "TemplateVariantList"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        module_path, attr = _LAZY_EXPORTS[name]
        module = __import__(module_path, fromlist=[attr])
        value = getattr(module, attr)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ParameterType",
    "TemplateAtlas",
    "TemplateAtlasV2",
    "TemplateBase",
    "TemplateCNN",
    "TemplateCovertype",
    "TemplateDL",
    "TemplateFC",
    "TemplateFMnistCNN",
    "TemplateFMnistFC",
    "TemplateFactory",
    "TemplateHiggs",
    "TemplateMnistCNN",
    "TemplateMnistFC",
    "TemplateSotaAddMul",
    "TemplateSotaCVR",
    "TemplateSotaSynEval",
    "TemplateVariant",
    "TemplateVariantFactory",
    "TemplateVariantList",
]
