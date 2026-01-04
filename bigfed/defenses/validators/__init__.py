"""Validator factory function."""

from .no_validation import NoValidation
from .adaptive import AdaptiveValidator
from .fedms_filter import FedMSFilter


def get_validator(name: str, **params):
    """
    Factory function to create validator by name.

    Args:
        name: Validator name
        **params: Validator-specific parameters

    Returns:
        Validator instance

    Raises:
        ValueError: If validator name is unknown
    """
    validators = {
        'none': NoValidation,
        'adaptive': AdaptiveValidator,
        'fedms': FedMSFilter,
    }

    if name not in validators:
        raise ValueError(
            f"Unknown validator: {name}. "
            f"Available: {list(validators.keys())}"
        )

    return validators[name](**params)


__all__ = [
    'get_validator',
    'NoValidation',
    'AdaptiveValidator',
    'FedMSFilter',
]
