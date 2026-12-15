"""Lightweight typed schema validation for synapse-dag node inputs and outputs."""

from __future__ import annotations

from dataclasses import dataclass
import types
from typing import Any, Union, get_args, get_origin


class SchemaValidationError(ValueError):
    """Raised when a node input or output payload violates its declared schema."""

    def __init__(self, path: str, message: str) -> None:
        self.path = path
        self.detail = message
        super().__init__(f"Schema validation failed at {path}: {message}")


@dataclass(frozen=True, slots=True)
class FieldSpec:
    """Explicit field schema with optionality control."""

    expected_type: Any
    required: bool = True


def _is_valid_scalar(value: Any, expected: Any) -> bool:
    if expected is Any:
        return True
    if expected is type(None) or expected is None:
        return value is None
    if expected is bool:
        return isinstance(value, bool)
    if expected is int:
        return isinstance(value, int) and not isinstance(value, bool)
    if expected is float:
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected is str:
        return isinstance(value, str)
    if expected is list:
        return isinstance(value, list)
    if expected is dict:
        return isinstance(value, dict)
    return isinstance(value, expected)


def validate_value(value: Any, schema: Any, path: str = "$") -> None:
    """Recursively validate ``value`` against ``schema``.

    Supported schema forms:
    - ``None`` or ``typing.Any``: accepts anything.
    - Primitive types: ``str``, ``int``, ``float``, ``bool``, ``list``, ``dict``.
    - Parameterized generics: ``list[T]``, ``dict[K, V]``, ``T | None``, ``Union[...]``.
    - Mapping schema: ``{"field_a": str, "field_b": FieldSpec(int, required=False)}``.
    """
    if schema is None or schema is Any:
        return

    origin = get_origin(schema)
    args = get_args(schema)

    if origin is Union or origin is types.UnionType:
        errors: list[str] = []
        for candidate in args:
            try:
                validate_value(value, candidate, path)
                return
            except SchemaValidationError as exc:
                errors.append(exc.detail)
        raise SchemaValidationError(path, f"value {value!r} matched none of union {args}: {'; '.join(errors)}")

    if origin is list:
        if not isinstance(value, list):
            raise SchemaValidationError(path, f"expected list, got {type(value).__name__}")
        if args:
            item_schema = args[0]
            for idx, item in enumerate(value):
                validate_value(item, item_schema, f"{path}[{idx}]")
        return

    if origin is dict:
        if not isinstance(value, dict):
            raise SchemaValidationError(path, f"expected dict, got {type(value).__name__}")
        if len(args) == 2:
            key_schema, val_schema = args
            for k, v in value.items():
                validate_value(k, key_schema, f"{path}.<key:{k!r}>")
                validate_value(v, val_schema, f"{path}.{k}")
        return

    if isinstance(schema, dict):
        if not isinstance(value, dict):
            raise SchemaValidationError(path, f"expected dict, got {type(value).__name__}")
        for key, spec in schema.items():
            if isinstance(spec, FieldSpec):
                if key not in value:
                    if spec.required:
                        raise SchemaValidationError(f"{path}.{key}", "missing required key")
                    continue
                validate_value(value[key], spec.expected_type, f"{path}.{key}")
            else:
                if key not in value:
                    raise SchemaValidationError(f"{path}.{key}", "missing required key")
                validate_value(value[key], spec, f"{path}.{key}")
        return

    if isinstance(schema, FieldSpec):
        validate_value(value, schema.expected_type, path)
        return

    if not _is_valid_scalar(value, schema):
        expected_name = getattr(schema, "__name__", repr(schema))
        raise SchemaValidationError(path, f"expected {expected_name}, got {type(value).__name__}")
