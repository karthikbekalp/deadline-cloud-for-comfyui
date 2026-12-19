# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
"""
Reads an API workflow's values as ComfyUI reads them when it checks a prompt, before it runs it.

ComfyUI's validate_inputs converts the literal value of each declared INT, FLOAT, STRING or
BOOLEAN input with int(), float(), str() or bool(), and the node gets the result. So a local run
accepts 0 or "" for a BOOLEAN, which a workflow saved before its node gained or lost a widget can
hold. The workers' comfy run checks the workflow before their ComfyUI sees it, and refuses such
values, so the job runs the workflow with its values as ComfyUI reads them.

It doesn't import ComfyUI. The caller says which inputs each node type declares.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

# The input types whose literal values ComfyUI converts, in the order it tries them.
CONVERTED_TYPES = ("INT", "FLOAT", "STRING", "BOOLEAN")
# ComfyUI's frontend wraps a widget's list value in this key, so that it isn't read as a link.
WRAPPED_VALUE = "__value__"

# Says the type of each input a node type declares, by input name, for a node with these inputs,
# or None for a node type that ComfyUI doesn't have. A V3 node's dynamic inputs depend on its
# inputs, such as a combo's choice.
InputTypes = Callable[[str, Mapping[str, Any]], Mapping[str, Any] | None]


@dataclass(frozen=True)
class Conversion:
    """A value in the workflow that ComfyUI reads as another one."""

    node_id: str
    input: str
    input_type: Any
    # As the workflow holds it.
    value: Any
    # As ComfyUI reads it, which the job runs.
    converted: Any


@dataclass
class CheckedPrompt:
    """An API workflow as ComfyUI reads it before it runs it."""

    # A copy of the workflow, with its values as ComfyUI reads them.
    workflow: dict[str, Any]
    # Each value that ComfyUI reads as another, in the workflow's order.
    conversions: list[Conversion] = field(default_factory=list)


def declared_input_types(definition: Mapping[str, Any]) -> dict[str, Any]:
    """
    The type of each required and optional input in a node type's INPUT_TYPES(), as ComfyUI's
    validate_inputs reads it: the first item of the input's definition, and the required one's
    when an input is both. ComfyUI doesn't check hidden inputs, so they're left out. In the order
    they're declared. Raises for a definition that ComfyUI couldn't read either.
    """
    required = definition.get("required", {})
    optional = definition.get("optional", {})
    types: dict[str, Any] = {}
    # The names listed in either, as ComfyUI takes them, though some packs' optional inputs say
    # they have every name.
    for name in dict.fromkeys([*required, *optional]):
        types[name] = (required[name] if name in required else optional[name])[0]
    return types


def comfyui_value(input_type: Any, value: Any) -> Any:
    """
    What ComfyUI's validate_inputs makes of a literal value of an input of input_type, when the
    workflow holds another value. None when ComfyUI reads the value as the workflow holds it,
    doesn't convert inputs of that type, or refuses the value, which the worker then reports as a
    local run would. A non-finite float is also None: a JSON workflow can't hold one.
    """
    # A link to another node's output, or what ComfyUI refuses as a malformed one.
    if isinstance(value, list):
        return None
    # Each in turn, as validate_inputs tries them. A pack's input type can compare in its own way,
    # and ComfyUI compares it in the same try as the conversions.
    try:
        if not any(input_type == name for name in CONVERTED_TYPES):
            return None
        converted = value
        if isinstance(converted, dict) and WRAPPED_VALUE in converted:
            converted = converted[WRAPPED_VALUE]
        if input_type == "INT":
            converted = int(converted)
        if input_type == "FLOAT":
            converted = float(converted)
        if input_type == "STRING":
            converted = str(converted)
        if input_type == "BOOLEAN":
            converted = bool(converted)
    except Exception:  # noqa: BLE001 - ComfyUI refuses a value when any of this raises.
        return None
    if isinstance(converted, float) and not math.isfinite(converted):
        return None
    return None if _same_json_value(converted, value) else converted


def _same_json_value(converted: Any, value: Any) -> bool:
    """
    Whether a converted value is the one the workflow holds. JSON has one kind of number, and the
    frontend writes 8.0 as 8: ComfyUI and comfy run read 8 for a FLOAT, or 8.0 for an INT, as the
    same number. A bool is never a number here.
    """
    if isinstance(converted, bool) or isinstance(value, bool):
        return converted is value
    if isinstance(converted, (int, float)) and isinstance(value, (int, float)):
        return converted == value
    return type(converted) is type(value) and converted == value


def check_prompt(workflow: Mapping[str, Any], input_types: InputTypes) -> CheckedPrompt:
    """
    A copy of an API workflow with each literal value of a declared INT, FLOAT, STRING or BOOLEAN
    input as ComfyUI reads it before it runs the prompt, as input_types declares them. Every node
    is read, including one that no output reaches: comfy run checks those too. A node type that
    input_types doesn't know, an input it doesn't declare, a link and a value ComfyUI refuses are
    left as they are, so the worker reports what's wrong, as a local run would. workflow isn't
    changed.
    """
    checked = copy.deepcopy(dict(workflow))
    conversions: list[Conversion] = []
    for node_id, node in checked.items():
        if not isinstance(node, dict) or not isinstance(node.get("inputs"), dict):
            continue
        class_type = node.get("class_type")
        if not isinstance(class_type, str):
            continue
        inputs = node["inputs"]
        for name, input_type in (input_types(class_type, inputs) or {}).items():
            if name not in inputs:
                continue
            converted = comfyui_value(input_type, inputs[name])
            if converted is None:
                continue
            conversions.append(Conversion(str(node_id), name, input_type, inputs[name], converted))
            inputs[name] = converted
    return CheckedPrompt(checked, conversions)
