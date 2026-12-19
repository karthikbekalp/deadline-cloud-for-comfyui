# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
"""
Tests for reading a workflow's values as ComfyUI's validate_inputs converts them
(execution.py, ComfyUI 0.49.0), which the workers' comfy run doesn't.
"""

import copy
import math
from typing import Any

import pytest

from deadline.comfyui_submitter.prompt_check import (
    Conversion,
    check_prompt,
    comfyui_value,
    declared_input_types,
)


@pytest.mark.parametrize(
    "input_type, value, converted",
    [
        # comfy run: "expected BOOLEAN, got int", "got str ''" and "got str 'sdpa'", in
        # AnimateDiff-Evolved's, AdvancedLivePortrait's and Florence2's published workflows.
        ("BOOLEAN", 0, False),
        ("BOOLEAN", 1, True),
        ("BOOLEAN", "", False),
        # As in a local run, though the widget value is stale.
        ("BOOLEAN", "sdpa", True),
        ("BOOLEAN", "false", True),
        ("BOOLEAN", 0.0, False),
        ("BOOLEAN", None, False),
        ("BOOLEAN", {}, False),
        # comfy run: "expected integer, got 0.7".
        ("INT", 0.7, 0),
        ("INT", -1.9, -1),
        ("INT", "1536", 1536),
        ("INT", " -3 ", -3),
        ("INT", True, 1),
        # comfy run: "expected FLOAT, got bool".
        ("FLOAT", True, 1.0),
        ("FLOAT", False, 0.0),
        ("FLOAT", "0.5", 0.5),
        ("FLOAT", "1e-3", 0.001),
        ("STRING", 5, "5"),
        ("STRING", 0.5, "0.5"),
        ("STRING", True, "True"),
        ("STRING", None, "None"),
        ("STRING", {"a": 1}, "{'a': 1}"),
    ],
)
def test_values_are_read_as_comfyui_converts_them(input_type, value, converted):
    result = comfyui_value(input_type, value)
    assert result == converted
    assert type(result) is type(converted)


@pytest.mark.parametrize(
    "input_type, value",
    [
        ("BOOLEAN", True),
        ("BOOLEAN", False),
        ("INT", 5),
        ("INT", -9007199254740991),
        ("STRING", ""),
        ("STRING", "a prompt"),
        ("FLOAT", 0.5),
        # JSON has one kind of number, and the frontend writes 8.0 as 8.
        ("FLOAT", 8),
        ("INT", 8.0),
    ],
)
def test_values_comfyui_reads_as_they_are_stay(input_type, value):
    assert comfyui_value(input_type, value) is None


@pytest.mark.parametrize(
    "input_type, value",
    [
        # Each makes ComfyUI refuse the prompt, so the worker reports it, as a local run does.
        ("INT", None),
        ("INT", "abc"),
        ("INT", "1.5"),
        ("INT", "1536.0"),
        ("INT", {"a": 1}),
        ("INT", {"__value__": [1, 2]}),
        ("FLOAT", None),
        ("FLOAT", "x"),
        ("FLOAT", {"__value__": "x"}),
        # ComfyUI takes these, but a JSON workflow can't hold what it makes of them.
        ("FLOAT", "nan"),
        ("FLOAT", "inf"),
        ("FLOAT", "-Infinity"),
    ],
)
def test_values_comfyui_refuses_stay_as_they_are(input_type, value):
    assert comfyui_value(input_type, value) is None


@pytest.mark.parametrize("input_type", ["INT", "FLOAT", "STRING", "BOOLEAN"])
@pytest.mark.parametrize("value", [["4", 0], ["4", 0.0], ["4"], [], [1, 2, 3], ["4", "0"]])
def test_links_stay_as_they_are(input_type, value):
    """A list is a link, or what ComfyUI refuses as a malformed one."""
    assert comfyui_value(input_type, value) is None


@pytest.mark.parametrize(
    "input_type, value, converted",
    [
        # The frontend wraps a widget's list value, which a STRING or BOOLEAN reads whole.
        ("STRING", {"__value__": ["a", "b"]}, "['a', 'b']"),
        ("BOOLEAN", {"__value__": []}, False),
        ("BOOLEAN", {"__value__": ["a"]}, True),
        ("INT", {"__value__": "5"}, 5),
        ("INT", {"__value__": 5}, 5),
        ("FLOAT", {"__value__": 2}, 2.0),
        ("STRING", {"__value__": "x", "other": 1}, "x"),
    ],
)
def test_wrapped_values_are_unwrapped_as_comfyui_unwraps_them(input_type, value, converted):
    result = comfyui_value(input_type, value)
    assert result == converted
    assert type(result) is type(converted)


@pytest.mark.parametrize(
    "input_type, value",
    [
        # ComfyUI checks a combo's value against its options, but doesn't convert it.
        (["fp16", "bf16"], True),
        ("COMBO", 1),
        # Unwrapped, it would be a list, which the worker's ComfyUI reads as a link.
        ("COMBO", {"__value__": ["a", "b"]}),
        ("IMAGE", 0),
        ("*", 0),
        ("INT,FLOAT", "5"),
        (None, 0),
    ],
)
def test_other_input_types_stay_as_they_are(input_type, value):
    assert comfyui_value(input_type, value) is None


def test_an_input_type_that_matches_every_type_is_converted_as_comfyui_converts_it():
    """Some packs' "any" type equals every type, so ComfyUI tries each conversion in turn."""

    class AnyType(str):
        def __eq__(self, other):
            return True

        def __ne__(self, other):
            return False

        __hash__ = str.__hash__

    assert comfyui_value(AnyType("*"), "7") is True
    assert comfyui_value(AnyType("*"), "x") is None
    # int() takes it, then float() overflows, so ComfyUI refuses it.
    assert comfyui_value(AnyType("*"), "9" * 400) is None


def test_an_input_type_that_cant_be_compared_leaves_only_its_own_value():
    """ComfyUI compares an input's type in the same try as its conversions, so refuses only it."""

    class Strange(str):
        def __eq__(self, other):
            raise RuntimeError("can't compare")

        __hash__ = str.__hash__

    assert comfyui_value(Strange("INT"), "5") is None
    workflow = {
        "1": {"class_type": "Strange", "inputs": {"odd": "5", "enabled": 0}},
        "3": {"class_type": "KSampler", "inputs": {"seed": "5"}},
    }
    declared: dict[str, Any] = {
        "Strange": {"odd": Strange("INT"), "enabled": "BOOLEAN"},
        **TYPES,
    }
    checked = check_prompt(workflow, lambda class_type, inputs: declared.get(class_type))
    assert checked.workflow["1"]["inputs"] == {"odd": "5", "enabled": False}
    assert checked.workflow["3"]["inputs"] == {"seed": 5}
    assert [(c.node_id, c.input) for c in checked.conversions] == [("1", "enabled"), ("3", "seed")]


def test_declared_input_types_are_read_as_comfyui_reads_them():
    class EveryName(dict):
        """Like some packs' optional inputs, which say they have every name."""

        def __contains__(self, key):
            return True

        def __getitem__(self, key):
            return super().get(key, ("*",))

    definition = {
        "required": {"seed": ("INT", {"default": 0}), "both": ("BOOLEAN",)},
        "optional": {"text": ("STRING", {"multiline": True}), "both": ("FLOAT",)},
        "hidden": {"prompt": "PROMPT", "unique_id": "UNIQUE_ID"},
    }
    assert declared_input_types(definition) == {"seed": "INT", "both": "BOOLEAN", "text": "STRING"}
    assert list(declared_input_types(definition)) == ["seed", "both", "text"]
    assert declared_input_types({"required": {"x": (["a", "b"],)}}) == {"x": ["a", "b"]}
    assert declared_input_types({}) == {}
    flexible = {"required": {"model": ("MODEL",)}, "optional": EveryName(lora_1=("*",))}
    assert declared_input_types(flexible) == {"model": "MODEL", "lora_1": "*"}
    with pytest.raises(TypeError):
        declared_input_types({"required": None})


SETTINGS = {"adapt_denoise_steps": "BOOLEAN", "batch_offset": "INT", "noise_type": "COMBO"}
LIVE_PORTRAIT = {
    "retargeting_eyes": "FLOAT",
    "crop_factor": "FLOAT",
    "turn_on": "BOOLEAN",
    "tracking_src_vid": "BOOLEAN",
    "animate_without_vid": "BOOLEAN",
    "command": "STRING",
    "src_images": "IMAGE",
}
FLORENCE = {
    "model": ["microsoft/Florence-2-base"],
    "precision": ["fp16"],
    "convert_to_safetensors": "BOOLEAN",
}
RELIGHT = {"light_position_x": "FLOAT", "light_position_y": "FLOAT", "light_color_r": "INT"}
TYPES = {
    "ADE_AnimateDiffSamplingSettings": SETTINGS,
    "AdvancedLivePortrait": LIVE_PORTRAIT,
    "DownloadAndLoadFlorence2Model": FLORENCE,
    "ReLight": RELIGHT,
    "KSampler": {"seed": "INT", "cfg": "FLOAT", "model": "MODEL"},
}


def _types(class_type: str, inputs: Any):
    return TYPES.get(class_type)


# The nodes of the published workflows that comfy run refused, with the values the panel sent:
# VHS 01's node 40, VHS 05's node 28, KJNodes 04's node 88 and essentials 02's node 40.
PUBLISHED: dict[str, Any] = {
    "40": {
        "class_type": "ADE_AnimateDiffSamplingSettings",
        "inputs": {"batch_offset": 0, "noise_type": "FreeNoise", "adapt_denoise_steps": 0},
    },
    "28": {
        "class_type": "AdvancedLivePortrait",
        "inputs": {
            "retargeting_eyes": 0,
            "crop_factor": 1.5,
            "turn_on": True,
            "tracking_src_vid": "",
            "animate_without_vid": False,
            "command": "",
            "src_images": ["30", 0],
        },
    },
    "88": {
        "class_type": "DownloadAndLoadFlorence2Model",
        "inputs": {
            "model": "microsoft/Florence-2-base",
            "precision": "fp16",
            "convert_to_safetensors": "sdpa",
        },
    },
    "41": {
        "class_type": "ReLight",
        "inputs": {"light_position_x": True, "light_position_y": 0.26, "light_color_r": 0.7},
    },
}


def test_the_published_workflows_values_are_read_as_comfyui_reads_them():
    checked = check_prompt(PUBLISHED, _types)
    assert checked.conversions == [
        Conversion("40", "adapt_denoise_steps", "BOOLEAN", 0, False),
        Conversion("28", "tracking_src_vid", "BOOLEAN", "", False),
        Conversion("88", "convert_to_safetensors", "BOOLEAN", "sdpa", True),
        Conversion("41", "light_position_x", "FLOAT", True, 1.0),
        Conversion("41", "light_color_r", "INT", 0.7, 0),
    ]
    expected = copy.deepcopy(PUBLISHED)
    expected["40"]["inputs"]["adapt_denoise_steps"] = False
    expected["28"]["inputs"]["tracking_src_vid"] = False
    expected["88"]["inputs"]["convert_to_safetensors"] = True
    expected["41"]["inputs"].update(light_position_x=1.0, light_color_r=0)
    assert checked.workflow == expected
    # Only the values that comfy run refused change: 0 for a FLOAT is read as the same number.
    assert type(checked.workflow["28"]["inputs"]["retargeting_eyes"]) is int


def test_only_the_declared_inputs_of_known_nodes_change_and_the_workflow_is_left_as_it_is():
    workflow: dict[str, Any] = {
        "3": {
            "class_type": "KSampler",
            "inputs": {"seed": "5", "cfg": True, "model": ["4", 0], "steps": "20"},
            "_meta": {"title": "KSampler", "deadline_task": "seed"},
        },
        # A node type this ComfyUI doesn't have, which the worker may.
        "5": {"class_type": "StudioSampler", "inputs": {"seed": "5", "enabled": 0}},
        "6": {"class_type": "KSampler", "inputs": "not inputs"},
        "7": {"class_type": ["KSampler"], "inputs": {"seed": "5"}},
        "8": {"inputs": {"seed": "5"}},
        "9": "not a node",
        "10": {"class_type": "KSampler", "inputs": {"seed": ["5", 0], "cfg": {"__value__": "6"}}},
    }
    original = copy.deepcopy(workflow)
    checked = check_prompt(workflow, _types)
    assert workflow == original
    expected = copy.deepcopy(original)
    # steps isn't one of KSampler's inputs here, so ComfyUI ignores it. The _meta marks stay.
    expected["3"]["inputs"].update(seed=5, cfg=1.0)
    expected["10"]["inputs"]["cfg"] = 6.0
    assert checked.workflow == expected
    assert [(c.node_id, c.input) for c in checked.conversions] == [
        ("3", "seed"),
        ("3", "cfg"),
        ("10", "cfg"),
    ]
    # A copy, so the job's workflow can't change the artist's.
    checked.workflow["5"]["inputs"]["seed"] = 6
    assert workflow == original


def test_a_node_reads_the_types_declared_for_its_own_inputs():
    """A V3 node's dynamic inputs depend on its inputs, such as which option a combo chose."""
    seen = []

    def types(class_type, inputs):
        seen.append((class_type, dict(inputs)))
        return {"mode": "COMBO", f"mode.{inputs['mode']}": "FLOAT"}

    workflow = {
        "1": {"class_type": "Dynamic", "inputs": {"mode": "a", "mode.a": "0.5", "mode.b": "x"}},
        "2": {"class_type": "Dynamic", "inputs": {"mode": "b", "mode.a": "x", "mode.b": "2"}},
    }
    checked = check_prompt(workflow, types)
    assert checked.workflow["1"]["inputs"] == {"mode": "a", "mode.a": 0.5, "mode.b": "x"}
    assert checked.workflow["2"]["inputs"] == {"mode": "b", "mode.a": "x", "mode.b": 2.0}
    assert seen == [("Dynamic", workflow["1"]["inputs"]), ("Dynamic", workflow["2"]["inputs"])]


def test_nothing_changes_without_node_definitions():
    workflow = copy.deepcopy(PUBLISHED)
    checked = check_prompt(workflow, lambda class_type, inputs: None)
    assert checked.workflow == PUBLISHED
    assert checked.conversions == []


def test_converted_values_are_json_values():
    workflow = {
        "1": {"class_type": "KSampler", "inputs": {"seed": 1e300, "cfg": "1e308"}},
        "2": {"class_type": "KSampler", "inputs": {"seed": "12345678901234567890", "cfg": "1e309"}},
    }
    checked = check_prompt(workflow, _types)
    # A whole number already, which comfy run takes for an INT.
    assert checked.workflow["1"]["inputs"]["seed"] == 1e300
    cfg = checked.workflow["1"]["inputs"]["cfg"]
    assert cfg == 1e308 and math.isfinite(cfg)
    assert checked.workflow["2"]["inputs"] == {"seed": 12345678901234567890, "cfg": "1e309"}
