# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
import copy
import json
import os
import re
import stat
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
import yaml
from openjd.model import (
    StepParameterSpaceIterator,
    create_job,
    decode_job_template,
    preprocess_job_parameters,
)

from deadline.comfyui_submitter import submit
from deadline.comfyui_submitter.submit import (
    SubmitError,
    check_cli_version,
    create_job_bundle,
    get_safe_path,
    local_node_packs,
    parse_cli_version,
    resolve_deadline_cli,
    resolve_job_template,
    safe_name,
    template_defines_parameter,
    validate_api_workflow,
    workflow_models,
)

API_WORKFLOW = {
    "3": {
        "class_type": "KSampler",
        "inputs": {"seed": 156680208700286, "steps": 20, "model": ["4", 0]},
    },
    "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "v1-5.safetensors"}},
    "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": "comfyui", "images": ["8", 0]}},
}


@pytest.fixture(autouse=True)
def clean_env(monkeypatch, tmp_path):
    for var in (
        submit.TEMPLATE_ENV_VAR,
        submit.CLI_ENV_VAR,
        submit.CONDA_CHANNELS_ENV_VAR,
    ):
        monkeypatch.delenv(var, raising=False)
    # Never read a developer's real config.
    monkeypatch.setenv(submit.CONFIG_ENV_VAR, str(tmp_path / "config" / submit.CONFIG_FILE_NAME))


def _write_config(tmp_path, config) -> Path:
    path = tmp_path / "config" / submit.CONFIG_FILE_NAME
    path.parent.mkdir(exist_ok=True)
    path.write_text(config if isinstance(config, str) else json.dumps(config))
    return path


def test_load_config(tmp_path):
    _write_config(tmp_path, {"conda_channels": "s3://b/Conda/Default conda-forge"})
    assert submit.load_config() == {"conda_channels": "s3://b/Conda/Default conda-forge"}


@pytest.mark.parametrize("content", ["{not json", "[]"])
def test_load_config_rejects_invalid(tmp_path, content):
    _write_config(tmp_path, content)
    with pytest.raises(SubmitError, match="submitter config"):
        submit.load_config()


def test_default_config_path_is_extension_root():
    root = Path(submit.__file__).resolve().parents[3]
    assert submit.DEFAULT_CONFIG_PATH == root / submit.CONFIG_FILE_NAME
    assert (root / "__init__.py").is_file()


def test_resolve_conda_channels_from_config():
    config = {"conda_channels": "  s3://b/Conda/Default\n conda-forge "}
    assert submit.resolve_conda_channels(config) == "s3://b/Conda/Default conda-forge"


def test_resolve_conda_channels_env_var_wins(monkeypatch):
    monkeypatch.setenv(submit.CONDA_CHANNELS_ENV_VAR, "s3://other conda-forge")
    assert submit.resolve_conda_channels({"conda_channels": "x"}) == "s3://other conda-forge"


@pytest.mark.parametrize(
    "version, spec",
    [
        ("0.46.4", "comfy<0.47"),
        ("0.47.0", "comfy<0.48"),
        ("v1.9", "comfy<1.10"),
        ("0.45.0", "comfy<0.46"),
        # Older than the oldest comfy package, so no limit: comfy<0.45 would match nothing.
        ("0.44.9", None),
        (None, None),
        ("unknown", None),
        ("0.46.4\nfake", None),
    ],
)
def test_comfy_spec_limits_comfy_to_the_comfyui_release(version, spec):
    assert submit.comfy_spec(version) == spec


@pytest.mark.parametrize("version, warns", [("0.44.9", True), ("0.45.0", False), (None, False)])
def test_old_comfyui_warning_names_the_oldest_comfy_package(version, warns):
    warning = submit.old_comfyui_warning(version)
    assert bool(warning) is warns
    if warning:
        assert "comfy 0.45 and later" in warning and "comfy=0.45" in warning


def test_resolve_job_template_defaults_to_comfy_cli_job():
    assert resolve_job_template() == submit.JOB_TEMPLATE


def test_job_template_needs_the_comfy_package():
    assert "default: comfy\n" in resolve_job_template().read_text()


def test_resolve_job_template_uses_env_var(monkeypatch, tmp_path):
    template = tmp_path / "studio_comfyui.yaml"
    template.write_text("specificationVersion: 'jobtemplate-2023-09'\n")
    monkeypatch.setenv(submit.TEMPLATE_ENV_VAR, str(template))
    assert resolve_job_template() == template


@pytest.mark.parametrize("name", [None, "template.txt"])
def test_resolve_job_template_rejects_bad_env_var(monkeypatch, tmp_path, name):
    path = tmp_path / "missing.yaml"
    if name:
        path = tmp_path / name
        path.write_text("")
    monkeypatch.setenv(submit.TEMPLATE_ENV_VAR, str(path))
    with pytest.raises(SubmitError, match=submit.TEMPLATE_ENV_VAR):
        resolve_job_template()


def _make_executable(path: Path) -> Path:
    path.write_text("#!/bin/sh\n")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


@pytest.mark.skipif(os.name == "nt", reason="POSIX executable bits")
def test_resolve_deadline_cli_uses_env_var(monkeypatch, tmp_path):
    cli = _make_executable(tmp_path / "deadline")
    monkeypatch.setenv(submit.CLI_ENV_VAR, str(cli))
    assert resolve_deadline_cli() == str(cli)


@pytest.mark.skipif(os.name == "nt", reason="POSIX executable bits")
def test_resolve_deadline_cli_from_config_relative_to_config(monkeypatch, tmp_path):
    config_dir = _write_config(tmp_path, {}).parent
    (config_dir / ".deadline-cli" / "bin").mkdir(parents=True)
    cli = _make_executable(config_dir / ".deadline-cli" / "bin" / "deadline")
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    assert resolve_deadline_cli({"deadline_cli": ".deadline-cli/bin/deadline"}) == str(cli)


@pytest.mark.skipif(os.name == "nt", reason="POSIX executable bits")
def test_resolve_deadline_cli_env_var_wins_over_config(monkeypatch, tmp_path):
    cli = _make_executable(tmp_path / "deadline")
    monkeypatch.setenv(submit.CLI_ENV_VAR, str(cli))
    assert resolve_deadline_cli({"deadline_cli": "/nope/deadline"}) == str(cli)


def test_resolve_deadline_cli_rejects_missing_config_path(tmp_path):
    with pytest.raises(SubmitError, match="deadline_cli in"):
        resolve_deadline_cli({"deadline_cli": "/nope/deadline"})


def test_resolve_deadline_cli_rejects_missing_env_var_path(monkeypatch, tmp_path):
    monkeypatch.setenv(submit.CLI_ENV_VAR, str(tmp_path / "missing"))
    with pytest.raises(SubmitError, match="isn't an executable"):
        resolve_deadline_cli()


@pytest.mark.skipif(os.name == "nt", reason="POSIX executable bits")
def test_resolve_deadline_cli_searches_path(monkeypatch, tmp_path):
    cli = _make_executable(tmp_path / "deadline")
    monkeypatch.setenv("PATH", str(tmp_path))
    assert resolve_deadline_cli() == str(cli)


def test_resolve_deadline_cli_explains_how_to_install(monkeypatch, tmp_path):
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(SubmitError, match=r'pip install "deadline\[gui\]>=0.61.0,<0.62"'):
        resolve_deadline_cli()


@pytest.mark.parametrize(
    ("output", "expected"),
    [
        ("deadline, version 0.60.10\n", (0, 60, 10)),
        ("deadline, version 1.2.3.dev4+gabc", (1, 2, 3)),
        ("something else", None),
    ],
)
def test_parse_cli_version(output, expected):
    assert parse_cli_version(output) == expected


@pytest.mark.parametrize("version", ["0.61.0", "0.61.2", "1.0.0"])
def test_check_cli_version_accepts_fixed_versions(version):
    check_cli_version("deadline", f"deadline, version {version}")


@pytest.mark.parametrize("version", ["0.60.3", "0.60.7", "0.60.8", "0.60.12", "0.59.2"])
def test_check_cli_version_rejects_versions_with_known_bugs(version):
    with pytest.raises(SubmitError, match=r'pip install --upgrade "deadline\[gui\]>=0.61.0,<0.62"'):
        check_cli_version("deadline", f"deadline, version {version}")


def test_cli_version_range_matches_the_installer_dependency_pin():
    """The CLI that users install by hand is the range the installers bundle."""
    import tomllib

    pyproject = tomllib.loads((Path(submit.__file__).parents[3] / "pyproject.toml").read_text())
    (pin,) = pyproject["dependency-groups"]["installer"]
    assert pin.replace(" ", "") == f"deadline{submit.CLI_VERSION_RANGE}"


def test_validate_api_workflow_accepts_api_format():
    assert validate_api_workflow(API_WORKFLOW) is API_WORKFLOW


@pytest.mark.parametrize("workflow", [None, {}, [], "workflow"])
def test_validate_api_workflow_rejects_empty(workflow):
    with pytest.raises(SubmitError, match="empty"):
        validate_api_workflow(workflow)


def test_validate_api_workflow_rejects_ui_format():
    with pytest.raises(SubmitError, match="UI format"):
        validate_api_workflow({"nodes": [], "links": [], "version": 0.4})


def test_validate_api_workflow_rejects_node_without_class_type():
    with pytest.raises(SubmitError, match="node 7 because"):
        validate_api_workflow({**API_WORKFLOW, "7": {"inputs": {}}})


def test_validate_api_workflow_names_missing_node_type_and_pack():
    ui_workflow = {
        "nodes": [{"id": 7, "type": "ImageResizeKJv2", "properties": {"cnr_id": "comfyui-kjnodes"}}]
    }
    with pytest.raises(
        SubmitError, match=r"node 7 \(ImageResizeKJv2, from the comfyui-kjnodes node pack\)"
    ):
        validate_api_workflow({**API_WORKFLOW, "7": {"inputs": {}}}, ui_workflow)


def test_validate_api_workflow_finds_missing_node_in_subgraph():
    ui_workflow = {
        "nodes": [],
        "definitions": {"subgraphs": [{"nodes": [{"id": 137, "type": "MissingNode"}]}]},
    }
    with pytest.raises(SubmitError, match=r"node 12:137 \(MissingNode\)"):
        validate_api_workflow({**API_WORKFLOW, "12:137": {"inputs": {}}}, ui_workflow)


def test_validate_api_workflow_follows_a_subgraph_nodes_path():
    """Subgraph node IDs often repeat top-level ones, so 12:137 is node 137 of 12's subgraph."""
    ui_workflow = {
        "nodes": [{"id": 137, "type": "KSampler"}, {"id": 12, "type": "subgraph-a"}],
        "definitions": {
            "subgraphs": [
                {"id": "subgraph-b", "nodes": [{"id": 137, "type": "OtherNode"}]},
                {"id": "subgraph-a", "nodes": [{"id": 137, "type": "MissingNode"}]},
            ]
        },
    }
    with pytest.raises(SubmitError, match=r"node 12:137 \(MissingNode\)"):
        validate_api_workflow({**API_WORKFLOW, "12:137": {"inputs": {}}}, ui_workflow)


def test_validate_api_workflow_describes_a_bounded_number_of_missing_nodes(monkeypatch):
    """A workflow with thousands of missing nodes reads its UI workflow once."""
    missing: dict[str, dict] = {str(n): {"inputs": {}} for n in range(100, 20100)}
    ui_workflow = {"nodes": [{"id": n, "type": f"Missing{n}"} for n in range(100, 20100)]}
    indexed: list[int] = []
    ui_nodes = submit._UiNodes

    def counted(value):
        indexed.append(1)
        return ui_nodes(value)

    monkeypatch.setattr(submit, "_UiNodes", counted)
    with pytest.raises(SubmitError) as error:
        validate_api_workflow({**API_WORKFLOW, **missing}, ui_workflow)
    assert indexed == [1]
    assert "node 100 (Missing100), " in str(error.value)
    assert "and 19980 more" in str(error.value)
    assert len(str(error.value)) < 2000


def test_workflow_models():
    workflow = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "sdxl.safetensors"}},
        "2": {"class_type": "VAELoader", "inputs": {"vae_name": "ae.safetensors"}},
        "3": {"class_type": "LoraLoader", "inputs": {"lora_name": "styles\\Ink.SAFETENSORS"}},
        "4": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": "flux/q4.gguf"}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"text": "a cat", "clip": ["1", 1]}},
        "6": {"class_type": "LoadImage", "inputs": {"image": "photo.png"}},
    }
    assert workflow_models(workflow) == [
        "ae.safetensors",
        "flux/q4.gguf",
        "sdxl.safetensors",
        "styles/Ink.SAFETENSORS",
    ]


def test_workflow_models_include_onnx_models():
    """Impact Pack's ONNXDetectorProvider lists its models from the onnx folder type."""
    workflow = {
        "1": {"class_type": "ONNXDetectorProvider", "inputs": {"model_name": "yolov8n-face.onnx"}},
        "2": {"class_type": "StudioDetector", "inputs": {"model": "faces\\Detector.ONNX"}},
    }
    assert workflow_models(workflow) == ["faces/Detector.ONNX", "yolov8n-face.onnx"]


def test_workflow_models_read_nested_inputs():
    """rgthree's Power Lora Loader holds each LoRA in a dict, which ComfyUI on Windows names with \\."""
    workflow = {
        "25": {
            "class_type": "Power Lora Loader (rgthree)",
            "inputs": {
                "PowerLoraLoaderHeaderWidget": {"type": "PowerLoraLoaderHeaderWidget"},
                "lora_1": {"on": True, "lora": "krea2\\turbo.safetensors", "strength": 1},
                "model": ["4", 0],
            },
        },
        "26": {"class_type": "StudioLoraStack", "inputs": {"loras": [["styles\\ink.pt", 0.5]]}},
    }
    assert workflow_models(workflow) == ["krea2/turbo.safetensors", "styles/ink.pt"]


def test_workflow_models_leave_out_loras_that_are_switched_off():
    """Power Lora Loader doesn't load a LoRA whose "on" is false, so the job doesn't need it."""
    workflow = {
        "19": {
            "class_type": "Power Lora Loader (rgthree)",
            "inputs": {
                "lora_1": {"on": False, "lora": "krea2\\turbo.safetensors", "strength": 0.25},
                "lora_2": {"on": False, "lora": "krea2\\off.safetensors", "strength": 1},
            },
        },
        "25": {
            "class_type": "Power Lora Loader (rgthree)",
            "inputs": {"lora_1": {"on": True, "lora": "krea2\\turbo.safetensors", "strength": 1}},
        },
        # A fork that saves its LoRAs the same way.
        "26": {
            "class_type": "StudioPowerLoraLoader",
            "inputs": {"lora_1": {"on": False, "lora": "fork.safetensors", "strength": 1}},
        },
    }
    assert workflow_models(workflow) == ["krea2/turbo.safetensors"]


def test_workflow_models_list_other_dicts_that_are_off():
    """Only a dict saved as Power Lora Loader saves a LoRA is known not to be loaded when off."""
    workflow = {
        "1": {
            "class_type": "StudioLoader",
            "inputs": {
                "model_1": {"on": False, "model": "studio\\x.safetensors"},
                "lora_1": {"on": False, "lora": "studio\\y.safetensors"},
            },
        }
    }
    assert workflow_models(workflow) == ["studio/x.safetensors", "studio/y.safetensors"]


# Prompts that end with a model extension: with escaped parentheses, an embedding, or more than one
# line, such as a Text Values list.
PROMPTS = [
    "masterpiece, \\(best quality\\), embedding:easynegative.safetensors",
    "a \\(fox\\) by styles\\ink.safetensors",
    "Embedding:SD1.5\\easynegative.safetensors",
    "a fox, styles\\ink.safetensors\nSD1.5\\b.safetensors",
    "SD1.5\\a.safetensors\r\nSD1.5\\b.safetensors",
]


@pytest.mark.parametrize("prompt", PROMPTS)
def test_workflow_models_leave_out_prompts(prompt):
    workflow = {
        "1": {"class_type": "StudioNode", "inputs": {"text": prompt, "nested": {"text": prompt}}}
    }
    assert workflow_models(workflow) == []


def test_workflow_models_read_subfolders_that_start_with_a_parenthesis():
    """On Windows, \\( starts a subfolder such as (old), not an escaped parenthesis."""
    workflow = {
        "1": {"class_type": "LoraLoader", "inputs": {"lora_name": "old\\(v1)\\a.safetensors"}},
        "2": {
            "class_type": "Power Lora Loader (rgthree)",
            "inputs": {
                "lora_1": {"on": True, "lora": "styles\\(old)\\x.safetensors", "strength": 1}
            },
        },
    }
    assert workflow_models(workflow) == ["old/(v1)/a.safetensors", "styles/(old)/x.safetensors"]


def test_nodes_and_inputs_that_arent_dicts_name_no_models():
    workflow: dict[str, Any] = {
        "1": None,
        "2": {"class_type": "StudioNode"},
        "3": {"class_type": "StudioNode", "inputs": None},
        "4": {"class_type": "StudioNode", "inputs": ["styles\\a.safetensors"]},
    }
    original = copy.deepcopy(workflow)
    assert workflow_models(workflow) == []
    assert submit.with_forward_slash_model_names(workflow, "win32") == original


def test_workflow_models_leave_out_urls_and_links():
    """A node downloads from a URL, and ComfyUI reads [node_id, output] as a link."""
    workflow = {
        "1": {
            "class_type": "StudioDownloader",
            "inputs": {
                "url": "https://example.com/flux/a.safetensors",
                "mirror": "https://example.com/flux/b.safetensors",
                "model": {"name": "flux/q4.gguf", "url": "https://example.com/flux/q4.gguf"},
                "mirrors": ["hf://studio/flux/q4.gguf"],
            },
        },
        # A node whose ID ends with a model extension, and a link to its output.
        "styles\\x.safetensors": {"class_type": "StudioNode", "inputs": {}},
        "2": {"class_type": "StudioNode", "inputs": {"model": ["styles\\x.safetensors", 0]}},
    }
    assert workflow_models(workflow) == ["flux/q4.gguf"]


# Model names as ComfyUI on Windows lists them, with \ between the subfolders.
WINDOWS_MODEL_NAMES: dict[str, Any] = {
    "4": {
        "class_type": "CheckpointLoaderSimple",
        "inputs": {"ckpt_name": "SD1.5\\3d\\disney.safetensors"},
    },
    # rgthree's Power Lora Loader holds each LoRA in a dict.
    "5": {
        "class_type": "Power Lora Loader (rgthree)",
        "inputs": {
            "lora_1": {"on": True, "lora": "krea2\\Ink.SAFETENSORS", "strength": 1},
            "model": ["4", 0],
        },
    },
    # Not on this machine: the workers can have it on their own storage.
    "6": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": "gone\\flux\\q4.gguf"}},
    "7": {"class_type": "StudioLoraStack", "inputs": {"loras": [["styles\\a.pt", 0.5]]}},
    # Spaces and parentheses are common in model file names.
    "8": {
        "class_type": "StudioLoraPair",
        "inputs": {
            "lora_a": "SD1.5\\Disney Pixar Cartoon type A.safetensors",
            "lora_b": "styles\\model (1).safetensors",
        },
    },
}


def test_windows_model_names_are_written_with_forward_slashes():
    """
    ComfyUI on Windows lists SD1.5\\3d\\x.safetensors, and a Linux worker
    SD1.5/3d/x.safetensors.
    """
    written = submit.with_forward_slash_model_names(WINDOWS_MODEL_NAMES, "win32")
    assert written == {
        "4": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": {"ckpt_name": "SD1.5/3d/disney.safetensors"},
        },
        "5": {
            "class_type": "Power Lora Loader (rgthree)",
            "inputs": {
                "lora_1": {"on": True, "lora": "krea2/Ink.SAFETENSORS", "strength": 1},
                "model": ["4", 0],
            },
        },
        "6": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": "gone/flux/q4.gguf"}},
        "7": {"class_type": "StudioLoraStack", "inputs": {"loras": [["styles/a.pt", 0.5]]}},
        "8": {
            "class_type": "StudioLoraPair",
            "inputs": {
                "lora_a": "SD1.5/Disney Pixar Cartoon type A.safetensors",
                "lora_b": "styles/model (1).safetensors",
            },
        },
    }
    # The request's workflow itself is left as it was.
    assert WINDOWS_MODEL_NAMES["4"]["inputs"]["ckpt_name"] == "SD1.5\\3d\\disney.safetensors"
    assert WINDOWS_MODEL_NAMES["5"]["inputs"]["lora_1"]["lora"] == "krea2\\Ink.SAFETENSORS"


@pytest.mark.parametrize("platform", ["win32", "linux", "darwin"])
def test_windows_onnx_model_names_are_written_with_forward_slashes(platform):
    """ComfyUI on Windows lists an ONNX model in a subfolder of the onnx folder with \\."""
    workflow: dict[str, Any] = {
        "2": {
            "class_type": "ONNXDetectorProvider",
            "inputs": {"model_name": "faces\\yolov8n-face-lindevs.onnx"},
        }
    }
    written = submit.with_forward_slash_model_names(workflow, platform)
    assert written["2"]["inputs"]["model_name"] == (
        "faces/yolov8n-face-lindevs.onnx"
        if platform == "win32"
        else "faces\\yolov8n-face-lindevs.onnx"
    )
    assert workflow["2"]["inputs"]["model_name"] == "faces\\yolov8n-face-lindevs.onnx"


def test_model_names_follow_this_machines_platform_by_default():
    """The Windows CI legs check the default that routes.py uses."""
    written = submit.with_forward_slash_model_names(WINDOWS_MODEL_NAMES)
    assert written["4"]["inputs"]["ckpt_name"] == (
        "SD1.5/3d/disney.safetensors"
        if sys.platform == "win32"
        else "SD1.5\\3d\\disney.safetensors"
    )


@pytest.mark.parametrize("platform", ["linux", "darwin"])
def test_model_names_are_left_as_they_are_on_linux_and_macos(platform):
    """On Linux and macOS, \\ can be part of a file name."""
    original = copy.deepcopy(WINDOWS_MODEL_NAMES)
    assert submit.with_forward_slash_model_names(WINDOWS_MODEL_NAMES, platform) == original


@pytest.mark.parametrize(
    "value",
    [
        "renders\\shot",
        "photos\\fox.png",
        # ComfyUI's escaped parentheses in a prompt.
        "a \\(red\\) fox",
        *PROMPTS,
        # Absolute paths, which ComfyUI never lists as a model name.
        "C:\\models\\checkpoints\\x.safetensors",
        "d:/models\\x.safetensors",
        "\\\\server\\models\\x.safetensors",
        "\\models\\x.safetensors",
        # A URL, which a node downloads from.
        "https://example.com/models\\x.safetensors",
    ],
)
def test_other_values_are_left_as_they_are_on_windows(value):
    workflow = {
        "1": {"class_type": "StudioNode", "inputs": {"value": value, "nested": {"value": value}}}
    }
    original = copy.deepcopy(workflow)
    assert submit.with_forward_slash_model_names(workflow, "win32") == original


def test_windows_names_each_model_as_workflow_models_lists_it():
    """
    The job attaches each model by the name workflow_models lists, so the job's workflow has to
    load it by that name. Links, download URLs and prompts aren't model names, and a link has to
    keep the ID of the node it leads to.
    """
    workflow: dict[str, Any] = {
        "4": {"class_type": "UNETLoader", "inputs": {"unet_name": "krea2\\raw.safetensors"}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": PROMPTS[1]}},
        "19": {
            "class_type": "Power Lora Loader (rgthree)",
            "inputs": {
                "lora_1": {"on": False, "lora": "krea2\\off.safetensors", "strength": 0.25},
                "model": ["4", 0],
            },
        },
        "25": {
            "class_type": "Power Lora Loader (rgthree)",
            "inputs": {
                "lora_1": {"on": True, "lora": "krea2\\turbo.safetensors", "strength": 1},
                "lora_2": {"on": True, "lora": "styles\\(old)\\x.safetensors", "strength": 1},
                "model": ["styles\\x.safetensors", 0],
            },
        },
        "styles\\x.safetensors": {"class_type": "StudioNode", "inputs": {}},
        "27": {
            "class_type": "StudioDownloader",
            "inputs": {"model": {"name": "flux\\q4.gguf", "url": "flux\\q4.gguf"}},
        },
    }
    original = copy.deepcopy(workflow)
    written = submit.with_forward_slash_model_names(workflow, "win32")
    assert {key: node["inputs"] for key, node in written.items()} == {
        "4": {"unet_name": "krea2/raw.safetensors"},
        "6": {"text": PROMPTS[1]},
        # Not loaded, but still written as the workers list it.
        "19": {
            "lora_1": {"on": False, "lora": "krea2/off.safetensors", "strength": 0.25},
            "model": ["4", 0],
        },
        "25": {
            "lora_1": {"on": True, "lora": "krea2/turbo.safetensors", "strength": 1},
            "lora_2": {"on": True, "lora": "styles/(old)/x.safetensors", "strength": 1},
            "model": ["styles\\x.safetensors", 0],
        },
        "styles\\x.safetensors": {},
        "27": {"model": {"name": "flux/q4.gguf", "url": "flux\\q4.gguf"}},
    }
    # The names the job's workflow loads, as they're written in it.
    named: set[str] = set()

    def collect(text: str) -> str:
        if submit._is_model_name(text):
            named.add(text)
        return text

    for node in written.values():
        submit._map_input_strings(node["inputs"], collect, loaded_only=True)
    loaded = [
        "flux/q4.gguf",
        "krea2/raw.safetensors",
        "krea2/turbo.safetensors",
        "styles/(old)/x.safetensors",
    ]
    assert sorted(named) == workflow_models(workflow) == loaded
    assert workflow == original


# Prompts, and the names ComfyUI's text encoders try for each embedding they name, in order
# (comfy/sd1_clip.py: SDTokenizer.tokenize_with_weights and _try_get_embedding).
EMBEDDING_PROMPTS = {
    "two, with commas": (
        "embedding:easynegative, embedding:badhandv4, lowres",
        [("easynegative,", "easynegative"), ("badhandv4,", "badhandv4")],
    ),
    "weight": ("(embedding:badhandv4:1.2), lowres", [("badhandv4",)]),
    "parentheses": ("(embedding:x)", [("x",)]),
    "nested weights": ("((embedding:x:0.8))", [("x",)]),
    "inside a weighted part": ("(a fox, embedding:x:1.1)", [("x",)]),
    "not a weight": ("(embedding:x:high)", [("x:high",)]),
    "subfolder and extension": ("embedding:sub/x.pt, a fox", [("sub/x.pt,", "sub/x.pt")]),
    "extension": ("embedding:x.safetensors", [("x.safetensors",)]),
    "after a line break": ("a fox\nembedding:x", [("x",)]),
    "before a lora": ("embedding:x<lora:y:1>", [("x",)]),
    "before a bracket": ("embedding:x[a:b:5]", [("x",)]),
    "after a space": ("embedding: x", [("x",)]),
    "escaped parentheses": ("embedding:x\\(1\\)", [("x(1)",)]),
    "an unmatched parenthesis": ("embedding:x)", [("x)",)]),
    "capitals and other words": ("Embedding:x, an_embedding:x, a fox,embedding:x", []),
    "the word": ("text embedding model, embeddings", []),
    "after an escaped parenthesis": ("\\(embedding:x\\)", []),
    # ComfyUI's ) without its ( takes in the next pair.
    "after an unmatched parenthesis": ("a) (embedding:x)", []),
    # ComfyUI fails the node.
    "no name": ("a fox, embedding:", []),
    "no embeddings": ("a fox, lowres, (worst quality:1.4)", []),
}


@pytest.mark.parametrize("prompt, names", EMBEDDING_PROMPTS.values(), ids=list(EMBEDDING_PROMPTS))
def test_prompts_name_embeddings_as_comfyui_reads_them(prompt, names):
    found = submit.prompt_embeddings(prompt)
    assert [embedding.names for embedding in found] == names
    # Where each name is, as it's written: \( and \) are parentheses in a name.
    escaped = submit._escaped(prompt)
    assert [submit._unescaped(escaped[e.start : e.end]) for e in found] == [n[0] for n in names]


def test_workflow_embeddings_read_every_prompt():
    """
    Packs pass prompts on, such as Impact Pack's wildcard encoder and Easy-Use's prompt nodes, so
    every string in the inputs is read, in their dicts and lists too.
    """
    workflow: dict[str, Any] = {
        "6": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": "embedding:easynegative, embedding:badhandv4, lowres"},
        },
        "7": {"class_type": "easy negative", "inputs": {"negative": "embedding:badhandv4, "}},
        "8": {
            "class_type": "ImpactWildcardEncode",
            "inputs": {
                "wildcard_text": "__style__, (embedding:sub/ink:0.8)",
                "populated_text": "watercolor, (embedding:sub/ink:0.8)",
            },
        },
        "9": {"class_type": "StudioPrompts", "inputs": {"prompts": [{"text": "embedding:a.pt"}]}},
        # A link, and a download URL, aren't prompts.
        "10": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": ["embedding:x", 0], "url": "https://x/ embedding:y"},
        },
        "11": {"class_type": "CLIPTextEncode", "inputs": {"text": "a fox, no embeddings"}},
    }
    original = copy.deepcopy(workflow)
    assert submit.workflow_embeddings(workflow) == [
        ("a.pt",),
        ("badhandv4,", "badhandv4"),
        ("easynegative,", "easynegative"),
        ("sub/ink",),
    ]
    assert workflow == original


def test_each_line_of_text_values_is_its_own_prompt():
    """Each line is a task's prompt, so a pair of parentheses doesn't span two lines."""
    workflow: dict[str, Any] = {
        "1": {
            "class_type": "DeadlineTextValues",
            "inputs": {"values": "a fox (embedding:x\nembedding:y:1.2)\n\nembedding:z, owl"},
        },
        "2": {"class_type": "CLIPTextEncode", "inputs": {"text": "(embedding:x\nembedding:y:1.2)"}},
    }
    assert submit.workflow_embeddings({"1": workflow["1"]}) == [("y:1.2)",), ("z,", "z")]
    # In one prompt, they're one weighted part.
    assert submit.workflow_embeddings({"2": workflow["2"]}) == [("x",), ("y",)]


def test_the_jobs_copy_writes_embedding_names_as_the_workers_load_them():
    """
    ComfyUI on Windows loads embedding:sub\\x from the subfolder sub, and on Windows and macOS,
    embedding:EasyNegative from easynegative.safetensors. The workers, which run Linux, look for
    the file sub\\x and EasyNegative. Only the names this machine found change, in place.
    """
    prompt = (
        "a \\(red\\) fox, embedding:sub\\x, (embedding:sub\\y:1.2), embedding:old\\\\(v1)\\z, "
        "embedding:gone\\w, C:\\notes\\x, embedding:EasyNegative, embedding:,Bad,, lowres"
    )
    workflow: dict[str, Any] = {
        "4": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": {"ckpt_name": "SD1.5\\3d\\disney.safetensors"},
        },
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt}},
        "7": {"class_type": "StudioPrompts", "inputs": {"prompts": [{"text": "embedding:sub\\x"}]}},
        # Text that isn't a prompt can look like one.
        "8": {"class_type": "StudioRegexReplace", "inputs": {"pattern": "embedding:\\S+,?\\s*"}},
        "9": {
            "class_type": "DeadlineTextValues",
            "inputs": {"values": "embedding:sub\\x, fox\nowl"},
            "_meta": {"deadline_items": ["embedding:sub\\x, fox", "owl"]},
        },
        # ComfyUI here loads Fox, by its name with the comma, so that's left as it is.
        "10": {"class_type": "CLIPTextEncode", "inputs": {"text": "embedding:Fox, a fox"}},
    }
    original = copy.deepcopy(workflow)
    names = {
        "sub\\x": "sub/x",
        "sub\\y": "sub/y",
        "old\\(v1)\\z": "old/(v1)/z",
        "EasyNegative": "easynegative",
        "Bad": "bad",
        "Fox,": "Fox,",
        "Fox": "fox",
    }
    written = submit.with_embedding_names(workflow, names)
    # Model names are with_forward_slash_model_names's.
    assert written["4"] == workflow["4"]
    # The escaped parentheses stay, in a name too, and so does the rest of the prompt.
    assert written["6"]["inputs"]["text"] == (
        "a \\(red\\) fox, embedding:sub/x, (embedding:sub/y:1.2), embedding:old/\\(v1)/z, "
        "embedding:gone\\w, C:\\notes\\x, embedding:easynegative, embedding:,bad,, lowres"
    )
    assert written["7"]["inputs"]["prompts"] == [{"text": "embedding:sub/x"}]
    assert written["8"] == workflow["8"]
    assert written["9"]["inputs"]["values"] == "embedding:sub/x, fox\nowl"
    assert written["9"]["_meta"]["deadline_items"] == ["embedding:sub/x, fox", "owl"]
    assert written["10"] == workflow["10"]
    # Written so, ComfyUI on a worker reads the names it loads here.
    assert [e.names for e in submit.prompt_embeddings(written["6"]["inputs"]["text"])] == [
        ("sub/x,", "sub/x"),
        ("sub/y",),
        ("old/(v1)/z,", "old/(v1)/z"),
        ("gone\\w,", "gone\\w"),
        ("easynegative,", "easynegative"),
        (",bad,,", "bad"),
    ]
    assert workflow == original


def test_each_line_of_text_values_is_written_as_its_own_prompt():
    """
    A list of prompts that runs as one task reads its Text Values node's values, so each line is
    written as workflow_embeddings reads it, and its line breaks stay.
    """
    values = "a)\r\n(embedding:sub\\x)\n(embedding:sub\\x\n)"
    workflow = {"1": {"class_type": "DeadlineTextValues", "inputs": {"values": values}}}
    assert submit.workflow_embeddings(workflow) == [("sub\\x",)]
    written = submit.with_embedding_names(workflow, {"sub\\x": "sub/x"})
    # In the second line only: in the third, it's not an embedding.
    assert written["1"]["inputs"]["values"] == "a)\r\n(embedding:sub/x)\n(embedding:sub\\x\n)"


@pytest.mark.parametrize("names", [{}, {"sub\\x": "sub\\x"}], ids=["none", "the same"])
def test_the_jobs_copy_is_the_workflow_when_no_embedding_name_changes(names):
    workflow = {"6": {"class_type": "CLIPTextEncode", "inputs": {"text": "embedding:sub\\x"}}}
    assert submit.with_embedding_names(workflow, names) is workflow


KJ_API = {
    "1": {"class_type": "KSampler", "inputs": {}},
    "2": {"class_type": "ImageResizeKJv2", "inputs": {}},
    "3": {"class_type": "VHS_VideoCombine", "inputs": {}},
}


def test_local_node_packs_attaches_every_custom_pack_the_workflow_uses(tmp_path):
    """Workers get custom nodes only through job attachments, registry installs included."""
    kj, vhs, unused = (tmp_path / name for name in ("comfyui-kjnodes", "vhs", "unused"))
    # ComfyUI's own nodes, such as KSampler, aren't loaded from custom_nodes, so aren't listed.
    loaded = {"ImageResizeKJv2": kj, "VHS_VideoCombine": vhs, "Unused": unused}
    assert local_node_packs(KJ_API, loaded) == {"comfyui-kjnodes": kj, "vhs": vhs}


def test_local_node_packs_lists_each_folder_once(tmp_path):
    pack = tmp_path / "studio-nodes"
    loaded = {"ImageResizeKJv2": pack, "VHS_VideoCombine": pack}
    assert local_node_packs(KJ_API, loaded) == {"studio-nodes": pack}


def test_local_node_packs_includes_single_file_nodes(tmp_path):
    script = tmp_path / "custom_nodes" / "single.py"
    assert local_node_packs(KJ_API, {"ImageResizeKJv2": script}) == {"single.py": script}


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ("parameterDefinitions:\n- name: ModelDirectory\n  type: PATH\n", True),
        ("parameterDefinitions:\n  - name: 'ModelDirectory'\n", True),
        ('{"parameterDefinitions": [{"name": "ModelDirectory", "type": "PATH"}]}', True),
        ("parameterDefinitions:\n- name: ModelDir\n", False),
        ("description: set ModelDirectory to attach models\n", False),
    ],
)
def test_template_defines_parameter(tmp_path, content, expected):
    template = tmp_path / "template.yaml"
    template.write_text(content, encoding="utf-8")
    assert template_defines_parameter(template, "ModelDirectory") is expected


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("my workflow.json", "my_workflow"),
        ("../../etc/passwd", "etc_passwd"),
        ("Portrait v2", "Portrait_v2"),
        ("", "workflow"),
        ("***", "workflow"),
    ],
)
def test_safe_name(name, expected):
    assert safe_name(name) == expected


def test_get_safe_path_keeps_paths_inside_the_base(tmp_path):
    target = get_safe_path("20261019T123005123456Z_my_workflow", tmp_path)
    assert target == Path(os.path.realpath(tmp_path)) / "20261019T123005123456Z_my_workflow"


@pytest.mark.parametrize("user_input", ["../escape", "sub/../../escape", "/etc/passwd"])
def test_get_safe_path_rejects_escapes(tmp_path, user_input):
    with pytest.raises(ValueError, match="Path injection"):
        get_safe_path(user_input, tmp_path)


def test_get_safe_path_rejects_a_sibling_prefixed_like_the_base(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    (tmp_path / "base_evil").mkdir()
    with pytest.raises(ValueError, match="Path injection"):
        get_safe_path("../base_evil", base)


def test_get_safe_path_rejects_a_symlink_that_escapes(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    base = tmp_path / "base"
    base.mkdir()
    (base / "link").symlink_to(outside)
    with pytest.raises(ValueError, match="Path injection"):
        get_safe_path("link", base)


def test_create_job_bundle(tmp_path):
    now = datetime(2026, 10, 19, 12, 30, 5, 123456, tzinfo=UTC)
    template = submit.JOB_TEMPLATE
    bundle_dir, workflow_path = create_job_bundle(
        template, API_WORKFLOW, "my workflow", tmp_path / "submissions", now=now
    )
    assert bundle_dir == tmp_path / "submissions" / "20261019T123005123456Z_my_workflow"
    assert (bundle_dir / "template.yaml").read_text() == template.read_text()
    assert workflow_path == bundle_dir / "my_workflow_api.json"
    assert json.loads(workflow_path.read_text()) == API_WORKFLOW


def test_create_job_bundle_keeps_json_template(tmp_path):
    template = tmp_path / "studio.json"
    template.write_text("{}")
    bundle_dir, _ = create_job_bundle(template, API_WORKFLOW, "w", tmp_path / "submissions")
    assert sorted(path.name for path in bundle_dir.iterdir()) == ["template.json", "w_api.json"]


@pytest.mark.parametrize(
    "requirements",
    [
        {"attributes": [{"name": "attr.worker.os.family", "anyOf": ["linux", "windows"]}]},
        {"attributes": [{"name": "attr.worker.cpu.arch", "anyOf": ["x86_64"]}]},
        {"amounts": [{"name": "amount.worker.vcpu", "min": 4, "max": 16}]},
        {"amounts": [{"name": "amount.worker.memory", "min": 8192}]},
        {"amounts": [{"name": "amount.worker.gpu.memory", "max": 24576}]},
        {"amounts": [{"name": "amount.worker.disk.scratch", "min": 100}]},
        {"amounts": [{"name": "amount.license.nuke", "min": 1}]},
        {"attributes": [{"name": "attr.software.config", "allOf": ["a_b", "c-d"]}]},
    ],
)
def test_host_requirements_openjd_accepts(requirements, tmp_path):
    assert submit.host_requirements(requirements) == requirements
    bundle_dir, _ = create_job_bundle(
        submit.JOB_TEMPLATE, {}, "w", tmp_path, requirements=requirements
    )
    template = yaml.safe_load((bundle_dir / "template.yaml").read_text())
    assert template["steps"][0]["hostRequirements"] == requirements
    decode_job_template(template=template, supported_extensions=["EXPR"])


@pytest.mark.parametrize(
    ("requirements", "message"),
    [
        ("linux", "must be an object"),
        ({"amounts": "gpu"}, "must be a list"),
        ({"amounts": [1]}, "must be an object"),
        ({"attributes": [1]}, "must be an object"),
        ({"amounts": [{"name": "amount.worker.gpu"}]}, "needs a min or a max"),
        ({"amounts": [{"name": "amount.worker.gpu", "min": -1}]}, "positive number"),
        ({"amounts": [{"name": "amount.worker.gpu", "min": True}]}, "positive number"),
        ({"amounts": [{"name": "amount.worker.gpu", "min": "1"}]}, "positive number"),
        ({"amounts": [{"name": "amount.worker.gpu", "min": float("nan")}]}, "positive number"),
        ({"amounts": [{"name": "amount.worker.gpu", "max": float("inf")}]}, "positive number"),
        ({"amounts": [{"name": "amount.worker.gpu", "min": 2, "max": 1}]}, "more than its max"),
        ({"amounts": [{"name": "amount.worker.other", "min": 1}]}, "doesn't start with"),
        ({"amounts": [{"name": "amount.job.x", "min": 1}]}, "doesn't start with"),
        ({"amounts": [{"name": "amount.", "min": 1}]}, "needs a name"),
        ({"amounts": [{"name": "license", "min": 1}]}, "needs a name"),
        ({"amounts": [{"name": "amount.a b", "min": 1}]}, "needs a name"),
        ({"attributes": [{"name": "attr.task.x", "anyOf": ["a"]}]}, "doesn't start with"),
        ({"attributes": [{"name": "attr.software"}]}, "either anyOf or allOf"),
        ({"attributes": [{"name": "attr.a", "anyOf": ["a"], "allOf": ["b"]}]}, "either anyOf"),
        ({"attributes": [{"name": "attr.a", "anyOf": []}]}, "needs values"),
        ({"attributes": [{"name": "attr.a", "anyOf": ["$(id)"]}]}, "needs values"),
    ],
)
def test_host_requirements_rejects(requirements, message):
    with pytest.raises(SubmitError, match=re.escape(message)):
        submit.host_requirements(requirements)


def test_host_requirements_none_keeps_the_templates_and_empty_removes_them():
    assert submit.host_requirements(None) is None
    assert submit.host_requirements({}) == {}
    assert submit.host_requirements({"attributes": [], "amounts": []}) == {}


@pytest.mark.parametrize(
    "requirements", [{}, {"amounts": [{"name": "amount.worker.memory", "min": 8192}]}]
)
def test_create_job_bundle_sets_or_removes_every_steps_host_requirements(requirements, tmp_path):
    """A studio template with requirements on each step. The panel's form replaces them all."""
    base = yaml.safe_load(submit.JOB_TEMPLATE.read_text())
    [step] = base["steps"]
    linux = {"attributes": [{"name": "attr.worker.os.family", "anyOf": ["linux"]}]}
    base["steps"] = [
        {**step, "hostRequirements": linux},
        {**step, "name": "Again", "hostRequirements": linux},
    ]
    studio = tmp_path / "studio.yaml"
    studio.write_text(yaml.safe_dump(base))
    bundle_dir, _ = create_job_bundle(studio, {}, "w", tmp_path / "s", requirements=requirements)
    template = yaml.safe_load((bundle_dir / "template.yaml").read_text())
    assert [step.get("hostRequirements") for step in template["steps"]] == [
        requirements or None
    ] * 2
    decode_job_template(template=template, supported_extensions=["EXPR"])


@pytest.mark.parametrize(
    ("template", "expected"),
    [
        ({"steps": [{"hostRequirements": {"amounts": []}}]}, {"amounts": []}),
        ({"steps": [{}]}, {}),
        ({"steps": []}, {}),
        ({}, {}),
    ],
)
def test_template_host_requirements(template, expected):
    assert submit.template_host_requirements(template) == expected


def test_job_description():
    assert submit.job_description(None) is None
    assert submit.job_description("") is None
    assert submit.job_description("Fox") == "Fox"
    with pytest.raises(SubmitError, match="must be a string"):
        submit.job_description(1)
    with pytest.raises(SubmitError, match="2048"):
        submit.job_description("x" * 2049)


def test_create_job_bundle_description_is_valid_at_the_limit(tmp_path):
    description = "x" * submit.MAX_JOB_DESCRIPTION
    bundle_dir, _ = create_job_bundle(
        submit.JOB_TEMPLATE, {}, "w", tmp_path, description=description
    )
    template = yaml.safe_load((bundle_dir / "template.yaml").read_text())
    assert template["description"] == description
    decode_job_template(template=template, supported_extensions=["EXPR"])


def _tasks(bundle_dir: Path, tmp_path: Path, **values: str) -> list[dict[str, str]]:
    """Creates the bundle's job with openjd-model, as Deadline Cloud does, and lists its tasks."""
    template = decode_job_template(
        template=yaml.safe_load((bundle_dir / "template.yaml").read_text()),
        supported_extensions=["EXPR"],
    )
    parameters = preprocess_job_parameters(
        job_template=template,
        job_parameter_values={"WorkflowFile": str(bundle_dir / "w_api.json"), **values},
        job_template_dir=bundle_dir,
        current_working_dir=tmp_path,
    )
    job = create_job(job_template=template, job_parameter_values=parameters)
    space = job.steps[0].parameterSpace
    if space is None:
        return [{}]
    return [
        {name: value.value for name, value in task.items()}
        for task in StepParameterSpaceIterator(space=space)
    ]


def test_base_template_runs_once(tmp_path):
    bundle_dir, _ = create_job_bundle(submit.JOB_TEMPLATE, API_WORKFLOW, "w", tmp_path)
    assert _tasks(bundle_dir, tmp_path) == [{}]


def test_create_job_bundle_writes_scripts_as_literal_blocks(tmp_path):
    bundle_dir, _ = create_job_bundle(
        submit.JOB_TEMPLATE, API_WORKFLOW, "w", tmp_path, description="Rewritten"
    )
    text = (bundle_dir / "template.yaml").read_text()
    # Enter, CheckRequirements, ServerLog, PromptWorkerWatch, Exit and the task's Run script.
    assert text.count("data: |\n") == 6
    assert "\\nimport json" not in text


@pytest.mark.parametrize("content", ["key: [unclosed", "just text"])
def test_create_job_bundle_rejects_unreadable_templates(tmp_path, content):
    template = tmp_path / "studio.yaml"
    template.write_text(content)
    with pytest.raises(SubmitError, match="studio.yaml"):
        create_job_bundle(template, API_WORKFLOW, "w", tmp_path / "s", description="x")
    assert not (tmp_path / "s").exists()


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("fox.png", "fox.png"),
        ("fox.png [input]", "fox.png"),
        ("cats/a.png", "cats/a.png"),
        ("fox.png [output]", None),
        ("../secrets.txt", None),
        ("/etc/passwd", None),
        (".", None),
        ("", None),
        (["4", 0], None),
    ],
)
def test_input_path(tmp_path, name, expected):
    path = submit.input_path(tmp_path, name)
    assert path == (tmp_path / expected if expected else None)


def _input_dir(tmp_path: Path) -> Path:
    input_dir = tmp_path / "input"
    (input_dir / "cats").mkdir(parents=True)
    for name in ("fox.png", "unused.png", "cats/a.png", "cats/b.jpg", "cats/a.txt"):
        (input_dir / name).write_text(name)
    return input_dir


def test_input_folders(tmp_path):
    input_dir = _input_dir(tmp_path)
    (tmp_path / "outside").mkdir()
    workflow = {
        "1": {"class_type": "LoadImage", "inputs": {"image": "fox.png"}},
        "2": {"class_type": "LoadImageTextDataSetFromFolder", "inputs": {"folder": "cats"}},
        "3": {"class_type": "LoadImageDataSetFromFolder", "inputs": {"folder": "cats [input]"}},
        # Only folder loaders attach folders, and only folders in the input directory.
        "4": {"class_type": "CLIPTextEncode", "inputs": {"text": "cats"}},
        "5": {"class_type": "LoadImageDataSetFromFolder", "inputs": {"folder": "../outside"}},
        "6": {"class_type": "LoadImageDataSetFromFolder", "inputs": {"folder": "missing"}},
    }
    assert submit.input_folders(workflow, input_dir) == [input_dir / "cats"]


def _symlink(link: Path, target: Path) -> None:
    link.parent.mkdir(parents=True, exist_ok=True)
    try:
        link.symlink_to(target, target_is_directory=target.is_dir())
    except OSError:
        pytest.skip("This system can't create symbolic links.")


def test_input_folders_leave_out_a_folder_that_links_outside(tmp_path):
    input_dir = _input_dir(tmp_path)
    (tmp_path / "Documents").mkdir()
    _symlink(input_dir / "documents", tmp_path / "Documents")
    _symlink(input_dir / "kittens", input_dir / "cats")
    workflow = {
        "1": {"class_type": "LoadImageDataSetFromFolder", "inputs": {"folder": "documents"}},
        "2": {"class_type": "LoadImageDataSetFromFolder", "inputs": {"folder": "kittens"}},
    }
    warnings: list[str] = []
    # A link to another folder in the input directory is kept.
    assert submit.input_folders(workflow, input_dir, warnings) == [input_dir / "kittens"]
    assert warnings == [
        (
            "Node 1 loads the folder 'documents', which links outside ComfyUI's input folder, so "
            "it isn't attached. Add it with Add folder… if the job needs it."
        )
    ]


def test_input_folders_follow_an_input_directory_that_is_a_link(tmp_path):
    disk = _input_dir(tmp_path / "disk")
    input_dir = tmp_path / "ComfyUI" / "input"
    _symlink(input_dir, disk)
    workflow = {"1": {"class_type": "LoadImageDataSetFromFolder", "inputs": {"folder": "cats"}}}
    assert submit.input_folders(workflow, input_dir) == [input_dir / "cats"]


@pytest.mark.parametrize(
    ("platform", "kind", "program", "expected"),
    [
        ("darwin", "folder", "osascript", "choose folder"),
        ("darwin", "files", "osascript", "multiple selections allowed"),
        # One file, for a path parameter such as Workflow File.
        ("darwin", "file", "osascript", 'POSIX path of (choose file with prompt "Choose a file'),
        ("win32", "folder", "powershell", "FolderBrowserDialog"),
        ("win32", "files", "powershell", "Multiselect=$true"),
        ("win32", "file", "powershell", "Multiselect=$false"),
    ],
)
def test_picker_command(platform, kind, program, expected):
    command = submit.picker_command(kind, platform) or []
    assert command[0] == program
    text = " ".join(command)
    assert expected in text
    # The panel's Browse… for a path parameter, such as Output Directory, doesn't attach it.
    assert "for the Deadline Cloud job" in text
    assert "attach" not in text


@pytest.mark.parametrize("kind", ["folder", "files", "file"])
def test_windows_picker_writes_utf8(kind):
    """The server decodes the chosen paths as UTF-8, so PowerShell can't use the console code page."""
    script = (submit.picker_command(kind, "win32") or [])[-1]
    assert script.startswith("[Console]::OutputEncoding=[System.Text.Encoding]::UTF8;")


def test_picker_command_on_linux(monkeypatch):
    monkeypatch.setattr(submit.shutil, "which", lambda name: "/usr/bin/zenity")
    assert "--directory" in (submit.picker_command("folder", "linux") or [])
    assert "--multiple" in (submit.picker_command("files", "linux") or [])
    single = submit.picker_command("file", "linux") or []
    assert "--file-selection" in single
    assert "--multiple" not in single
    monkeypatch.setattr(submit.shutil, "which", lambda name: None)
    assert submit.picker_command("files", "linux") is None


@pytest.mark.parametrize(
    ("value", "expected"),
    [(True, True), ("true", True), ("Yes", True), ("ON", True), ("1", True), (1, True)]
    + [(False, False), ("FALSE", False), ("no", False), ("off", False), ("0", False), (0, False)]
    + [("", None), ("garbage", None), (2, None), ("1.0", None), (None, None)]
    # OpenJD refuses spaces around a BOOL.
    + [(" true", None), ("false ", None), (" ON ", None)],
)
def test_parse_bool_reads_bool_parameters_as_openjd_does(value, expected):
    assert submit.parse_bool(value) is expected


TYPED_PARAMETERS: list[dict[str, Any]] = [
    {"name": "Switch", "type": "BOOL"},
    {"name": "Steps", "type": "INT", "minValue": 1, "maxValue": 50},
    {"name": "Scale", "type": "FLOAT", "minValue": "0.5", "allowedValues": [0.5, 1, 2.5]},
    {"name": "Mode", "type": "STRING", "allowedValues": ["fast", "best"]},
    {"name": "Tag", "type": "STRING", "minLength": 2, "maxLength": 4},
    {"name": "Out", "type": "PATH"},
    {
        "name": "Folder",
        "type": "PATH",
        "minLength": 3,
        "maxLength": 8,
        "allowedValues": ["/a/b", "/shared"],
    },
]


@pytest.mark.parametrize(
    "parameters",
    [
        {"Switch": "off", "Steps": "20", "Scale": "2.5", "Mode": "best", "Tag": "abc"},
        {"Steps": 50, "Scale": 1, "Out": "", "Folder": "/shared"},
        # OpenJD reads spaces around an INT.
        {"Steps": " 20 "},
        # Parameters the template doesn't define, such as the queue's, are the library's to check.
        {"CondaChannels": "deadline-cloud"},
    ],
)
def test_check_parameter_values_accepts_what_openjd_does(parameters):
    submit.check_parameter_values(TYPED_PARAMETERS, parameters)


@pytest.mark.parametrize(
    ("parameters", "error"),
    [
        ({"Switch": "maybe"}, "Switch must be true or false, not 'maybe'."),
        ({"Steps": "1.5"}, "Steps must be a whole number, not '1.5'."),
        ({"Steps": True}, "Steps must be a whole number, not True."),
        ({"Steps": "0"}, "Steps must be at least 1, not '0'."),
        ({"Steps": 51}, "Steps must be at most 50, not 51."),
        ({"Scale": "nan"}, "Scale must be a number, not 'nan'."),
        ({"Scale": "0.25"}, "Scale must be at least 0.5, not '0.25'."),
        ({"Scale": "2"}, "Scale must be one of 0.5, 1, 2.5, not '2'."),
        ({"Mode": "slow"}, "Mode must be one of fast, best, not 'slow'."),
        ({"Tag": "a"}, "Tag must be at least 2 characters long."),
        ({"Tag": "abcde"}, "Tag must be at most 4 characters long."),
        ({"Switch": " true"}, "Switch must be true or false, not ' true'."),
        ({"Steps": "1" * 4301}, "Steps must be a whole number, not '" + "1" * 4301 + "'."),
        ({"Folder": "/a"}, "Folder must be at least 3 characters long."),
        ({"Folder": "/a/b/c/d/e"}, "Folder must be at most 8 characters long."),
        ({"Folder": "/elsewhere"[:8]}, "Folder must be one of /a/b, /shared, not '/elsewhe'."),
    ],
)
def test_check_parameter_values_says_what_is_wrong(parameters, error):
    with pytest.raises(SubmitError) as raised:
        submit.check_parameter_values(TYPED_PARAMETERS, parameters)
    assert str(raised.value) == error


def _folder(name: str) -> dict[str, Any]:
    return {"class_type": "LoadImageDataSetFromFolder", "inputs": {"folder": name}}


def _listed(input_dir: Path, name: str) -> list[str]:
    """The files a folder loader's folder attaches, relative to the folder."""
    listed = submit.list_input_folders({"1": _folder(name)}, input_dir)
    return [
        path.relative_to(input_dir / name).as_posix() for path in listed[input_dir / name].files
    ]


def test_folder_files(tmp_path):
    input_dir = tmp_path / "input"
    for name in ("b.PNG", "a.webp", "c.txt", "sub/e.png"):
        (input_dir / "cats" / name).parent.mkdir(parents=True, exist_ok=True)
        (input_dir / "cats" / name).write_text("x")
    (input_dir / "cats" / "d.jpg").mkdir()
    # Every file in the folder and its subfolders is attached.
    assert _listed(input_dir, "cats") == ["a.webp", "b.PNG", "c.txt", "sub/e.png"]
    assert submit.list_input_folders({"1": _folder("missing")}, input_dir) == {}


def test_folder_files_leave_out_files_that_link_outside_the_input_directory(tmp_path):
    input_dir = _input_dir(tmp_path)
    secret = tmp_path / "Documents" / "passport.jpg"
    secret.parent.mkdir()
    secret.write_bytes(b"x")
    _symlink(input_dir / "cats" / "passport.jpg", secret)
    _symlink(input_dir / "cats" / "fox.png", input_dir / "fox.png")
    assert _listed(input_dir, "cats") == ["a.png", "a.txt", "b.jpg", "fox.png"]
    listed = submit.list_input_folders({"1": _folder("cats")}, input_dir)
    assert listed[input_dir / "cats"].outside == [input_dir / "cats" / "passport.jpg"]


def test_folder_loaders_include_the_video_dataset_loaders():
    """Each loads its folder from ComfyUI's input folder, so the folder is attached."""
    assert set(submit.FOLDER_INPUT_NODES) == {
        "LoadImageDataSetFromFolder",
        "LoadImageTextDataSetFromFolder",
        "LoadVideoDataSetFromFolder",
        "LoadVideoTextDataSetFromFolder",
    }


def test_folders_share_a_bounded_number_of_entries(tmp_path, monkeypatch):
    """A folder of empty folders, or of links that lead out, has no files to count."""
    monkeypatch.setattr(submit, "MAX_FOLDER_ENTRIES", 4)
    input_dir = _input_dir(tmp_path)
    for index in range(3):
        (input_dir / "a_empty" / str(index)).mkdir(parents=True)
    workflow = {
        "1": {"class_type": "LoadImageTextDataSetFromFolder", "inputs": {"folder": "a_empty"}},
        "3": _folder("cats"),
    }
    listed = submit.list_input_folders(workflow, input_dir)
    assert listed[input_dir / "a_empty"] == submit.FolderFiles()
    # cats is read second, in name order, with one entry left for its three.
    assert listed[input_dir / "cats"] == submit.FolderFiles(
        too_big="takes the workflow's folders past 4 entries"
    )


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        (r"\\?\C:\ComfyUI\input\cats\a.png", r"C:\ComfyUI\input\cats\a.png"),
        (r"\\?\UNC\server\share\input\a.png", r"\\server\share\input\a.png"),
        (r"\\?\unc\server\share", r"\\server\share"),
        (r"C:\ComfyUI\input", r"C:\ComfyUI\input"),
        (r"\\server\share\input", r"\\server\share\input"),
        (r"\\.\pipe\name", r"\\.\pipe\name"),
        ("/home/me/ComfyUI/input", "/home/me/ComfyUI/input"),
        ("", ""),
    ],
)
def test_without_long_path_prefix(path, expected):
    """Windows' realpath adds \\\\?\\ to a long path, so a file in the input folder compares
    as inside it."""
    assert submit.without_long_path_prefix(path) == expected


def test_a_long_path_in_the_input_folder_leads_inside_it(tmp_path, monkeypatch):
    image = tmp_path / "input" / "cats" / "a.png"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"x")
    root = submit.real_path(tmp_path / "input")
    realpath = os.path.realpath

    def long_realpath(path, *args, **kwargs):
        # As Windows' realpath returns a path past MAX_PATH, while the root's is short.
        return "\\\\?\\" + realpath(path, *args, **kwargs)

    monkeypatch.setattr(os.path, "realpath", long_realpath)
    assert submit.leads_inside(image, root)
    listed = submit.list_input_folders({"1": _folder("cats")}, tmp_path / "input")
    assert listed[tmp_path / "input" / "cats"] == submit.FolderFiles([image])


def test_without_submitter_meta_leaves_the_workflows_own_keys():
    workflow = {
        "1": {"class_type": "X", "inputs": {}, "_meta": {"title": "Fox", "deadline_files": []}},
        "2": {"class_type": "Y", "inputs": {}, "_meta": {"deadline_item": "List2"}},
    }
    cleaned = submit.without_submitter_meta(workflow)
    assert cleaned == {
        "1": {"class_type": "X", "inputs": {}, "_meta": {"title": "Fox"}},
        "2": {"class_type": "Y", "inputs": {}, "_meta": {}},
    }
    # The workflow itself is left as it was.
    assert workflow["2"]["_meta"] == {"deadline_item": "List2"}
