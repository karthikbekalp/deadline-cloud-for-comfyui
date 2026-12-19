# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
import json
import os
from typing import Any

import pytest
import yaml
from openjd.model import decode_job_template

from deadline.comfyui_submitter.model_paths import MODEL_ROOTS_ENV, attach_model_paths
from deadline.comfyui_submitter.submit import JOB_TEMPLATE, create_job_bundle


def make_model(root, name):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"synthetic model")
    return path.resolve()


@pytest.mark.parametrize("extension", [".yaml", ".json"])
def test_maps_selected_original_files_from_multiple_model_roots(tmp_path, extension):
    template = tmp_path / ("template" + extension)
    document = yaml.safe_load(JOB_TEMPLATE.read_text())
    template.write_text(json.dumps(document) if extension == ".json" else yaml.safe_dump(document))
    checkpoint = make_model(tmp_path / "external models", "nested/checkpoint.safetensors")
    lora = make_model(tmp_path / "other drive", "lora.safetensors")
    unused = make_model(tmp_path / "external models", "unused.safetensors")
    models = {
        "checkpoints/nested/checkpoint.safetensors": checkpoint,
        "loras/lora.safetensors": lora,
    }
    directories = {key: key.split("/")[0] for key in models}

    result = attach_model_paths(models, directories, template)

    assert result is not None
    assert result.filenames == models
    assert unused not in result.filenames.values()
    assert result.values == {
        "ComfyModelRoot0": str((tmp_path / "external models").resolve()),
        "ComfyModelRoot1": str((tmp_path / "other drive").resolve()),
    }
    changed = yaml.safe_load(template.read_text())
    decode_job_template(template=changed, supported_extensions=["EXPR"])
    [environment] = changed["jobEnvironments"]
    assert json.loads(environment["variables"][MODEL_ROOTS_ENV]) == [
        ["checkpoints", "COMFYUI_MODEL_ROOT_0"],
        ["loras", "COMFYUI_MODEL_ROOT_1"],
    ]
    assert environment["variables"]["COMFYUI_MODEL_ROOT_0"] == "{{Param.ComfyModelRoot0}}"
    definitions = {p["name"]: p for p in changed["parameterDefinitions"]}
    assert definitions["ComfyModelRoot0"]["type"] == "PATH"
    assert definitions["ComfyModelRoot0"]["dataFlow"] == "NONE"
    assert definitions["ComfyModelRoot0"]["userInterface"] == {"control": "HIDDEN"}
    # Hidden parameters need a default: the Deadline Cloud library rejects the bundle otherwise.
    assert definitions["ComfyModelRoot0"]["default"] == ""


def test_two_model_roots_of_the_same_category_keep_separate_paths(tmp_path):
    template = tmp_path / "template.yaml"
    template.write_text(JOB_TEMPLATE.read_text())
    models = {
        "checkpoints/one.safetensors": make_model(tmp_path / "first", "one.safetensors"),
        "checkpoints/two.safetensors": make_model(tmp_path / "second", "two.safetensors"),
    }
    result = attach_model_paths(models, {key: "checkpoints" for key in models}, template)
    assert result is not None
    assert list(result.values.values()) == [
        str((tmp_path / "first").resolve()),
        str((tmp_path / "second").resolve()),
    ]


def test_switching_workflows_keeps_shared_model_attachment_paths(tmp_path):
    shared = make_model(tmp_path / "models", "shared.safetensors")
    only_a = make_model(tmp_path / "models", "only_a.safetensors")
    only_b = make_model(tmp_path / "models", "only_b.safetensors")
    bundles = []
    for files in ([shared, only_a], [shared, only_b], [shared, only_a]):
        bundle, _ = create_job_bundle(JOB_TEMPLATE, {}, "workflow", tmp_path / "bundles")
        bundles.append(bundle)
        models = {f"checkpoints/{path.name}": path for path in files}
        result = attach_model_paths(
            models, {key: "checkpoints" for key in models}, bundle / "template.yaml"
        )
        assert result is not None
        assert result.filenames["checkpoints/shared.safetensors"] == shared
        assert set(result.filenames.values()) == set(files)
        assert not (bundle / "local_models").exists()
    assert len(set(bundles)) == 3


@pytest.mark.parametrize(
    "reason", ["old_template", "collision", "parameter_limit", "env_collision"]
)
def test_unsupported_templates_fall_back_without_modification(tmp_path, reason):
    template = tmp_path / "template.yaml"
    document = yaml.safe_load(JOB_TEMPLATE.read_text())
    [environment] = document["jobEnvironments"]
    if reason == "old_template":
        environment["variables"].pop(MODEL_ROOTS_ENV)
    elif reason == "collision":
        document["parameterDefinitions"].append({"name": "ComfyModelRoot0", "type": "STRING"})
    elif reason == "env_collision":
        environment["variables"]["COMFYUI_MODEL_ROOT_0"] = "studio value"
    else:
        while len(document["parameterDefinitions"]) < 50:
            document["parameterDefinitions"].append(
                {"name": f"Studio{len(document['parameterDefinitions'])}", "type": "STRING"}
            )
    original = yaml.safe_dump(document)
    template.write_text(original)
    source = make_model(tmp_path / "models", "model.safetensors")
    assert (
        attach_model_paths(
            {"checkpoints/model.safetensors": source},
            {"checkpoints/model.safetensors": "checkpoints"},
            template,
        )
        is None
    )
    assert template.read_text() == original


@pytest.mark.parametrize("folder", ["custom_nodes", "base_path", "is_default", "../checkpoints"])
def test_refuses_reserved_or_unsafe_model_folders(tmp_path, folder):
    template = tmp_path / "template.yaml"
    template.write_text(JOB_TEMPLATE.read_text())
    source = make_model(tmp_path / "models", "model.safetensors")
    original = template.read_text()
    key = f"{folder}/model.safetensors"
    assert attach_model_paths({key: source}, {key: folder}, template) is None
    assert template.read_text() == original


@pytest.mark.parametrize(
    ("actual", "logical"),
    [
        ("different.safetensors", "logical.safetensors"),
        ("MODEL.safetensors", "model.safetensors"),
        ("Nested/model.safetensors", "nested/model.safetensors"),
    ],
)
def test_mismatched_model_name_falls_back_to_staging(tmp_path, actual, logical):
    template = tmp_path / "template.yaml"
    template.write_text(JOB_TEMPLATE.read_text())
    source = make_model(tmp_path / "models", actual)
    assert (
        attach_model_paths(
            {f"checkpoints/{logical}": source},
            {f"checkpoints/{logical}": "checkpoints"},
            template,
        )
        is None
    )


@pytest.mark.parametrize("name", ["../model.safetensors", "/model.safetensors"])
def test_unsafe_model_names_do_not_modify_the_template(tmp_path, name):
    template = tmp_path / "template.yaml"
    template.write_text(JOB_TEMPLATE.read_text())
    original = template.read_text()
    source = make_model(tmp_path / "models", "model.safetensors")
    key = f"checkpoints/{name}"
    assert attach_model_paths({key: source}, {key: "checkpoints"}, template) is None
    assert template.read_text() == original


def test_missing_model_falls_back_without_modifying_the_template(tmp_path):
    template = tmp_path / "template.yaml"
    template.write_text(JOB_TEMPLATE.read_text())
    original = template.read_text()
    key = "checkpoints/missing.safetensors"
    assert (
        attach_model_paths({key: tmp_path / "missing.safetensors"}, {key: "checkpoints"}, template)
        is None
    )
    assert template.read_text() == original


def _impact_folders(models):
    """Impact Subpack's folder types: it lists ultralytics_bbox and ultralytics_segm, and loads
    through ultralytics, their parent (subpack_nodes.py:9-11, 23-25, 32). Each also has ComfyUI's
    own models folder, which this machine doesn't have."""
    extensions = {".pt", ".pth", ".safetensors"}
    root = models / "ultralytics"
    defaults = models.parent / "ComfyUI" / "models" / "ultralytics"
    return {
        "checkpoints": ([str(models / "checkpoints")], {".safetensors"}),
        "ultralytics_bbox": ([str(root / "bbox"), str(defaults / "bbox")], extensions),
        "ultralytics_segm": ([str(root / "segm"), str(defaults / "segm")], extensions),
        "ultralytics": ([str(root), str(defaults)], extensions),
        # Read as code by ComfyUI, so never mapped from a model folder.
        "custom_nodes": ([str(root / "bbox")], set()),
    }


def _roots_and_variables(template):
    [environment] = yaml.safe_load(template.read_text())["jobEnvironments"]
    variables = environment["variables"]
    roots = json.loads(variables[MODEL_ROOTS_ENV])
    return roots, {variable: variables[variable] for _, variable in roots}


def test_folder_types_inside_a_model_root_are_mapped_to_its_subfolders(tmp_path):
    """
    Impact Subpack lists bbox/face_yolov8m.pt from ultralytics_bbox, but the file is found, and
    attached, as ultralytics/bbox/face_yolov8m.pt. The worker's ultralytics_bbox has to list it.
    """
    template = tmp_path / "template.yaml"
    template.write_text(JOB_TEMPLATE.read_text())
    models = tmp_path / "models"
    face = make_model(models / "ultralytics", "bbox/face_yolov8m.pt")
    (models / "ultralytics" / "segm").mkdir()
    key = "ultralytics/bbox/face_yolov8m.pt"
    folders = _impact_folders(models)

    result = attach_model_paths({key: face}, {key: "ultralytics"}, template, folders)

    assert result is not None
    assert result.filenames == {key: face}
    # The subfolders use the root's parameter, so they add none of their own.
    assert result.values == {"ComfyModelRoot0": str((models / "ultralytics").resolve())}
    changed = yaml.safe_load(template.read_text())
    decode_job_template(template=changed, supported_extensions=["EXPR"])
    assert [p["name"] for p in changed["parameterDefinitions"] if "ModelRoot" in p["name"]] == [
        "ComfyModelRoot0"
    ]
    assert _roots_and_variables(template) == (
        [
            ["ultralytics", "COMFYUI_MODEL_ROOT_0"],
            ["ultralytics_bbox", "COMFYUI_MODEL_ROOT_0_1"],
            ["ultralytics_segm", "COMFYUI_MODEL_ROOT_0_2"],
        ],
        {
            "COMFYUI_MODEL_ROOT_0": "{{Param.ComfyModelRoot0}}",
            "COMFYUI_MODEL_ROOT_0_1": "{{Param.ComfyModelRoot0}}/bbox",
            "COMFYUI_MODEL_ROOT_0_2": "{{Param.ComfyModelRoot0}}/segm",
        },
    )


def test_folder_types_at_a_model_root_share_its_parameter(tmp_path):
    """
    ComfyUI-GGUF's unet_gguf lists diffusion_models' folders. Found under diffusion_models only,
    the model is mapped for unet_gguf too.
    """
    template = tmp_path / "template.yaml"
    template.write_text(JOB_TEMPLATE.read_text())
    unet = tmp_path / "models" / "diffusion_models"
    flux = make_model(unet, "flux-q8.gguf")
    folders = {
        "diffusion_models": ([str(unet)], {".safetensors"}),
        "unet_gguf": ([str(unet)], {".gguf"}),
    }
    key = "diffusion_models/flux-q8.gguf"
    result = attach_model_paths({key: flux}, {key: "diffusion_models"}, template, folders)
    assert result is not None
    assert result.values == {"ComfyModelRoot0": str(unet.resolve())}
    assert _roots_and_variables(template) == (
        [["diffusion_models", "COMFYUI_MODEL_ROOT_0"], ["unet_gguf", "COMFYUI_MODEL_ROOT_0"]],
        {"COMFYUI_MODEL_ROOT_0": "{{Param.ComfyModelRoot0}}"},
    )


def test_a_gguf_folder_type_root_maps_its_base_folder_type_too(tmp_path):
    """
    ComfyUI-GGUF replaces unet_gguf's folders with diffusion_models' list when it loads
    (nodes.py:20-33), after the worker has read its extra model paths. Found under unet_gguf
    only, the model is listed on the worker through diffusion_models.
    """
    template = tmp_path / "template.yaml"
    template.write_text(JOB_TEMPLATE.read_text())
    unet = tmp_path / "models" / "diffusion_models"
    flux = make_model(unet, "flux-q8.gguf")
    folders = {
        "diffusion_models": ([str(unet)], {".safetensors"}),
        "unet_gguf": ([str(unet)], {".gguf"}),
    }
    key = "unet_gguf/flux-q8.gguf"
    assert attach_model_paths({key: flux}, {key: "unet_gguf"}, template, folders) is not None
    assert _roots_and_variables(template)[0] == [
        ["unet_gguf", "COMFYUI_MODEL_ROOT_0"],
        ["diffusion_models", "COMFYUI_MODEL_ROOT_0"],
    ]


def test_a_model_found_under_two_folder_types_maps_as_before(tmp_path):
    """
    Issue 13: the model is found under both diffusion_models and unet_gguf, and each keeps its
    root, which GGUF needs on the worker. The folder types add nothing to that.
    """
    unet = tmp_path / "models" / "diffusion_models"
    flux = make_model(unet, "flux-q8.gguf")
    folders = {
        "diffusion_models": ([str(unet)], {".safetensors"}),
        "unet_gguf": ([str(unet)], {".gguf"}),
    }
    models = {"diffusion_models/flux-q8.gguf": flux, "unet_gguf/flux-q8.gguf": flux}
    directories = {key: key.split("/")[0] for key in models}
    templates: list[str] = []
    for registered in (None, folders):
        template = tmp_path / f"template{len(templates)}.yaml"
        template.write_text(JOB_TEMPLATE.read_text())
        assert attach_model_paths(models, directories, template, registered) is not None
        templates.append(template.read_text())
    assert templates[0] == templates[1]
    assert _roots_and_variables(tmp_path / "template1.yaml")[0] == [
        ["diffusion_models", "COMFYUI_MODEL_ROOT_0"],
        ["unet_gguf", "COMFYUI_MODEL_ROOT_1"],
    ]


def test_only_folders_inside_a_model_root_are_mapped(tmp_path):
    template = tmp_path / "template.yaml"
    template.write_text(JOB_TEMPLATE.read_text())
    models = tmp_path / "models"
    bbox = models / "ultralytics" / "bbox"
    face = make_model(bbox, "face_yolov8m.pt")
    for folder in (bbox / "deep" / "er", bbox / "odd {{x}}", bbox / "sams", models / "sams"):
        folder.mkdir(parents=True)
    # Some malformed entries too: ComfyUI and the packs share this dict.
    folders: dict[str, Any] = {
        # Above the root: on the worker, that's more than the attached files.
        "ultralytics": ([str(models / "ultralytics")], {".pt"}),
        "ultralytics_bbox": ([str(bbox)], {".pt"}),
        "deep": ([str(bbox / "deep" / "er")], {".pt"}),
        # Beside the root, missing, unsafe in an OpenJD format string, and not a folder type name.
        "sams": ([str(models / "sams"), str(bbox / "missing")], {".pth"}),
        "odd": ([str(bbox / "odd {{x}}")], {".pt"}),
        "bad-name": ([str(bbox / "sams")], {".pt"}),
        "broken": None,
        "text": "not a list",
        "nothing": (None, set()),
        "single": (bbox / "sams", {".pt"}),
        "number": (7, set()),
        "items": ([None, 7, str(bbox / "missing")], set()),
    }
    key = "ultralytics_bbox/face_yolov8m.pt"
    result = attach_model_paths({key: face}, {key: "ultralytics_bbox"}, template, folders)
    assert result is not None
    assert _roots_and_variables(template) == (
        [["ultralytics_bbox", "COMFYUI_MODEL_ROOT_0"], ["deep", "COMFYUI_MODEL_ROOT_0_1"]],
        {
            "COMFYUI_MODEL_ROOT_0": "{{Param.ComfyModelRoot0}}",
            "COMFYUI_MODEL_ROOT_0_1": "{{Param.ComfyModelRoot0}}/deep/er",
        },
    )


def test_a_folder_beside_a_model_root_with_its_name_as_a_prefix_isnt_mapped(tmp_path):
    template = tmp_path / "template.yaml"
    template.write_text(JOB_TEMPLATE.read_text())
    models = tmp_path / "models"
    other = tmp_path / "other"
    attached = {
        "ultralytics/person.pt": make_model(models / "ultralytics", "person.pt"),
        "ultralytics_bbox/face_yolov8m.pt": make_model(other / "bbox", "face_yolov8m.pt"),
    }
    for folder in (models / "ultralytics_old", other / "bbox2"):
        folder.mkdir()
    folders = {
        "old": ([str(models / "ultralytics_old")], {".pt"}),
        "bbox2": ([str(other / "bbox2")], {".pt"}),
    }
    directories = {key: key.split("/")[0] for key in attached}
    assert attach_model_paths(attached, directories, template, folders) is not None
    assert _roots_and_variables(template)[0] == [
        ["ultralytics", "COMFYUI_MODEL_ROOT_0"],
        ["ultralytics_bbox", "COMFYUI_MODEL_ROOT_1"],
    ]


@pytest.mark.skipif(os.name != "nt", reason="Windows paths ignore case")
def test_a_folder_registered_in_another_case_is_mapped_as_it_is_on_disk(tmp_path):
    """A case-sensitive worker has the attached files' spelling, not the registered one."""
    template = tmp_path / "template.yaml"
    template.write_text(JOB_TEMPLATE.read_text())
    models = tmp_path / "models"
    face = make_model(models / "ultralytics", "bbox/face_yolov8m.pt")
    folders = {"ultralytics_bbox": ([str(models / "ULTRALYTICS" / "BBox")], {".pt"})}
    key = "ultralytics/bbox/face_yolov8m.pt"
    assert attach_model_paths({key: face}, {key: "ultralytics"}, template, folders) is not None
    assert _roots_and_variables(template)[1] == {
        "COMFYUI_MODEL_ROOT_0": "{{Param.ComfyModelRoot0}}",
        "COMFYUI_MODEL_ROOT_0_1": "{{Param.ComfyModelRoot0}}/bbox",
    }


def test_a_folder_type_with_folders_in_two_model_roots_is_mapped_in_both(tmp_path):
    """A second models folder, such as an extra model paths base, has its own subfolders."""
    template = tmp_path / "template.yaml"
    template.write_text(JOB_TEMPLATE.read_text())
    first = tmp_path / "models" / "ultralytics"
    second = tmp_path / "shared" / "ultralytics"
    attached = {
        "ultralytics/bbox/face_yolov8m.pt": make_model(first, "bbox/face_yolov8m.pt"),
        "ultralytics/bbox/hand_yolov8s.pt": make_model(second, "bbox/hand_yolov8s.pt"),
    }
    folders = {
        "ultralytics": ([str(first), str(second)], {".pt"}),
        "ultralytics_bbox": ([str(first / "bbox"), str(second / "bbox")], {".pt"}),
    }
    directories = {key: "ultralytics" for key in attached}
    assert attach_model_paths(attached, directories, template, folders) is not None
    assert _roots_and_variables(template) == (
        [
            ["ultralytics", "COMFYUI_MODEL_ROOT_0"],
            ["ultralytics", "COMFYUI_MODEL_ROOT_1"],
            ["ultralytics_bbox", "COMFYUI_MODEL_ROOT_0_1"],
            ["ultralytics_bbox", "COMFYUI_MODEL_ROOT_1_1"],
        ],
        {
            "COMFYUI_MODEL_ROOT_0": "{{Param.ComfyModelRoot0}}",
            "COMFYUI_MODEL_ROOT_1": "{{Param.ComfyModelRoot1}}",
            "COMFYUI_MODEL_ROOT_0_1": "{{Param.ComfyModelRoot0}}/bbox",
            "COMFYUI_MODEL_ROOT_1_1": "{{Param.ComfyModelRoot1}}/bbox",
        },
    )


def test_a_folder_in_two_model_roots_is_mapped_from_the_nearest(tmp_path):
    template = tmp_path / "template.yaml"
    template.write_text(JOB_TEMPLATE.read_text())
    root = tmp_path / "models" / "ultralytics"
    models = {
        "ultralytics/person.pt": make_model(root, "person.pt"),
        "ultralytics_bbox/face_yolov8m.pt": make_model(root / "bbox", "face_yolov8m.pt"),
    }
    folders = {"yolo": ([str(root / "bbox")], {".pt"})}
    directories = {key: key.split("/")[0] for key in models}
    assert attach_model_paths(models, directories, template, folders) is not None
    assert _roots_and_variables(template)[0] == [
        ["ultralytics", "COMFYUI_MODEL_ROOT_0"],
        ["ultralytics_bbox", "COMFYUI_MODEL_ROOT_1"],
        ["yolo", "COMFYUI_MODEL_ROOT_1"],
    ]


def test_a_studio_variable_keeps_its_value(tmp_path):
    """A subfolder takes the next name that the template doesn't use itself."""
    template = tmp_path / "template.yaml"
    document = yaml.safe_load(JOB_TEMPLATE.read_text())
    studio = {"COMFYUI_MODEL_ROOT_0_1": "studio value", "COMFYUI_MODEL_ROOT_0_3": "another"}
    document["jobEnvironments"][0]["variables"].update(studio)
    template.write_text(yaml.safe_dump(document))
    root = tmp_path / "models" / "ultralytics"
    face = make_model(root, "bbox/face_yolov8m.pt")
    (root / "segm").mkdir()
    folders = {
        "ultralytics_bbox": ([str(root / "bbox")], {".pt"}),
        "ultralytics_segm": ([str(root / "segm")], {".pt"}),
    }
    key = "ultralytics/bbox/face_yolov8m.pt"
    assert attach_model_paths({key: face}, {key: "ultralytics"}, template, folders) is not None
    [environment] = yaml.safe_load(template.read_text())["jobEnvironments"]
    assert studio.items() <= environment["variables"].items()
    assert _roots_and_variables(template) == (
        [
            ["ultralytics", "COMFYUI_MODEL_ROOT_0"],
            ["ultralytics_bbox", "COMFYUI_MODEL_ROOT_0_2"],
            ["ultralytics_segm", "COMFYUI_MODEL_ROOT_0_4"],
        ],
        {
            "COMFYUI_MODEL_ROOT_0": "{{Param.ComfyModelRoot0}}",
            "COMFYUI_MODEL_ROOT_0_2": "{{Param.ComfyModelRoot0}}/bbox",
            "COMFYUI_MODEL_ROOT_0_4": "{{Param.ComfyModelRoot0}}/segm",
        },
    )


def test_model_folders_stay_within_openjd_limit_on_a_variable(tmp_path):
    """OpenJD refuses an environment variable longer than 2048 characters."""
    template = tmp_path / "template.yaml"
    template.write_text(JOB_TEMPLATE.read_text())
    root = tmp_path / "models" / "ultralytics"
    face = make_model(root, "face_yolov8m.pt")
    folders = {}
    for index in range(80):
        (root / f"sub{index:02}").mkdir()
        folders[f"nested_folder_type_{index:02}"] = ([str(root / f"sub{index:02}")], {".pt"})
    key = "ultralytics/face_yolov8m.pt"
    assert attach_model_paths({key: face}, {key: "ultralytics"}, template, folders) is not None
    roots, _ = _roots_and_variables(template)
    assert roots[0] == ["ultralytics", "COMFYUI_MODEL_ROOT_0"]
    assert 1 < len(roots) < 81
    changed = yaml.safe_load(template.read_text())
    assert len(changed["jobEnvironments"][0]["variables"][MODEL_ROOTS_ENV]) <= 2048
    decode_job_template(template=changed, supported_extensions=["EXPR"])


def test_a_folder_that_holds_an_attached_model_is_mapped_before_the_others(tmp_path):
    """When there's no room for every folder type, the ones the job needs are kept."""
    template = tmp_path / "template.yaml"
    template.write_text(JOB_TEMPLATE.read_text())
    root = tmp_path / "models" / "ultralytics"
    face = make_model(root, "bbox/face_yolov8m.pt")
    folders = {"ultralytics_bbox": ([str(root / "bbox")], {".pt"})}
    for index in range(60):
        (root / f"aaa{index:02}").mkdir()
        folders[f"aaa_nested_folder_type_{index:02}"] = ([str(root / f"aaa{index:02}")], {".pt"})
    key = "ultralytics/bbox/face_yolov8m.pt"
    assert attach_model_paths({key: face}, {key: "ultralytics"}, template, folders) is not None
    roots, variables = _roots_and_variables(template)
    assert roots[:3] == [
        ["ultralytics", "COMFYUI_MODEL_ROOT_0"],
        ["ultralytics_bbox", "COMFYUI_MODEL_ROOT_0_1"],
        ["aaa_nested_folder_type_00", "COMFYUI_MODEL_ROOT_0_2"],
    ]
    assert variables["COMFYUI_MODEL_ROOT_0_1"] == "{{Param.ComfyModelRoot0}}/bbox"
    # Some of the others didn't fit.
    assert len(roots) < 62
    changed = yaml.safe_load(template.read_text())
    assert len(changed["jobEnvironments"][0]["variables"][MODEL_ROOTS_ENV]) <= 2048
    decode_job_template(template=changed, supported_extensions=["EXPR"])


def test_too_many_model_roots_for_openjd_fall_back_to_staging(tmp_path):
    template = tmp_path / "template.yaml"
    template.write_text(JOB_TEMPLATE.read_text())
    original = template.read_text()
    models = {}
    for index in range(30):
        folder = f"folder_type_with_a_long_name_{index:02}_" + "x" * 40
        models[f"{folder}/model.safetensors"] = make_model(
            tmp_path / "models" / folder, "model.safetensors"
        )
    directories = {key: key.split("/")[0] for key in models}
    assert attach_model_paths(models, directories, template) is None
    assert template.read_text() == original
