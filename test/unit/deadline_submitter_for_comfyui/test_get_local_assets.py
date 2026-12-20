# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
import os
import shutil
import sys
import types
from pathlib import Path
from typing import Any

import pytest
import yaml

from deadline.comfyui_submitter.get_local_assets import (
    CORE_FILE_INPUTS,
    FileInputs,
    LocalAssets,
    LocalEmbedding,
    NodePackSize,
    _search_local_models,
    find_local_model,
    find_workflow_local_embeddings,
    find_workflow_local_models,
    get_local_assets,
    input_file_models,
    listing_folders,
    node_file_inputs,
    node_pack_size,
    pack_provided_models,
    stage_local_models,
    stage_local_node_packs,
    workflow_file_inputs,
    write_asset_references,
)
from deadline.comfyui_submitter.submit import MODEL_EXTENSIONS


@pytest.fixture
def comfy(tmp_path):
    """ComfyUI's input, output, and model directories."""
    root = tmp_path / "ComfyUI"
    dirs = {
        "input": root / "input",
        "output": root / "output",
        "temp": root / "temp",
        "checkpoints": root / "models" / "checkpoints",
        "loras": root / "models" / "loras",
        "diffusers": root / "models" / "diffusers",
        "custom_nodes": root / "custom_nodes",
    }
    for directory in dirs.values():
        directory.mkdir(parents=True)
    return dirs


def touch(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x")
    return path


# The file inputs of the loaders in these tests, as workflow_file_inputs finds them.
FILE_INPUTS = {"LoadImage": {"image"}, "LoadVideo": {"file"}}


def assets(workflow, comfy, file_inputs=FILE_INPUTS):
    return get_local_assets(
        workflow,
        input_dir=comfy["input"],
        output_dir=comfy["output"],
        temp_dir=comfy["temp"],
        file_inputs=file_inputs,
    )


def node(class_type="Node", **inputs):
    return {"class_type": class_type, "inputs": inputs}


def load_image(image):
    return node("LoadImage", image=image)


def test_finds_input_files_and_skips_models(comfy):
    touch(comfy["checkpoints"] / "sd" / "v1-5.safetensors")
    touch(comfy["loras"] / "style.safetensors")
    image = touch(comfy["input"] / "cat.png")
    video = touch(comfy["input"] / "clips" / "run.mp4")
    workflow = {
        "1": node("CheckpointLoaderSimple", ckpt_name="sd/v1-5.safetensors"),
        "2": node("LoraLoader", lora_name="style.safetensors", strength=0.5, model=["1", 0]),
        "3": load_image("cat.png"),
        "4": node("LoadVideo", file="clips/run.mp4"),
        "5": node("CLIPTextEncode", text="a cat riding a horse"),
    }
    assert assets(workflow, comfy) == LocalAssets(sorted([image, video]), [])


def test_reads_only_file_inputs(comfy, tmp_path):
    """A prompt, or any other text in a shared workflow, can't attach a file by naming it."""
    secret = touch(tmp_path / "Documents" / "passport.jpg")
    touch(comfy["input"] / "fox.png")
    touch(comfy["output"] / "render.png")
    workflow = {
        "1": node("CLIPTextEncode", text=str(secret)),
        "2": node("CLIPTextEncode", text="fox.png"),
        "3": node("SaveImage", filename_prefix="render.png [output]", images=["4", 0]),
        # A loader's other inputs aren't file inputs either.
        "4": node("LoadImage", image=["5", 0], upload="fox.png"),
        "5": node("StringConstant", string="fox.png [input]"),
    }
    found = assets(workflow, comfy)
    assert not found
    # The files they name aren't attached, and the artist is told so.
    assert found.warnings == [
        (
            "These inputs hold file paths, which aren't attached: node 1's text, node 2's text, "
            "node 3's filename_prefix, node 4's upload, node 5's string. Add the files with Add "
            "files… if the job needs them."
        )
    ]


def test_ignores_missing_files_and_models(comfy):
    touch(comfy["checkpoints"] / "notes.txt")
    touch(comfy["input"] / "notes.txt")
    # Model discovery attaches models from the model folders.
    touch(comfy["checkpoints"] / "m.ckpt")
    workflow = {
        "1": node("CheckpointLoaderSimple", ckpt_name="notes.txt"),
        "2": load_image("missing.png"),
        "3": node("CheckpointLoaderSimple", ckpt_name="gone.ckpt"),
        "4": node("LoadVideo", file="m.ckpt [input]"),
        "5": load_image("notes.png"),
    }
    assert assets(workflow, comfy) == LocalAssets([], [])


def test_attaches_model_files_that_file_inputs_name_in_the_input_folder(comfy):
    """
    The node loads them from the input folder, with or without an annotation, not from a model
    folder, such as a .onnx file uploaded into it.
    """
    onnx = touch(comfy["input"] / "faces" / "custom.onnx")
    ckpt = touch(comfy["input"] / "m.ckpt")
    workflow = {
        "1": node("LoadVideo", file="faces/custom.onnx"),
        "2": node("LoadVideo", file="m.ckpt [input]"),
    }
    assert assets(workflow, comfy) == LocalAssets(sorted([onnx, ckpt]), [])


def test_attaches_any_file_a_file_input_names(comfy):
    """ComfyUI lists a loader's files by MIME type, so a file input's extension isn't checked."""
    names = ["clip.mpg", "phone.3gp", "take.aiff", "photo.jfif", "scan.splat", "data.csv"]
    files = [touch(comfy["input"] / name) for name in names]
    out = touch(comfy["output"] / "render.ksplat")
    workflow = {str(n): node("LoadVideo", file=name) for n, name in enumerate(names)}
    workflow["9"] = load_image("render.ksplat [output]")
    assert assets(workflow, comfy) == LocalAssets(sorted([*files, out]), [])


def test_annotated_values(comfy):
    """Each annotation names a file in its own folder."""
    image = touch(comfy["input"] / "a.png")
    out = touch(comfy["output"] / "b.png")
    temp = touch(comfy["temp"] / "c.png")
    touch(comfy["input"] / "b.png")
    workflow = {
        "1": load_image("a.png [input]"),
        "2": load_image("b.png [output]"),
        "3": load_image("c.png [temp]"),
        "4": load_image("c.png [output]"),
    }
    assert assets(workflow, comfy) == LocalAssets(sorted([image, out, temp]), [])


def test_invalid_annotated_value(comfy):
    touch(comfy["temp"] / "a.png")
    # Without the temp folder, a file in it isn't found.
    found = get_local_assets(
        {"1": load_image("a.png [temp]")}, input_dir=comfy["input"], file_inputs=FILE_INPUTS
    )
    assert found == LocalAssets([], [])


def test_skips_directories(comfy, tmp_path):
    touch(comfy["checkpoints"] / "a.safetensors")
    (comfy["diffusers"] / "sd-turbo").mkdir()
    (comfy["input"] / "sd-turbo").mkdir()
    workflow = {"1": node("Loader", ckpt_name="a.safetensors", model_path="sd-turbo")}
    assert assets(workflow, comfy, {"Loader": {"ckpt_name", "model_path"}}) == LocalAssets([], [])


def test_never_attaches_absolute_paths(comfy, tmp_path):
    """The artist adds files from elsewhere in the panel. A workflow can't name them."""
    video = touch(tmp_path / "v.mov")
    # Not even in the input folder: ComfyUI's loaders name their files relative to it.
    image = touch(comfy["input"] / "fox.png")
    workflow = {"1": node("LoadVideo", file=str(video)), "2": load_image(f"{image} [input]")}
    found = assets(workflow, comfy)
    assert not found
    assert len(found.warnings) == 2
    assert found.warnings[0].startswith("Node 1 loads '")
    assert found.warnings[0].endswith(
        "v.mov', which is an absolute path, so it isn't attached automatically. Add it with Add "
        "files… if the job needs it."
    )
    assert found.warnings[1].startswith("Node 2 loads '")
    assert "fox.png [input]', which is an absolute path" in found.warnings[1]


@pytest.mark.parametrize("value", [r"C:\Users\me\fox.png", "D:/fox.png", r"\fox.png"])
def test_never_attaches_absolute_windows_paths(comfy, value):
    """A workflow made on Windows names the same absolute paths when it's submitted elsewhere."""
    found = assets({"1": load_image(value)}, comfy)
    assert not found
    [warning] = found.warnings
    assert "which is an absolute path, so it isn't attached automatically." in warning


@pytest.mark.parametrize(
    "value",
    [
        r"\\attacker\share\a.png",
        "//attacker/share/a.png",
        r"\\attacker@SSL\DavWWWRoot\a.png",
        r"\\?\UNC\attacker\share\a.png",
        r"\\.\pipe\a.png",
        r"/\attacker\share\a.png",
        r"\\attacker\share\a.png [input]",
    ],
)
def test_never_checks_network_or_device_paths(comfy, monkeypatch, value):
    # On Windows, checking these paths contacts the server they name.
    checked: list[Path] = []

    def check(self: Path) -> bool:
        checked.append(self)
        return True

    def resolve(path, *args, **kwargs):
        checked.append(Path(path))
        return path

    monkeypatch.setattr(Path, "is_file", check)
    monkeypatch.setattr(Path, "is_dir", check)
    monkeypatch.setattr(os.path, "realpath", resolve)
    assert not get_local_assets({"1": load_image(value)}, input_dir=comfy["input"])
    # Only the input folder itself is resolved, to check what's attached from it.
    assert set(checked) == {comfy["input"]}


def test_refuses_an_absolute_path_that_starts_with_two_separators(comfy, tmp_path):
    video = touch(tmp_path / "elsewhere" / "v.mov")
    # POSIX treats //path as /path, but on Windows it's a UNC path.
    assert not assets({"1": node("LoadVideo", file="/" + video.as_posix())}, comfy)


def test_rejects_paths_that_leave_the_directory(comfy, tmp_path):
    touch(tmp_path / "secret.png")
    workflow = {
        "1": load_image("../../secret.png"),
        "2": load_image("../ComfyUI/input/../../x.png"),
    }
    found = assets(workflow, comfy)
    assert not found
    assert [warning.split(", so")[0] for warning in found.warnings] == [
        "Node 1 loads '../../secret.png', which isn't in ComfyUI's input folder",
        "Node 2 loads '../ComfyUI/input/../../x.png', which isn't in ComfyUI's input folder",
    ]


def test_never_attaches_a_link_out_of_its_folder(comfy, tmp_path):
    """Job attachments uploads what a link points to, which could be any file on the disk."""
    secret = touch(tmp_path / "Documents" / "passport.jpg")
    _symlink(comfy["input"] / "fox.jpg", secret)
    _symlink(comfy["input"] / "documents", secret.parent)
    _symlink(comfy["output"] / "render.jpg", secret)
    # A link to another file in the folder is attached under its own name.
    alias = comfy["input"] / "cat.png"
    _symlink(alias, touch(comfy["input"] / "shared" / "cat.png"))
    workflow = {
        "1": load_image("fox.jpg"),
        "2": load_image("documents/passport.jpg"),
        "3": load_image("render.jpg [output]"),
        "4": load_image("cat.png"),
    }
    found = assets(workflow, comfy)
    assert found.filenames == [alias]
    advice = ", so it isn't attached. Add it with Add files… if the job needs it."
    assert found.warnings == [
        "Node 1 loads 'fox.jpg', which links outside ComfyUI's input folder" + advice,
        "Node 2 loads 'documents/passport.jpg', which links outside ComfyUI's input folder"
        + advice,
        "Node 3 loads 'render.jpg [output]', which links outside ComfyUI's output folder" + advice,
    ]


def test_attaches_from_an_input_folder_that_is_a_link(tmp_path):
    """Such as a ComfyUI whose input folder is on another disk."""
    disk = tmp_path / "disk" / "input"
    touch(disk / "fox.png")
    touch(disk / "cats" / "a.png")
    input_dir = tmp_path / "ComfyUI" / "input"
    _symlink(input_dir, disk)
    workflow = {
        "1": load_image("fox.png"),
        "2": node("LoadImageDataSetFromFolder", folder="cats"),
    }
    found = get_local_assets(workflow, input_dir=input_dir, file_inputs=FILE_INPUTS)
    # Attached as the paths ComfyUI uses, which the job's input directory maps.
    cat = input_dir / "cats" / "a.png"
    assert found == LocalAssets(
        [cat, input_dir / "fox.png"], [], folders={input_dir / "cats": [cat]}
    )


def test_folder_loaders_attach_the_files_that_stay_in_the_input_folder(comfy, tmp_path):
    secret = touch(tmp_path / "Documents" / "passport.jpg")
    cats = comfy["input"] / "cats"
    kept = [touch(cats / "a.png"), touch(cats / "a.txt"), touch(cats / "2_cats" / "b.png")]
    shared = touch(comfy["input"] / "shared" / "c.png")
    _symlink(cats / "passport.jpg", secret)
    _symlink(cats / "2_cats" / "documents", secret.parent)
    # A link to a file in the input folder is attached under its own name.
    _symlink(cats / "c.png", shared)
    kept.append(cats / "c.png")
    # Links to folders in the input folder aren't followed, so walking can't loop.
    _symlink(cats / "shared", shared.parent)
    _symlink(cats / "2_cats" / "up", comfy["input"])
    found = assets({"1": node("LoadImageTextDataSetFromFolder", folder="cats")}, comfy)
    # The library is never handed the folder, which it would upload with the links' targets.
    assert found.directories == []
    assert found.filenames == sorted(kept)
    assert found.warnings == [
        (
            "Entries in the folder 'cats' that link outside ComfyUI's input folder aren't "
            "attached: 2_cats/documents, passport.jpg."
        )
    ]


def test_folder_loaders_refuse_a_folder_that_links_out(comfy, tmp_path):
    touch(tmp_path / "Documents" / "passport.jpg")
    _symlink(comfy["input"] / "documents", tmp_path / "Documents")
    found = assets({"7": node("LoadImageDataSetFromFolder", folder="documents")}, comfy)
    assert not found
    assert found.warnings == [
        (
            "Node 7 loads the folder 'documents', which links outside ComfyUI's input folder, so "
            "it isn't attached. Add it with Add folder… if the job needs it."
        )
    ]


def test_folder_loaders_leave_a_huge_folder_to_the_artist(comfy, monkeypatch):
    monkeypatch.setattr("deadline.comfyui_submitter.submit.MAX_FOLDER_FILES", 2)
    for name in ("a.png", "b.png", "c.png"):
        touch(comfy["input"] / "cats" / name)
    found = assets({"1": node("LoadImageDataSetFromFolder", folder="cats")}, comfy)
    assert not found
    assert found.folders == {}
    assert found.warnings == [
        (
            "The folder 'cats' has more than 2 files, so it isn't attached. Add it with Add "
            "folder… if the job needs it."
        )
    ]


def test_folder_loaders_read_a_bounded_number_of_entries_in_all(comfy, monkeypatch):
    """Folders of empty folders, or of links that lead out, have no files to count."""
    monkeypatch.setattr("deadline.comfyui_submitter.submit.MAX_FOLDER_ENTRIES", 5)
    for index in range(4):
        (comfy["input"] / "a_empty" / str(index)).mkdir(parents=True)
    kept = touch(comfy["input"] / "b_one" / "a.png")
    for name in ("a.png", "b.png"):
        touch(comfy["input"] / "c_two" / name)
    workflow = {
        "1": node("LoadImageTextDataSetFromFolder", folder="a_empty"),
        "2": node("LoadVideoDataSetFromFolder", folder="b_one"),
        "3": node("LoadVideoTextDataSetFromFolder", folder="c_two"),
    }
    found = assets(workflow, comfy)
    # The folders are read in name order, and the first two read all five entries.
    assert found.filenames == [kept]
    assert found.folders == {comfy["input"] / "a_empty": [], comfy["input"] / "b_one": [kept]}
    assert found.warnings == [
        (
            "The folder 'c_two' takes the workflow's folders past 5 entries, so it isn't "
            "attached. Add it with Add folder… if the job needs it."
        )
    ]


def test_folders_group_the_files_attached_from_each(comfy):
    """The panel shows each folder as one row. Its files are in filenames too."""
    cats = [touch(comfy["input"] / "cats" / name) for name in ("b.png", "a.png", "2_x/c.png")]
    dogs = touch(comfy["input"] / "dogs" / "d.png")
    fox = touch(comfy["input"] / "fox.png")
    workflow = {
        "1": node("LoadImageDataSetFromFolder", folder="dogs"),
        "2": node("LoadImageTextDataSetFromFolder", folder="./cats/"),
        "3": node("LoadImageDataSetFromFolder", folder="cats"),
        "4": load_image("fox.png"),
    }
    found = assets(workflow, comfy)
    assert found.filenames == sorted([*cats, dogs, fox])
    # By the folder's path in the input folder, once however many loaders read it.
    assert found.folders == {comfy["input"] / "cats": sorted(cats), comfy["input"] / "dogs": [dogs]}
    assert list(found.folders) == [comfy["input"] / "cats", comfy["input"] / "dogs"]
    assert LocalAssets().folders == {}


def test_tolerates_odd_values(comfy):
    workflow = {
        "1": node(a="", b="x" * 5000, c="line\nbreak.png", d="nul\0.png", e=None, f=3, g=[1, 2]),
        "2": "not a node",
        "3": {"class_type": "X"},
        "4": {"class_type": ["X"], "inputs": {"a": "fox.png"}},
    }
    assert not assets(workflow, comfy, {"Node": set("abcdefg"), "X": {"a"}})


def test_deduplicates(comfy):
    image = touch(comfy["input"] / "cat.png")
    workflow = {"1": load_image("cat.png"), "2": load_image("cat.png [input]")}
    assert assets(workflow, comfy).filenames == [image]


def test_reads_comfyuis_own_loaders_without_node_definitions(comfy):
    image = touch(comfy["input"] / "cat.png")
    workflow = {"1": load_image("cat.png"), "2": node("Custom", image="cat.png")}
    found = get_local_assets(workflow, input_dir=comfy["input"])
    assert found.filenames == [image]
    assert found.warnings == [
        (
            "Node 2's image input holds a file path, which isn't attached. Add it with Add "
            "files… if the job needs it."
        )
    ]
    assert CORE_FILE_INPUTS["LoadImage"] == {"image"}


class UploadLoader:
    """A node class whose definition marks its file inputs as ComfyUI's loaders do."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "picture": (["fox.png"], {"image_upload": True}),
                "mode": (["a", "b"],),
                "seed": ("INT", {"default": 0}),
            },
            "optional": {
                # As a V3 node's combo is defined.
                "clip": ("COMBO", {"video_upload": True, "options": []}),
                "sound": ([], {"audio_upload": True}),
                "mesh": ([], {"file_upload": True}),
                "frames": ([], {"animated_image_upload": True}),
                "capture": ("WEBCAM", {}),
                "note": ("STRING", {"multiline": True}),
                "unset": ([], {"image_upload": False}),
            },
            "hidden": {"prompt": "PROMPT"},
        }


UPLOAD_INPUTS = {"picture", "clip", "sound", "mesh", "frames", "capture"}


class TextNode:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"text": ("STRING", {"multiline": True})}}


class BrokenNode:
    @classmethod
    def INPUT_TYPES(cls):
        raise RuntimeError("its folder is missing")


def test_node_file_inputs_reads_upload_and_capture_widgets():
    assert node_file_inputs(UploadLoader) == UPLOAD_INPUTS
    assert node_file_inputs(TextNode) == frozenset()


@pytest.mark.parametrize(
    "node_class",
    [
        None,
        BrokenNode,
        types.SimpleNamespace(),
        types.SimpleNamespace(INPUT_TYPES=lambda: None),
        types.SimpleNamespace(INPUT_TYPES=lambda: {"required": ["image"]}),
        types.SimpleNamespace(INPUT_TYPES=lambda: {"required": {"image": "IMAGE", 3: ([], {})}}),
    ],
)
def test_node_file_inputs_tolerates_definitions_it_cant_read(node_class):
    assert node_file_inputs(node_class) == frozenset()


def test_workflow_file_inputs_finds_each_node_types_file_inputs(comfy, caplog):
    image = touch(comfy["input"] / "fox.png")
    touch(comfy["input"] / "cat.png")
    workflow = {
        "1": node("UploadLoader", picture="fox.png", note="cat.png"),
        "2": node("TextNode", text="cat.png"),
        "3": node("BrokenNode", image="cat.png"),
        "4": node("Missing", image="cat.png"),
        "5": "not a node",
    }
    node_classes = {"UploadLoader": UploadLoader, "TextNode": TextNode, "BrokenNode": BrokenNode}
    file_inputs = workflow_file_inputs(workflow, node_classes)
    assert file_inputs == {"UploadLoader": UPLOAD_INPUTS}
    # Its other combo, with its choices. An upload widget's value needn't be one of its choices.
    loader = file_inputs["UploadLoader"]
    assert isinstance(loader, FileInputs) and loader.choices == {"mode": {"a", "b"}}
    assert "Couldn't read the inputs of node BrokenNode: its folder is missing" in caplog.text
    found = assets(workflow, comfy, file_inputs)
    assert found.filenames == [image]
    assert found.warnings == [
        (
            "These inputs hold file paths, which aren't attached: node 1's note, node 2's "
            "text, node 3's image, node 4's image. Add the files with Add files… if the job "
            "needs them."
        )
    ]


class VideoLoader:
    """A custom loader, such as Video Helper Suite's, that adds its upload button in JavaScript."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"video": (["clip.mp4", "other.mp4"],), "force_rate": ("FLOAT", {})},
            # As a V3 node's combo is defined.
            "optional": {"mesh": ("COMBO", {"options": ["3d/scan.splat", "none"]})},
        }


class Unused:
    @classmethod
    def INPUT_TYPES(cls):
        raise AssertionError("A node type the workflow doesn't use is never read.")


def video_assets(workflow, comfy):
    classes = {"VideoLoader": VideoLoader, "Unused": Unused}
    return assets(workflow, comfy, workflow_file_inputs(workflow, classes))


def test_attaches_a_combos_value_when_its_one_of_the_choices(comfy):
    clip = touch(comfy["input"] / "clip.mp4")
    scan = touch(comfy["input"] / "3d" / "scan.splat")
    touch(comfy["input"] / "third.mp4")
    workflow = {
        "1": node("VideoLoader", video="clip.mp4", mesh="3d/scan.splat"),
        # Not one of the choices, so not a file, even though the input folder has it.
        "2": node("VideoLoader", video="third.mp4", mesh="none", force_rate="0"),
        "3": node("VideoLoader", video="other.mp4"),
    }
    found = video_assets(workflow, comfy)
    assert found.filenames == [scan, clip]
    # A value ComfyUI would refuse holds a path, which the artist is told isn't attached.
    assert found.warnings == [
        (
            "Node 2's video input holds a file path, which isn't attached. Add it with Add "
            "files… if the job needs it."
        )
    ]


def test_a_combos_value_stays_in_comfyuis_folders(comfy, tmp_path):
    """A choice that leads out of the input folder isn't attached, as a file input's isn't."""

    class Outward:
        @classmethod
        def INPUT_TYPES(cls):
            choices = ["../secret.mp4", "/etc/hosts", "link.mp4", "render.mp4 [output]"]
            return {"required": {"video": (choices,)}}

    touch(comfy["input"].parent / "secret.mp4")
    _symlink(comfy["input"] / "link.mp4", touch(tmp_path / "home" / "clip.mp4"))
    render = touch(comfy["output"] / "render.mp4")
    values = ["../secret.mp4", "/etc/hosts", "link.mp4", "render.mp4 [output]"]
    workflow = {str(n): node("Outward", video=value) for n, value in enumerate(values)}
    found = assets(workflow, comfy, workflow_file_inputs(workflow, {"Outward": Outward}))
    assert found.filenames == [render]
    assert [warning.split("', which ")[1].split(".")[0] for warning in found.warnings] == [
        "isn't in ComfyUI's input folder, so it isn't attached",
        "is an absolute path, so it isn't attached automatically",
        "links outside ComfyUI's input folder, so it isn't attached",
    ]


def test_a_combo_with_choices_that_arent_strings_isnt_a_file_input():
    class Numbers:
        @classmethod
        def INPUT_TYPES(cls):
            return {
                "required": {
                    "scale": ([1, 2, 4],),
                    "mixed": (["fox.png", 3],),
                    "empty": ([],),
                    "tuple": (("fox.png",),),
                    "v3": ("COMBO", {"options": "fox.png"}),
                }
            }

    assert node_file_inputs(Numbers).choices == {}


@pytest.mark.parametrize(
    "value",
    [
        "/home/me/clips/run.mp4",
        r"C:\Users\me\clips",
        r"\\studio\share\plates",
        "~/plates",
        "/mnt/plates",
        "clips/run.mpg",
        "scan.splat",
        "run.mp4 [input]",
    ],
)
def test_a_text_input_that_holds_a_file_path_gets_a_warning(comfy, value, monkeypatch):
    touch(comfy["input"] / "clips" / "run.mpg")
    checked: list[Path] = []

    def is_file(self: Path) -> bool:
        checked.append(self)
        return True

    monkeypatch.setattr(Path, "is_file", is_file)
    found = assets({"12": node("VHS_LoadVideoPath", video=value)}, comfy)
    assert not found
    assert found.warnings == [
        (
            "Node 12's video input holds a file path, which isn't attached. Add it with Add "
            "files… if the job needs it."
        )
    ]
    # The disk isn't checked.
    assert checked == []


@pytest.mark.parametrize(
    "value",
    [
        "https://example.test/clip.mp4",
        "s3://bucket/clip.mp4",
        "sd/v1-5.safetensors",
        r"C:\models\lora.pt",
        "renders/shot",
        "/imagine a fox",
        "a fox, 1/2 lit",
        "a fox\non clip.mp4",
        "/",
        "",
    ],
)
def test_text_that_isnt_a_media_path_gets_no_warning(comfy, value):
    """Model discovery finds models, a node downloads a URL, and the rest is text."""
    assert assets({"1": node("Text", text=value)}, comfy).warnings == []


def test_the_warning_about_paths_stays_short(comfy):
    workflow = {str(n): node("VHS_LoadVideoPath", video=f"/clips/{n}.mp4") for n in range(1000)}
    [warning] = assets(workflow, comfy).warnings
    assert warning == (
        "These inputs hold file paths, which aren't attached: node 0's video, node 1's video, "
        "node 2's video, node 3's video, node 4's video, and 995 more. Add the files with Add "
        "files… if the job needs them."
    )


def test_asset_references_yaml_format(tmp_path):
    assets = LocalAssets(
        [tmp_path / "a b.png", tmp_path / 'q"uote: é.ckpt'], [tmp_path / "models" / "dir"]
    )
    path = write_asset_references(assets, tmp_path / "asset_references.yaml")
    assert yaml.safe_load(path.read_text(encoding="utf-8")) == {
        "assetReferences": {
            "inputs": {
                "filenames": [str(p) for p in assets.filenames],
                "directories": [str(tmp_path / "models" / "dir")],
            },
            "outputs": {"directories": []},
            "referencedPaths": [],
        }
    }


def test_find_local_model_searches_registered_directories(comfy, tmp_path):
    extra = tmp_path / "extra" / "vae"
    expected = touch(extra / "nested" / "ae.safetensors")
    touch(comfy["checkpoints"] / "ae.safetensors")
    folders = {
        "vae": ([str(comfy["checkpoints"]), str(extra)], {".safetensors"}),
    }
    assert find_local_model(folders, "vae", "nested/ae.safetensors") == expected
    assert find_local_model(folders, "vae", "../secret.safetensors") is None
    assert find_local_model(folders, "loras", "ae.safetensors") is None


def test_find_workflow_local_models_skips_missing_files(comfy, caplog):
    path = touch(comfy["checkpoints"] / "custom.safetensors")
    folders = {"checkpoints": ([str(comfy["checkpoints"])], {".safetensors"})}
    ui = {
        "nodes": [
            {
                "properties": {
                    "models": [
                        {"directory": "checkpoints", "name": "custom.safetensors"},
                        {"directory": "checkpoints", "name": "gone.safetensors"},
                    ]
                }
            }
        ]
    }
    api = {
        "1": {
            "inputs": {"ckpt_name": "custom.safetensors", "lora_name": "gone.safetensors"},
        }
    }
    found, directories = find_workflow_local_models(ui, api, folders)
    assert found == {"checkpoints/custom.safetensors": path}
    assert directories == {"checkpoints/custom.safetensors": "checkpoints"}
    assert "gone.safetensors" in caplog.text


def test_stage_local_models_skips_a_file_that_cannot_be_placed(comfy, tmp_path, monkeypatch):
    kept = touch(comfy["checkpoints"] / "kept.safetensors")
    dropped = touch(comfy["loras"] / "dropped.safetensors")

    copy_file = shutil.copy2

    def fail_link(source, target):
        raise OSError("link")

    def fail_copy(source, target):
        if Path(source).name == "dropped.safetensors":
            raise OSError("disk full")
        copy_file(source, target)

    monkeypatch.setattr("deadline.comfyui_submitter.get_local_assets.os.link", fail_link)
    monkeypatch.setattr("deadline.comfyui_submitter.get_local_assets.shutil.copy2", fail_copy)
    dest = tmp_path / "local_models"
    staged = stage_local_models(
        {"checkpoints/kept.safetensors": kept, "loras/dropped.safetensors": dropped},
        {"checkpoints/kept.safetensors": "checkpoints", "loras/dropped.safetensors": "loras"},
        dest,
    )
    assert staged == {"checkpoints/kept.safetensors": dest / "checkpoints" / "kept.safetensors"}
    assert not (dest / "loras" / "dropped.safetensors").exists()


def test_stage_local_models_uses_comfy_folder_layout(comfy, tmp_path):
    source = touch(comfy["checkpoints"] / "nested" / "custom.safetensors")
    secret = touch(tmp_path / "secret.safetensors")
    dest = tmp_path / "local_models"
    staged = stage_local_models(
        {
            "checkpoints/nested/custom.safetensors": source,
            "checkpoints/../../secret.safetensors": secret,
        },
        {
            "checkpoints/nested/custom.safetensors": "checkpoints",
            "checkpoints/../../secret.safetensors": "checkpoints",
        },
        dest,
    )
    expected = dest / "checkpoints" / "nested" / "custom.safetensors"
    assert staged == {"checkpoints/nested/custom.safetensors": expected}
    assert expected.read_bytes() == source.read_bytes()
    assert expected.stat().st_ino == source.stat().st_ino
    assert not (dest / "checkpoints" / "secret.safetensors").exists()


def test_stage_local_node_packs_copies_the_pack_code(comfy, tmp_path):
    pack = comfy["custom_nodes"] / "studio-nodes"
    init = touch(pack / "__init__.py")
    touch(pack / "nodes" / "resize.py")
    touch(pack / "requirements.txt")
    for skipped in (
        ".git/HEAD",
        "__pycache__/x.pyc",
        "nodes/old.pyc",
        ".venv/lib/x.py",
        "node_modules/pkg/index.js",
    ):
        touch(pack / skipped)
    touch(pack / ".venv" / "pyvenv.cfg")
    dest = tmp_path / "local_nodes"
    staged = stage_local_node_packs({"studio-nodes": pack}, dest)
    assert staged == {"studio-nodes": dest / "studio-nodes"}
    files = sorted(p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file())
    assert files == [
        "studio-nodes/__init__.py",
        "studio-nodes/nodes/resize.py",
        "studio-nodes/requirements.txt",
    ]
    assert (dest / "studio-nodes" / "__init__.py").stat().st_ino == init.stat().st_ino


def test_stage_local_node_packs_links_a_single_file_node(comfy, tmp_path):
    source = touch(comfy["custom_nodes"] / "single.py")
    dest = tmp_path / "local_nodes"
    staged = stage_local_node_packs({"single.py": source}, dest)
    assert staged == {"single.py": dest / "single.py"}
    assert (dest / "single.py").stat().st_ino == source.stat().st_ino


def test_stage_local_node_packs_refuses_unsafe_names_and_missing_folders(comfy, tmp_path):
    pack = comfy["custom_nodes"] / "pack"
    touch(pack / "__init__.py")
    script = touch(comfy["custom_nodes"] / "single.py")
    notes = touch(comfy["custom_nodes"] / "notes.txt")
    dest = tmp_path / "local_nodes"
    staged = stage_local_node_packs(
        {
            "..": pack,
            "a/b": pack,
            "": pack,
            "gone": comfy["custom_nodes"] / "gone",
            "renamed.py": script,  # The key must be the file's own name.
            "notes.txt": notes,  # Only .py files are attached.
        },
        dest,
    )
    assert staged == {}
    assert not dest.exists()


def test_stage_local_node_packs_skips_a_pack_that_cannot_be_copied(comfy, tmp_path, monkeypatch):
    kept = comfy["custom_nodes"] / "kept"
    touch(kept / "__init__.py")
    dropped = comfy["custom_nodes"] / "dropped"
    touch(dropped / "__init__.py")
    copy_tree = shutil.copytree

    def fail_copy(source, target, **kwargs):
        if Path(source).name == "dropped":
            raise OSError("disk full")
        return copy_tree(source, target, **kwargs)

    monkeypatch.setattr("deadline.comfyui_submitter.get_local_assets.shutil.copytree", fail_copy)
    dest = tmp_path / "local_nodes"
    staged = stage_local_node_packs({"kept": kept, "dropped": dropped}, dest)
    assert staged == {"kept": dest / "kept"}
    assert not (dest / "dropped").exists()


def test_find_workflow_local_models_reads_extensions_under_nodes(tmp_path):
    checkpoints = tmp_path / "checkpoints"
    folders = {"checkpoints": ([str(checkpoints)], set[str]())}
    names = [f"m{extension}" for extension in MODEL_EXTENSIONS]
    for name in names:
        touch(checkpoints / name)
    touch(checkpoints / "photo.png")
    ui = {
        "nodes": [
            {
                "type": "CheckpointLoaderSimple",
                "properties": {
                    "models": [{"directory": "checkpoints", "name": name} for name in names]
                },
                "widgets_values": [*names, "photo.png"],
            }
        ]
    }
    api = {"1": {"inputs": {name: name for name in [*names, "photo.png"]}}}
    found, directories = find_workflow_local_models(ui, api, folders)
    assert found == {f"checkpoints/{name}": checkpoints / name for name in names}
    assert directories == {f"checkpoints/{name}": "checkpoints" for name in names}


def test_model_folders_read_each_subgraph_once(tmp_path, monkeypatch):
    """Many instances of a large subgraph used to read all of it again for every file name."""
    from deadline.comfyui_submitter import get_local_assets

    model = touch(tmp_path / "checkpoints" / "sd.safetensors")
    folders = {"checkpoints": ([str(model.parent)], {".safetensors"})}
    loader = {
        "type": "CheckpointLoaderSimple",
        "inputs": [{"name": "ckpt_name", "widget": {"name": "ckpt_name"}, "link": 1}],
        "properties": {"models": [{"name": "sd.safetensors", "directory": "checkpoints"}]},
    }
    padding = [
        {"type": "Note", "inputs": [{"name": f"x{i}", "link": 10_000 + i}]} for i in range(500)
    ]
    subgraph = {
        "id": "sg",
        "inputs": [{"name": "ckpt_name", "linkIds": [1, *range(2, 2000)]}],
        "nodes": [*padding, loader],
    }
    instance = {
        "type": "sg",
        "inputs": [{"name": "ckpt_name", "widget": {"name": "ckpt_name"}}],
        "widgets_values": ["sd.safetensors"],
    }
    ui = {"nodes": [instance] * 200, "definitions": {"subgraphs": [subgraph]}}
    api = {"1": {"inputs": {"ckpt_name": "sd.safetensors"}}}
    calls = []
    node_models = get_local_assets._node_models

    def counted(node):
        calls.append(1)
        return node_models(node)

    monkeypatch.setattr(get_local_assets, "_node_models", counted)
    found, _ = find_workflow_local_models(ui, api, folders)
    assert found == {"checkpoints/sd.safetensors": model}
    # The subgraph's 501 inner nodes once, and each of the 200 instances once.
    assert len(calls) <= 501 + 200


def test_find_workflow_local_models_reads_properties_on_a_node_inside_a_subgraph(tmp_path):
    """A subgraph node's properties name the folder. A URL there doesn't stop it being staged."""
    checkpoint = touch(tmp_path / "checkpoints" / "sd.safetensors")
    kept = touch(tmp_path / "loras" / "style.safetensors")
    folders = {
        "checkpoints": ([str(checkpoint.parent)], {".safetensors"}),
        "loras": ([str(kept.parent)], {".safetensors"}),
    }
    ui = {
        "nodes": [
            {
                "type": "sg",
                "properties": {"cnr_id": "comfy-core", "ver": "0.3.64"},
                "inputs": [
                    {"name": "ckpt_name", "widget": {"name": "ckpt_name"}},
                    {"name": "lora_name", "widget": {"name": "lora_name"}},
                ],
                "widgets_values_named": {
                    "ckpt_name": "sd.safetensors",
                    "lora_name": "style.safetensors",
                },
            }
        ],
        "definitions": {
            "subgraphs": [
                {
                    "id": "sg",
                    "inputs": [
                        {"name": "ckpt_name", "linkIds": [1]},
                        {"name": "lora_name", "linkIds": [2]},
                    ],
                    "nodes": [
                        {
                            "type": "CheckpointLoaderSimple",
                            "inputs": [
                                {
                                    "name": "ckpt_name",
                                    "widget": {"name": "ckpt_name"},
                                    "link": 1,
                                }
                            ],
                            "properties": {
                                "models": [
                                    {
                                        "directory": "checkpoints",
                                        "name": "sd.safetensors",
                                        "url": "https://x.test/sd.safetensors",
                                    }
                                ]
                            },
                        },
                        {
                            "type": "LoraLoader",
                            "inputs": [
                                {"name": "lora_name", "widget": {"name": "lora_name"}, "link": 2}
                            ],
                            "properties": {
                                "models": [{"directory": "loras", "name": "style.safetensors"}]
                            },
                        },
                    ],
                }
            ]
        },
    }
    api = {
        "1": {"inputs": {"ckpt_name": "sd.safetensors"}},
        "2": {"inputs": {"lora_name": "style.safetensors"}},
    }
    found, directories = find_workflow_local_models(ui, api, folders)
    assert found == {"checkpoints/sd.safetensors": checkpoint, "loras/style.safetensors": kept}
    assert directories == {
        "checkpoints/sd.safetensors": "checkpoints",
        "loras/style.safetensors": "loras",
    }
    dest = tmp_path / "local_models"
    staged = stage_local_models(found, directories, dest)
    assert staged == {
        "checkpoints/sd.safetensors": dest / "checkpoints" / "sd.safetensors",
        "loras/style.safetensors": dest / "loras" / "style.safetensors",
    }


def test_find_workflow_local_models_searches_registered_folders_without_a_directory(tmp_path):
    path = touch(tmp_path / "loras" / "style.pt")
    other = touch(tmp_path / "checkpoints" / "other.ckpt")
    folders = {
        "checkpoints": ([str(tmp_path / "checkpoints")], set[str]()),
        "loras": ([str(path.parent)], set[str]()),
    }
    # other.ckpt is only an API input. models_without_links still counts it, so it is attached.
    ui = {"nodes": [{"widgets_values": ["style.pt", "notes.txt"]}]}
    api = {"1": {"inputs": {"lora_name": "style.pt", "ckpt_name": "other.ckpt"}}}
    found, directories = find_workflow_local_models(ui, api, folders)
    assert found == {"checkpoints/other.ckpt": other, "loras/style.pt": path}
    assert directories == {"checkpoints/other.ckpt": "checkpoints", "loras/style.pt": "loras"}


@pytest.mark.parametrize("declared", [None, "custom_nodes"])
def test_find_workflow_local_models_never_attaches_files_from_custom_nodes(tmp_path, declared):
    """A pack's cache or settings file isn't a model, even when a workflow names it as one."""
    touch(tmp_path / "custom_nodes" / "SomePack" / "cache" / "session.pkl")
    folders = {
        "checkpoints": ([str(tmp_path / "checkpoints")], set[str]()),
        "custom_nodes": ([str(tmp_path / "custom_nodes")], set[str]()),
    }
    name = "SomePack/cache/session.pkl"
    models = [{"directory": declared, "name": name}] if declared else []
    ui = {"nodes": [{"properties": {"models": models}, "widgets_values": [name]}]}
    api = {"1": {"inputs": {"ckpt_name": name}}}
    assert find_workflow_local_models(ui, api, folders) == ({}, {})


@pytest.mark.parametrize(
    ("hint", "folder"), [("clip", "text_encoders"), ("unet", "diffusion_models")]
)
def test_find_workflow_local_models_maps_legacy_folder_names(tmp_path, hint, folder):
    """ComfyUI loads clip and unet models from text_encoders and diffusion_models."""
    path = touch(tmp_path / folder / "m.safetensors")
    folders = {folder: ([str(path.parent)], set[str]())}
    ui = {"nodes": [{"properties": {"models": [{"directory": hint, "name": "m.safetensors"}]}}]}
    api = {"1": {"inputs": {"clip_name": "m.safetensors"}}}
    assert find_workflow_local_models(ui, api, folders) == (
        {f"{folder}/m.safetensors": path},
        {f"{folder}/m.safetensors": folder},
    )


def test_find_workflow_local_models_trusts_the_folder_a_loader_declares(tmp_path, caplog):
    """The worker's loader only reads its folder, so a file elsewhere wouldn't help it."""
    touch(tmp_path / "vae" / "m.safetensors")
    folders = {
        "checkpoints": ([str(tmp_path / "checkpoints")], set[str]()),
        "vae": ([str(tmp_path / "vae")], set[str]()),
    }
    ui = {
        "nodes": [
            {"properties": {"models": [{"directory": "checkpoints", "name": "m.safetensors"}]}}
        ]
    }
    api = {"1": {"inputs": {"ckpt_name": "m.safetensors"}}}
    assert find_workflow_local_models(ui, api, folders) == ({}, {})
    assert "m.safetensors" in caplog.text


@pytest.mark.parametrize("hint", [("checkpoints", False), ("my_models", True)])
def test_find_workflow_local_models_searches_every_folder_when_an_unsure_hint_misses(
    tmp_path, hint
):
    """A guess from a subgraph, or a folder ComfyUI doesn't register, doesn't hide a model."""
    path = touch(tmp_path / "vae" / "m.safetensors")
    folders = {
        "checkpoints": ([str(tmp_path / "checkpoints")], set[str]()),
        "vae": ([str(path.parent)], set[str]()),
    }
    assert _search_local_models(folders, "m.safetensors", [hint]) == [(path, "vae")]


# rgthree's Power Lora Loader, as ComfyUI on Windows saves it. Its widgets hold each LoRA in a dict.
def _power_lora_loader(node_id: int, *loras: dict) -> dict:
    return {
        "id": node_id,
        "type": "Power Lora Loader (rgthree)",
        "mode": 0,
        "properties": {"cnr_id": "rgthree-comfy", "Show Strengths": "Single Strength"},
        "widgets_values": [{}, {"type": "PowerLoraLoaderHeaderWidget"}, *loras, {}, ""],
    }


def test_find_workflow_local_models_attaches_models_in_nested_inputs(tmp_path):
    """
    Each LoRA that Power Lora Loader loads is attached under the name the job's workflow gives
    it on Windows. A LoRA that's switched off isn't loaded on the worker, so it isn't attached.
    """
    lora = touch(tmp_path / "loras" / "krea2" / "turbo.safetensors")
    touch(tmp_path / "loras" / "krea2" / "off.safetensors")
    folders = {
        "checkpoints": ([str(tmp_path / "checkpoints")], {".safetensors"}),
        "loras": ([str(tmp_path / "loras")], {".safetensors"}),
    }
    api = {
        "25": node(
            "Power Lora Loader (rgthree)",
            PowerLoraLoaderHeaderWidget={"type": "PowerLoraLoaderHeaderWidget"},
            lora_1={"on": True, "lora": "krea2\\turbo.safetensors", "strength": 1},
            lora_2={"on": False, "lora": "krea2\\off.safetensors", "strength": 1},
            model=["4", 0],
        )
    }
    assert find_workflow_local_models({}, api, folders) == (
        {"loras/krea2/turbo.safetensors": lora},
        {"loras/krea2/turbo.safetensors": "loras"},
    )


def test_find_workflow_local_models_reads_the_folder_declared_for_a_nested_name(tmp_path):
    """
    The folder that the UI node declares for a LoRA in its widgets is the one searched, as for a
    top-level name, so a file of the same name in another folder isn't attached too.
    """
    lora = touch(tmp_path / "loras" / "krea2" / "turbo.safetensors")
    touch(tmp_path / "checkpoints" / "krea2" / "turbo.safetensors")
    folders = {
        "checkpoints": ([str(tmp_path / "checkpoints")], {".safetensors"}),
        "loras": ([str(tmp_path / "loras")], {".safetensors"}),
    }
    on = {"on": True, "lora": "krea2\\turbo.safetensors", "strength": 1}
    api = {"25": node("Power Lora Loader (rgthree)", lora_1=on, model=["4", 0])}
    # Without a folder, every folder is searched.
    assert sorted(find_workflow_local_models({}, api, folders)[0]) == [
        "checkpoints/krea2/turbo.safetensors",
        "loras/krea2/turbo.safetensors",
    ]
    ui_node = _power_lora_loader(25, on)
    ui_node["properties"]["models"] = [
        {
            "name": "krea2\\turbo.safetensors",
            "url": "https://example.com/krea2/turbo.safetensors",
            "directory": "loras",
        }
    ]
    assert find_workflow_local_models({"nodes": [ui_node]}, api, folders) == (
        {"loras/krea2/turbo.safetensors": lora},
        {"loras/krea2/turbo.safetensors": "loras"},
    )


def test_find_workflow_local_models_attaches_onnx_models(tmp_path):
    """Impact Pack's ONNXDetectorProvider lists the onnx folder type, which it registers for .onnx."""
    model = touch(tmp_path / "onnx" / "yolov8n-face-lindevs.onnx")
    folders = {
        "checkpoints": ([str(tmp_path / "checkpoints")], {".safetensors"}),
        "onnx": ([str(model.parent)], {".onnx"}),
    }
    api = {"1": node("ONNXDetectorProvider", model_name="yolov8n-face-lindevs.onnx")}
    assert find_workflow_local_models({}, api, folders) == (
        {"onnx/yolov8n-face-lindevs.onnx": model},
        {"onnx/yolov8n-face-lindevs.onnx": "onnx"},
    )


class DWPreprocessor:
    """As comfyui_controlnet_aux's DWPose Estimator offers its models: names it downloads."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"image": ("IMAGE",)},
            "optional": {
                "bbox_detector": (["None", "yolox_l.torchscript.pt", "yolox_l.onnx"], {}),
                "pose_estimator": (["dw-ll_ucoco_384_bs5.torchscript.pt", "dw-ll_ucoco.onnx"], {}),
            },
        }


class DownloadAndLoadSAM2Model:
    """As segment-anything-2's loader offers its models: names it downloads into models/sam2."""

    @classmethod
    def INPUT_TYPES(cls):
        choices = ["sam2_hiera_base_plus.safetensors", "sam2_hiera_small.safetensors"]
        return {"required": {"model": (choices,), "precision": (["fp16", "bf16"],)}}


def _folder_loader(*files: str) -> type:
    """A loader that lists its model folder's files, as CheckpointLoaderSimple does."""
    return type(
        "Loader",
        (),
        {"INPUT_TYPES": classmethod(lambda cls: {"required": {"name": (list(files),)}})},
    )


def test_pack_provided_models_are_fixed_choices_that_no_model_folder_has(tmp_path):
    """
    DWPose Estimator and the SAM2 loader download their models where the submitter doesn't find
    them as models, so their names are the packs' own. A checkpoint that this machine doesn't have
    isn't one of its loader's choices, so it isn't.
    """
    annotators = tmp_path / "custom_nodes" / "comfyui_controlnet_aux" / "ckpts"
    # Where a local run leaves them: by repository in controlnet_aux's annotators folder type,
    # which is in the pack, and in models/sam2, which isn't a folder type.
    touch(
        annotators / "hr16" / "DWPose-TorchScript-BatchSize5" / "dw-ll_ucoco_384_bs5.torchscript.pt"
    )
    touch(annotators / "yzd-v" / "DWPose" / "yolox_l.onnx")
    touch(tmp_path / "models" / "sam2" / "sam2_hiera_small.safetensors")
    folders = {
        "checkpoints": ([str(tmp_path / "models" / "checkpoints")], {".safetensors"}),
        "onnx": ([str(tmp_path / "models" / "onnx")], {".onnx"}),
        "annotators": ([str(annotators)], set[str]()),
        "custom_nodes": ([str(tmp_path / "custom_nodes")], set[str]()),
    }
    touch(tmp_path / "models" / "checkpoints" / "other.safetensors")
    api = {
        "28": node(
            "DWPreprocessor",
            image=["1", 0],
            bbox_detector="yolox_l.onnx",
            pose_estimator="dw-ll_ucoco_384_bs5.torchscript.pt",
        ),
        "106": node(
            "DownloadAndLoadSAM2Model", model="sam2_hiera_small.safetensors", precision="fp16"
        ),
        "4": node("CheckpointLoaderSimple", name="gone.safetensors"),
    }
    classes = {
        "DWPreprocessor": DWPreprocessor,
        "DownloadAndLoadSAM2Model": DownloadAndLoadSAM2Model,
        "CheckpointLoaderSimple": _folder_loader("other.safetensors"),
    }
    # models/sam2 is a folder the loader could list, but it has only 1 of its choices.
    listed = listing_folders(tmp_path / "models", folders)
    assert tmp_path / "models" / "sam2" in listed
    found = pack_provided_models(api, workflow_file_inputs(api, classes), folders, listed)
    assert found.provided == {
        "dw-ll_ucoco_384_bs5.torchscript.pt",
        "sam2_hiera_small.safetensors",
        "yolox_l.onnx",
    }
    assert found.unregistered == {}
    # Nor are they attached: the job doesn't need them.
    assert find_workflow_local_models({}, api, folders) == ({}, {})


def test_a_fixed_choice_that_a_model_folder_has_is_attached(tmp_path):
    """
    The file in the model folder is attached, as any model is, so it isn't one that only the
    pack provides. Without a file there, it's in custom_nodes, which doesn't count.
    """
    model = touch(tmp_path / "onnx" / "yolox_l.onnx")
    touch(tmp_path / "custom_nodes" / "yolox_l.onnx")
    folders = {
        "onnx": ([str(model.parent)], {".onnx"}),
        "custom_nodes": ([str(tmp_path / "custom_nodes")], set[str]()),
    }
    api = {"28": node("DWPreprocessor", bbox_detector="yolox_l.onnx")}
    file_inputs = workflow_file_inputs(api, {"DWPreprocessor": DWPreprocessor})
    assert pack_provided_models(api, file_inputs, folders).provided == set()
    assert find_workflow_local_models({}, api, folders) == (
        {"onnx/yolox_l.onnx": model},
        {"onnx/yolox_l.onnx": "onnx"},
    )
    del folders["onnx"]
    assert pack_provided_models(api, file_inputs, folders).provided == {"yolox_l.onnx"}


def test_a_model_named_outside_its_nodes_choices_isnt_the_packs(tmp_path):
    """
    Only an input's whole value can be one of its choices. Wherever else the workflow names the
    same model, it's loaded as any other, so it isn't the pack's.
    """
    folders = {"onnx": ([str(tmp_path / "onnx")], {".onnx"})}
    classes = {
        "DWPreprocessor": DWPreprocessor,
        "DownloadAndLoadSAM2Model": DownloadAndLoadSAM2Model,
    }
    api = {
        "28": node(
            "DWPreprocessor",
            bbox_detector="yolox_l.onnx",
            # Another input's choice, and one in a dict.
            pose_estimator="yolox_l.torchscript.pt",
            extra={"model": "dw-ll_ucoco.onnx"},
        ),
        "29": node("DWPreprocessor", pose_estimator="dw-ll_ucoco.onnx"),
        # A node with no definition here, which names the same model.
        "30": node("StudioDetector", model="yolox_l.onnx"),
        # One of the choices, written with other capitals, which ComfyUI refuses.
        "106": node("DownloadAndLoadSAM2Model", model="SAM2_hiera_small.safetensors"),
    }
    assert pack_provided_models(api, workflow_file_inputs(api, classes), folders).provided == set()
    # Without the StudioDetector, yolox_l.onnx is the pack's, and dw-ll_ucoco.onnx isn't.
    del api["30"]
    assert pack_provided_models(api, workflow_file_inputs(api, classes), folders).provided == {
        "yolox_l.onnx"
    }


@pytest.mark.parametrize(
    "file_inputs",
    [{}, {"DWPreprocessor": frozenset()}, {"DWPreprocessor": FileInputs()}],
    ids=["none", "plain", "no-choices"],
)
def test_nodes_without_choices_name_no_pack_models(tmp_path, file_inputs):
    """Without the node's definition, such as outside ComfyUI, every model gets its warning."""
    api = {
        "28": node("DWPreprocessor", bbox_detector="yolox_l.onnx"),
        "29": None,
        "30": {"class_type": ["DWPreprocessor"], "inputs": {"bbox_detector": "yolox_l.onnx"}},
        "31": {"class_type": "DWPreprocessor", "inputs": None},
    }
    assert pack_provided_models(api, file_inputs, {}).provided == set()
    assert pack_provided_models(None, file_inputs, {}).provided == set()


def test_models_a_node_lists_from_another_folder_arent_the_packs(tmp_path):
    """
    comfy_mtb's face restoration loader lists models/face_restore, which isn't a folder type
    unless extra_model_paths.yaml adds it (nodes/faceenhance.py:22-75, utils.py:936-961), and its
    face swap loader lists models/insightface (faceswap.py:56-75). The job can't attach their
    models, and the workers' folders are empty. Each keeps a warning, with the folder.
    """
    face_restore = tmp_path / "models" / "face_restore"
    insightface = tmp_path / "models" / "insightface"
    touch(face_restore / "GFPGANv1.4.pth")
    touch(face_restore / "codeformer.pth")
    touch(insightface / "inswapper_128.onnx")
    folders = {"checkpoints": ([str(tmp_path / "models" / "checkpoints")], {".safetensors"})}
    touch(tmp_path / "models" / "checkpoints" / "m.safetensors")
    api = {
        "5": node("MTB_LoadFaceEnhanceModel", name="GFPGANv1.4.pth"),
        "6": node("MTB_LoadFaceSwapModel", name="inswapper_128.onnx"),
    }
    classes = {
        "MTB_LoadFaceEnhanceModel": _folder_loader("GFPGANv1.4.pth", "codeformer.pth"),
        "MTB_LoadFaceSwapModel": _folder_loader("inswapper_128.onnx"),
    }
    file_inputs = workflow_file_inputs(api, classes)
    listed = listing_folders(tmp_path / "models", folders)
    # models/checkpoints is a folder type's, so it isn't one of them.
    assert listed == [face_restore, insightface]
    found = pack_provided_models(api, file_inputs, folders, listed)
    assert found.provided == set()
    assert found.unregistered == {
        "GFPGANv1.4.pth": face_restore,
        "inswapper_128.onnx": insightface,
    }
    # When the node's other choice isn't there, it doesn't list the folder.
    (face_restore / "codeformer.pth").unlink()
    found = pack_provided_models(api, file_inputs, folders, listed)
    assert found.provided == {"GFPGANv1.4.pth"}


def test_models_a_node_lists_from_the_input_folder_are_input_files(tmp_path):
    """
    Impact's ImageReceiver lists every file in the input folder (impact_pack.py:2449), so a
    model file there is one of its choices. get_local_assets attaches it as an input file, so
    the input folder isn't one of the folders that a node lists models from, which would warn
    that the job can't attach it.
    """
    face = touch(tmp_path / "input" / "face.onnx")
    touch(tmp_path / "input" / "fox.png")
    receiver = type(
        "ImageReceiver",
        (),
        {
            "INPUT_TYPES": classmethod(
                lambda cls: {"required": {"image": (["face.onnx", "fox.png"],)}}
            )
        },
    )
    api = {"5": node("ImageReceiver", image="face.onnx")}
    file_inputs = workflow_file_inputs(api, {"ImageReceiver": receiver})
    found = pack_provided_models(api, file_inputs, {}, listing_folders(tmp_path / "models", {}))
    assert found.unregistered == {}
    assert input_file_models(api, file_inputs, input_dir=tmp_path / "input") == {"face.onnx"}
    attached = get_local_assets(api, input_dir=tmp_path / "input", file_inputs=file_inputs)
    assert attached.filenames == [face]


def test_a_choice_named_with_its_folder_in_front_is_in_that_model_folder(tmp_path):
    """
    Impact Subpack lists bbox/face_yolov8m.pt from ultralytics_bbox, which can be a folder of its
    own on other storage, where <root>/<name> doesn't find it. The model is in a model folder,
    so it isn't the pack's.
    """
    nas = touch(tmp_path / "nas" / "bbox" / "face_yolov8m.pt").parent
    folders = {
        "ultralytics": ([str(tmp_path / "models" / "ultralytics")], {".pt"}),
        "ultralytics_bbox": ([str(nas)], {".pt"}),
    }
    provider = _folder_loader("bbox/face_yolov8m.pt")
    api = {"5": node("UltralyticsDetectorProvider", name="bbox/face_yolov8m.pt")}
    file_inputs = workflow_file_inputs(api, {"UltralyticsDetectorProvider": provider})
    found = pack_provided_models(api, file_inputs, folders)
    assert found.provided == set()
    assert found.unregistered == {}
    # Nor is it attached, since the worker's ultralytics_bbox isn't that folder.
    assert find_workflow_local_models({}, api, folders) == ({}, {})


def test_input_file_models_are_the_models_the_input_scan_attaches(tmp_path):
    """
    A file input's model file, or a choice's when the node lists the input folder, is attached
    as an input file. A checkpoint loader doesn't list the input folder, so a checkpoint that
    happens to be there too is still a model, and its copy there isn't attached.
    """
    inputs = tmp_path / "input"
    for name in ("custom.onnx", "poses.pt", "m.safetensors", "out.onnx"):
        touch(inputs / name)
    touch(tmp_path / "output" / "render.onnx")
    checkpoints = tmp_path / "models" / "checkpoints"
    touch(checkpoints / "m.safetensors")
    touch(checkpoints / "other.safetensors")
    folders = {"checkpoints": ([str(checkpoints)], {".safetensors"})}
    upload = type(
        "Upload",
        (),
        {
            "INPUT_TYPES": classmethod(
                lambda cls: {"required": {"file": (["custom.onnx"], {"file_upload": True})}}
            )
        },
    )
    classes = {
        "LoadOnnxUpload": upload,
        "LoadPoseTensor": _folder_loader("poses.pt"),
        "CheckpointLoaderSimple": _folder_loader("m.safetensors", "other.safetensors"),
    }
    api = {
        "1": node("LoadOnnxUpload", file="custom.onnx"),
        "2": node("LoadPoseTensor", name="poses.pt"),
        "3": node("CheckpointLoaderSimple", name="m.safetensors"),
        "4": node("LoadOnnxUpload", file="render.onnx [output]"),
        # Missing, and named elsewhere too.
        "5": node("LoadOnnxUpload", file="gone.onnx"),
        "6": node("LoadOnnxUpload", file="out.onnx"),
        "7": node("StudioLoader", model="out.onnx"),
    }
    file_inputs = workflow_file_inputs(api, classes)
    found = input_file_models(
        api, file_inputs, input_dir=inputs, output_dir=tmp_path / "output", model_folders=folders
    )
    assert found == {"custom.onnx", "poses.pt"}
    # And get_local_assets attaches them, with out.onnx from the input folder, and not the
    # checkpoint's copy there.
    attached = get_local_assets(
        api,
        input_dir=inputs,
        output_dir=tmp_path / "output",
        file_inputs=file_inputs,
        model_folders=folders,
    )
    assert attached.filenames == sorted(
        [
            inputs / "custom.onnx",
            inputs / "out.onnx",
            inputs / "poses.pt",
            tmp_path / "output" / "render.onnx",
        ]
    )
    # Without node definitions, only ComfyUI's own loaders' file inputs are read.
    assert input_file_models(api, None, input_dir=inputs, model_folders=folders) == set()
    assert input_file_models(None, file_inputs, input_dir=inputs, model_folders=folders) == set()


def test_a_models_copy_in_the_input_folder_is_attached_only_when_its_node_lists_that_folder(
    tmp_path,
):
    """
    A checkpoint loader lists the checkpoints folder and loads its model from there, so a copy
    in the input folder isn't attached: the job attaches the model, and the loader never reads
    the copy. A loader with one model can't show which folder it lists, so it's taken to list
    the model folder. A file input's file is attached all the same, and so is a choice that only
    the input folder has, such as when a node offers the input folder's files beside fixed names.
    """
    inputs = tmp_path / "input"
    for name in ("m.safetensors", "solo.safetensors", "mine.pt", "upload.safetensors"):
        touch(inputs / name)
    checkpoints = tmp_path / "models" / "checkpoints"
    for name in ("m.safetensors", "other.safetensors", "solo.safetensors", "upload.safetensors"):
        touch(checkpoints / name)
    folders = {"checkpoints": ([str(checkpoints)], {".safetensors"})}
    upload = type(
        "Upload",
        (),
        {
            "INPUT_TYPES": classmethod(
                lambda cls: {"required": {"file": (["upload.safetensors"], {"file_upload": True})}}
            )
        },
    )
    classes = {
        "CheckpointLoaderSimple": _folder_loader("m.safetensors", "other.safetensors"),
        "OneCheckpointLoader": _folder_loader("solo.safetensors"),
        "MergedLoader": _folder_loader("default.pt", "mine.pt"),
        "Upload": upload,
    }
    api = {
        "1": node("CheckpointLoaderSimple", name="m.safetensors"),
        "2": node("OneCheckpointLoader", name="solo.safetensors"),
        "3": node("MergedLoader", name="mine.pt"),
        "4": node("Upload", file="upload.safetensors"),
    }
    file_inputs = workflow_file_inputs(api, classes)
    found = get_local_assets(api, input_dir=inputs, file_inputs=file_inputs, model_folders=folders)
    assert found == LocalAssets([inputs / "mine.pt", inputs / "upload.safetensors"], [])
    assert input_file_models(api, file_inputs, input_dir=inputs, model_folders=folders) == {
        "upload.safetensors"
    }
    # When the other checkpoint is in the input folder too, and in no model folder, the loader
    # lists the input folder, and loads its model from there.
    touch(inputs / "other.safetensors")
    (checkpoints / "other.safetensors").unlink()
    found = get_local_assets(api, input_dir=inputs, file_inputs=file_inputs, model_folders=folders)
    assert inputs / "m.safetensors" in found.filenames
    assert "m.safetensors" in input_file_models(
        api, file_inputs, input_dir=inputs, model_folders=folders
    )


@pytest.mark.parametrize("model_folder", [False, True], ids=["input only", "a model folder too"])
def test_a_choice_that_a_link_leads_out_to_still_shows_that_a_node_lists_the_input_folder(
    tmp_path, model_folder
):
    """
    A node that lists the input folder, links unresolved, offers the files that a link there
    leads out to as well. get_local_assets doesn't attach those, but they're files there, so the
    node lists the input folder: its value is attached as an input file, with no model warning,
    even when a model folder has a file of that name too.
    """
    inputs = tmp_path / "input"
    face = touch(inputs / "face.onnx")
    touch(tmp_path / "elsewhere" / "other.onnx")
    _folder_link(inputs / "linked", tmp_path / "elsewhere")
    onnx = tmp_path / "models" / "onnx"
    if model_folder:
        touch(onnx / "face.onnx")
    folders = {"onnx": ([str(onnx)], {".onnx"})}
    loader = _folder_loader("face.onnx", "linked/other.onnx")
    api = {"5": node("RecursiveInputLoader", name="face.onnx")}
    file_inputs = workflow_file_inputs(api, {"RecursiveInputLoader": loader})
    assert input_file_models(api, file_inputs, input_dir=inputs, model_folders=folders) == {
        "face.onnx"
    }
    found = get_local_assets(api, input_dir=inputs, file_inputs=file_inputs, model_folders=folders)
    assert found.filenames == [face]


@pytest.mark.parametrize(
    "others, lists_the_input_folder",
    [(["fox.png"], True), ([], False), (["None"], False), (["fox.png", "other.onnx"], False)],
    ids=["beside an image", "alone", "beside a placeholder", "beside an image and another model"],
)
def test_a_node_that_lists_the_input_folder_beside_images_attaches_a_model_file_there(
    tmp_path, others, lists_the_input_folder
):
    """
    Impact's ImageReceiver lists every file in the input folder. When its only model file is in
    a model folder too, its images show that it lists the input folder, and the worker's node
    reads the input copy, so that's attached. A loader that lists a model folder offers only its
    model files, and placeholders such as "None": with nothing else that the input folder has,
    the input is taken to list the model folder. A node that offers a model folder's files beside
    the input folder's images, one of which the input folder doesn't have, lists the model folder
    for its models.
    """
    inputs = tmp_path / "input"
    face = touch(inputs / "face.onnx")
    touch(inputs / "fox.png")
    onnx = tmp_path / "models" / "onnx"
    touch(onnx / "face.onnx")
    touch(onnx / "other.onnx")
    folders = {"onnx": ([str(onnx)], {".onnx"})}
    api = {"5": node("ImageReceiver", name="face.onnx")}
    loader = _folder_loader("face.onnx", *others)
    file_inputs = workflow_file_inputs(api, {"ImageReceiver": loader})
    found = get_local_assets(api, input_dir=inputs, file_inputs=file_inputs, model_folders=folders)
    assert found.filenames == ([face] if lists_the_input_folder else [])
    assert input_file_models(api, file_inputs, input_dir=inputs, model_folders=folders) == (
        {"face.onnx"} if lists_the_input_folder else set()
    )


@pytest.mark.parametrize(
    "value, folder, extensions",
    [("poses/a.pt", "checkpoints", {".pt"}), ("faces/face.onnx", "onnx", {".onnx"})],
    ids=["pt", "onnx"],
)
def test_a_model_folder_that_has_a_choice_only_by_its_base_name_doesnt_keep_its_input_copy_out(
    tmp_path, value, folder, extensions
):
    """
    Model discovery attaches only <root>/<name>, so a model folder that has the choice only by
    its name without its leading folders doesn't make a tie: no model is attached for it, and
    the input copy is the one the job gets. When the model folder has it by the same name, the
    node's only model file is in both, and the input is taken to list the model folder.
    """
    inputs = tmp_path / "input"
    copy = touch(inputs / value)
    root = tmp_path / "models" / folder
    touch(root / value.rsplit("/", 1)[1])
    folders = {folder: ([str(root)], extensions)}
    api = {"5": node("LoadPoseTensor", name=value)}
    file_inputs = workflow_file_inputs(api, {"LoadPoseTensor": _folder_loader(value)})
    found = get_local_assets(api, input_dir=inputs, file_inputs=file_inputs, model_folders=folders)
    assert found.filenames == [copy]
    assert input_file_models(api, file_inputs, input_dir=inputs, model_folders=folders) == {value}
    touch(root / value)
    found = get_local_assets(api, input_dir=inputs, file_inputs=file_inputs, model_folders=folders)
    assert found.filenames == []
    assert input_file_models(api, file_inputs, input_dir=inputs, model_folders=folders) == set()


def test_a_mixed_lists_value_that_a_model_folder_has_only_by_its_base_name_is_attached(tmp_path):
    """
    A node that offers the input folder's files beside fixed names doesn't list the input folder
    by _lists_its_folder. When a model folder has its value only by its name without its leading
    folders, no model is attached for it either, so the input copy is.
    """
    inputs = tmp_path / "input"
    copy = touch(inputs / "poses" / "a.pt")
    checkpoints = tmp_path / "models" / "checkpoints"
    touch(checkpoints / "a.pt")
    folders = {"checkpoints": ([str(checkpoints)], {".pt"})}
    api = {"5": node("MergedLoader", name="poses/a.pt")}
    loader = _folder_loader("default.pt", "poses/a.pt")
    file_inputs = workflow_file_inputs(api, {"MergedLoader": loader})
    found = get_local_assets(api, input_dir=inputs, file_inputs=file_inputs, model_folders=folders)
    assert found.filenames == [copy]


def test_listing_folders_are_the_unregistered_folders_in_models(tmp_path):
    """ComfyUI's input folder isn't one: get_local_assets attaches its files."""
    models = tmp_path / "models"
    for name in ("checkpoints", "sam2", "face_restore"):
        (models / name).mkdir(parents=True)
    touch(models / "put_models_here.txt")
    folders: dict[str, Any] = {
        "checkpoints": ([str(models / "checkpoints")], {".safetensors"}),
        "broken": None,
        "custom_nodes": ([str(tmp_path / "custom_nodes")], set[str]()),
    }
    assert listing_folders(models, folders) == [models / "face_restore", models / "sam2"]
    assert listing_folders(None, folders) == []
    assert listing_folders(tmp_path / "missing", folders) == []


def _embedding_folders(*roots: Path) -> dict:
    # Its extensions are ComfyUI's model extensions, which load_embed doesn't use.
    return {"embeddings": ([str(root) for root in roots], {".safetensors", ".pt", ".bin"})}


def _prompt(text: str) -> dict:
    return {"6": node("CLIPTextEncode", text=text, clip=["4", 1])}


def _folder_link(link: Path, target: Path) -> None:
    """A link to a folder: a directory junction on Windows, which needs no privilege."""
    link.parent.mkdir(parents=True, exist_ok=True)
    if sys.platform == "win32":
        import _winapi

        _winapi.CreateJunction(str(target), str(link))
    else:
        link.symlink_to(target, target_is_directory=True)


def _found(path: Path, name: str, written: str | None = None) -> LocalEmbedding:
    """An embedding found at path, by name, in an embeddings folder at path's parents."""
    root = next(parent for parent in path.parents if parent.name == "embeddings")
    key = "embeddings/" + path.relative_to(root).as_posix()
    return LocalEmbedding({key: path}, {name: name if written is None else written})


def test_find_workflow_local_embeddings_finds_files_as_comfyui_loads_them(tmp_path):
    """
    ComfyUI's load_embed tries the name as it is, then with .safetensors, .pt and .bin, in each
    embeddings folder and every folder inside one. A name with commas around it is tried as it
    is, then without them.
    """
    root = tmp_path / "models" / "embeddings"
    other = tmp_path / "studio" / "embeddings"
    files = {
        name: touch(root / name)
        for name in (
            "easynegative.safetensors",
            "badhandv4.pt",
            "noext",
            "noext.safetensors",
            "both.safetensors",
            "both.pt",
            "ptbin.pt",
            "ptbin.bin",
            "comma,.pt",
            "comma.pt",
            "sub/ink.bin",
        )
    }
    only = touch(other / "only.pt")
    prompt = (
        "embedding:easynegative, (embedding:badhandv4:1.2), embedding:noext, embedding:both, "
        "embedding:ptbin, embedding:comma, embedding:sub/ink, embedding:only, "
        "embedding:missingneg, lowres"
    )
    found = find_workflow_local_embeddings(_prompt(prompt), _embedding_folders(root, other))
    assert found == {
        "badhandv4": _found(files["badhandv4.pt"], "badhandv4"),
        "both": _found(files["both.safetensors"], "both"),
        # As it is, with its comma, first.
        "comma": _found(files["comma,.pt"], "comma,"),
        "easynegative": _found(files["easynegative.safetensors"], "easynegative"),
        "missingneg": LocalEmbedding(),
        # The name as it is comes first.
        "noext": _found(files["noext"], "noext"),
        "only": _found(only, "only"),
        "ptbin": _found(files["ptbin.pt"], "ptbin"),
        "sub/ink": _found(files["sub/ink.bin"], "sub/ink"),
    }


def test_find_workflow_local_embeddings_never_look_outside_the_folder(tmp_path):
    """A name that climbs out of the folder, or is a path of its own, names no file in it."""
    root = tmp_path / "models" / "embeddings"
    touch(root / "ink.pt")
    secret = touch(tmp_path / "models" / "secret.pt")
    if " " in str(secret):
        pytest.skip("A name in a prompt ends at a space.")
    names = [
        "../secret",
        "sub/../../secret",
        str(secret.with_suffix("")),
        secret.with_suffix("").as_posix(),
        "\\\\localhost\\share\\secret",
    ]
    if sys.platform == "win32":
        # ComfyUI here reads D:ink as ink in each folder on D:, and the workers as a file's name.
        names += ["\\\\?\\" + str(secret.with_suffix("")), root.drive + "ink"]
    prompt = ", ".join(f"embedding:{name}" for name in names)
    found = find_workflow_local_embeddings(_prompt(prompt), _embedding_folders(root))
    assert found == {name: LocalEmbedding() for name in names}


def test_find_workflow_local_embeddings_find_a_name_in_the_folders_inside(tmp_path):
    """
    ComfyUI searches every folder inside the embeddings folder, in no fixed order, so a name in
    two of them is attached from each. Its model ID is its name inside the embeddings folder.
    """
    root = tmp_path / "embeddings"
    top = touch(root / "ink.pt")
    inside = touch(root / "styles" / "v2" / "ink.safetensors")
    found = find_workflow_local_embeddings(_prompt("(embedding:ink:0.9)"), _embedding_folders(root))
    assert found == {
        "ink": LocalEmbedding(
            {"embeddings/ink.pt": top, "embeddings/styles/v2/ink.safetensors": inside},
            {"ink": "ink"},
        )
    }


def test_find_workflow_local_embeddings_read_subfolders_as_this_machine_does(tmp_path):
    """On Windows, embedding:sub\\ink names sub/ink, as it does for a local run."""
    root = tmp_path / "embeddings"
    ink = touch(root / "sub" / "ink.pt")
    found = find_workflow_local_embeddings(_prompt("embedding:sub\\ink"), _embedding_folders(root))
    if os.name == "nt":
        # The job's copy writes it with /, as the workers read it.
        assert found == {"sub\\ink": _found(ink, "sub\\ink", "sub/ink")}
    else:
        # A file name can have \ in it.
        assert found == {"sub\\ink": LocalEmbedding()}


def test_find_workflow_local_embeddings_tell_capitals_apart_on_linux(tmp_path):
    """Like the workers, ComfyUI on Linux doesn't load embedding:easycase from EasyCase.pt."""
    root = tmp_path / "embeddings"
    touch(root / "EasyCase.pt")
    touch(root / "styles" / "EASYCASE.safetensors")
    found = find_workflow_local_embeddings(
        _prompt("embedding:easycase"), _embedding_folders(root), "linux"
    )
    assert found == {
        "easycase": LocalEmbedding(capitals=("EasyCase.pt", "styles/EASYCASE.safetensors"))
    }


@pytest.mark.parametrize("platform", ["win32", "darwin"])
def test_find_workflow_local_embeddings_respell_a_name_on_windows_and_macos(tmp_path, platform):
    """
    ComfyUI on Windows and macOS loads embedding:EasyNegative from easynegative.safetensors, and
    the workers, which run Linux, don't. So when the files it finds are spelled one way, they're
    attached, and the job's copy names them as they're spelled. Otherwise, the workers can't load
    them all.
    """
    root = tmp_path / "embeddings"
    other = tmp_path / "studio" / "embeddings"
    easynegative = touch(root / "easynegative.safetensors")
    ink = touch(root / "Styles" / "Ink.pt")
    again = touch(other / "Styles" / "Ink.safetensors")
    exactly = touch(root / "exactly.pt")
    touch(root / "sub" / "EXACTLY.pt")
    touch(root / "Two.pt")
    touch(root / "sub" / "TWO.pt")
    touch(root / "Upper.PT")
    prompt = (
        "embedding:EasyNegative, (embedding:styles/ink:1.1), embedding:exactly, embedding:two, "
        "embedding:upper"
    )
    found = find_workflow_local_embeddings(
        _prompt(prompt), _embedding_folders(root, other), platform
    )
    assert found == {
        "EasyNegative": _found(easynegative, "EasyNegative", "easynegative"),
        "exactly": _found(exactly, "exactly"),
        "styles/ink": LocalEmbedding(
            {"embeddings/Styles/Ink.pt": ink, "embeddings/Styles/Ink.safetensors": again},
            {"styles/ink": "Styles/Ink"},
        ),
        # Spelled two ways.
        "two": LocalEmbedding(capitals=("Two.pt", "sub/TWO.pt")),
        # The workers add .pt, not .PT.
        "upper": LocalEmbedding(capitals=("Upper.PT",)),
    }


@pytest.mark.parametrize("platform", ["linux", "win32", "darwin"])
def test_find_workflow_local_embeddings_attach_through_a_link_only_model_files(tmp_path, platform):
    """
    A link in the embeddings folder can lead anywhere, and the name as it is is tried first, so
    embedding:credentials could attach ~/.aws/credentials. A file that a link leads to outside
    the folder is attached only when its name ends in one of the folder type's extensions, and
    ComfyUI doesn't look further in that folder. That's so whatever the name's capitals.
    """
    root = tmp_path / "embeddings"
    home = tmp_path / "home"
    touch(home / ".aws" / "credentials")
    touch(home / ".aws" / "credentials.pt")
    touch(home / "shared.safetensors")
    noext = touch(root / "noext")
    _folder_link(root / "linked", home)
    prompt = (
        "embedding:credentials, embedding:linked/.aws/credentials, embedding:CREDENTIALS, "
        "embedding:Linked/.aws/credentials, embedding:shared, embedding:noext"
    )
    found = find_workflow_local_embeddings(_prompt(prompt), _embedding_folders(root), platform)
    refused = LocalEmbedding(refused=("linked/.aws/credentials",))
    # ComfyUI on Windows and macOS loads credentials for these, and on Linux loads nothing, so
    # there's no file spelled with other capitals that the job could attach either.
    respelled = refused if platform in ("win32", "darwin") else LocalEmbedding()
    assert found == {
        "credentials": refused,
        "linked/.aws/credentials": refused,
        "CREDENTIALS": respelled,
        "Linked/.aws/credentials": respelled,
        "noext": _found(noext, "noext"),
        "shared": LocalEmbedding(
            {"embeddings/linked/shared.safetensors": root / "linked" / "shared.safetensors"},
            {"shared": "shared"},
        ),
    }


def test_find_workflow_local_embeddings_climb_out_of_each_folder_as_comfyui_does(tmp_path):
    """
    load_embed joins a name onto each folder, and loads a file only from inside that folder. So
    embedding:../embeddings/ink names ink in a folder named embeddings, and not in the others
    inside it, and embedding:../k/ink names ink in a folder named k.
    """
    root = tmp_path / "embeddings"
    ink = touch(root / "ink.pt")
    again = touch(root / "x" / "embeddings" / "ink.safetensors")
    touch(root / "plain" / "ink.pt")
    linked = touch(tmp_path / "home" / "sub" / "ink.pt")
    _folder_link(root / "k", linked.parent)
    prompt = "embedding:../embeddings/ink, (embedding:../k/ink:1.1)"
    found = find_workflow_local_embeddings(_prompt(prompt), _embedding_folders(root))
    assert found == {
        "../embeddings/ink": LocalEmbedding(
            {"embeddings/ink.pt": ink, "embeddings/x/embeddings/ink.safetensors": again},
            {"../embeddings/ink": "../embeddings/ink"},
        ),
        "../k/ink": LocalEmbedding(
            {"embeddings/k/ink.pt": root / "k" / "ink.pt"}, {"../k/ink": "../k/ink"}
        ),
    }


def test_find_workflow_local_embeddings_search_at_most_so_many_folders(
    tmp_path, monkeypatch, caplog
):
    monkeypatch.setattr("deadline.comfyui_submitter.get_local_assets.MAX_EMBEDDING_FOLDERS", 2)
    root = tmp_path / "embeddings"
    first = touch(root / "a" / "first.pt")
    touch(root / "b" / "last.pt")
    other = tmp_path / "studio" / "embeddings"
    touch(other / "other.pt")
    found = find_workflow_local_embeddings(
        _prompt("embedding:first, embedding:last, embedding:other"),
        _embedding_folders(root, other),
    )
    # The embeddings folder, then a.
    assert found == {
        "first": _found(first, "first"),
        "last": LocalEmbedding(unsearched=True),
        "other": LocalEmbedding(unsearched=True),
    }
    assert caplog.text.count("Not searching for embeddings in more than 2 folders") == 1


def test_find_workflow_local_embeddings_look_up_names_in_the_folders_that_have_them(
    tmp_path, monkeypatch
):
    """Each folder is listed once, and a name is looked for only where it is."""
    root = tmp_path / "embeddings"
    ink = touch(root / "a" / "ink.pt")
    for name in "bcdefgh":
        touch(root / name / "other.pt")
    looked: list = []
    search = sys.modules["deadline.comfyui_submitter.get_local_assets"]._EmbeddingSearch
    original = search._file

    def file(self, folder, *args, **kwargs):
        looked.append(folder)
        return original(self, folder, *args, **kwargs)

    monkeypatch.setattr(search, "_file", file)
    found = find_workflow_local_embeddings(
        _prompt("embedding:ink, embedding:gone"), _embedding_folders(root)
    )
    assert found == {"gone": LocalEmbedding(), "ink": _found(ink, "ink")}
    assert set(looked) == {root / "a"}


def test_find_workflow_local_embeddings_follow_links_once(tmp_path):
    root = tmp_path / "embeddings"
    ink = touch(root / "sub" / "ink.pt")
    _folder_link(root / "sub" / "back", root)
    found = find_workflow_local_embeddings(_prompt("embedding:ink"), _embedding_folders(root))
    assert found == {"ink": _found(ink, "ink")}


@pytest.mark.parametrize(
    "folders",
    [
        {},
        {"embeddings": None},
        {"embeddings": ("models/embeddings", set())},
        {"embeddings": ([""],)},
        {"embeddings": (5, None)},
    ],
    ids=["none", "not a pair", "a single path", "an empty path", "not paths"],
)
def test_find_workflow_local_embeddings_without_embeddings_folders(folders, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    touch(tmp_path / "ink.pt")
    found = find_workflow_local_embeddings(_prompt("embedding:ink"), folders)
    assert found == {"ink": LocalEmbedding()}


def test_find_workflow_local_embeddings_read_no_folder_for_a_workflow_without_any(
    tmp_path, monkeypatch
):
    def scandir(*_args, **_kwargs):
        raise AssertionError("searched")

    monkeypatch.setattr("deadline.comfyui_submitter.get_local_assets.os.scandir", scandir)
    folders = _embedding_folders(tmp_path)
    assert find_workflow_local_embeddings(_prompt("a fox, embeddings"), folders) == {}
    assert find_workflow_local_embeddings(None, folders) == {}


def test_stage_local_models_warns_when_it_copies_a_model(comfy, tmp_path, monkeypatch, caplog):
    """A copy, such as of a model on another drive, takes time and space, so it's logged."""
    source = touch(comfy["checkpoints"] / "m.safetensors")

    def fail_link(source, target):
        raise OSError("Invalid cross-device link")

    monkeypatch.setattr("deadline.comfyui_submitter.get_local_assets.os.link", fail_link)
    dest = tmp_path / "local_models"
    key = "checkpoints/m.safetensors"
    staged = stage_local_models({key: source}, {key: "checkpoints"}, dest)
    assert staged == {key: dest / "checkpoints" / "m.safetensors"}
    assert "Copying model 'm.safetensors' into the job bundle" in caplog.text
    assert "Invalid cross-device link" in caplog.text


def test_models_with_the_same_name_in_different_folders_are_each_attached(tmp_path):
    """A checkpoint and a LoRA can share a file name. Each loader needs its own."""
    checkpoint = touch(tmp_path / "checkpoints" / "shared.safetensors")
    lora = touch(tmp_path / "loras" / "shared.safetensors")
    folders = {
        "checkpoints": ([str(checkpoint.parent)], set[str]()),
        "loras": ([str(lora.parent)], set[str]()),
        "vae": ([str(tmp_path / "vae")], set[str]()),
    }
    api = {
        "1": {"inputs": {"ckpt_name": "shared.safetensors"}},
        "2": {"inputs": {"lora_name": "shared.safetensors"}},
    }
    expected = (
        {"checkpoints/shared.safetensors": checkpoint, "loras/shared.safetensors": lora},
        {"checkpoints/shared.safetensors": "checkpoints", "loras/shared.safetensors": "loras"},
    )
    # With the loaders' folders.
    ui = {
        "nodes": [
            {"properties": {"models": [{"directory": folder, "name": "shared.safetensors"}]}}
            for folder in ("checkpoints", "loras")
        ]
    }
    assert find_workflow_local_models(ui, api, folders) == expected
    # Without them, every folder with the name.
    assert find_workflow_local_models({"nodes": []}, api, folders) == expected
    # With one folder, only that one.
    ui = {
        "nodes": [
            {"properties": {"models": [{"directory": "loras", "name": "shared.safetensors"}]}}
        ]
    }
    assert find_workflow_local_models(ui, api, folders) == (
        {"loras/shared.safetensors": lora},
        {"loras/shared.safetensors": "loras"},
    )
    # Each is staged in its own folder.
    dest = tmp_path / "local_models"
    staged = stage_local_models(*expected, dest)
    assert staged == {
        "checkpoints/shared.safetensors": dest / "checkpoints" / "shared.safetensors",
        "loras/shared.safetensors": dest / "loras" / "shared.safetensors",
    }


def test_stage_local_node_packs_leaves_out_files_that_can_hold_credentials(comfy, tmp_path, caplog):
    """An API-backed pack can keep its keys in its folder, and anyone who can use the queue can
    read job attachments."""
    pack = comfy["custom_nodes"] / "api-nodes"
    # The pack's own code stays, even when it's named like a credentials file.
    kept_files = (
        "__init__.py",
        "config.json",
        "keys/README.md",
        ".env.py/__init__.py",
        "credentials.py",
        "auth/Credentials.py",
        "auth/.env.py",
        "web/credentials.js",
        "token.py",
        "tokenizer.json",
        "models/tokenizer_config.json",
    )
    for kept in kept_files:
        touch(pack / kept)
    for secret in (
        ".env",
        ".env.local",
        "certs/client.pem",
        "api.KEY",
        "credentials",
        "credentials.json",
        "credentials.cfg",
        "auth/Credentials.TXT",
        "secrets.json",
        ".git-credentials",
        ".npmrc",
        ".pypirc",
        "token",
        "hf_token",
        "api_key.txt",
        "putty.ppk",
        "id_dsa",
        "service_account.json",
        "client_secret_1234.json",
        "prod.env",
        ".envrc",
        ".boto",
        ".s3cfg",
        "kubeconfig",
        "keys/release.jks",
        ".htpasswd",
        "nested/deeper/hf_token",
    ):
        touch(pack / secret)
    dest = tmp_path / "local_nodes"
    stage_local_node_packs({"api-nodes": pack}, dest)
    files = sorted(
        p.relative_to(dest / "api-nodes").as_posix() for p in dest.rglob("*") if p.is_file()
    )
    assert files == sorted(kept_files)
    assert "can hold credentials" in caplog.text


def _symlink(link: Path, target: Path) -> None:
    link.parent.mkdir(parents=True, exist_ok=True)
    try:
        link.symlink_to(target, target_is_directory=target.is_dir())
    except OSError:
        pytest.skip("This system can't create symbolic links.")


def _staged_files(dest: Path, name: str) -> list[str]:
    return sorted(
        p.relative_to(dest / name).as_posix() for p in (dest / name).rglob("*") if p.is_file()
    )


def test_stage_local_node_packs_keeps_links_inside_the_pack_only(comfy, tmp_path, caplog):
    """A link's content is attached, so a link out of the pack, or to a credentials file, isn't."""
    pack = comfy["custom_nodes"] / "linked-nodes"
    touch(pack / "__init__.py")
    touch(pack / "data" / "styles.csv")
    touch(pack / ".env")
    outside = touch(tmp_path / "home" / "secret.txt")
    touch(tmp_path / "shared" / "models" / "big.safetensors")
    _symlink(pack / "notes.txt", outside)
    _symlink(pack / "models", tmp_path / "shared" / "models")
    _symlink(pack / "config.txt", pack / ".env")
    _symlink(pack / "styles.csv", pack / "data" / "styles.csv")
    _symlink(pack / "data" / "loop", pack)
    dest = tmp_path / "local_nodes"
    stage_local_node_packs({"linked-nodes": pack}, dest)
    assert _staged_files(dest, "linked-nodes") == ["__init__.py", "data/styles.csv", "styles.csv"]
    assert caplog.text.count("it links outside the pack") == 2
    assert "config.txt out of the job: it can hold credentials" in caplog.text
    assert "loop out of the job: it links to a folder in the pack" in caplog.text


def test_stage_local_node_packs_keeps_relative_links(comfy, tmp_path, monkeypatch):
    """A relative link is read from its own folder, not from the server's working directory."""
    pack = comfy["custom_nodes"] / "linked-nodes"
    touch(pack / "nodes" / "real.py")
    try:
        (pack / "nodes" / "alias.py").symlink_to("real.py")
    except OSError:
        pytest.skip("This system can't create symbolic links.")
    monkeypatch.chdir(tmp_path)
    dest = tmp_path / "local_nodes"
    stage_local_node_packs({"linked-nodes": pack}, dest)
    assert _staged_files(dest, "linked-nodes") == ["nodes/alias.py", "nodes/real.py"]


def test_stage_local_node_packs_leaves_out_links_into_left_out_folders(comfy, tmp_path, caplog):
    """A link can't bring back what's left out, such as .git/config, which can hold a token."""
    pack = comfy["custom_nodes"] / "linked-nodes"
    touch(pack / "__init__.py")
    touch(pack / ".git" / "config")
    touch(pack / "__pycache__" / "nodes.cpython-312.pyc")
    _symlink(pack / "repo", pack / ".git")
    _symlink(pack / "git_config.txt", pack / ".git" / "config")
    _symlink(pack / "cache.bin", pack / "__pycache__" / "nodes.cpython-312.pyc")
    dest = tmp_path / "local_nodes"
    stage_local_node_packs({"linked-nodes": pack}, dest)
    assert _staged_files(dest, "linked-nodes") == ["__init__.py"]
    assert "repo out of the job: it links to a folder in the pack" in caplog.text
    assert caplog.text.count("it links to a file that's left out") == 2


def test_stage_local_node_packs_stops_at_links_between_sibling_folders(comfy, tmp_path, caplog):
    """Folders that link to each other would otherwise be copied into each other again and again."""
    pack = comfy["custom_nodes"] / "linked-nodes"
    touch(pack / "a" / "a.py")
    touch(pack / "b" / "b.py")
    _symlink(pack / "a" / "to_b", pack / "b")
    _symlink(pack / "b" / "to_a", pack / "a")
    dest = tmp_path / "local_nodes"
    stage_local_node_packs({"linked-nodes": pack}, dest)
    assert _staged_files(dest, "linked-nodes") == ["a/a.py", "b/b.py"]
    assert caplog.text.count("it links to a folder in the pack") == 2


def test_stage_local_node_packs_refuses_names_that_differ_only_in_case(comfy, tmp_path, caplog):
    """On a file system that ignores case, both packs would be merged into one folder."""
    first = touch(tmp_path / "root1" / "MyPack" / "first.py").parent
    second = touch(tmp_path / "root2" / "mypack" / "second.py").parent
    dest = tmp_path / "local_nodes"
    assert stage_local_node_packs({"MyPack": first, "mypack": second}, dest) == {
        "MyPack": dest / "MyPack"
    }
    assert _staged_files(dest, "MyPack") == ["first.py"]
    assert "its name and 'MyPack' differ in case alone" in caplog.text


def test_node_pack_size_counts_what_staging_attaches(comfy, tmp_path):
    pack = comfy["custom_nodes"] / "studio-nodes"
    (pack / "nodes").mkdir(parents=True)
    (pack / "__init__.py").write_bytes(b"x" * 10)
    (pack / "nodes" / "big.bin").write_bytes(b"x" * 1000)
    touch(pack / ".git" / "objects" / "pack.idx")
    touch(pack / ".env")
    _symlink(pack / "nodes" / "loop", pack)
    assert node_pack_size(pack) == NodePackSize(bytes=1010, files=2, complete=True)
    assert node_pack_size(touch(tmp_path / "single.py")) == NodePackSize(1, 1, True)


def test_node_pack_size_stops_counting_a_huge_pack(comfy, monkeypatch):
    """A pack that downloads models into its own folder can store thousands of files."""
    monkeypatch.setattr("deadline.comfyui_submitter.get_local_assets.MAX_COUNTED_NODE_FILES", 3)
    pack = comfy["custom_nodes"] / "studio-nodes"
    for index in range(5):
        touch(pack / "ckpts" / f"{index}.bin")
    assert node_pack_size(pack) == NodePackSize(bytes=3, files=3, complete=False)


@pytest.mark.skipif(sys.platform == "win32", reason="Named pipes are POSIX only.")
def test_stage_local_node_packs_leaves_out_special_files(comfy, tmp_path, caplog):
    """Copying a named pipe would wait for a writer forever."""
    pack = comfy["custom_nodes"] / "pipe-nodes"
    touch(pack / "__init__.py")
    # Windows has no os.mkfifo, and mypy checks this file for Windows too.
    if sys.platform != "win32":
        os.mkfifo(pack / "events")
    dest = tmp_path / "local_nodes"
    stage_local_node_packs({"pipe-nodes": pack}, dest)
    assert _staged_files(dest, "pipe-nodes") == ["__init__.py"]
    assert "events out of the job: it isn't a file or a folder" in caplog.text


def test_stage_local_node_packs_links_the_file_a_link_points_to(comfy, tmp_path, monkeypatch):
    """Windows would hard link the link itself, so the bundle would hold a link, not the file."""
    pack = comfy["custom_nodes"] / "linked-nodes"
    nodes = touch(pack / "nodes.py")
    _symlink(pack / "nodes_link.py", nodes)
    linked = []
    real_link = os.link

    def link(source, target):
        linked.append((Path(source), Path(target).name))
        real_link(source, target)

    monkeypatch.setattr("deadline.comfyui_submitter.get_local_assets.os.link", link)
    stage_local_node_packs({"linked-nodes": pack}, tmp_path / "local_nodes")
    assert sorted(linked, key=lambda item: item[1]) == [
        (nodes.resolve(), "nodes.py"),
        (nodes.resolve(), "nodes_link.py"),
    ]


@pytest.mark.skipif(sys.platform != "win32", reason="Directory junctions are Windows only.")
def test_stage_local_node_packs_leaves_out_junctions_outside_the_pack(comfy, tmp_path, caplog):
    """Python doesn't count a directory junction as a symbolic link, so it's resolved as well."""
    pack = comfy["custom_nodes"] / "junction-nodes"
    touch(pack / "__init__.py")
    shared = tmp_path / "shared" / "models"
    touch(shared / "big.safetensors")
    if sys.platform == "win32":
        import _winapi

        _winapi.CreateJunction(str(shared), str(pack / "models"))
    dest = tmp_path / "local_nodes"
    stage_local_node_packs({"junction-nodes": pack}, dest)
    assert _staged_files(dest, "junction-nodes") == ["__init__.py"]
    assert "models out of the job: it links outside the pack" in caplog.text


def test_stage_local_node_packs_follows_a_pack_that_is_a_link(comfy, tmp_path):
    """A pack installed as a link to a checkout elsewhere is attached from the checkout."""
    checkout = tmp_path / "dev" / "studio-nodes"
    touch(checkout / "__init__.py")
    touch(checkout / "nodes" / "fox.py")
    _symlink(comfy["custom_nodes"] / "studio-nodes", checkout)
    dest = tmp_path / "local_nodes"
    stage_local_node_packs({"studio-nodes": comfy["custom_nodes"] / "studio-nodes"}, dest)
    assert _staged_files(dest, "studio-nodes") == ["__init__.py", "nodes/fox.py"]


def test_stage_local_node_packs_warns_when_it_copies_a_file(comfy, tmp_path, monkeypatch, caplog):
    """A copy, such as of a pack on another drive, takes time and space, so it's logged."""
    pack = comfy["custom_nodes"] / "studio-nodes"
    touch(pack / "__init__.py")
    touch(pack / "nodes.py")

    def fail_link(source, target):
        raise OSError("Invalid cross-device link")

    monkeypatch.setattr("deadline.comfyui_submitter.get_local_assets.os.link", fail_link)
    dest = tmp_path / "local_nodes"
    assert stage_local_node_packs({"studio-nodes": pack}, dest) == {
        "studio-nodes": dest / "studio-nodes"
    }
    assert (dest / "studio-nodes" / "__init__.py").is_file()
    # Once for the pack, not for each file.
    [record] = [r for r in caplog.records if "Copied" in r.getMessage()]
    assert "Copied 2 files of custom node pack 'studio-nodes'" in record.getMessage()
