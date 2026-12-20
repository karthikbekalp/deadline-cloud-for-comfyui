# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
"""
Finds the local files an API-format ComfyUI workflow reads (input images, videos, audio and so on,
but not custom nodes) and writes them to a job bundle's asset_references.yaml. Only the inputs
that ComfyUI's node definitions mark as files, or offer files in, are read, and only files in
ComfyUI's input, output and temp folders are attached, whatever their extension, other than a
copy of a model that its node loads from a model folder. A model the workflow loads, or a
textual-inversion embedding that a prompt names, is attached at its original path when the job
template supports mapped model roots; otherwise it is staged into the job's model directory. A
custom node pack the workflow uses is staged into the job's custom nodes directory.
"""

from __future__ import annotations

import fnmatch
import functools
import json
import logging
import os
import re
import shutil
import sys
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePath, PurePosixPath
from typing import Any, Self

from .submit import (
    _ABSOLUTE_PATH,
    MODEL_EXTENSIONS,
    _map_strings,
    leads_inside,
    list_input_folders,
    real_path,
    workflow_embeddings,
    workflow_models,
    write_private_text,
)

# The image, video, audio and 3D files that ComfyUI's loaders read, which it tells apart by their
# MIME type. A text input that names one, rather than a file input, gets a warning, since its file
# isn't attached.
MEDIA_EXTENSIONS = frozenset(
    {
        # Images
        ".png", ".jpg", ".jpeg", ".jpe", ".jfif", ".webp", ".bmp", ".gif", ".tif", ".tiff",
        ".exr", ".hdr", ".avif", ".heic", ".heif", ".jxl", ".tga", ".ico", ".svg",
        # Videos
        ".mp4", ".webm", ".mov", ".mkv", ".avi", ".m4v", ".flv", ".wmv", ".mpg", ".mpeg", ".3gp",
        ".3g2", ".ogv", ".mts", ".m2ts", ".qt",
        # Audio
        ".wav", ".mp3", ".flac", ".ogg", ".m4a", ".opus", ".aac", ".aif", ".aiff", ".aifc",
        ".mp2", ".wma",
        # 3D, with the Gaussian splats that Load3D lists
        ".glb", ".gltf", ".obj", ".ply", ".stl", ".fbx", ".usd", ".usdz", ".spz", ".splat",
        ".ksplat",
    }
)  # fmt: skip

# A value can name its directory with a suffix: "example.png [input]".
_ANNOTATED = re.compile(r"(?P<name>.+) \[(?P<directory>input|output|temp)\]")
_MAX_VALUE_LENGTH = 1024
# A path that's clearly a path on its own: one on a drive, a UNC or device path, or one in the
# home folder.
_PATH_START = re.compile(r"(?:[A-Za-z]:|~)[\\/]|[\\/]{2}")
_SEPARATORS = re.compile(r"[\\/]+")
# The most inputs that a warning about file paths that aren't attached names.
_MAX_NAMED_INPUTS = 5

# The options a ComfyUI node definition sets on an input whose widget uploads a file into
# ComfyUI's input folder, such as LoadImage's image. The input's value names the file to load.
UPLOAD_OPTIONS = frozenset(
    {"image_upload", "animated_image_upload", "video_upload", "audio_upload", "file_upload"}
)
# Input types whose widget saves a capture into ComfyUI's folders and names it, such as
# WebcamCapture's image.
CAPTURE_INPUT_TYPES = frozenset({"WEBCAM", "AUDIO_RECORD"})
# The file inputs of ComfyUI's own loaders. get_local_assets reads these when it isn't given the
# node definitions' own, such as in a test, or when ComfyUI's nodes module can't be imported.
CORE_FILE_INPUTS: dict[str, frozenset[str]] = {
    "LoadImage": frozenset({"image"}),
    "LoadImageMask": frozenset({"image"}),
    "LoadImageOutput": frozenset({"image"}),
    "LoadVideo": frozenset({"file"}),
    "LoadAudio": frozenset({"audio"}),
    "Load3D": frozenset({"model_file"}),
    "WebcamCapture": frozenset({"image"}),
}
# folder_paths.folder_names_and_paths maps a folder type to (directories, extensions).
ModelFolders = Mapping[str, Sequence[Any]]
# The model folder type that ComfyUI's text encoders load textual-inversion embeddings from.
EMBEDDINGS = "embeddings"
# What ComfyUI's load_embed (comfy/sd1_clip.py) adds to an embedding's name, in order: nothing,
# then each extension. Not the folder type's extensions.
_EMBEDDING_EXTENSIONS = ("", ".safetensors", ".pt", ".bin")
# The most folders searched for embeddings, each embeddings folder and the folders inside it.
MAX_EMBEDDING_FOLDERS = 10_000
# The platforms where ComfyUI finds a file whatever the capitals of its name.
_IGNORES_CAPITALS = ("win32", "darwin")

logger = logging.getLogger(__name__)


@dataclass
class LocalEmbedding:
    """This machine's files for a textual-inversion embedding that a prompt names."""

    # Each file ComfyUI could load for it, by model ID, such as embeddings/easynegative.safetensors.
    # ComfyUI loads one of them; which one isn't fixed.
    files: dict[str, Path] = field(default_factory=dict)
    # Each name for it in the prompts that ComfyUI here loads files by, to the name that the job's
    # copy of the workflow writes, so that the workers load them: with / between folders, and as
    # the files spell it.
    names: dict[str, str] = field(default_factory=dict)
    # When it has no files: those whose names differ only in capitals, which the workers, which
    # run Linux, don't load, by their names in the embeddings folder.
    capitals: tuple[str, ...] = ()
    # When it has no files: those that a link leads to outside the embeddings folder, which
    # aren't attached, since their names don't end in a model extension.
    refused: tuple[str, ...] = ()
    # When it has no files: whether some of the embeddings folders weren't searched.
    unsearched: bool = False


@dataclass
class LocalAssets:
    filenames: list[Path] = field(default_factory=list)
    directories: list[Path] = field(default_factory=list)
    # What the workflow names but isn't attached, and why, for the panel to show.
    warnings: list[str] = field(default_factory=list)
    # The files attached from each folder that a folder loader reads, by the folder's path as
    # ComfyUI joins it onto its input folder, links unresolved. They're in filenames too. A folder
    # that's too big, or that links outside the input folder, isn't attached, so it isn't here.
    folders: dict[Path, list[Path]] = field(default_factory=dict)

    def __bool__(self) -> bool:
        return bool(self.filenames or self.directories)


class FileInputs(frozenset[str]):
    """
    A node type's file inputs, as node_file_inputs reads them: the names of the inputs its
    definition marks as files, which compare as a frozenset. choices holds its other combo
    inputs whose choices are strings, by name, with their choices. A combo's value names a file
    only when it's one of them, as ComfyUI checks it.
    """

    choices: Mapping[str, frozenset[str]]

    def __new__(
        cls, names: Iterable[str] = (), choices: Mapping[str, frozenset[str]] | None = None
    ) -> Self:
        inputs = super().__new__(cls, names)
        inputs.choices = dict(choices or {})
        return inputs


def workflow_file_inputs(
    workflow: Mapping[str, Any], node_classes: Mapping[str, Any]
) -> dict[str, frozenset[str]]:
    """
    The file inputs of each node type in the workflow, by node type, as its ComfyUI node
    definition marks them or offers files in them. Each is a FileInputs. node_classes is
    ComfyUI's nodes.NODE_CLASS_MAPPINGS. Node types with neither, or whose definition can't be
    read, are left out. Only the workflow's own node types are read.
    """
    class_types = {
        node.get("class_type") for node in workflow.values() if isinstance(node, Mapping)
    }
    found: dict[str, frozenset[str]] = {}
    for class_type in sorted(name for name in class_types if isinstance(name, str)):
        names = node_file_inputs(node_classes.get(class_type))
        if names or names.choices:
            found[class_type] = names
    return found


def node_file_inputs(node_class: Any) -> FileInputs:
    """
    The inputs that a node class's INPUT_TYPES marks as files: an upload widget, such as
    LoadImage's image, or a capture widget, such as WebcamCapture's. Its other combo inputs whose
    choices are strings are in choices, such as a custom video loader that lists the input
    folder's videos and adds its upload button in JavaScript. Each input is (type, options), in
    its "required" or "optional" inputs. A definition that can't be read has none.
    """
    if node_class is None:
        return FileInputs()
    try:
        definition = node_class.INPUT_TYPES()
        names = set()
        choices = {}
        for group in ("required", "optional"):
            inputs = definition.get(group) if isinstance(definition, Mapping) else None
            for name, spec in inputs.items() if isinstance(inputs, Mapping) else ():
                if not isinstance(name, str):
                    continue
                if _is_file_input(spec):
                    names.add(name)
                elif (listed := _combo_choices(spec)) is not None:
                    choices[name] = listed
    except Exception as e:  # noqa: BLE001 - one node's definition mustn't stop the plan.
        # Any node's definition can fail, such as a custom node's that lists a missing folder.
        # Its inputs then aren't attached, which the job's own error makes clear.
        label = getattr(node_class, "__name__", type(node_class).__name__)
        logger.warning("Couldn't read the inputs of node %s: %s", _shown(label), _shown(e))
        return FileInputs()
    return FileInputs(names, choices)


def _is_file_input(spec: Any) -> bool:
    if not isinstance(spec, (tuple, list)) or not spec:
        return False
    if isinstance(spec[0], str) and spec[0] in CAPTURE_INPUT_TYPES:
        return True
    options = spec[1] if len(spec) > 1 else None
    return isinstance(options, Mapping) and any(options.get(key) is True for key in UPLOAD_OPTIONS)


def _combo_choices(spec: Any) -> frozenset[str] | None:
    """
    A combo input's choices, when they're all strings, in the forms ComfyUI checks a value
    against: ([choices], options) in a V1 definition, or ("COMBO", {"options": [choices]}) in a
    V3 one.
    """
    if not isinstance(spec, (tuple, list)) or not spec:
        return None
    options = spec[1] if len(spec) > 1 else None
    listed: Any
    if isinstance(spec[0], list):
        listed = spec[0]
    elif spec[0] == "COMBO" and isinstance(options, Mapping):
        listed = options.get("options")
    else:
        return None
    if not isinstance(listed, list) or not listed:
        return None
    if not all(isinstance(choice, str) for choice in listed):
        return None
    return frozenset(listed)


def get_local_assets(
    workflow: Mapping[str, Any],
    *,
    input_dir: str | os.PathLike[str],
    output_dir: str | os.PathLike[str] | None = None,
    temp_dir: str | os.PathLike[str] | None = None,
    file_inputs: Mapping[str, Collection[str]] | None = None,
    model_folders: ModelFolders | None = None,
) -> LocalAssets:
    """
    Returns the existing local files the workflow loads: the files its file inputs name, such as
    a LoadImage's image, and the files in the folders its folder loaders read. file_inputs is by
    node type, as workflow_file_inputs finds them. Without it, the inputs of ComfyUI's own
    loaders in CORE_FILE_INPUTS are read.

    No other input is read, so a prompt, or any other text in a shared workflow, can't attach a
    file by naming it. A file input, or a combo input whose value is one of its choices, names a
    file in ComfyUI's input folder, such as "fox.png" or "cats/fox.mpg", or with "[input]",
    "[output]" or "[temp]", a file in that folder. An absolute path isn't attached: the artist
    can add files from anywhere in the panel. Neither is a file or a folder's entry that leads
    out of its folder through a link. Each of those adds a warning, as do text inputs that hold
    file paths. A file is attached whatever its extension, including a model file's, such as a
    .onnx file that a node lists from the input folder.

    model_folders is folder_paths.folder_names_and_paths. A combo input whose value names a
    model file that a model folder has too, as <root>/<name>, loads it from there, unless the
    input lists the input folder, as _lists_its_folder decides. So a checkpoint loader's model
    that has a copy in the input folder isn't attached from there: the job attaches the model,
    and the loader never reads the copy.
    """
    base = Path(os.path.abspath(input_dir))
    resolver = _Resolver(
        {
            "input": base,
            "output": Path(os.path.abspath(output_dir)) if output_dir else None,
            "temp": Path(os.path.abspath(temp_dir)) if temp_dir else None,
        }
    )
    file_inputs = CORE_FILE_INPUTS if file_inputs is None else file_inputs

    filenames: set[Path] = set()
    warnings: list[str] = []
    # The inputs that hold a file path but aren't file inputs, as (node ID, input name).
    paths: list[tuple[Any, str]] = []
    for node_id, node in workflow.items():
        inputs = node.get("inputs") if isinstance(node, Mapping) else None
        class_type = node.get("class_type") if isinstance(node, Mapping) else None
        if not isinstance(inputs, Mapping) or not isinstance(class_type, str):
            continue
        marked = file_inputs.get(class_type, ())
        choices = marked.choices if isinstance(marked, FileInputs) else {}
        for name, value in inputs.items():
            # A link to another node's output is a list.
            if not isinstance(value, str):
                continue
            if name not in marked and value not in choices.get(name, ()):
                if isinstance(name, str) and _holds_a_path(value):
                    paths.append((node_id, name))
                continue
            # Such as a checkpoint loader's model, which the job attaches from its model folder.
            if name not in marked and _from_a_model_folder(
                resolver, model_folders, value, choices[name]
            ):
                continue
            try:
                path, problem = resolver.resolve(value)
            except (OSError, ValueError):
                # An over-long or otherwise invalid path can't be one of the workflow's files.
                continue
            if path is not None:
                filenames.add(path)
            elif problem:
                warnings.append(
                    f"Node {_shown(node_id)} loads {_shown(value)!r}, which {problem}. Add it "
                    "with Add files… if the job needs it."
                )
    if paths:
        warnings.append(_paths_warning(paths))

    # Job attachments would upload what every link in a folder points to, so a folder is
    # attached as the files in it that stay in the input folder.
    folders: dict[Path, list[Path]] = {}
    for folder, listing in list_input_folders(workflow, base, warnings).items():
        shown = _shown(folder.relative_to(base).as_posix())
        if listing.too_big:
            warnings.append(
                f"The folder {shown!r} {listing.too_big}, so it isn't attached. Add it with Add "
                "folder… if the job needs it."
            )
            continue
        filenames.update(listing.files)
        folders[folder] = listing.files
        if listing.outside:
            names = [_shown(path.relative_to(folder).as_posix()) for path in listing.outside]
            more = f", and {len(names) - 5} more" if len(names) > 5 else ""
            warnings.append(
                f"Entries in the folder {shown!r} that link outside ComfyUI's input folder "
                f"aren't attached: {', '.join(names[:5])}{more}."
            )

    return LocalAssets(sorted(filenames), [], list(dict.fromkeys(warnings)), folders)


def _holds_a_path(value: str) -> bool:
    """
    Whether a text input's value looks like the path of a media file or folder for a node to
    load, without checking the disk: a name with an image, video, audio or 3D extension, a path
    on a drive, a UNC path, a path in the home folder, or an absolute path of two parts or more,
    such as /data/frames. A relative path without such an extension isn't one, since output
    prefixes such as renders/shot look like that, and nor is "/imagine". Model names are left to
    model discovery, and URLs to the nodes that download them.
    """
    if len(value) > _MAX_VALUE_LENGTH or "://" in value or any(c in value for c in "\n\r\0"):
        return False
    annotated = _ANNOTATED.fullmatch(value)
    name = (annotated["name"] if annotated else value).strip()
    if not name or name.lower().endswith(MODEL_EXTENSIONS):
        return False
    if PurePosixPath(name.replace("\\", "/")).suffix.lower() in MEDIA_EXTENSIONS:
        return True
    if _PATH_START.match(name):
        return True
    return name.startswith(("/", "\\")) and len(_SEPARATORS.split(name.strip("\\/"))) > 1


def _paths_warning(paths: Sequence[tuple[Any, str]]) -> str:
    """A warning about text inputs that hold file paths, which names the first few."""
    if len(paths) == 1:
        [(node_id, name)] = paths
        return (
            f"Node {_shown(node_id, 20)}'s {_shown(name, 40)} input holds a file path, which "
            "isn't attached. Add it with Add files… if the job needs it."
        )
    named = [
        f"node {_shown(node_id, 20)}'s {_shown(name, 40)}"
        for node_id, name in paths[:_MAX_NAMED_INPUTS]
    ]
    more = f", and {len(paths) - len(named):,} more" if len(paths) > len(named) else ""
    return (
        f"These inputs hold file paths, which aren't attached: {', '.join(named)}{more}. Add the "
        "files with Add files… if the job needs them."
    )


def write_asset_references(assets: LocalAssets, path: Path) -> Path:
    """
    Writes asset_references.yaml in the job bundle format. Outputs aren't listed because the job
    template's OutputDir path parameter already covers them.
    """

    def block(key: str, paths: Iterable[Path], indent: str) -> list[str]:
        paths = list(paths)
        if not paths:
            return [f"{indent}{key}: []"]
        # A JSON string is also a valid, quoted YAML string.
        return [f"{indent}{key}:"] + [
            f"{indent}- {json.dumps(str(p), ensure_ascii=False)}" for p in paths
        ]

    lines = [
        "assetReferences:",
        "  inputs:",
        *block("filenames", assets.filenames, "    "),
        *block("directories", assets.directories, "    "),
        "  outputs:",
        *block("directories", [], "    "),
        *block("referencedPaths", [], "  "),
    ]
    write_private_text(path, "\n".join(lines) + "\n")
    return path


def find_local_model(folders: ModelFolders, directory: str, name: str) -> Path | None:
    """
    The file ComfyUI would load for this folder type and name, or None. folders is
    folder_paths.folder_names_and_paths: each value is (directories, extensions). The directories
    are searched in order. name may include a subfolder.
    """
    entry = folders.get(directory)
    if not entry:
        return None
    try:
        roots = entry[0]
    except (TypeError, KeyError):
        return None
    if isinstance(roots, (str, bytes)):
        return None
    for root in roots:
        try:
            path = _Resolver._contained(Path(root), name)
        except (OSError, ValueError, TypeError):
            continue
        if path is not None and path.is_file():
            return path
    return None


def model_id(directory: str, name: str) -> str:
    """
    What identifies a local model: its model folder and the name the workflow loads it by, such
    as checkpoints/sd.safetensors. Two models can share a name in different folders.
    """
    return f"{directory}/{name}"


def model_name(key: str) -> str:
    """The name part of a model ID. ComfyUI's model folder names don't contain "/"."""
    return key.split("/", 1)[-1]


def stage_local_models(
    models: Mapping[str, Path], directories: Mapping[str, str], dest: Path
) -> dict[str, Path]:
    """
    Places each model at dest/<directory>/<name> and returns the path of each, by model ID.
    models and directories are by model ID too. The destination matches the model folders in the
    job's extra model paths config, so ComfyUI on the worker loads the original file name from the
    mapped model directory. A hard link is used when the destination is on the same volume;
    otherwise the file is copied. A file that cannot be placed is logged and left out.
    """
    staged: dict[str, Path] = {}
    for key, source in models.items():
        directory = directories.get(key)
        name = model_name(key)
        relative = _model_relative_path(directory, name)
        if relative is None:
            continue
        try:
            target = _Resolver._contained(dest, relative)
        except (OSError, ValueError):
            continue
        if target is None or not source.is_file():
            logger.warning("Not staging model %r from %s", name, source)
            continue
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                try:
                    os.link(source, target)
                except OSError as e:
                    # Such as a model on another drive. The copy is deleted with the bundle.
                    logger.warning(
                        "Copying model %r into the job bundle, since it can't be linked from %s: %s",
                        name,
                        source,
                        e,
                    )
                    shutil.copy2(source, target)
        except OSError:
            logger.exception("Couldn't stage model %r from %s", name, source)
            continue
        staged[key] = target
    return dict(sorted(staged.items()))


# Left out of staged node packs: version control, caches and Python virtual environments.
_SKIPPED_NODE_DIRS = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        "__pycache__",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        "node_modules",
    }
)


# Left out of staged node packs: files that usually hold credentials, such as an API-backed
# pack's keys. Job attachments can be read by anyone who can use the queue. Settings files such
# as config.json are kept, since packs need them to run, so a list of names can't catch every
# secret: the panel lets the artist leave a whole pack out.
_SECRET_NODE_FILES = (
    # Environment files, such as .env.local and prod.env.
    ".env",
    ".env.*",
    "*.env",
    ".envrc",
    # Keys and certificates.
    "*.pem",
    "*.key",
    "*.p12",
    "*.pfx",
    "*.ppk",
    "*.jks",
    "*.keystore",
    "id_rsa",
    "id_dsa",
    "id_ecdsa",
    "id_ed25519",
    # Tokens and API keys, such as hf_token and api_key.txt. tokenizer.json isn't one.
    "token",
    "token.*",
    "*_token",
    "*_token.*",
    "*-token",
    "*-token.*",
    "api_key",
    "api_key.*",
    "*_api_key",
    "*_api_key.*",
    "apikey",
    "apikey.*",
    # Credentials of other tools.
    ".netrc",
    ".git-credentials",
    ".npmrc",
    ".pypirc",
    ".pgpass",
    ".htpasswd",
    ".boto",
    ".s3cfg",
    ".dockercfg",
    "kubeconfig",
    "*.kubeconfig",
    "credentials",
    "credentials.*",
    "service_account*.json",
    "service-account*.json",
    "client_secret*.json",
    "secrets.json",
    "secrets.toml",
    "secrets.yaml",
    "secrets.yml",
)


_NODE_CODE_SUFFIXES = (".py", ".pyi", ".js", ".mjs")


def _is_secret_node_file(name: str) -> bool:
    name = name.lower()
    # A code file is the pack's own, such as a credentials.py that its nodes import, or its web
    # extension's JavaScript.
    if name.endswith(_NODE_CODE_SUFFIXES):
        return False
    return any(fnmatch.fnmatch(name, pattern) for pattern in _SECRET_NODE_FILES)


def _ignore_node_files(root: Path, directory: str, names: list[str], log: bool = True) -> set[str]:
    """
    The entries of a pack's folder to leave out of the job. root is the pack's folder's
    real_path. copytree follows links, so an entry is attached only when it resolves inside the
    pack, and is checked as its target as well as by its own name. A link to a folder in the pack
    is left out: the folder is attached under its own name, and following it could loop. Every
    entry is resolved, not only symbolic links, since Python doesn't count a Windows directory
    junction as one.
    """
    warn = logger.warning if log else _quiet
    ignored = set()
    real_directory = str(real_path(directory))
    for name in names:
        path = Path(directory, name)
        if _skipped_node_entry(name, path):
            ignored.add(name)
            continue
        target = real_path(path)
        is_link = str(target) != os.path.join(real_directory, name)
        if not target.is_relative_to(root):
            warn("Leaving %s out of the job: it links outside the pack", path)
            ignored.add(name)
        elif not (path.is_file() or path.is_dir()):
            # Such as a named pipe, which would block the copy, or a link to nothing.
            warn("Leaving %s out of the job: it isn't a file or a folder", path)
            ignored.add(name)
        elif is_link and path.is_dir():
            warn(
                "Leaving %s out of the job: it links to a folder in the pack, which is attached "
                "under its own name",
                path,
            )
            ignored.add(name)
        elif is_link and _in_skipped_node_entry(root, target):
            warn("Leaving %s out of the job: it links to a file that's left out", path)
            ignored.add(name)
        elif path.is_file() and (_is_secret_node_file(name) or _is_secret_node_file(target.name)):
            warn("Leaving %s out of the job: it can hold credentials", path)
            ignored.add(name)
    return ignored


def _quiet(*_args: Any) -> None:
    pass


def _skipped_node_entry(name: str, path: Path) -> bool:
    """Version control, caches, compiled Python and virtual environments."""
    return name in _SKIPPED_NODE_DIRS or name.endswith(".pyc") or (path / "pyvenv.cfg").is_file()


def _in_skipped_node_entry(root: Path, target: Path) -> bool:
    """Whether a link's target in the pack is, or is inside, an entry that's left out."""
    path = root
    for part in target.relative_to(root).parts:
        path = path / part
        if _skipped_node_entry(part, path):
            return True
    return False


def _link_or_copy(source: str, target: str, copied: list[str] | None = None) -> str:
    """
    Hard links source to target, or copies it, such as from another drive, into copied. A link is
    resolved first, so the target holds the file itself on every platform: Windows would otherwise
    hard link the link.
    """
    source = os.path.realpath(source)
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)
        if copied is not None:
            copied.append(source)
    return target


# Counting a pack's files stops here. Planning stays quick for a pack with a folder of models.
MAX_COUNTED_NODE_FILES = 100_000


@dataclass
class NodePackSize:
    """What a custom node pack adds to a job, leaving out what staging leaves out."""

    bytes: int = 0
    files: int = 0
    # False when the pack has more than MAX_COUNTED_NODE_FILES files, and counting stopped.
    complete: bool = True


def node_pack_size(source: Path) -> NodePackSize:
    """The size and file count of a custom node pack, as staging would attach it."""
    size = NodePackSize()
    if not source.is_dir():
        size.bytes, size.files = _file_size(source), 1
        return size
    root = real_path(source)
    # Following links is bounded: the ignore rules leave out every link to a folder in the pack.
    for directory, folders, files in os.walk(source, followlinks=True):
        ignored = _ignore_node_files(root, directory, folders + files, log=False)
        folders[:] = [folder for folder in folders if folder not in ignored]
        for name in files:
            if name in ignored:
                continue
            if size.files == MAX_COUNTED_NODE_FILES:
                size.complete = False
                return size
            size.bytes += _file_size(Path(directory, name))
            size.files += 1
    return size


def _file_size(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


def stage_local_node_packs(packs: Mapping[str, Path], dest: Path) -> dict[str, Path]:
    """
    Places each custom node pack at dest/<name>: a pack folder is linked file by file, a
    single-file custom node as one file. Files are hard linked when the destination is on the
    same volume, and copied otherwise. Version control, cache and virtual environment folders
    are left out of folders. A pack that cannot be placed is logged and left out.
    """
    staged: dict[str, Path] = {}
    # Packs from two custom node folders, such as MyPack and mypack, would share one folder on a
    # file system that ignores case.
    folded: dict[str, str] = {}
    for name, source in packs.items():
        if not name or name != source.name or PurePath(name).name != name or name in (".", ".."):
            logger.warning("Not staging custom node pack %r from %s", name, source)
            continue
        if name.casefold() in folded:
            logger.warning(
                "Not staging custom node pack %r from %s: its name and %r differ in case alone",
                name,
                source,
                folded[name.casefold()],
            )
            continue
        folded[name.casefold()] = name
        target = dest / name
        copied: list[str] = []
        try:
            if source.is_dir():
                # The pack's own folder can be a link, such as to a checkout elsewhere.
                shutil.copytree(
                    source,
                    target,
                    ignore=functools.partial(_ignore_node_files, real_path(source)),
                    copy_function=functools.partial(_link_or_copy, copied=copied),
                    dirs_exist_ok=True,
                )
            elif source.is_file() and source.suffix == ".py":
                target.parent.mkdir(parents=True, exist_ok=True)
                if not target.exists():
                    _link_or_copy(str(source), str(target), copied)
            else:
                logger.warning("Not staging custom node pack %r from %s", name, source)
                continue
        except (OSError, shutil.Error):
            logger.exception("Couldn't stage custom node pack %r from %s", name, source)
            if target.is_dir():
                shutil.rmtree(target, ignore_errors=True)
            else:
                target.unlink(missing_ok=True)
            continue
        if copied:
            # Copying takes time and space. The copies are deleted with the bundle.
            logger.warning(
                "Copied %d files of custom node pack %r into the job bundle, since they can't be "
                "linked from %s",
                len(copied),
                name,
                source,
            )
        staged[name] = target
    return dict(sorted(staged.items()))


def _model_relative_path(directory: str | None, name: str) -> str | None:
    """`directory/name` with separators normalized. `..` is refused."""
    if not isinstance(directory, str) or not name:
        return None
    parts = (*PurePath(directory).parts, *PurePath(name).parts)
    if ".." in parts:
        return None
    return "/".join(parts) or None


def find_workflow_local_models(
    ui_workflow: Any, api_workflow: Mapping[str, Any], folders: ModelFolders
) -> tuple[dict[str, Path], dict[str, str]]:
    """
    Local files for the models the workflow loads. The names are the same list as
    workflow_models. The folder comes from the loader's properties, or from the subgraph
    definition when the file name is on a subgraph widget. Without a folder, or when the folder
    doesn't have the file, every registered model folder is searched, and a name found in more
    than one folder is attached from each, since the workflow doesn't say which loader reads
    which. Missing files are logged and omitted.

    Returns, by model ID, the local path and folder type of each file to stage as a job attachment.
    """
    if not isinstance(api_workflow, dict):
        return {}, {}
    known = _model_directories(ui_workflow)
    found: dict[str, Path] = {}
    directories: dict[str, str] = {}
    for name in workflow_models(api_workflow):
        located = _search_local_models(folders, name, known.get(name, []))
        if not located:
            logger.warning("No local file for model %r in folders %r", name, known.get(name))
        for path, folder in located:
            found[model_id(folder, name)] = path
            directories[model_id(folder, name)] = folder
    return found, directories


@dataclass
class PackModels:
    """
    What pack_provided_models finds: the models that the workflow names only as one of its nodes'
    own choices for an input, and that no registered model folder has.
    """

    # The ones that no folder the node could list has, so the pack provides them, such as DWPose
    # Estimator's dw-ll_ucoco_384_bs5.torchscript.pt, which comfyui_controlnet_aux downloads into
    # a folder of its own. They get no warning.
    provided: set[str] = field(default_factory=set)
    # The ones that a node lists from a folder that isn't a model folder, such as comfy_mtb's
    # face restoration models in models/face_restore, by name, with that folder. The job can't
    # attach them, so they keep a warning.
    unregistered: dict[str, Path] = field(default_factory=dict)


def pack_provided_models(
    api_workflow: Any,
    file_inputs: Mapping[str, Collection[str]],
    folders: ModelFolders,
    listed: Sequence[Path] = (),
) -> PackModels:
    """
    The models the workflow loads, as workflow_models lists them, that it names only as one of
    its nodes' own choices for an input, and that no registered model folder has, other than
    custom_nodes, as <root>/<name> or as <root>/<name without its leading folders>. A loader
    that lists a model folder offers only the files in it, so a model this machine doesn't have
    isn't one of its choices. file_inputs is by node type, as workflow_file_inputs finds them.

    listed is the other folders a node could list its choices from, as listing_folders finds
    them. A model is in one when it's a file there, and so is every choice of that input that
    names a model file: that node lists the folder, and the model is unregistered. Otherwise the
    pack provides it, such as a pack's fixed names, which it downloads when the node runs. The
    SAM2 loader offers 8, and downloads only the one the workflow chooses into models/sam2.
    """
    found = PackModels()
    for name, uses in _named_only_in(api_workflow, file_inputs, _is_a_choice).items():
        if _in_a_model_folder(folders, name):
            continue
        folder = next(
            (
                folder
                for folder in listed
                for value, choices in uses
                if _lists(folder, value, choices)
            ),
            None,
        )
        if folder is None:
            found.provided.add(name)
        else:
            found.unregistered[name] = folder
    return found


def input_file_models(
    api_workflow: Any,
    file_inputs: Mapping[str, Collection[str]] | None,
    *,
    input_dir: str | os.PathLike[str],
    output_dir: str | os.PathLike[str] | None = None,
    temp_dir: str | os.PathLike[str] | None = None,
    model_folders: ModelFolders | None = None,
) -> set[str]:
    """
    The models the workflow loads, as workflow_models lists them, that get_local_assets attaches
    as input files instead, such as a .onnx or .pt file that a node lists from ComfyUI's input
    folder. The workflow names each only as the value of a file input, or of a combo input that
    lists the folder its file is in, as _lists_its_folder decides, and the file is there. So a
    checkpoint loader's model that's also in the input folder is still a model. file_inputs,
    model_folders and the input folders are as for get_local_assets.
    """
    resolver = _Resolver(
        {
            "input": Path(os.path.abspath(input_dir)),
            "output": Path(os.path.abspath(output_dir)) if output_dir else None,
            "temp": Path(os.path.abspath(temp_dir)) if temp_dir else None,
        }
    )

    def attached(value: str) -> bool:
        try:
            return resolver.resolve(value)[0] is not None
        except (OSError, ValueError):
            return False

    def is_input_file(
        name: Any, value: str, marked: Collection[str], choices: Mapping[Any, frozenset[str]]
    ) -> bool:
        if name in marked:
            return attached(value)
        offered = choices.get(name, frozenset())
        return (
            value in offered
            and attached(value)
            and _lists_its_folder(resolver, model_folders, value, offered)
        )

    file_inputs = CORE_FILE_INPUTS if file_inputs is None else file_inputs
    return set(_named_only_in(api_workflow, file_inputs, is_input_file))


def listing_folders(models_dir: str | os.PathLike[str] | None, folders: ModelFolders) -> list[Path]:
    """
    The folders that a node could list its models from that aren't ComfyUI's model folders: each
    folder directly in its models folder (folder_paths.models_dir) that isn't a registered folder
    type's, such as models/face_restore, which comfy_mtb lists its face restoration models from,
    and models/sam2, where the SAM2 loader downloads its models. A folder that can't be read is
    left out. ComfyUI's input folder isn't one: get_local_assets attaches a model file that a node
    lists from there, or warns that it can't.
    """
    found: list[Path] = []
    if not models_dir:
        return found
    registered = {
        os.path.normcase(os.path.abspath(root))
        for entry in folders.values()
        for root in _folder_entry(entry)[0]
    }
    try:
        entries = sorted(Path(os.path.abspath(models_dir)).iterdir())
    except (OSError, ValueError):
        return found
    for entry in entries:
        try:
            if entry.is_dir() and os.path.normcase(str(entry)) not in registered:
                found.append(entry)
        except OSError:
            continue
    return found


def _is_a_choice(
    name: Any, value: str, marked: Collection[str], choices: Mapping[Any, frozenset[str]]
) -> bool:
    return value in choices.get(name, ())


def _named_only_in(
    api_workflow: Any,
    file_inputs: Mapping[str, Collection[str]],
    where: Callable[[Any, str, Collection[str], Mapping[Any, frozenset[str]]], bool],
) -> dict[str, list[tuple[str, frozenset[str]]]]:
    """
    The models the workflow loads, as workflow_models lists them, that it names only as the
    whole value of inputs for which where(input name, value, the node type's file inputs, their
    choices) holds, each with those values and the input's choices. Wherever else the workflow
    names a model, such as in a dict, under another input or in a node with no definition, it's
    loaded as any other. file_inputs is by node type, as workflow_file_inputs finds them.
    """
    if not isinstance(api_workflow, dict):
        return {}
    uses: dict[str, list[tuple[str, frozenset[str]]]] = {}
    # The workflow without those inputs, which names the models it loads anywhere else.
    elsewhere: dict[Any, Any] = {}
    for node_id, node in api_workflow.items():
        if not isinstance(node, dict) or not isinstance(node.get("inputs"), dict):
            continue
        class_type = node.get("class_type")
        marked = file_inputs.get(class_type, ()) if isinstance(class_type, str) else ()
        choices = marked.choices if isinstance(marked, FileInputs) else {}
        kept = {}
        for name, value in node["inputs"].items():
            if isinstance(value, str) and where(name, value, marked, choices):
                offered = choices.get(name, frozenset())
                uses.setdefault(value.replace("\\", "/"), []).append((value, offered))
            else:
                kept[name] = value
        elsewhere[node_id] = {"inputs": kept}
    only = set(workflow_models(api_workflow)) - set(workflow_models(elsewhere))
    return {name: uses[name] for name in sorted(only) if name in uses}


def _in_a_model_folder(folders: ModelFolders, name: str) -> bool:
    """
    Whether a registered model folder, other than custom_nodes, has the model: as <root>/<name>,
    as model discovery finds it, or as <root>/<name without its leading folders>. A node can list
    a model with its folder's name in front, such as Impact Subpack's bbox/face_yolov8m.pt from
    ultralytics_bbox, which can be a folder of its own on other storage.
    """
    parts = name.split("/")
    return any(_search_local_models(folders, "/".join(parts[i:]), ()) for i in range(len(parts)))


def _a_model_folder_has(folders: ModelFolders, name: str) -> bool:
    """
    Whether a registered model folder, other than custom_nodes, has the model as <root>/<name>:
    the file that model discovery attaches for it.
    """
    return bool(_search_local_models(folders, name.replace("\\", "/"), ()))


def _from_a_model_folder(
    resolver: _Resolver, folders: ModelFolders | None, value: str, offered: Collection[str]
) -> bool:
    """
    Whether a combo input that offers these choices loads its value from a model folder, rather
    than from ComfyUI's input, output or temp folder: the value names a model file, a model
    folder has it as <root>/<name>, and the input doesn't list the folder the resolver finds it
    in. One that a model folder has only by its name without its leading folders isn't attached
    as a model, so its copy in the input folder is the one the job gets.
    """
    if not folders or not value.lower().endswith(MODEL_EXTENSIONS):
        return False
    return _a_model_folder_has(folders, value) and not _lists_its_folder(
        resolver, folders, value, offered
    )


def _lists_its_folder(
    resolver: _Resolver, folders: ModelFolders | None, value: str, offered: Collection[str]
) -> bool:
    """
    Whether a combo input that offers these choices lists the folder that the resolver finds its
    value in, such as Impact's ImageReceiver, which lists ComfyUI's input folder, as far as the
    disk shows: the value and every other choice that names a model file are files there, one
    that a link leads out of the folder to included, and either a choice that doesn't name a
    model file is a file there too, such as ImageReceiver's images, or a model folder doesn't
    have them all as <root>/<name>. A loader that lists a model folder offers that folder's model
    files, and placeholders such as "None", so a copy of its value in the input folder is there
    by chance, and the loader's other models aren't. When a model folder has every one, the input
    is taken to list the model folder, as a loader with one model does.
    """
    models = {value, *(choice for choice in offered if choice.lower().endswith(MODEL_EXTENSIONS))}
    if not all(resolver.is_file(name) for name in models):
        return False
    if any(
        not choice.lower().endswith(MODEL_EXTENSIONS) and resolver.is_file(choice)
        for choice in offered
    ):
        return True
    return not (folders and all(_a_model_folder_has(folders, name) for name in models))


def _lists(folder: Path, value: str, choices: Collection[str]) -> bool:
    """
    Whether a node input that offers these choices lists the folder, as far as the disk shows:
    its value is a file there, and so is every choice that names a model file. A pack's fixed
    names aren't all in a folder it downloads only the one it needs into.
    """
    for name in (
        value,
        *(choice for choice in choices if choice.lower().endswith(MODEL_EXTENSIONS)),
    ):
        try:
            path = _Resolver._contained(folder, name)
            if path is None or not path.is_file():
                return False
        except (OSError, ValueError):
            return False
    return True


def find_workflow_local_embeddings(
    api_workflow: Any, folders: ModelFolders, platform: str = sys.platform
) -> dict[str, LocalEmbedding]:
    """
    The textual-inversion embeddings the workflow's prompts name, as workflow_embeddings lists
    them, by PromptEmbedding.name, with this machine's files for each. A file is found as
    ComfyUI's load_embed finds it, in the embeddings folders: the name as it is, then with
    .safetensors, .pt and .bin, in each embeddings folder and in every folder inside one. A name
    that leads out of the folder isn't one, and neither is a file that a link inside the folder
    leads to, unless its name ends in one of the folder type's extensions.

    ComfyUI on Windows and macOS (platform) finds a file whatever the capitals of its name, and
    the workers, which run Linux, don't. When the files found that way have one spelling, they're
    attached, and LocalEmbedding.names says how the job's copy of the workflow writes the name.
    A name with no file is logged and has none.
    """
    if not isinstance(api_workflow, dict):
        return {}
    lookups = workflow_embeddings(api_workflow)
    search = _EmbeddingSearch(folders) if lookups else None
    found: dict[str, LocalEmbedding] = {}
    for names in lookups:
        embedding = found.setdefault(names[-1], LocalEmbedding())
        if search is not None:
            search.find(names, platform in _IGNORES_CAPITALS, embedding)
    for name, embedding in found.items():
        embedding.files = dict(sorted(embedding.files.items()))
        if embedding.files:
            embedding.capitals, embedding.refused, embedding.unsearched = (), (), False
        else:
            logger.warning("No local file for the embedding %r", _shown(name))
    return dict(sorted(found.items()))


class _EmbeddingSearch:
    """
    Finds embeddings' files as ComfyUI's load_embed does. The folders are walked once, and what's
    in each is indexed by name, so a name is only looked for in the folders that have it.
    """

    def __init__(self, folders: ModelFolders):
        # Each embeddings folder, with its real path.
        self.roots: list[tuple[Path, Path]] = []
        # Each folder searched, followed links too, in order, by its root's index in roots.
        self.folders: list[tuple[int, Path]] = []
        # Whether every folder was searched.
        self.complete = True
        # What's in each folder, and each by its name in lowercase.
        self._listings: dict[Path, tuple[frozenset[str], dict[str, str]]] = {}
        # The folders each name is in, by its name in lowercase, as indexes into folders.
        self._index: dict[str, list[int]] = {}
        roots, extensions = _folder_entry(folders.get(EMBEDDINGS))
        self.extensions = extensions
        seen: set[str] = set()
        for root in roots:
            top = Path(os.path.normpath(root))
            try:
                self.roots.append((top, real_path(top)))
                self._walk(top, seen)
            except (OSError, ValueError):
                continue
            if not self.complete:
                logger.warning(
                    "Not searching for embeddings in more than %d folders", len(self.folders)
                )
                break

    def _walk(self, top: Path, seen: set[str]) -> None:
        """
        Lists the last root's folder and every folder in it, following links, as os.walk does,
        top down and each folder's folders by name. Only a link's real path is looked up, as the
        others' follow from their parents', and each real folder is listed once.
        """
        pending = [(top, os.path.realpath(top))]
        while pending:
            folder, real = pending.pop()
            # A link to a folder above it would otherwise be followed forever.
            if real in seen:
                continue
            if len(self.folders) >= MAX_EMBEDDING_FOLDERS:
                self.complete = False
                return
            try:
                with os.scandir(folder) as listing:
                    entries = list(listing)
            except OSError:
                continue
            seen.add(real)
            subfolders = []
            for entry in entries:
                try:
                    if entry.is_dir():
                        subfolders.append(entry)
                except OSError:
                    pass
            _, lowered = self._listed(folder, [entry.name for entry in entries])
            for name in lowered:
                self._index.setdefault(name, []).append(len(self.folders))
            self.folders.append((len(self.roots) - 1, folder))
            for entry in sorted(subfolders, key=lambda entry: entry.name, reverse=True):
                try:
                    linked = entry.is_symlink() or entry.is_junction()
                except OSError:
                    linked = True
                inside = os.path.realpath(entry.path) if linked else os.path.join(real, entry.name)
                pending.append((Path(entry.path), inside))

    def _listed(
        self, folder: Path, entries: Iterable[str]
    ) -> tuple[frozenset[str], dict[str, str]]:
        names = sorted(set(entries))
        lowered: dict[str, str] = {}
        for name in names:
            lowered.setdefault(name.lower(), name)
        self._listings[folder] = frozenset(names), lowered
        return self._listings[folder]

    def _listing(self, folder: Path) -> tuple[frozenset[str], dict[str, str]]:
        """What's in a folder, and each by its name in lowercase."""
        if folder in self._listings:
            return self._listings[folder]
        try:
            entries = os.listdir(folder)
        except OSError:
            entries = []
        return self._listed(folder, entries)

    def _file(self, folder: Path, parts: Sequence[str], exact: bool) -> Path | None:
        """
        The file at parts inside folder, with each name spelled as it is, or else only matching
        in lowercase. The folder's own listing decides, so the check is the same on every OS.
        """
        path = folder
        for part in parts:
            names, lowered = self._listing(path)
            if part in names:
                spelled: str | None = part
            else:
                spelled = None if exact else lowered.get(part.lower())
            if spelled is None:
                return None
            path = path / spelled
        try:
            return path if path.is_file() else None
        except (OSError, ValueError):
            return None

    def _attachable(self, path: Path, real_root: Path) -> bool:
        """
        Whether a file found for a name can be attached. A link in the embeddings folder can lead
        anywhere, and the name as it is, without an extension, is tried first, so a file that a
        link leads to outside the folder is attached only when it's named like a model.
        """
        if os.path.splitext(path.name)[1].lower() in self.extensions:
            return True
        return leads_inside(path, real_root)

    def _candidates(self, root: int, parts: Sequence[str]) -> list[int]:
        """The folders of a root, in order, that have what parts starts with."""
        if len(parts) > 1:
            keys = [parts[0].lower()]
        else:
            keys = [(parts[0] + extension).lower() for extension in _EMBEDDING_EXTENSIONS]
        return sorted(
            {
                index
                for key in keys
                for index in self._index.get(key, ())
                if self.folders[index][0] == root
            }
        )

    def find(self, names: Sequence[str], ignores_capitals: bool, into: LocalEmbedding) -> None:
        """
        Adds an embedding's files to into, from the first of names that ComfyUI here loads a file
        for, as ComfyUI tries them, or else what it found that can't be attached.
        """
        for name in names:
            if self._find(name, ignores_capitals, into):
                return
        if not self.complete:
            into.unsearched = True

    def _find(self, name: str, ignores_capitals: bool, into: LocalEmbedding) -> bool:
        """
        Adds the files ComfyUI here loads for one name to into. In each folder, that's the first
        of the name and the names with each extension that's a file, spelled as the name is or,
        with ignores_capitals, otherwise. Returns whether there was one, attached or not.
        """
        exact: dict[str, Path] = {}
        written: str | None = None
        respelled: dict[str, dict[str, Path]] = {}
        capitals: list[str] = []
        refused: list[str] = []
        found = False
        named = _name_parts(name)
        if not named:
            return False
        for root, (top, real_root) in enumerate(self.roots):
            for index in self._candidates(root, named):
                folder = self.folders[index][1]
                # As load_embed does, the name is joined onto each folder, and names a file only
                # inside it. So ../embeddings/x is in a folder named embeddings, not in the rest.
                try:
                    inside = _Resolver._contained(folder, name)
                except (OSError, ValueError, TypeError):
                    continue
                if inside is None:
                    continue
                parts = inside.relative_to(os.path.normpath(folder)).parts
                near = False
                for extension in _EMBEDDING_EXTENSIONS:
                    candidate = (*parts[:-1], parts[-1] + extension)
                    path = self._file(folder, candidate, exact=True)
                    spelled = path is not None
                    if path is None:
                        path = self._file(folder, candidate, exact=False)
                        if path is None:
                            continue
                        if not ignores_capitals:
                            # Neither ComfyUI here nor on the workers loads it. Spelled as the
                            # first such file is, the name would load that file from this folder.
                            if not near and self._attachable(path, real_root):
                                capitals.append(_relative_name(top, path))
                            near = True
                            continue
                    found = True
                    relative = _relative_name(top, path)
                    key = model_id(EMBEDDINGS, relative)
                    if not self._attachable(path, real_root):
                        refused.append(relative)
                    elif spelled:
                        exact.setdefault(key, path)
                        written = written or _job_name(name, parts, candidate, extension)
                    elif new := _job_name(name, parts, path.relative_to(folder).parts, extension):
                        respelled.setdefault(new, {}).setdefault(key, path)
                    else:
                        capitals.append(relative)
                    # ComfyUI loads this one from this folder, and doesn't look further in it.
                    break
        files: dict[str, Path] = {}
        if exact and written:
            # A file spelled as the name is comes first, as on the workers.
            files, into.names[name] = exact, written
        elif len(respelled) == 1:
            [(new, files)] = respelled.items()
            into.names[name] = new
        else:
            # Each spelling is another name, so the workers can't load them all.
            capitals.extend(model_name(key) for same in respelled.values() for key in same)
        into.files.update((key, path) for key, path in files.items() if key not in into.files)
        into.capitals = tuple(dict.fromkeys([*into.capitals, *capitals]))
        into.refused = tuple(dict.fromkeys([*into.refused, *refused]))
        return found


def _name_parts(name: str) -> tuple[str, ...]:
    """
    The parts of the file that name leads to inside any folder it names a file in, such as
    ("x",) for ../embeddings/x, which leads back into a folder named embeddings. No parts for
    a path of its own, such as /x, or D:x on Windows, which the workers read as a file's name.
    """
    try:
        path = PurePath(os.path.normpath(name))
    except (TypeError, ValueError):
        return ()
    if path.anchor:
        return ()
    parts = path.parts
    climbs = 0
    while climbs < len(parts) and parts[climbs] == os.pardir:
        climbs += 1
    # A name climbs back into a folder through as many folders as it climbs out of.
    return parts[2 * climbs :]


def _folder_entry(entry: Any) -> tuple[list[str], frozenset[str]]:
    """
    A folder type's directories and extensions, from its entry in folder_paths, or none of
    either when the entry isn't one. Not "", which would be the current folder.
    """
    roots: Any = []
    extensions: Any = ()
    if entry:
        try:
            roots = entry[0]
            extensions = entry[1] if len(entry) > 1 else ()
        except (TypeError, KeyError, IndexError):
            roots, extensions = [], ()
    if isinstance(roots, (str, bytes)):
        roots = []
    try:
        roots = [os.fspath(root) for root in roots if isinstance(root, (str, os.PathLike))]
        lowered = frozenset(value.lower() for value in extensions if isinstance(value, str))
    except TypeError:
        return [], frozenset()
    return [root for root in roots if isinstance(root, str) and root], lowered


# Where a name's folders are split. On Windows, \ is one too.
_SEPARATORS = re.compile(r"[\\/]" if os.name == "nt" else "/")


def _job_name(
    name: str, parts: Sequence[str], spelled: Sequence[str], extension: str
) -> str | None:
    """
    name as the job's copy of the workflow writes it, so that ComfyUI on a worker finds the file
    at spelled, the parts ComfyUI here found for it and their extension: with / between folders,
    and each folder and file name spelled as the file's is. None when that can't be written in
    name's place, as for a file whose extension has other capitals.
    """
    last = spelled[-1]
    if extension:
        if not last.endswith(extension):
            return None
        last = last[: -len(extension)]
    respelled = [*spelled[:-1], last]
    written = _SEPARATORS.split(name)
    if written == list(parts):
        if any(len(old) != len(new) for old, new in zip(written, respelled)):
            return None
        return "/".join(respelled)
    # A name that ComfyUI reads after tidying it, such as ./x, is only written with /.
    return _SEPARATORS.sub("/", name) if respelled == list(parts) else None


def _relative_name(root: Path, path: Path) -> str:
    return "/".join(path.relative_to(root).parts)


def embedding_label(name: str) -> str:
    """An embedding as the panel's warnings name it: as a prompt does, on one line."""
    return f"embedding:{_shown(name)}"


def embedding_files_label(names: Sequence[str]) -> str:
    """Files in the embeddings folder, by name, as the panel's warnings list them."""
    shown = [_shown(name) for name in names[:3]]
    if len(names) > 3:
        return ", ".join(shown) + f", and {len(names) - 3} more"
    if len(shown) < 3:
        return " and ".join(shown)
    return ", ".join(shown[:-1]) + f", and {shown[-1]}"


def _model_directories(ui_workflow: Any) -> dict[str, list[tuple[str, bool]]]:
    """
    Maps a model file name written on UI nodes to the ComfyUI folders they load it from, each with
    whether the loader declares it, rather than it being a guess from a subgraph.
    """
    subgraphs = _subgraphs_by_id(ui_workflow)
    # Each subgraph is indexed once, however many nodes are instances of it.
    indexes: dict[str, _SubgraphIndex] = {}
    directories: dict[str, list[tuple[str, bool]]] = {}
    nodes = ui_workflow.get("nodes") if isinstance(ui_workflow, Mapping) else None
    if not isinstance(nodes, list):
        return directories
    for node in nodes:
        # mode 2 and 4 are muted and bypassed. Their models aren't in the API workflow.
        if not isinstance(node, Mapping) or node.get("mode") in (2, 4):
            continue
        node_type = node.get("type")
        index = None
        if isinstance(node_type, str) and node_type in subgraphs:
            index = indexes.get(node_type)
            if index is None:
                index = indexes[node_type] = _SubgraphIndex(subgraphs[node_type])
        widgets = _widget_names_by_value(node) if index else {}
        declared = _node_models(node)
        for filename in _model_filenames(node):
            hint = _model_directory(declared, filename, widgets.get(filename, ()), index)
            # workflow_models normalizes separators, so the lookup key has to match.
            folders = directories.setdefault(filename.replace("\\", "/"), [])
            if hint and hint not in folders:
                folders.append(hint)
    return directories


def _is_model_filename(value: str) -> bool:
    if len(value) > _MAX_VALUE_LENGTH or "://" in value:
        return False
    if any(char in value for char in "\n\r\0"):
        return False
    return PurePath(value).suffix.lower() in MODEL_EXTENSIONS


def _model_filenames(node: Mapping[str, Any]) -> list[str]:
    """
    Model file names written anywhere on a UI node, such as in its widgets and properties and in
    their dicts and lists, with spaces around them stripped. Download URLs are left out, but LoRAs
    switched off in Power Lora Loader aren't. The names are only looked up for the folders of the
    ones that workflow_models lists, so the extra ones are harmless.
    """
    found: dict[str, None] = {}

    def add(value: str) -> str:
        filename = value.strip()
        if _is_model_filename(filename):
            found.setdefault(filename)
        return value

    _map_strings(node, add)
    return list(found)


def _node_models(node: Mapping[str, Any]) -> list[dict[str, Any]]:
    properties = node.get("properties")
    if not isinstance(properties, Mapping):
        return []
    models = properties.get("models")
    if not isinstance(models, list):
        return []
    return [model for model in models if isinstance(model, dict)]


def _subgraphs(ui_workflow: Any) -> list[Mapping[str, Any]]:
    if not isinstance(ui_workflow, Mapping):
        return []
    definitions = ui_workflow.get("definitions")
    if not isinstance(definitions, Mapping):
        return []
    subgraphs = definitions.get("subgraphs")
    if not isinstance(subgraphs, list):
        return []
    return [subgraph for subgraph in subgraphs if isinstance(subgraph, Mapping)]


def _subgraphs_by_id(ui_workflow: Any) -> dict[str, Mapping[str, Any]]:
    return {
        subgraph_id: subgraph
        for subgraph in _subgraphs(ui_workflow)
        if isinstance(subgraph_id := subgraph.get("id"), str)
    }


def _widget_inputs(node: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    inputs = node.get("inputs")
    if not isinstance(inputs, list):
        return []
    return [
        item
        for item in inputs
        if isinstance(item, Mapping) and isinstance(item.get("widget"), dict)
    ]


def _widget_name(item: Mapping[str, Any]) -> str | None:
    name = item["widget"].get("name")
    if isinstance(name, str):
        return name
    fallback = item.get("name")
    return fallback if isinstance(fallback, str) else None


def _widget_names_by_value(node: Mapping[str, Any]) -> dict[str, list[str]]:
    """Each string widget value on a node, with the names of the widgets that hold it."""
    names: dict[str, list[str]] = {}
    seen: set[tuple[str, str]] = set()

    def add(value: Any, name: Any) -> None:
        if isinstance(value, str) and isinstance(name, str) and (value, name) not in seen:
            seen.add((value, name))
            names.setdefault(value, []).append(name)

    named = node.get("widgets_values_named")
    if isinstance(named, Mapping):
        for key, value in named.items():
            add(value, key)
    widgets = node.get("widgets_values")
    if isinstance(widgets, list):
        for index, item in enumerate(_widget_inputs(node)):
            if index < len(widgets):
                add(widgets[index], _widget_name(item))
    return names


def _directory_from_models(models: Iterable[dict[str, Any]], filename: str) -> str | None:
    for model in models:
        directory = model.get("directory")
        if model.get("name") == filename and isinstance(directory, str):
            return directory
    return None


def _hashable(value: Any) -> bool:
    try:
        hash(value)
    except TypeError:
        return False
    return True


class _SubgraphIndex:
    """
    What a subgraph's widget inputs feed: the links each input has, and, for each link, the first
    inner node that it connects to and that declares a model folder. Built once per subgraph, so
    looking up a file name doesn't read every inner node again.
    """

    def __init__(self, subgraph: Mapping[str, Any]):
        self.input_links: dict[str, list[Any]] = {}
        inputs = subgraph.get("inputs")
        for item in inputs if isinstance(inputs, list) else []:
            ids = item.get("linkIds") if isinstance(item, Mapping) else None
            name = item.get("name") if isinstance(item, Mapping) else None
            if isinstance(name, str) and isinstance(ids, list):
                self.input_links.setdefault(name, []).extend(i for i in ids if _hashable(i))
        # For each link, the position of the first inner node it feeds that declares a folder,
        # and that folder.
        self.first_directory: dict[Any, tuple[int, str]] = {}
        nodes = subgraph.get("nodes")
        for position, inner in enumerate(nodes if isinstance(nodes, list) else []):
            if not isinstance(inner, Mapping) or not isinstance(inner.get("inputs"), list):
                continue
            directory = next(
                (
                    model["directory"]
                    for model in _node_models(inner)
                    if isinstance(model.get("directory"), str)
                ),
                None,
            )
            if directory is None:
                continue
            for item in inner["inputs"]:
                link = item.get("link") if isinstance(item, Mapping) else None
                if link is not None and _hashable(link):
                    self.first_directory.setdefault(link, (position, directory))

    def directory(self, widget_names: Iterable[str]) -> str | None:
        """The folder of the first inner loader that these widget inputs feed, if any."""
        found = [
            self.first_directory[link]
            for name in set(widget_names)
            for link in self.input_links.get(name, ())
            if link in self.first_directory
        ]
        return min(found)[1] if found else None


def _model_directory(
    declared: list[dict[str, Any]],
    filename: str,
    widget_names: Iterable[str],
    subgraph: _SubgraphIndex | None,
) -> tuple[str, bool] | None:
    """
    The folder a node loads a model file from, and whether the node declares it. declared is the
    node's own models, and widget_names the widgets that hold the file name, which a subgraph
    feeds into its inner loaders.
    """
    folder = _directory_from_models(declared, filename)
    if folder:
        return folder, True
    guessed = subgraph.directory(widget_names) if subgraph else None
    return (guessed, False) if guessed else None


# Folder names ComfyUI still accepts from older workflows, as its folder_paths.map_legacy does.
_LEGACY_FOLDERS = {"clip": "text_encoders", "unet": "diffusion_models"}
# Folders ComfyUI registers that don't hold models. A workflow's model name could otherwise
# attach any file from them, such as a custom node pack's cache or settings. Packs are attached
# separately, as a whole.
_NOT_MODEL_FOLDERS = frozenset({"custom_nodes"})


def _search_local_models(
    folders: ModelFolders, name: str, hints: Sequence[tuple[str, bool]]
) -> list[tuple[Path, str]]:
    """
    The local files for a model name, and the folder each was found in. hints are the folders the
    workflow names, each with whether its loader declares it. They're searched first. A loader
    on the worker only reads its declared folder, so when that doesn't have the file, the model
    isn't found. Otherwise, such as for a guess from a subgraph or a folder ComfyUI doesn't
    register, every folder is searched.
    """
    hinted = [
        (_LEGACY_FOLDERS.get(hint, hint) if hint not in folders else hint, declared)
        for hint, declared in hints
    ]
    certain = any(declared and hint in folders for hint, declared in hinted)
    searches = [dict.fromkeys(hint for hint, _ in hinted)]
    if not certain:
        searches.append(dict.fromkeys(folders))
    for candidates in searches:
        located = [
            (path, folder_name)
            for folder_name in candidates
            if folder_name not in _NOT_MODEL_FOLDERS
            and (path := find_local_model(folders, folder_name, name)) is not None
        ]
        if located:
            return located
    return []


def _shown(value: Any, length: int = 60) -> str:
    """
    A value from the workflow for a message, on one line. A long one keeps its end, so a path
    keeps its file name.
    """
    text = re.sub(r"[\s\x00-\x1f\x7f-\x9f]+", " ", str(value)).strip()
    return text if len(text) <= length else "…" + text[-(length - 1) :]


class _Resolver:
    """Finds the file that a file input's value names, in ComfyUI's input, output or temp folder."""

    def __init__(self, roots: Mapping[str, Path | None]):
        self._roots = roots
        self._real_roots: dict[str, Path] = {}
        # Each value is resolved once, such as a sampler's name that a thousand nodes share.
        self._resolved: dict[str, tuple[Path | None, str | None]] = {}

    def _real_root(self, kind: str, root: Path) -> Path:
        # Resolved, so a ComfyUI whose input folder is itself a link, such as to another disk,
        # still attaches the files in it.
        if kind not in self._real_roots:
            self._real_roots[kind] = real_path(root)
        return self._real_roots[kind]

    def resolve(self, value: str) -> tuple[Path | None, str | None]:
        """
        The file a file input's value names, or None, with why it isn't attached when the artist
        should know. The input is known to name a file, so its extension isn't checked: ComfyUI
        lists files by MIME type, such as .mpg videos and .splat 3D files.
        """
        if value not in self._resolved:
            self._resolved[value] = self._resolve(value)
        return self._resolved[value]

    def is_file(self, value: str) -> bool:
        """
        Whether the value names a file in its folder, as resolve reads it, including one that a
        link leads out of the folder to, which resolve refuses.
        """
        try:
            return self._locate(value)[0] is not None
        except (OSError, ValueError):
            return False

    def _resolve(self, value: str) -> tuple[Path | None, str | None]:
        path, problem, kind = self._locate(value)
        root = self._roots.get(kind)
        if path is None or root is None:
            return None, problem
        if not leads_inside(path, self._real_root(kind, root)):
            return None, f"links outside ComfyUI's {kind} folder, so it isn't attached"
        return path, None

    def _locate(self, value: str) -> tuple[Path | None, str | None, str]:
        """
        The file the value names in its folder, whether or not a link leads out of the folder to
        it, or None, with why it isn't attached when the artist should know, and the folder's kind.
        """
        if len(value) > _MAX_VALUE_LENGTH or any(c in value for c in "\n\r\0"):
            return None, None, "input"

        annotated = _ANNOTATED.fullmatch(value)
        kind, name = (annotated["directory"], annotated["name"]) if annotated else ("input", value)
        name = name.strip()
        # Refused before anything is read from the disk. On Windows, checking a UNC
        # (\\server\share) or device (\\?\, \\.\) path contacts that server or device, which can
        # send the user's credentials to a host that a downloaded workflow names. An absolute
        # path can name any file on the disk: the artist adds those in the panel.
        if _ABSOLUTE_PATH.match(name) or PurePath(name).is_absolute():
            return None, "is an absolute path, so it isn't attached automatically", kind
        # Such as "" or ".", which name a folder.
        if not PurePath(name).name:
            return None, None, kind

        root = self._roots.get(kind)
        if root is None:
            return None, None, kind
        path = self._contained(root, name)
        if path is None:
            return None, f"isn't in ComfyUI's {kind} folder, so it isn't attached", kind
        if not path.is_file():
            return None, None, kind
        return path, None, kind

    @staticmethod
    def _contained(directory: Path, name: str) -> Path | None:
        """Joins name onto directory, refusing names that climb out of it (for example `../x`)."""
        path = Path(os.path.normpath(directory / name))
        base = Path(os.path.normpath(directory))
        return path if base in path.parents else None
