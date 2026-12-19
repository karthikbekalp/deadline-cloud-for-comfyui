# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
"""Attach models at stable source paths and map their folders through OpenJD."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from .get_local_assets import ModelFolders, model_name
from .submit import _dump_template, read_job_template, write_private_text

MODEL_ROOTS_ENV = "COMFYUI_MODEL_ROOTS"
_RESERVED_FOLDERS = {"base_path", "is_default", "custom_nodes"}
# OpenJD's limit on an environment variable's value, COMFYUI_MODEL_ROOTS's included.
_VARIABLE_LIMIT = 2048
# A folder inside a model root follows the root's {{Param.…}} in an OpenJD format string, and
# ComfyUI reads each line of an extra model paths value as a path of its own.
_SUBFOLDER = re.compile(r"[^{}\x00-\x1f\x7f]+")

logger = logging.getLogger(__name__)


@dataclass
class ModelAttachments:
    filenames: dict[str, Path]
    values: dict[str, str]


def attach_model_paths(
    models: dict[str, Path],
    directories: dict[str, str],
    template: Path,
    folders: ModelFolders | None = None,
) -> ModelAttachments | None:
    """Update a bundle's template to map original model folders instead of staging copies.

    Only environments advertising COMFYUI_MODEL_ROOTS support this contract. Old studio
    templates, renamed/symlinked files that don't match their logical names, and templates
    without room for the extra parameters retain the existing staging behavior.

    folders is folder_paths.folder_names_and_paths: each value is (directories, extensions).
    A folder type with a folder at or inside a mapped root is mapped to that folder under the
    root's worker path too, as the root's parameter followed by the subfolder, so it needs no
    parameter of its own. Impact Subpack, for example, lists ultralytics_bbox,
    <models>/ultralytics/bbox, and loads the same file through ultralytics.
    """
    if not models:
        return None
    document = read_job_template(template)
    environments = [
        environment
        for environment in document.get("jobEnvironments", [])
        if (environment.get("variables") or {}).get(MODEL_ROOTS_ENV) == "[]"
    ]
    if not environments:
        return None

    roots: dict[tuple[str, Path], None] = {}
    filenames: dict[str, Path] = {}
    for key, source in sorted(models.items()):
        folder = directories.get(key, "")
        name = PurePosixPath(model_name(key).replace("\\", "/"))
        if (
            not re.fullmatch(r"[A-Za-z0-9_]+", folder)
            or folder in _RESERVED_FOLDERS
            or name.is_absolute()
            or not name.parts
            or ".." in name.parts
        ):
            return None
        try:
            source = source.resolve(strict=True)
            if not source.is_file() or len(source.parents) < len(name.parts):
                return None
            root = source.parents[len(name.parts) - 1]
            # Preserve spelling as well as layout: a Windows submission can run on a
            # case-sensitive worker. Symlinks may also resolve to a different name.
            if root.joinpath(*name.parts).parts != source.parts:
                return None
        except (OSError, ValueError):
            return None
        roots[folder, root] = None
        filenames[key] = source

    definitions = document.setdefault("parameterDefinitions", [])
    limit = 200 if "FEATURE_BUNDLE_1" in document.get("extensions", []) else 50
    if len(definitions) + len(roots) > limit:
        return None
    names = {definition["name"] for definition in definitions}
    values: dict[str, str] = {}
    variables: dict[str, str] = {}
    entries: list[list[str]] = []
    for index, (folder, root) in enumerate(roots):
        parameter = f"ComfyModelRoot{index}"
        variable = f"COMFYUI_MODEL_ROOT_{index}"
        if parameter in names or any(
            variable in environment["variables"] for environment in environments
        ):
            return None
        values[parameter] = str(root)
        variables[variable] = "{{Param." + parameter + "}}"
        entries.append([folder, variable])
    # A template OpenJD would refuse can't be submitted, while a staged copy still works.
    if len(json.dumps(entries)) > _VARIABLE_LIMIT:
        return None

    # The number of the last subfolder variable of each root.
    subfolders: dict[int, int] = {}
    inside_roots = _folders_inside(list(roots), folders or {}, list(filenames.values()))
    for folder, index, inside in inside_roots:
        variable = f"COMFYUI_MODEL_ROOT_{index}"
        value = None
        number = subfolders.get(index, 0) + 1
        if inside.parts:
            subfolder = "/".join(inside.parts)
            value = "{{Param.ComfyModelRoot" + str(index) + "}}/" + subfolder
            if not _SUBFOLDER.fullmatch(subfolder) or len(value) > _VARIABLE_LIMIT:
                continue
            # A variable the template defines itself keeps its value: take the next free name.
            while any(
                f"{variable}_{number}" in environment["variables"] for environment in environments
            ):
                number += 1
            variable += f"_{number}"
        if len(json.dumps([*entries, [folder, variable]])) > _VARIABLE_LIMIT:
            logger.warning("Not mapping the %r models folder: too many model folders", folder)
            continue
        entries.append([folder, variable])
        if value is not None:
            subfolders[index] = number
            variables[variable] = value

    for parameter in values:
        definitions.append(
            {
                "name": parameter,
                "type": "PATH",
                "objectType": "DIRECTORY",
                # Only selected files are attached, never the entire model folder.
                "dataFlow": "NONE",
                # The Deadline Cloud library requires a hidden parameter to have a default or a
                # value in parameter_values.yaml, and checks this before it applies the values
                # submitted with the job. The submitted value replaces this empty default.
                "default": "",
                "userInterface": {"control": "HIDDEN"},
            }
        )
    for environment in environments:
        environment["variables"].update(variables)
        environment["variables"][MODEL_ROOTS_ENV] = json.dumps(entries)
    text = (
        json.dumps(document, indent=2)
        if template.suffix.lower() == ".json"
        else _dump_template(document)
    )
    write_private_text(template, text)
    return ModelAttachments(filenames=filenames, values=values)


def _folders_inside(
    roots: Sequence[tuple[str, Path]], folders: ModelFolders, sources: Sequence[Path]
) -> list[tuple[str, int, PurePosixPath]]:
    """
    Each registered folder type with a local folder at or inside one of the model roots, other
    than the roots themselves: the folder type, the index of the nearest root that holds the
    folder, and the folder's path inside that root. A folder that isn't there, or that a link
    takes outside every root, isn't one: the worker has only the files attached under a root.

    Folders that hold one of the attached sources come first, so they're the last to go when
    COMFYUI_MODEL_ROOTS has no room left. Otherwise they're ordered by folder type.
    """
    found: dict[tuple[str, Path], tuple[int, PurePosixPath]] = {}
    # A copy: a pack can register a folder type while the server answers another request.
    for folder, entry in sorted(dict(folders).items(), key=lambda item: item[0]):
        if not re.fullmatch(r"[A-Za-z0-9_]+", folder) or folder in _RESERVED_FOLDERS:
            continue
        try:
            paths = entry[0]
        except (TypeError, KeyError, IndexError):
            continue
        # ComfyUI registers a list. Anything else, such as None or a single path, isn't mapped.
        if not isinstance(paths, (list, tuple, set, frozenset)):
            continue
        if isinstance(paths, (set, frozenset)):
            paths = sorted(paths, key=str)
        for path in paths:
            try:
                local = Path(path).resolve(strict=True)
                if (folder, local) in roots or (folder, local) in found or not local.is_dir():
                    continue
            except (OSError, ValueError, TypeError, RuntimeError):
                continue
            inside = [
                (index, PurePosixPath(*local.relative_to(root).parts))
                for index, (_, root) in enumerate(roots)
                if local.is_relative_to(root)
            ]
            if inside:
                found[folder, local] = min(inside, key=lambda item: len(item[1].parts))
    # A stable sort, so each group keeps its order.
    held = sorted(
        found.items(),
        key=lambda item: not any(source.is_relative_to(item[0][1]) for source in sources),
    )
    return [(folder, index, inside) for (folder, _), (index, inside) in held]
