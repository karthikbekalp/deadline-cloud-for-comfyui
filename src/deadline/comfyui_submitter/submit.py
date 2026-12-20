# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
"""Helpers for routes.py that don't import ComfyUI, so they can be unit tested."""

from __future__ import annotations

import copy
import json
import logging
import math
import os
import re
import shutil
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .values import _LINE_BREAK, TEXT_VALUES, text_values

TEMPLATE_ENV_VAR = "COMFYUI_DEADLINE_JOB_TEMPLATE"
CLI_ENV_VAR = "COMFYUI_DEADLINE_CLI"
# The Python the submitter panel's bridge runs with. By default, the Deadline Cloud CLI's own.
PYTHON_ENV_VAR = "COMFYUI_DEADLINE_PYTHON"
CONDA_CHANNELS_ENV_VAR = "COMFYUI_DEADLINE_CONDA_CHANNELS"
CONFIG_ENV_VAR = "COMFYUI_DEADLINE_CONFIG"

CONFIG_FILE_NAME = "deadline_cloud_submitter.json"
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[3] / CONFIG_FILE_NAME

JOB_TEMPLATE = Path(__file__).parent / "comfy_cli_job_template.yaml"
DEFAULT_WORKFLOW_NAME = "ComfyUI workflow"
# What a model file's name ends with: ComfyUI's supported_pt_extensions, the GGUF loader nodes'
# .gguf, and .onnx, which Impact Pack registers its onnx folder type for. Not every extension a
# folder type is registered for: ComfyUI's own configs and classifiers take .yaml and "", and ""
# would make every string a model's name.
MODEL_EXTENSIONS = (
    ".ckpt", ".pt", ".pt2", ".bin", ".pth", ".safetensors", ".pkl", ".sft",
    ".gguf", ".onnx",
)  # fmt: skip
# An absolute path on any system: one that starts with a separator, including a UNC or Windows
# device path, which starts with two, or with a drive, such as C:\.
_ABSOLUTE_PATH = re.compile(r"[\\/]|[A-Za-z]:[\\/]")

# The oldest CLI the submitter supports. Older libraries don't read BOOL job parameters, and
# before 0.61.0 they fail with a TypeError when the service returns new fields in a queue's job
# attachment settings.
MIN_CLI_VERSION = (0, 61, 0)
# The CLI releases to install: the supported ones, below the next minor release, which the
# submitter isn't tested with. The installer dependency group in pyproject.toml pins the same.
CLI_VERSION_RANGE = ">={},<0.62".format(".".join(map(str, MIN_CLI_VERSION)))
# The first botocore whose Deadline Cloud API can send BOOL job parameters. The CLI accepts older
# ones, which only fail when they create the job.
MIN_BOTOCORE_VERSION = (1, 43, 105)


logger = logging.getLogger(__name__)


class SubmitError(Exception):
    """An error whose message is shown to the artist in ComfyUI."""


def resolve_job_template() -> Path:
    override = os.environ.get(TEMPLATE_ENV_VAR)
    if override:
        template = Path(override)
        if not template.is_file() or template.suffix.lower() not in (".yaml", ".yml", ".json"):
            raise SubmitError(
                f"{TEMPLATE_ENV_VAR} is set to {template}, which isn't a YAML or JSON job template."
            )
        return template
    return JOB_TEMPLATE


def config_path() -> Path:
    return Path(os.environ.get(CONFIG_ENV_VAR) or DEFAULT_CONFIG_PATH)


def load_config() -> dict[str, Any]:
    path = config_path()
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as e:
        raise SubmitError(f"Couldn't read the submitter config {path}: {e}")
    if not isinstance(config, dict):
        raise SubmitError(f"The submitter config {path} isn't a JSON object.")
    return config


def resolve_deadline_cli(config: dict[str, Any] | None = None) -> str:
    """A relative deadline_cli in the config is relative to the config file."""
    configured = os.environ.get(CLI_ENV_VAR)
    source = CLI_ENV_VAR
    if not configured and (config or {}).get("deadline_cli"):
        configured = str(config_path().parent / str((config or {})["deadline_cli"]))
        source = f"deadline_cli in {config_path()}"
    if configured:
        if not (os.path.isfile(configured) and os.access(configured, os.X_OK)):
            raise SubmitError(f"{source} is set to {configured}, which isn't an executable file.")
        return configured
    found = shutil.which("deadline")
    if not found:
        raise SubmitError(
            "The Deadline Cloud CLI wasn't found. Run install_submitter.py to set it up, or install "
            "it into its own Python environment with pip install "
            f'"deadline[gui]{CLI_VERSION_RANGE}" and put it on the PATH or set {CLI_ENV_VAR} to its '
            "`deadline` executable."
        )
    return found


# pip writes this launcher instead of a shebang when the interpreter's path has spaces.
_EXEC_LAUNCHER = re.compile(r"^'''exec' \"?(?P<python>[^\"\n]+?)\"? \"\$0\" \"\$@\"$", re.MULTILINE)


def resolve_cli_python(cli: str) -> str:
    """
    Returns the Python the Deadline Cloud CLI runs with, from its shebang or pip launcher, or
    otherwise the python next to it.
    """
    configured = os.environ.get(PYTHON_ENV_VAR)
    if configured:
        if not (os.path.isfile(configured) and os.access(configured, os.X_OK)):
            raise SubmitError(
                f"{PYTHON_ENV_VAR} is set to {configured}, which isn't an executable file."
            )
        return configured
    candidates = []
    try:
        with open(cli, "rb") as f:
            head = f.read(4096).decode("utf-8", errors="replace")
    except OSError:
        head = ""
    launcher = _EXEC_LAUNCHER.search(head)
    if launcher:
        candidates.append(launcher["python"])
    elif head.startswith("#!"):
        candidates.append(head[2:].splitlines()[0].strip())
    directory = Path(cli).parent
    candidates += [str(directory / name) for name in ("python", "python3", "python.exe")]
    for candidate in candidates:
        if os.path.basename(candidate).lower().startswith("python") and os.path.isfile(candidate):
            return candidate
    raise SubmitError(
        f"Couldn't find the Python that runs the Deadline Cloud CLI {cli}. Set {PYTHON_ENV_VAR} "
        "to it."
    )


PICKER_KINDS = ("files", "folder", "file")
# The panel opens these for attachments and for the job's path parameters, such as its output
# directory, which isn't attached.
_PICKER_PROMPTS = {
    "files": "Choose files for the Deadline Cloud job",
    "folder": "Choose a folder for the Deadline Cloud job",
    "file": "Choose a file for the Deadline Cloud job",
}


def picker_command(kind: str, platform: str = sys.platform) -> list[str] | None:
    """
    Returns the command for a native file or folder dialog, which prints one absolute path per line,
    or None when there isn't one. The browser only chooses the kind: files, a folder, or one file.
    """
    prompt = _PICKER_PROMPTS[kind]
    if platform == "darwin":
        if kind == "folder":
            return ["osascript", "-e", f'POSIX path of (choose folder with prompt "{prompt}")']
        if kind == "file":
            return ["osascript", "-e", f'POSIX path of (choose file with prompt "{prompt}")']
        return [
            "osascript",
            "-e",
            f'set chosen to choose file with prompt "{prompt}" with multiple selections allowed',
            "-e",
            'set output to ""',
            "-e",
            "repeat with item_ in chosen",
            "-e",
            "set output to output & POSIX path of item_ & linefeed",
            "-e",
            "end repeat",
            "-e",
            "return output",
        ]
    if platform == "win32":
        # PowerShell writes in the console code page unless told otherwise, and the server reads
        # the paths as UTF-8, so paths with accents or dashes would come back garbled.
        utf8 = "[Console]::OutputEncoding=[System.Text.Encoding]::UTF8;"
        if kind == "folder":
            script = (
                utf8 + "Add-Type -AssemblyName System.Windows.Forms;"
                "$d=New-Object System.Windows.Forms.FolderBrowserDialog;"
                f"$d.Description='{prompt}';"
                "if($d.ShowDialog() -eq 'OK'){[Console]::Out.Write($d.SelectedPath)}"
            )
        else:
            multiple = "$true" if kind == "files" else "$false"
            script = (
                utf8 + "Add-Type -AssemblyName System.Windows.Forms;"
                "$d=New-Object System.Windows.Forms.OpenFileDialog;"
                f"$d.Title='{prompt}';$d.Multiselect={multiple};"
                "if($d.ShowDialog() -eq 'OK'){[Console]::Out.Write(($d.FileNames -join \"`n\"))}"
            )
        return ["powershell", "-NoProfile", "-STA", "-Command", script]
    if shutil.which("zenity"):
        command = ["zenity", "--file-selection", f"--title={prompt}"]
        if kind == "folder":
            return [*command, "--directory"]
        return [*command, "--multiple", "--separator=\n"] if kind == "files" else command
    return None


def resolve_conda_channels(config: dict[str, Any] | None = None) -> str | None:
    channels = os.environ.get(CONDA_CHANNELS_ENV_VAR) or (config or {}).get("conda_channels")
    if not channels:
        return None
    return " ".join(str(channels).split()) or None


# The oldest comfy release in the Deadline Cloud conda channels.
OLDEST_COMFY_RELEASE = (0, 45)


def comfyui_release(version: Any) -> tuple[int, int] | None:
    """The major and minor numbers of a ComfyUI version such as "0.46.4", or None if it isn't one."""
    match = re.fullmatch(r"v?(\d+)\.(\d+)(\.\d+)?", version) if isinstance(version, str) else None
    return (int(match[1]), int(match[2])) if match else None


def comfy_spec(version: Any) -> str | None:
    """
    The Conda Packages spec for the newest comfy package no newer than a ComfyUI version's
    release, such as comfy<0.47 for ComfyUI 0.46.4. None if version isn't one, or is older than
    OLDEST_COMFY_RELEASE, since no comfy package would match. It has no space before "<", since
    queue environments split Conda Packages into package specs at spaces.
    """
    release = comfyui_release(version)
    if release is None or release < OLDEST_COMFY_RELEASE:
        return None
    return f"comfy<{release[0]}.{release[1] + 1}"


def old_comfyui_warning(version: Any) -> str | None:
    """
    The panel's warning for a ComfyUI older than the oldest comfy package, whose jobs install the
    newest comfy instead, or None for any other version.
    """
    release = comfyui_release(version)
    if release is None or release >= OLDEST_COMFY_RELEASE:
        return None
    oldest = "{}.{}".format(*OLDEST_COMFY_RELEASE)
    return (
        f"This is ComfyUI {version}, and the Deadline Cloud conda channels have comfy {oldest} "
        "and later, so the job installs the newest comfy. Your workflow's custom nodes might not "
        f"work on it. Update ComfyUI to {oldest} or later, or choose a release in Conda Packages, "
        f"such as comfy={oldest}."
    )


def parse_cli_version(output: str) -> tuple[int, ...] | None:
    """Parses `deadline --version` output, for example "deadline, version 0.60.10"."""
    match = re.search(r"version (\d+)\.(\d+)\.(\d+)", output)
    return tuple(int(part) for part in match.groups()) if match else None


def check_cli_version(cli: str, version_output: str) -> None:
    version = parse_cli_version(version_output)
    # Let an unrecognized version through rather than block submissions on a format change.
    if version is not None and version < MIN_CLI_VERSION:
        minimum = ".".join(map(str, MIN_CLI_VERSION))
        raise SubmitError(
            f"The Deadline Cloud CLI at {cli} is version {'.'.join(map(str, version))}, which the "
            f"submitter doesn't support. Upgrade it to {minimum} or later with "
            f'pip install --upgrade "deadline[gui]{CLI_VERSION_RANGE}".'
        )


class _UiNodes:
    """
    A UI-format workflow's nodes, indexed once: the top-level nodes and each subgraph's nodes, by
    ID. A node inside a subgraph has an API ID like "12:137": node 137 of the subgraph that
    top-level node 12 is an instance of.
    """

    def __init__(self, ui_workflow: Any):
        self.top: dict[str, dict[str, Any]] = {}
        self.subgraphs: dict[str, dict[str, dict[str, Any]]] = {}
        # Any subgraph's node, by its own ID, for an API ID whose path can't be followed.
        self.anywhere: dict[str, dict[str, Any]] = {}
        if isinstance(ui_workflow, dict):
            self.top = self._index(ui_workflow.get("nodes"))
            self._add_subgraphs(ui_workflow, depth=0)

    @staticmethod
    def _index(nodes: Any) -> dict[str, dict[str, Any]]:
        index: dict[str, dict[str, Any]] = {}
        for node in nodes if isinstance(nodes, list) else []:
            if isinstance(node, dict):
                index.setdefault(str(node.get("id")), node)
        return index

    def _add_subgraphs(self, value: dict[str, Any], depth: int) -> None:
        definitions = value.get("definitions")
        subgraphs = definitions.get("subgraphs") if isinstance(definitions, dict) else None
        # ComfyUI keeps every subgraph's definition at the top. The depth limit is for nesting.
        if not isinstance(subgraphs, list) or depth > 32:
            return
        for subgraph in subgraphs:
            if not isinstance(subgraph, dict):
                continue
            nodes = self._index(subgraph.get("nodes"))
            self.subgraphs.setdefault(str(subgraph.get("id")), nodes)
            for node_id, node in nodes.items():
                self.anywhere.setdefault(node_id, node)
            self._add_subgraphs(subgraph, depth + 1)

    def find(self, api_id: str) -> dict[str, Any] | None:
        *path, last = api_id.split(":")
        scope: dict[str, dict[str, Any]] | None = self.top
        for part in path:
            instance = scope.get(part) if scope is not None else None
            scope = self.subgraphs.get(str(instance.get("type"))) if instance else None
        node = scope.get(last) if scope is not None else None
        return node or (self.anywhere.get(last) if path else None)


def _describe_missing_node(node_id: str, ui_nodes: _UiNodes) -> str:
    node = ui_nodes.find(node_id)
    if node is None:
        return node_id
    description = f"{node_id} ({node.get('type')}"
    properties = node.get("properties")
    pack = properties.get("cnr_id") if isinstance(properties, dict) else None
    if isinstance(pack, str):
        description += f", from the {pack} node pack"
    return description + ")"


# The most missing nodes an error describes. A workflow can have thousands.
_MAX_DESCRIBED_NODES = 20


# Job bundles hold the artist's workflow, prompts and file paths, so only the user that runs
# ComfyUI can open them. On Windows, files inherit the ACLs of the user directory instead.
PRIVATE_DIR_MODE = 0o700
PRIVATE_FILE_MODE = 0o600


def make_private_dir(path: Path) -> None:
    """Creates a directory, if it's missing, and limits it to its owner."""
    path.mkdir(mode=PRIVATE_DIR_MODE, parents=True, exist_ok=True)
    # mkdir's mode goes through the umask, and an existing directory keeps its own.
    os.chmod(path, PRIVATE_DIR_MODE)


def _private_opener(path: str, flags: int) -> int:
    """Opens a new file with only its owner's permissions."""
    return os.open(path, flags, PRIVATE_FILE_MODE)


def write_private_text(path: Path, text: str) -> None:
    """Writes a file that only its owner can read, whatever the umask."""
    with open(path, "w", encoding="utf-8", opener=_private_opener) as file:
        file.write(text)
    # An existing file keeps its mode when it's opened.
    os.chmod(path, PRIVATE_FILE_MODE)


def validate_api_workflow(workflow: Any, ui_workflow: Any = None) -> dict[str, Any]:
    if not isinstance(workflow, dict) or not workflow:
        raise SubmitError("The workflow is empty.")
    if "nodes" in workflow and "links" in workflow:
        raise SubmitError("The workflow is in UI format. The submitter needs the API format.")
    # ComfyUI leaves out class_type for a node type it has no definition for, so the node can't
    # be turned into the API format.
    missing_ids = [
        str(node_id)
        for node_id, node in workflow.items()
        if not isinstance(node, dict) or "class_type" not in node
    ]
    if missing_ids:
        ui_nodes = _UiNodes(ui_workflow)
        missing = [
            _describe_missing_node(node_id, ui_nodes)
            for node_id in missing_ids[:_MAX_DESCRIBED_NODES]
        ]
        if len(missing_ids) > _MAX_DESCRIBED_NODES:
            missing.append(f"and {len(missing_ids) - _MAX_DESCRIBED_NODES} more")
        raise SubmitError(
            f"This ComfyUI can't convert node {', '.join(missing)} because its node type isn't "
            "installed. Install the missing node packs and restart ComfyUI. Manager > Install "
            "Missing Custom Nodes finds packs from the Comfy Registry. A node with no pack named "
            "here isn't from the registry, so get its code from whoever made the workflow."
        )
    # ComfyUI always writes these as a string and an object, so anything else didn't come from it.
    for node_id, node in workflow.items():
        if not isinstance(node["class_type"], str) or not node["class_type"]:
            raise SubmitError(f"Node {_quoted(node_id)} has no node type in the workflow.")
        if not isinstance(node.get("inputs", {}), dict):
            raise SubmitError(f"Node {_quoted(node_id)} has inputs that aren't an object.")
        if node.get("_meta") is not None and not isinstance(node["_meta"], dict):
            raise SubmitError(f"Node {_quoted(node_id)} has a _meta that isn't an object.")
        if node["class_type"] == "CreateList":
            for key in node.get("inputs", {}):
                ascii_digits = _ANY_LIST_ITEM_INPUT.fullmatch(str(key))
                if _UNICODE_LIST_ITEM_INPUT.fullmatch(str(key)) and not ascii_digits:
                    raise SubmitError(
                        f"Create List {_quoted(node_id)} has an input named {_quoted(key)}, "
                        "numbered with digits that ComfyUI doesn't use."
                    )
                if ascii_digits and not _LIST_ITEM_INPUT.fullmatch(str(key)):
                    raise SubmitError(
                        f"Create List {_quoted(node_id)} has an input numbered past "
                        f"{_MAX_LIST_ITEM_DIGITS} digits, which ComfyUI doesn't make."
                    )
    return workflow


def _quoted(value: Any) -> str:
    """A value from a request, shortened and on one line, to quote in an error message."""
    text = re.sub(r"\s+", " ", str(value))
    return text if len(text) <= 40 else text[:39] + "…"


# Nodes whose folder input names a folder of the input directory, which is sent with the job.
FOLDER_INPUT_NODES = (
    "LoadImageDataSetFromFolder",
    "LoadImageTextDataSetFromFolder",
    "LoadVideoDataSetFromFolder",
    "LoadVideoTextDataSetFromFolder",
)
# The most files a folder loader's folder attaches, so the plan stays quick to make and to show.
# The artist can add a bigger folder in the panel.
MAX_FOLDER_FILES = 10_000
# The most entries read in all the folders of one workflow's folder loaders: files, folders, and
# links that lead out. A folder of empty folders or of links has no files to count.
MAX_FOLDER_ENTRIES = 50_000

# A Create List's item inputs: input0, input1 and so on, or inputs.input0 as ComfyUI's node API
# names them. The number is bounded so it's always safe to read, in the submitter and the task
# script.
_MAX_LIST_ITEM_DIGITS = 9
_LIST_ITEM_INPUT = re.compile(rf"(inputs\.)?input\d{{1,{_MAX_LIST_ITEM_DIGITS}}}", re.ASCII)
_ANY_LIST_ITEM_INPUT = re.compile(r"(inputs\.)?input\d+", re.ASCII)
# Digits in any script, such as Arabic-Indic ones, which Python's \d matches without re.ASCII.
_UNICODE_LIST_ITEM_INPUT = re.compile(r"(inputs\.)?input\d+")
# The _meta keys the submitter writes for the task script. A workflow's own are dropped.
_SUBMITTER_META_PREFIX = "deadline_"


def input_path(input_dir: Path | str, name: Any) -> Path | None:
    """
    The file or folder in ComfyUI's input directory that a node input names, such as "fox.png",
    "fox.png [input]" or "dataset/cats", or None if it names a path outside it.
    """
    if not isinstance(name, str) or not name.strip():
        return None
    if name.endswith(" [input]"):
        name = name[: -len(" [input]")]
    elif re.search(r" \[(output|temp)\]$", name):
        return None
    # ComfyUI checks paths this way too, without resolving symbolic links. The submitter checks
    # links as well, with leads_inside, before it attaches anything.
    base = Path(os.path.abspath(input_dir))
    path = Path(os.path.abspath(base / name))
    return path if path != base and path.is_relative_to(base) else None


def without_long_path_prefix(path: str) -> str:
    r"""
    path without the \\?\ prefix that Windows' realpath adds to a path that's too long to have
    none, so it compares with a path that doesn't have it. \\?\UNC\server\share becomes
    \\server\share. Comparing is all it's for: Windows may need the prefix to open a long path.
    """
    if path[:8].upper() == "\\\\?\\UNC\\":
        return "\\\\" + path[8:]
    if path.startswith("\\\\?\\"):
        return path[4:]
    return path


def real_path(path: Path | str) -> Path:
    """
    path with every link resolved, so a folder that's a link can still be a root, for comparing
    with another real path.
    """
    return Path(without_long_path_prefix(os.fspath(os.path.realpath(path))))


def leads_inside(path: Path | str, root: Path) -> bool:
    """
    Whether path, with every link resolved, is inside root, whose links are resolved already.
    Job attachments uploads what a link points to, so a link in ComfyUI's input folder could
    otherwise attach any file on the disk. Every path is resolved, not only symbolic links, since
    Python doesn't count a Windows directory junction as one.
    """
    try:
        real = real_path(path)
    except (OSError, ValueError):
        return False
    return real != root and real.is_relative_to(root)


def input_folders(
    workflow: Mapping[str, Any], input_dir: Path, warnings: list[str] | None = None
) -> list[Path]:
    """
    Returns the folders in ComfyUI's input directory that the workflow's folder loaders read. A
    folder that leads out of the input directory through a link is left out, with a warning in
    warnings. The folders aren't attached whole: get_local_assets attaches the files in them.
    """
    root = real_path(input_dir)
    folders = set()
    for node_id, node in workflow.items():
        if not isinstance(node, Mapping) or node.get("class_type") not in FOLDER_INPUT_NODES:
            continue
        inputs = node.get("inputs")
        folder = inputs.get("folder") if isinstance(inputs, Mapping) else None
        path = input_path(input_dir, folder)
        if path is None or not path.is_dir():
            continue
        if leads_inside(path, root):
            folders.add(path)
        elif warnings is not None:
            warnings.append(
                f"Node {_quoted(node_id)} loads the folder {_quoted(folder)!r}, which links "
                "outside ComfyUI's input folder, so it isn't attached. Add it with Add folder… "
                "if the job needs it."
            )
    return sorted(folders)


@dataclass
class FolderFiles:
    """What list_input_folders found in a folder loader's folder."""

    # The files that are attached, sorted.
    files: list[Path] = field(default_factory=list)
    # The entries that lead out of ComfyUI's input folder, which aren't attached, sorted.
    outside: list[Path] = field(default_factory=list)
    # Why nothing in the folder is attached when it's too big to list, to follow "The folder
    # 'cats' ", such as "has more than 10,000 files". None when it's listed in full.
    too_big: str | None = None


class _Budget:
    """The entries left to read in one workflow's folders."""

    def __init__(self, entries: int):
        self.left = entries


def list_input_folders(
    workflow: Mapping[str, Any], input_dir: Path, warnings: list[str] | None = None
) -> dict[Path, FolderFiles]:
    """
    The files in each folder that input_folders finds, by folder, as attachments and task lists
    both see them, so a folder whose files aren't attached is never split into tasks. The folders
    share MAX_FOLDER_ENTRIES, and each attaches at most MAX_FOLDER_FILES files. A folder that
    goes past either attaches nothing.
    """
    root = real_path(input_dir)
    budget = _Budget(MAX_FOLDER_ENTRIES)
    return {
        folder: _list_folder(folder, root, budget)
        for folder in input_folders(workflow, input_dir, warnings)
    }


def _list_folder(folder: Path, root: Path, budget: _Budget) -> FolderFiles:
    """
    The files in a folder and its subfolders, and the entries that lead out of root, the real
    path of ComfyUI's input folder. Each symbolic link and Windows directory junction is
    resolved; any other entry of a folder inside root is inside it too, so the walk stays linear
    in the folder's size. A link to a folder in the input folder isn't followed, so walking can't
    loop. A link to a file in it is attached under its own name.
    """
    files: list[Path] = []
    outside: list[Path] = []
    pending = [folder]
    while pending:
        directory = pending.pop()
        # (name, whether it's a link or junction, whether it's a folder, whether it's a file)
        found: list[tuple[str, bool, bool, bool]] = []
        try:
            with os.scandir(directory) as entries:
                for entry in entries:
                    budget.left -= 1
                    if budget.left < 0:
                        return FolderFiles(
                            too_big=f"takes the workflow's folders past {MAX_FOLDER_ENTRIES:,} "
                            "entries"
                        )
                    try:
                        linked = entry.is_symlink() or entry.is_junction()
                        found.append(
                            (
                                entry.name,
                                linked,
                                not linked and entry.is_dir(follow_symlinks=False),
                                not linked and entry.is_file(follow_symlinks=False),
                            )
                        )
                    except OSError:
                        continue
        except (OSError, ValueError):
            continue
        for name, linked, is_dir, is_file in sorted(found):
            path = directory / name
            if not linked:
                if is_dir:
                    pending.append(path)
                elif is_file:
                    files.append(path)
            else:
                try:
                    real = real_path(path)
                except (OSError, ValueError):
                    continue
                if not real.is_relative_to(root):
                    outside.append(path)
                elif path.is_file():
                    # A link to a folder in the input folder isn't followed.
                    files.append(path)
            if len(files) > MAX_FOLDER_FILES:
                return FolderFiles(too_big=f"has more than {MAX_FOLDER_FILES:,} files")
    return FolderFiles(sorted(files), sorted(outside))


def without_submitter_meta(workflow: dict[str, Any]) -> dict[str, Any]:
    """
    A copy of an API workflow without the _meta keys that the submitter writes for the task
    script. A shared workflow's own could make the task script follow a list, or load files, that
    the panel never showed.
    """
    workflow = copy.deepcopy(workflow)
    for node in workflow.values():
        meta = node.get("_meta") if isinstance(node, dict) else None
        if isinstance(meta, dict):
            for key in [key for key in meta if str(key).startswith(_SUBMITTER_META_PREFIX)]:
                del meta[key]
    return workflow


def _dump_template(job_template: dict[str, Any]) -> str:
    """Writes a job template as YAML, with multiline strings, such as scripts, as literal blocks."""
    import yaml

    class TemplateDumper(yaml.SafeDumper):
        pass

    TemplateDumper.add_representer(
        str,
        lambda dumper, value: dumper.represent_scalar(
            "tag:yaml.org,2002:str", value, style="|" if "\n" in value else None
        ),
    )
    return yaml.dump(job_template, Dumper=TemplateDumper, sort_keys=False, width=100)


# What makes a string a prompt rather than one model's name: more than one line, an embedding,
# which a prompt names as embedding:name.safetensors, or the \) that escapes a prompt's closing
# parenthesis. \( alone isn't one: on Windows, it starts a subfolder such as (old).
_PROMPT = re.compile(r"[\r\n]|embedding:|\\\)", re.IGNORECASE)


def _is_model_name(value: str) -> bool:
    """
    Whether a string in a workflow names a model file: it ends with a model extension, and isn't a
    URL, which a node downloads a model from, or a prompt. workflow_models lists these, and
    with_forward_slash_model_names writes them with /, so the job loads each model by the name
    it's attached under.
    """
    return (
        value.lower().endswith(MODEL_EXTENSIONS)
        and "://" not in value
        and not _PROMPT.search(value)
    )


def _is_link(value: Any) -> bool:
    """
    Whether an input's value is a link to another node's output, [node_id, output], as ComfyUI
    reads it. ComfyUI reads only an input's whole value as a link.
    """
    return (
        isinstance(value, list)
        and len(value) == 2
        and isinstance(value[0], str)
        and isinstance(value[1], (int, float))
    )


def _map_strings(
    value: Any, change: Callable[[str], str], loaded_only: bool = False, key: Any = None
) -> Any:
    """
    A copy of value, with change(text) in place of each string in it, including the strings in
    its dicts and lists, such as rgthree Power Lora Loader's
    {"on": true, "lora": "x.safetensors", "strength": 1}. change is called on each in order, so
    it can collect them too. What's under a "url" key, where a node downloads a model from, is
    left as it is, and so, with loaded_only, is a LoRA that's switched off in Power Lora Loader or
    a fork that saves it the same way: a dict with "lora" and "strength", whose "on" is false.
    The node doesn't load it.
    """
    if key == "url":
        return value
    if isinstance(value, str):
        return change(value)
    if isinstance(value, Mapping):
        if loaded_only and value.get("on") is False and "lora" in value and "strength" in value:
            return value
        return {name: _map_strings(item, change, loaded_only, name) for name, item in value.items()}
    if isinstance(value, list):
        return [_map_strings(item, change, loaded_only) for item in value]
    return value


def _map_input_strings(inputs: Any, change: Callable[[str], str], loaded_only: bool = False) -> Any:
    """
    A copy of a node's inputs, with change(text) in place of each string in them, as _map_strings
    finds them. An input that links to another node's output is left as it is: the node ID in it
    isn't a model name, even one that ends with a model extension.
    """
    if not isinstance(inputs, dict):
        return inputs
    return {
        key: value if _is_link(value) else _map_strings(value, change, loaded_only, key)
        for key, value in inputs.items()
    }


def workflow_models(api_workflow: dict[str, Any]) -> list[str]:
    """
    Lists the model files the workflow loads, written with /: each string input that names a
    model file, and each one in an input's dicts and lists, as _map_input_strings finds them.
    Prompts aren't listed, and neither is a LoRA that's switched off in Power Lora Loader, which
    isn't loaded. The
    submitter attaches a local copy of each one this machine has in ComfyUI's model folders,
    unless the job template can't attach models or the artist removed it. The job fails unless
    the workers already have the models it doesn't attach.
    """
    models: set[str] = set()

    def add(value: str) -> str:
        if _is_model_name(value):
            models.add(value.replace("\\", "/"))
        return value

    for node in api_workflow.values():
        if isinstance(node, dict):
            _map_input_strings(node.get("inputs"), add, loaded_only=True)
    return sorted(models)


# How ComfyUI's text encoders read a textual-inversion embedding in a prompt, embedding:name, as
# SDTokenizer does in comfy/sd1_clip.py. The submitter reads prompts the same way, so that the job
# attaches the embeddings a local run loads. In order, ComfyUI:
#   1. reads \( and \) as parentheses that don't weight, which _ESCAPED stands in for;
#   2. splits the prompt into parts by its weights: (a fox:1.2) is the part "a fox", and (a fox)
#      is too;
#   3. starts a word at embedding: at the start of a part or after a space, and nowhere else;
#   4. takes the name up to the first space, < or [, as in embedding:x<lora:y:1>, and tries it
#      without the commas around it too.
_EMBEDDING = "embedding:"
_EMBEDDING_WORD = re.compile(r"(?<=\s)embedding:")
_EMBEDDING_NAME_END = re.compile(r"[<\[]")
# ComfyUI's own stand-ins, two characters each, so a position in the prompt doesn't move.
_ESCAPED = {"\\)": "\0\1", "\\(": "\0\2"}
_PARENTHESIS = re.compile(r"[()]")
# The most parentheses read in one prompt. A prompt nested more deeply than any artist's could
# otherwise keep the panel's plan busy, as the parts in each pair are read again for each pair.
_MAX_PROMPT_PARENTHESES = 100_000


@dataclass(frozen=True)
class PromptEmbedding:
    """An embedding a prompt names."""

    # The names ComfyUI tries, in order: as written, then without the commas around it, as in
    # "embedding:easynegative, lowres".
    names: tuple[str, ...]
    # Where the name is in the prompt.
    start: int
    end: int

    @property
    def name(self) -> str:
        """The name the panel shows, without the commas around it."""
        return self.names[-1]


def _escaped(text: str) -> str:
    for escape, stand_in in _ESCAPED.items():
        text = text.replace(escape, stand_in)
    return text


def _unescaped(text: str) -> str:
    for escape, stand_in in _ESCAPED.items():
        text = text.replace(stand_in, escape[1])
    return text


def _bracketed(text: str, start: int, end: int) -> list[tuple[int, int]]:
    """
    The pieces of text[start:end] as ComfyUI's parse_parentheses cuts them: each pair of
    parentheses at the outer level, and what's between them. A ) without its ( is part of a
    piece, and so is everything up to the next ( that brings the count back to 0.
    """
    pieces: list[tuple[int, int]] = []
    piece = start
    depth = 0
    for match in _PARENTHESIS.finditer(text, start, end):
        at = match.start()
        if text[at] == "(":
            if depth == 0:
                if at > piece:
                    pieces.append((piece, at))
                piece = at
            depth += 1
        else:
            depth -= 1
            if depth == 0:
                pieces.append((piece, at + 1))
                piece = at + 1
    if end > piece:
        pieces.append((piece, end))
    return pieces


def _is_weight(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True


def _prompt_parts(text: str) -> list[tuple[int, int]]:
    """
    Where the parts of an escaped prompt are, as ComfyUI's token_weights splits it by its
    weights: the inside of each pair of parentheses, without a :weight at its end, is read again
    the same way. In the order they're in the prompt.
    """
    parts: list[tuple[int, int]] = []
    pending = [(0, len(text))]
    budget = _MAX_PROMPT_PARENTHESES
    while pending:
        start, end = pending.pop()
        budget -= text.count("(", start, end) + text.count(")", start, end)
        if budget < 0:
            logger.warning("Not reading the rest of a prompt nested this deeply for embeddings")
            break
        for first, last in _bracketed(text, start, end):
            if last - first < 2 or text[first] != "(" or text[last - 1] != ")":
                parts.append((first, last))
                continue
            first, last = first + 1, last - 1
            colon = text.rfind(":", first, last)
            if colon > first and _is_weight(text[colon + 1 : last]):
                last = colon
            pending.append((first, last))
    return sorted(parts)


def prompt_embeddings(text: str) -> list[PromptEmbedding]:
    """
    The embeddings a prompt names, as ComfyUI's text encoders find them: embedding:x,
    (embedding:x:1.2), embedding:subfolder/x and embedding:x.pt, each at the start of the prompt
    or of a part of it, or after a space. ComfyUI tells capitals apart in embedding:, so
    Embedding:x isn't one, and neither is an_embedding:x.
    """
    if _EMBEDDING not in text:
        return []
    escaped = _escaped(text)
    found: list[PromptEmbedding] = []
    for start, end in _prompt_parts(escaped):
        part = escaped[start:end]
        words = [match.start() for match in _EMBEDDING_WORD.finditer(part)]
        if part.startswith(_EMBEDDING):
            words.insert(0, 0)
        for word, following in zip(words, [*words[1:], len(part)]):
            body = part[word + len(_EMBEDDING) : following]
            tokens = body.split(maxsplit=1)
            # ComfyUI fails the node on an embedding: with no name.
            if not tokens:
                continue
            name = tokens[0]
            cut = _EMBEDDING_NAME_END.search(name)
            if cut:
                name = name[: cut.start()]
            if not name:
                continue
            stripped = name.strip(",")
            at = start + word + len(_EMBEDDING) + len(body) - len(body.lstrip())
            names = (name, stripped) if stripped and stripped != name else (name,)
            found.append(
                PromptEmbedding(tuple(_unescaped(each) for each in names), at, at + len(name))
            )
    return found


def _prompts(node: dict[str, Any]) -> list[str]:
    """
    The text in a node's inputs that a text encoder can read as a prompt, as _map_input_strings
    finds it: every string, since custom nodes pass prompts on, such as Impact Pack's wildcards
    and Easy-Use's prompt nodes. Each line of a Text Values node is a task's prompt.
    """
    inputs = node.get("inputs")
    texts: list[str] = []
    if node.get("class_type") == TEXT_VALUES and isinstance(inputs, dict):
        values = inputs.get("values")
        if isinstance(values, str):
            try:
                texts.extend(text_values(values))
            except ValueError:
                texts.append(values)
            inputs = {key: value for key, value in inputs.items() if key != "values"}

    def add(text: str) -> str:
        texts.append(text)
        return text

    _map_input_strings(inputs, add, loaded_only=True)
    return texts


def workflow_embeddings(api_workflow: dict[str, Any]) -> list[tuple[str, ...]]:
    """
    The textual-inversion embeddings the workflow's prompts name, as prompt_embeddings finds
    them, each as the names ComfyUI tries for it. A prompt that's put together while the
    workflow runs, such as by a wildcard or from text that a link joins, can name others.
    """
    found: dict[tuple[str, ...], None] = {}
    for node in api_workflow.values():
        if isinstance(node, dict):
            for text in _prompts(node):
                found.update(
                    dict.fromkeys(embedding.names for embedding in prompt_embeddings(text))
                )
    return sorted(found)


# tasks.ITEMS_META: the items of a list that the task script splits, from which it makes each
# task's Create List. tasks.py imports this module, so it's named here.
_ITEMS_META = "deadline_items"


def _with_forward_slashes(value: str) -> str:
    """
    value written with /, when it's a model name, as with_forward_slash_model_names says. An
    absolute path is left as it is: it's never attached, and no worker lists it either way.
    """
    if "\\" in value and _is_model_name(value) and not _ABSOLUTE_PATH.match(value):
        return value.replace("\\", "/")
    return value


def _node_with_forward_slashes(node: Any) -> Any:
    """A copy of the node, with the model names in its inputs and task items written with /."""
    if not isinstance(node, dict):
        return node
    node = dict(node)
    if isinstance(node.get("inputs"), dict):
        node["inputs"] = _map_input_strings(node["inputs"], _with_forward_slashes)
    meta = node.get("_meta")
    # The task script matches the task's value to the other deadline_* lists, so only the items
    # change.
    if isinstance(meta, dict) and isinstance(meta.get(_ITEMS_META), list):
        node["_meta"] = {
            **meta,
            _ITEMS_META: _map_strings(meta[_ITEMS_META], _with_forward_slashes),
        }
    return node


def with_forward_slash_model_names(
    api_workflow: dict[str, Any], platform: str = sys.platform
) -> dict[str, Any]:
    """
    The API workflow to write into the job bundle. ComfyUI on Windows lists a model in a subfolder
    as SD1.5\\3d\\x.safetensors, but the workers, which run Linux, list it as
    SD1.5/3d/x.safetensors and refuse the Windows name. So on Windows, each model name is written
    with /: every string in the inputs that workflow_models reads, and every item of a list that
    runs as tasks, that names a model, has a \\, isn't an absolute path and isn't a prompt. That
    includes models this machine doesn't have, which the workers can have on their own storage,
    and LoRAs switched off in Power Lora Loader. Links and URLs are left as they are. On Linux and
    macOS, \\ can be part of a file name, so the workflow is left as it is. api_workflow itself is
    never changed.
    """
    if platform != "win32":
        return api_workflow
    return {key: _node_with_forward_slashes(node) for key, node in api_workflow.items()}


def _prompt_with_embedding_names(text: str, names: Mapping[str, str]) -> str:
    """
    A prompt with each embedding name it names that's in names written as names maps it, in
    place: the characters in between, \\( and \\) in a name too, are left as they are.
    """
    changes = []
    for embedding in prompt_embeddings(text):
        # The first of its names that ComfyUI here loads a file by, as it tries them.
        name = next((each for each in embedding.names if each in names), None)
        if name is not None and names[name] != name and len(names[name]) == len(name):
            changes.append((embedding, name, names[name]))
    if not changes:
        return text
    escaped = _escaped(text)
    characters = list(text)
    for embedding, name, new in changes:
        first = embedding.names[0]
        # Without the commas around it, the name starts after the ones before it.
        at = embedding.start + (0 if name == first else len(first) - len(first.lstrip(",")))
        for old_character, new_character in zip(name, new):
            if old_character in "()" and escaped[at] == "\0":
                # \( or \), two characters in the prompt.
                at += 2
                continue
            if new_character != old_character:
                characters[at] = new_character
            at += 1
    return "".join(characters)


# A Text Values node's line breaks, kept when its values are split.
_LINE_BREAKS = re.compile(f"({_LINE_BREAK.pattern})")


def _node_with_embedding_names(node: Any, names: Mapping[str, str]) -> Any:
    """A copy of the node, with the embedding names in its inputs and task items written anew."""
    if not isinstance(node, dict):
        return node

    def change(text: str) -> str:
        return _prompt_with_embedding_names(text, names)

    node = dict(node)
    inputs = node.get("inputs")
    if isinstance(inputs, dict):
        values = inputs.get("values") if node.get("class_type") == TEXT_VALUES else None
        node["inputs"] = _map_input_strings(inputs, change, loaded_only=True)
        if isinstance(values, str):
            # Each line is its own prompt, as _prompts reads it, and its line breaks stay.
            node["inputs"]["values"] = "".join(
                piece if index % 2 else change(piece)
                for index, piece in enumerate(_LINE_BREAKS.split(values))
            )
    meta = node.get("_meta")
    if isinstance(meta, dict) and isinstance(meta.get(_ITEMS_META), list):
        node["_meta"] = {**meta, _ITEMS_META: _map_strings(meta[_ITEMS_META], change)}
    return node


def with_embedding_names(api_workflow: dict[str, Any], names: Mapping[str, str]) -> dict[str, Any]:
    """
    The API workflow to write into the job bundle, with each embedding name in its prompts
    written as names maps it: a name a prompt writes for an embedding that this machine has, to
    the name that the workers, which run Linux, load the same file by. That's with / between
    folders, where ComfyUI on Windows also reads \\, as in embedding:sub\\x, and on Windows and
    macOS, which find a file whatever the capitals of its name, as the file spells it, as in
    embedding:EasyNegative for easynegative.safetensors. ComfyUI doesn't make the name into
    tokens of the prompt, so the image is the same.

    The prompts are read as workflow_embeddings reads them, each line of a Text Values node on its
    own, and the task items too. The rest of each prompt is left as it is: text that isn't a
    prompt can look like one, such as a pattern that finds embedding:\\S+. api_workflow itself is
    never changed.
    """
    if all(new == name for name, new in names.items()):
        return api_workflow
    return {key: _node_with_embedding_names(node, names) for key, node in api_workflow.items()}


def _workflow_nodes(value: Any):
    """Yields every node of a UI-format workflow, including the nodes inside subgraphs."""
    if not isinstance(value, dict):
        return
    for node in value.get("nodes") or []:
        if isinstance(node, dict):
            yield node
    definitions = value.get("definitions")
    if isinstance(definitions, dict):
        for subgraph in definitions.get("subgraphs") or []:
            yield from _workflow_nodes(subgraph)


def local_node_packs(
    api_workflow: dict[str, Any], loaded_dirs: Mapping[str, Path]
) -> dict[str, Path]:
    """
    The custom node packs to attach, by folder or file name. loaded_dirs maps each node type that
    this ComfyUI loaded from a custom_nodes folder to its pack folder, or single .py file, so
    ComfyUI's own nodes aren't in it. Workers get every pack the workflow uses through job
    attachments. Each path is listed once, however many of its nodes are used.
    """
    packs: dict[str, Path] = {}
    for node in api_workflow.values():
        class_type = node.get("class_type") if isinstance(node, dict) else None
        path = loaded_dirs.get(class_type) if isinstance(class_type, str) else None
        if path is not None:
            packs.setdefault(path.name, path)
    return dict(sorted(packs.items()))


def template_defines_parameter(template: Path, name: str) -> bool:
    """Whether a YAML or JSON job template defines the job parameter `name`."""
    pattern = (
        rf"""^\s*(-\s*)?name:\s*['"]?{re.escape(name)}['"]?\s*$|"name"\s*:\s*"{re.escape(name)}\""""
    )
    try:
        return re.search(pattern, template.read_text(encoding="utf-8"), re.MULTILINE) is not None
    except OSError:
        return False


def safe_name(name: str) -> str:
    stem = name[: -len(".json")] if name.lower().endswith(".json") else name
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._-")
    return stem[:100] or "workflow"


def get_safe_path(user_input: str, base_dir: Path | str) -> Path:
    """
    user_input resolved against base_dir. Raises ValueError when the resolved path would fall
    outside base_dir, for example through ".." segments or a symlink, or when it is base_dir
    itself. realpath resolves both ".." and symlinks, and the boundary check compares against
    base_dir plus a path separator so a sibling such as "base_dir_evil" doesn't pass for a
    child of base_dir.
    """
    base = os.path.realpath(base_dir)
    target = os.path.realpath(os.path.join(base, user_input))
    if not target.startswith(base + os.sep):
        raise ValueError("Access Denied: Path injection attempt detected.")
    return Path(target)


def read_job_template(template: Path) -> dict[str, Any]:
    """Reads a YAML or JSON job template."""
    import yaml

    try:
        text = template.read_text(encoding="utf-8")
        base = json.loads(text) if template.suffix.lower() == ".json" else yaml.safe_load(text)
    except (OSError, ValueError, yaml.YAMLError) as e:
        raise SubmitError(f"Couldn't read the job template {template}: {e}")
    if not isinstance(base, dict):
        raise SubmitError(f"The job template {template} isn't a YAML or JSON object.")
    return base


# The worker capabilities that the panel has their own fields for. Other names are custom ones.
HOST_AMOUNTS = (
    "amount.worker.vcpu",
    "amount.worker.memory",
    "amount.worker.gpu",
    "amount.worker.gpu.memory",
    "amount.worker.disk.scratch",
)
HOST_ATTRIBUTES = ("attr.worker.os.family", "attr.worker.cpu.arch")
# OpenJD saves these first identifiers for its own capabilities and variables.
_RESERVED_CAPABILITY_NAMES = ("worker", "job", "step", "task")
_CAPABILITY_NAME = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]{0,63}(\.[a-zA-Z_][a-zA-Z0-9_]{0,63})*")
_ATTRIBUTE_VALUE = re.compile(r"[a-zA-Z_][a-zA-Z0-9_-]{0,99}")
MAX_JOB_DESCRIPTION = 2048
MAX_JOB_NAME = 128
# Template expressions, which OpenJD would read in a job name, and control characters. A
# description can have tabs and line breaks.
_NAME_FORBIDDEN = re.compile(r"\{\{|\}\}|[\x00-\x1f\x7f-\x9f]")
_DESCRIPTION_FORBIDDEN = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
# Deadline Cloud's limits for the job settings that are whole numbers.
_SETTING_RANGES = {
    "priority": (0, 100),
    "maxFailedTasksCount": (0, 2147483647),
    "maxRetriesPerTask": (0, 2147483647),
    "maxWorkerCount": (1, 2147483647),
}


def _capability_name(name: Any, prefix: str, standard: tuple[str, ...]) -> str:
    if name in standard:
        return name
    custom = name[len(prefix) :] if isinstance(name, str) and name.startswith(prefix) else ""
    if not _CAPABILITY_NAME.fullmatch(custom) or custom.split(".")[0] in _RESERVED_CAPABILITY_NAMES:
        reserved = ", ".join(_RESERVED_CAPABILITY_NAMES)
        raise SubmitError(
            f"Host requirement {name!r} needs a name of letters, numbers and underscores, "
            f"separated by periods, that doesn't start with {reserved}."
        )
    return name


def _host_amount(amount: Any) -> dict[str, Any]:
    if not isinstance(amount, dict):
        raise SubmitError("Each host requirement amount must be an object.")
    name = _capability_name(amount.get("name"), "amount.", HOST_AMOUNTS)
    result: dict[str, Any] = {"name": name}
    for key in ("min", "max"):
        value = amount.get(key)
        if value is None:
            continue
        # JSON from the panel can hold NaN and Infinity, which OpenJD doesn't accept.
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
        ):
            raise SubmitError(f"The {key} of host requirement {name} must be a positive number.")
        result[key] = value
    if len(result) == 1:
        raise SubmitError(f"Host requirement {name} needs a min or a max.")
    if result.get("min", 0) > result.get("max", float("inf")):
        raise SubmitError(f"The min of host requirement {name} is more than its max.")
    return result


def _host_attribute(attribute: Any) -> dict[str, Any]:
    if not isinstance(attribute, dict):
        raise SubmitError("Each host requirement attribute must be an object.")
    name = _capability_name(attribute.get("name"), "attr.", HOST_ATTRIBUTES)
    modes = [mode for mode in ("anyOf", "allOf") if mode in attribute]
    if len(modes) != 1:
        raise SubmitError(f"Host requirement {name} needs either anyOf or allOf.")
    values = attribute[modes[0]]
    if (
        not isinstance(values, list)
        or not values
        or not all(isinstance(value, str) and _ATTRIBUTE_VALUE.fullmatch(value) for value in values)
    ):
        raise SubmitError(
            f"Host requirement {name} needs values of letters, numbers, underscores and dashes, "
            "each starting with a letter or underscore."
        )
    return {"name": name, modes[0]: values}


def host_requirements(value: Any) -> dict[str, Any] | None:
    """
    Checks the panel's host requirements. None keeps the job template's, and an empty result
    removes them, so the job runs on any worker. Raises SubmitError.
    """
    if value is None:
        return None
    if not isinstance(value, dict):
        raise SubmitError("hostRequirements must be an object.")
    result: dict[str, Any] = {}
    for key, check in (("attributes", _host_attribute), ("amounts", _host_amount)):
        listed = value.get(key) or []
        if not isinstance(listed, list):
            raise SubmitError(f"hostRequirements.{key} must be a list.")
        if listed:
            result[key] = [check(item) for item in listed]
    return result


# The spellings OpenJD takes for a BOOL job parameter, in any case.
_TRUE_VALUES = frozenset({"true", "yes", "on", "1"})
_FALSE_VALUES = frozenset({"false", "no", "off", "0"})
_INT_VALUE = re.compile(r"[+-]?\d+")


def parse_bool(value: Any) -> bool | None:
    """A BOOL job parameter's value as OpenJD reads it, or None when OpenJD would refuse it."""
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return {0: False, 1: True}.get(value)
    # OpenJD refuses a value with spaces around it, such as " true".
    text = str(value).lower()
    if text in _TRUE_VALUES:
        return True
    if text in _FALSE_VALUES:
        return False
    return None


def _number(value: Any, kind: str) -> int | float | None:
    """An INT or FLOAT job parameter's value, or None when OpenJD would refuse it."""
    if isinstance(value, bool):
        return None
    if kind == "INT":
        if isinstance(value, int):
            return value
        text = str(value).strip()
        if not _INT_VALUE.fullmatch(text):
            return None
        try:
            return int(text)
        except ValueError:
            # Python refuses a number of over 4300 digits, as OpenJD does.
            return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def check_parameter_values(
    definitions: list[dict[str, Any]], parameters: Mapping[str, Any]
) -> None:
    """
    Checks the values of the job template's BOOL, INT, FLOAT, STRING and PATH parameters as Deadline
    Cloud would, so a bad one is refused before the bundle is created and files are copied for
    it. Parameters the template doesn't define, such as the queue's, are left to the library.
    Raises SubmitError.
    """
    for definition in definitions:
        if not isinstance(definition, dict) or definition.get("name") not in parameters:
            continue
        name = definition["name"]
        value = parameters[name]
        kind = definition.get("type")
        label = (definition.get("userInterface") or {}).get("label") or name
        checked: Any = value
        if kind == "BOOL":
            if parse_bool(value) is None:
                raise SubmitError(f"{label} must be true or false, not {value!r}.")
            continue
        if kind in ("INT", "FLOAT"):
            checked = _number(value, kind)
            if checked is None:
                what = "a whole number" if kind == "INT" else "a number"
                raise SubmitError(f"{label} must be {what}, not {value!r}.")
            low = _number(definition.get("minValue"), kind)
            high = _number(definition.get("maxValue"), kind)
            if low is not None and checked < low:
                raise SubmitError(f"{label} must be at least {low}, not {value!r}.")
            if high is not None and checked > high:
                raise SubmitError(f"{label} must be at most {high}, not {value!r}.")
        elif kind in ("STRING", "PATH"):
            checked = str(value)
            shortest, longest = definition.get("minLength"), definition.get("maxLength")
            if shortest is not None and len(checked) < int(shortest):
                raise SubmitError(f"{label} must be at least {shortest} characters long.")
            if longest is not None and len(checked) > int(longest):
                raise SubmitError(f"{label} must be at most {longest} characters long.")
        else:
            continue
        allowed = definition.get("allowedValues")
        if allowed and checked not in [
            str(item) if kind in ("STRING", "PATH") else _number(item, kind) for item in allowed
        ]:
            choices = ", ".join(str(item) for item in allowed)
            raise SubmitError(f"{label} must be one of {choices}, not {value!r}.")


def job_description(value: Any) -> str | None:
    """Checks the panel's job description. Empty keeps the job template's. Raises SubmitError."""
    if value is None or value == "":
        return None
    if not isinstance(value, str):
        raise SubmitError("description must be a string.")
    if len(value) > MAX_JOB_DESCRIPTION:
        raise SubmitError(f"The job description can't be over {MAX_JOB_DESCRIPTION} characters.")
    if _DESCRIPTION_FORBIDDEN.search(value):
        raise SubmitError(
            "The job description can't have control characters other than tabs and line breaks."
        )
    return value


def check_job_settings(settings: dict[str, Any]) -> None:
    """Checks the panel's job settings against Deadline Cloud's limits. Raises SubmitError."""
    name = settings.get("name")
    if name is not None and (
        not isinstance(name, str)
        or not 1 <= len(name) <= MAX_JOB_NAME
        or _NAME_FORBIDDEN.search(name)
    ):
        raise SubmitError(
            f"The job name must be 1 to {MAX_JOB_NAME} characters, without {{{{, }}}} or "
            "control characters."
        )
    for key, (low, high) in _SETTING_RANGES.items():
        value = settings.get(key)
        # Empty leaves the queue's default.
        if value is None or value == "":
            continue
        if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
            raise SubmitError(f"{key} must be a whole number from {low} to {high}.")
    status = settings.get("targetTaskRunStatus")
    if status not in (None, "") and str(status).upper() not in ("READY", "SUSPENDED"):
        raise SubmitError("targetTaskRunStatus must be READY or SUSPENDED.")


def template_host_requirements(job_template: dict[str, Any]) -> dict[str, Any]:
    """The host requirements of the job template's first step, for the panel to start from."""
    steps = job_template.get("steps")
    first = steps[0] if isinstance(steps, list) and steps else None
    requirements = first.get("hostRequirements") if isinstance(first, dict) else None
    return requirements if isinstance(requirements, dict) else {}


def create_job_bundle(
    template: Path,
    workflow: dict[str, Any],
    name: str,
    dest_dir: Path,
    now: datetime | None = None,
    requirements: dict[str, Any] | None = None,
    description: str | None = None,
    edit: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> tuple[Path, Path]:
    """
    Creates <dest_dir>/<timestamp>_<name>/ with the job template and the API-format workflow, and
    returns the bundle directory and the workflow file. They have to outlive the submitter dialog
    and the job attachments upload. The template is copied as it is, unless edit changes it, such
    as with the workflow's task parameters, or the artist changed its host requirements or
    description.
    """
    suffix = ".json" if template.suffix.lower() == ".json" else ".yaml"
    text = None
    if edit is not None or requirements is not None or description:
        job_template = read_job_template(template)
        if edit is not None:
            job_template = edit(job_template)
        if description:
            job_template["description"] = description
        if requirements is not None:
            for step in job_template.get("steps") or []:
                if requirements:
                    step["hostRequirements"] = requirements
                else:
                    step.pop("hostRequirements", None)
        text = (
            json.dumps(job_template, indent=2)
            if suffix == ".json"
            else _dump_template(job_template)
        )
    now = now or datetime.now(UTC)
    stem = safe_name(name)
    leaf = f"{now.strftime('%Y%m%dT%H%M%S%fZ')}_{stem}"
    # The name comes from the request. safe_name strips traversal, and get_safe_path checks again
    # that the bundle and workflow file land inside dest_dir.
    try:
        bundle_dir = get_safe_path(leaf, dest_dir)
    except ValueError as e:
        raise SubmitError(str(e)) from e
    # Everything in the bundle, such as linked models, is only reachable through these
    # directories, whatever its own permissions.
    make_private_dir(dest_dir)
    bundle_dir.mkdir(mode=PRIVATE_DIR_MODE)
    os.chmod(bundle_dir, PRIVATE_DIR_MODE)
    if text is None:
        text = template.read_text(encoding="utf-8")
    write_private_text(bundle_dir / f"template{suffix}", text)
    try:
        workflow_path = get_safe_path(f"{stem}_api.json", bundle_dir)
    except ValueError as e:
        raise SubmitError(str(e)) from e
    write_private_text(workflow_path, json.dumps(workflow, indent=2))
    return bundle_dir, workflow_path
