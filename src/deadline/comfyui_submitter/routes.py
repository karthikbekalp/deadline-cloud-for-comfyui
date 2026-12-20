# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
"""
The Deadline Cloud routes on the ComfyUI server. ComfyUI's submitter panel plans a submission with
/deadline/plan, calls the Deadline Cloud client library through /deadline/cloud/<command>, and
submits with /deadline/jobs. The library runs in the Deadline Cloud CLI's own Python, through
bridge.py. Background tasks report progress and results over the websocket.
"""

from __future__ import annotations

import asyncio
import ipaddress
import json
import logging
import platform
import re
import secrets
import shutil
import sys
import threading
import time
import uuid
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import folder_paths
import yaml
from aiohttp import web
from server import PromptServer
from yarl import URL

from .get_local_assets import (
    EMBEDDINGS,
    MAX_EMBEDDING_FOLDERS,
    LocalAssets,
    LocalEmbedding,
    PackModels,
    embedding_files_label,
    embedding_label,
    find_workflow_local_embeddings,
    find_workflow_local_models,
    get_local_assets,
    input_file_models,
    listing_folders,
    model_name,
    node_pack_size,
    pack_provided_models,
    stage_local_models,
    stage_local_node_packs,
    workflow_file_inputs,
    write_asset_references,
)
from .model_paths import attach_model_paths
from .prompt_check import Conversion, InputTypes, check_prompt, declared_input_types
from .submit import (
    DEFAULT_WORKFLOW_NAME,
    PICKER_KINDS,
    SubmitError,
    check_cli_version,
    check_job_settings,
    check_parameter_values,
    comfy_spec,
    create_job_bundle,
    host_requirements,
    job_description,
    load_config,
    local_node_packs,
    old_comfyui_warning,
    parse_bool,
    picker_command,
    read_job_template,
    resolve_cli_python,
    resolve_conda_channels,
    resolve_deadline_cli,
    resolve_job_template,
    template_defines_parameter,
    template_host_requirements,
    validate_api_workflow,
    with_embedding_names,
    with_forward_slash_model_names,
    workflow_models,
    write_private_text,
)
from .tasks import (
    COMBINE_VALUES,
    CREATE_LIST,
    DEADLINE_NODES,
    SOURCE_NODES,
    Attached,
    TaskPlan,
    add_task_parameters,
    name_local_outputs,
    plan_tasks,
    supports_tasks,
    unsaved_outputs_warning,
)

logger = logging.getLogger(__name__)

SUBMITTED_EVENT = "deadline.submitted"
PROGRESS_EVENT = "deadline.progress"
CONFIRM_EVENT = "deadline.confirm"
# The job template's switch for loading the attached custom node packs on the worker.
ATTACH_NODES = "AttachCustomNodes"
# A farm, queue or job ID.
_RESOURCE_ID = re.compile(r"(farm|queue|job)-[0-9a-f]{32}")
# The job settings that a saved bundle keeps as deadline:<name> parameter values, which `deadline
# bundle submit` reads.
SAVED_JOB_SETTINGS = (
    "priority",
    "targetTaskRunStatus",
    "maxFailedTasksCount",
    "maxRetriesPerTask",
    "maxWorkerCount",
)
_SUBMISSION_ID = re.compile(r"[0-9a-f]{32}")

BRIDGE = Path(__file__).resolve().parent / "bridge.py"
# The Deadline Cloud library and its dependencies, which the Linux, Windows and macOS installers
# unpack next to the extension's __init__.py. A source installation doesn't have them, and runs the
# bridge with the Deadline Cloud CLI's Python instead.
INSTALLED_DEPENDENCIES = Path(__file__).resolve().parents[3] / "dependencies"
# Which Pythons and CPU their compiled modules are for, written by scripts/deps_bundle.py.
DEPENDENCIES_DESCRIPTION = INSTALLED_DEPENDENCIES / "bundle.json"
# The bridge commands the panel can run directly.
CLOUD_COMMANDS = ("status", "login", "farms", "queues", "queue", "set-defaults")
BRIDGE_TIMEOUT = 120
# A first run of deadline --version can be slow, but it shouldn't hang.
CLI_VERSION_TIMEOUT = 60
# Logging in waits for the artist to finish in Deadline Cloud monitor.
LOGIN_TIMEOUT = 600
# A confirmation nobody answers, for example after its tab closed, is declined after this long, so
# the submission ends instead of waiting forever.
CONFIRM_TIMEOUT = 600
# A bundle made for a submission holds this file. The bundle is deleted when its submission is
# done, or if that didn't happen, such as when ComfyUI stopped, when ComfyUI next starts after a
# day. Bundles saved to keep don't have it.
SUBMISSION_MARKER = ".deadline-submission"
OLD_SUBMISSION_AGE = 24 * 60 * 60
# The queue environment parameter that the config's conda_channels fills in.
CONDA_CHANNELS_PARAMETER = "CondaChannels"

# Keeps a reference to each background task so it isn't garbage collected while it runs.
_watchers: set[asyncio.Task] = set()

_cli_versions: dict[str, str] = {}


@dataclass
class _Submission:
    name: str
    process: asyncio.subprocess.Process
    # The browser tab that submitted it, which alone gets its events.
    client_id: str
    canceled: bool = False
    # The ID of the confirmation prompt waiting for an answer, if one is. Each prompt gets a new
    # one, so a late or repeated answer to an earlier prompt can't answer a later one.
    prompt_id: str | None = None
    # Timers that decline unanswered confirmations, canceled when the submission ends.
    timers: list[asyncio.Task] = field(default_factory=list)
    # The job bundle, deleted once the job is created or the submission is canceled.
    bundle_dir: Path | None = None
    # Whether the library has started CreateJob, after which Cancel can't stop the job.
    creating: bool = False
    # The job CreateJob made, reported even if a later step fails: {jobId, farmId, queueId}.
    created: dict[str, str] | None = None


_submissions: dict[str, _Submission] = {}


@dataclass
class _Prepared:
    """What a workflow submits with, before the job bundle exists."""

    # How the workflow runs as tasks, with the workflow to submit: its lists marked when the
    # template runs them as tasks, without the value nodes it doesn't split, and with its values
    # as this ComfyUI reads them.
    tasks: TaskPlan
    # Job parameter values the submitter fills in. WorkflowFile isn't known until the bundle exists.
    values: dict[str, Any] = field(default_factory=dict)
    conda_channels: str | None = None
    warnings: list[str] = field(default_factory=list)
    # Local files for the models the workflow loads, and the model folder of each, by model ID:
    # the folder and the name the workflow loads it by.
    local_models: dict[str, Path] = field(default_factory=dict)
    model_directories: dict[str, str] = field(default_factory=dict)
    model_warnings: list[str] = field(default_factory=list)
    # Whether the job template can attach models, the names of the models this machine has a
    # file for, and those the artist chose not to attach, so each warning gives its own reason.
    attaches_models: bool = True
    found_models: set[str] = field(default_factory=set)
    removed_models: set[str] = field(default_factory=set)
    # The models the workflow names only in inputs that the job attaches as input files, as
    # input_file_models finds them, which get no model warning. And those it names only as its
    # nodes' own choices, which no model folder has, as pack_provided_models finds them: the
    # ones the packs provide get no warning, and the ones in another folder that the node lists
    # get one that names the folder.
    input_models: set[str] = field(default_factory=set)
    pack_models: PackModels = field(default_factory=PackModels)
    # The textual-inversion embeddings the prompts name, by the name the panel shows, with this
    # machine's files for each, which local_models has too.
    embeddings: dict[str, LocalEmbedding] = field(default_factory=dict)
    # The custom node packs the workflow uses, by folder or file name.
    local_nodes: dict[str, Path] = field(default_factory=dict)
    installed_nodes: _InstalledNodes | None = None
    node_warnings: list[str] = field(default_factory=list)
    # The packs the artist chose not to attach, by name.
    removed_nodes: set[str] = field(default_factory=set)
    # The values in the workflow to submit that this ComfyUI reads as others, which the job runs
    # as it reads them.
    conversions: list[Conversion] = field(default_factory=list)


@dataclass
class _Staged:
    """Files to attach, staged folders, and mapped original model-folder parameters."""

    model_dir: Path | None = None
    node_dir: Path | None = None
    filenames: list[Path] = field(default_factory=list)
    directories: list[Path] = field(default_factory=list)
    model_values: dict[str, str] = field(default_factory=dict)


@dataclass
class _InstalledNodes:
    # Node type to the custom node pack folder, or single .py file, ComfyUI loaded it from.
    dirs: dict[str, Path] = field(default_factory=dict)
    # Node types that come from a custom node module, whether or not its files were found.
    custom: set[str] = field(default_factory=set)


def _installed_node_packs(workflow: dict[str, Any]) -> _InstalledNodes:
    """
    Finds the custom node pack, and its folder, that ComfyUI loaded each workflow node from.
    Both the legacy NODE_CLASS_MAPPINGS packs and V3 extension packs (a comfy_entrypoint that
    returns a ComfyExtension) are found.
    """
    installed = _InstalledNodes()
    try:
        import nodes
    except ImportError:
        return installed
    # The extension's own value nodes aren't attached: the submitter or the task script takes them
    # out of the workflow.
    for class_type in {node["class_type"] for node in workflow.values()} - set(DEADLINE_NODES):
        name = _custom_node_pack_name(nodes.NODE_CLASS_MAPPINGS.get(class_type))
        if name is None:
            continue
        installed.custom.add(class_type)
        pack_path = _node_pack_path(nodes, name)
        if pack_path is None:
            continue
        installed.dirs[class_type] = pack_path
    return installed


def _custom_node_pack_name(cls: Any) -> str | None:
    """
    The name of the custom node pack ComfyUI loaded this node class from, or None when the node
    isn't from a custom node pack. ComfyUI tags each class it loads with RELATIVE_PYTHON_MODULE,
    "custom_nodes." and the pack's name, which can contain dots, such as "custom_nodes.Pack.v2".
    V3 extension classes loaded by a ComfyUI release that doesn't tag them still have the pack's
    path as their __module__, such as "/ComfyUI/custom_nodes/Pack_x_v2.nodes". ComfyUI writes
    the dots in a pack folder's name as "_x_" there.
    """
    module = str(getattr(cls, "RELATIVE_PYTHON_MODULE", "") or "")
    prefix = "custom_nodes."
    if module.startswith(prefix) and len(module) > len(prefix):
        return module[len(prefix) :]
    path_parts = re.split(r"[/\\]", str(getattr(cls, "__module__", "") or ""))
    for index, part in enumerate(path_parts[:-1]):
        if part == "custom_nodes":
            pack = path_parts[index + 1].split(".")[0].replace("_x_", ".")
            return pack or None
    return None


def _node_pack_path(nodes: Any, name: str) -> Path | None:
    """
    The custom node pack ComfyUI loaded as `name`: its folder, or its .py file for a single-file
    custom node. A single-file node records the custom_nodes folder itself in LOADED_MODULE_DIRS,
    so the folder check refuses it and the file check finds <name>.py beside it.
    """
    roots = []
    loaded = getattr(nodes, "LOADED_MODULE_DIRS", {}).get(name)
    if loaded:
        candidate = Path(loaded)
        # A single-file custom node's entry is the custom_nodes folder, not the pack name.
        if candidate.name == name and candidate.is_dir():
            return candidate
        roots.append(candidate)
    entry = getattr(folder_paths, "folder_names_and_paths", {}).get("custom_nodes")
    roots.extend(Path(root) for root in (entry[0] if entry else []))
    for root in roots:
        candidate = root / name
        if candidate.is_dir():
            return candidate
    for root in roots:
        candidate = root / f"{name}.py"
        if candidate.is_file():
            return candidate
    return None


async def _cli_version_output(cli: str) -> str:
    if cli not in _cli_versions:
        process = await asyncio.create_subprocess_exec(
            cli,
            "--version",
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        try:
            stdout, _ = await asyncio.wait_for(process.communicate(), CLI_VERSION_TIMEOUT)
        except TimeoutError:
            process.kill()
            await process.wait()
            raise
        _cli_versions[cli] = stdout.decode(errors="replace")
    return _cli_versions[cli]


def _dependencies_mismatch() -> str | None:
    """
    Why ComfyUI's Python can't run the installer's dependencies, or None when it can. Their
    compiled modules only load in the Python versions and on the CPU they were built for.
    """
    try:
        description = json.loads(DEPENDENCIES_DESCRIPTION.read_text(encoding="utf-8"))
        versions = [str(version) for version in description["python_versions"]]
        system, machine = str(description["platform"]), str(description["machine"])
    except (OSError, ValueError, KeyError, TypeError):
        return f"{DEPENDENCIES_DESCRIPTION} is missing or invalid. Run the installer again."
    python = f"{sys.version_info.major}.{sys.version_info.minor}"
    if python in versions and system == sys.platform and machine == platform.machine():
        return None
    return (
        f"The Deadline Cloud dependencies that the installer added are for Python "
        f"{' and '.join(versions)} on {machine}, but ComfyUI runs Python {python} on "
        f"{platform.machine()}."
    )


def _uses_installed_dependencies() -> bool:
    return INSTALLED_DEPENDENCIES.is_dir() and _dependencies_mismatch() is None


def _without_installed_dependencies(message: str) -> str:
    """Says why the installer's dependencies aren't used, before an error about the CLI."""
    mismatch = _dependencies_mismatch() if INSTALLED_DEPENDENCIES.is_dir() else None
    return f"{mismatch} {message}" if mismatch else message


async def _bridge_cli(config: dict[str, Any]) -> str | None | web.Response:
    """
    The Deadline Cloud CLI whose Python runs the bridge, or None when ComfyUI's Python runs it with
    the installer's dependencies. An error response when neither can.
    """
    if _uses_installed_dependencies():
        return None
    return await _checked_cli(config)


async def _checked_cli(config: dict[str, Any]) -> str | web.Response:
    """Returns the Deadline Cloud CLI, once it's a version the submitter supports."""
    try:
        cli = resolve_deadline_cli(config)
    except SubmitError as e:
        return _error(400, _without_installed_dependencies(str(e)))
    try:
        check_cli_version(cli, await _cli_version_output(cli))
    except SubmitError as e:
        # Check again next time, so upgrading the CLI doesn't need a ComfyUI restart.
        _cli_versions.pop(cli, None)
        return _error(400, _without_installed_dependencies(str(e)))
    except (TimeoutError, OSError) as e:
        return _error(500, f"Couldn't run the Deadline Cloud CLI: {e}")
    return cli


def _is_loopback(remote: str | None) -> bool:
    try:
        return remote is not None and ipaddress.ip_address(remote).is_loopback
    except ValueError:
        return False


def _is_local_host(host: str | None) -> bool:
    """
    Whether a Host header names this machine by localhost or a loopback address. Names under
    .localhost, and names with a trailing dot, can be resolved through DNS, so they're refused.
    """
    if host is None:
        return False
    host = host.strip("[]").lower()
    return host == "localhost" or _is_loopback(host)


_CLIENT_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")


def _client_id(body: dict[str, Any]) -> str | None:
    """The websocket client ID of the browser tab that sent a request, if it sent one."""
    client_id = body.get("clientId")
    return client_id if isinstance(client_id, str) and _CLIENT_ID.fullmatch(client_id) else None


def _send(event: str, data: dict[str, Any], client_id: str) -> None:
    """Sends an event to the browser tab that started it. It's never broadcast to every tab."""
    if not isinstance(client_id, str) or not _CLIENT_ID.fullmatch(client_id):
        raise ValueError("A Deadline Cloud event needs the client ID of its browser tab")
    PromptServer.instance.send_sync(event, data, client_id)


def _error(status: int, message: str) -> web.Response:
    return web.json_response({"error": message}, status=status)


def _log_value(value: object) -> str:
    """A value from a request, with its line breaks escaped so it can't forge log entries."""
    return str(value).replace("\r\n", "\\r\\n").replace("\n", "\\n").replace("\r", "\\r")


def _log_block(text: str) -> str:
    """Multi-line output for a log entry, indented so its lines can't pass for log entries."""
    return text.rstrip().replace("\r\n", "\n").replace("\n", "\n    ").replace("\r", "\\r")


def _comfyui_version() -> str | None:
    """This ComfyUI's version, from the comfyui_version module its server imports, or None."""
    try:
        import comfyui_version
    except ImportError:
        return None
    version = getattr(comfyui_version, "__version__", None)
    return version if isinstance(version, str) else None


# By default, jobs install a comfy conda package no newer than this ComfyUI's release.
COMFYUI_VERSION = _comfyui_version()
COMFY_SPEC = comfy_spec(COMFYUI_VERSION)
if COMFY_SPEC:
    logger.info("Deadline Cloud Submitter: jobs install %s by default.", COMFY_SPEC)
elif old_comfyui_warning(COMFYUI_VERSION):
    logger.warning("Deadline Cloud Submitter: %s", old_comfyui_warning(COMFYUI_VERSION))


# An ARN's account and resource, such as an assumed role's session name, which is often an email.
_ARN = re.compile(r"\b(arn:aws[\w-]*:[\w-]*:[\w-]*:)\d{12}:[^\s\"',;]*")
_ACCESS_KEY_ID = re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b")


def _redact_aws(text: str) -> str:
    """
    AWS error text without account IDs, ARNs or access key IDs. ComfyUI keeps its log in memory
    and serves it from /internal/logs, which doesn't check the Host header, so a website that
    points its domain at this machine could read the log. The browser tab still gets the full
    error.
    """
    return _ACCESS_KEY_ID.sub("<access key ID>", _ARN.sub(r"\1<account>:<redacted>", text))


# Headers that identify a forwarded request. A local proxy can connect from loopback on
# behalf of other browsers. A proxy that adds none of them can't be told apart from a local
# client, which is why the README and docs/security.md say to reach ComfyUI through localhost
# only.
_FORWARDING_HEADERS = (
    "Forwarded",
    "X-Forwarded-For",
    "X-Forwarded-Host",
    "X-Forwarded-Proto",
    "X-Real-IP",
    "Via",
    "CF-Connecting-IP",
    "True-Client-IP",
    "X-Client-IP",
)


def _has_local_host(request: web.Request) -> bool:
    """The single Host header must name a local authority matching the request target."""
    hosts = request.headers.getall("Host", [])
    if len(hosts) != 1:
        return False
    try:
        host = URL.build(scheme=request.scheme, authority=hosts[0])
        return (
            host.user is None
            and _is_local_host(host.host)
            and host.origin() == request.url.origin()
        )
    except ValueError:
        return False


def _has_matching_origin(request: web.Request) -> bool:
    """An explicit Origin must name the request's scheme, host and port."""
    origins = request.headers.getall("Origin", [])
    if not origins:
        return True
    if len(origins) != 1:
        return False
    try:
        origin = URL(origins[0])
        return (
            origin.scheme in ("http", "https")
            and origin.user is None
            and origin.raw_path == "/"
            and not origin.query_string
            and not origin.fragment
            and origin.origin() == request.url.origin()
        )
    except ValueError:
        return False


async def _read_body(request: web.Request) -> dict[str, Any] | web.Response:
    """Checks that a request comes from an allowed browser and returns its JSON object body."""
    # The routes act with this machine's AWS credentials, so they accept only ComfyUI's own page
    # or a request no page sent. --enable-cors-header turns off ComfyUI's origin check, and
    # "same-site" includes other ports on this machine.
    fetch_sites = request.headers.getall("Sec-Fetch-Site", [])
    if len(fetch_sites) > 1 or (fetch_sites and fetch_sites[0] not in ("same-origin", "none")):
        return _error(403, "Deadline Cloud doesn't accept requests from other websites.")
    if not _has_matching_origin(request):
        return _error(403, "Deadline Cloud doesn't accept requests from other websites.")
    forwarded = any(header in request.headers for header in _FORWARDING_HEADERS)
    if forwarded or not _is_loopback(request.remote):
        return _error(
            403,
            "Deadline Cloud uses the ComfyUI server's AWS credentials and only accepts requests "
            "from that machine. Use a browser on the machine running ComfyUI and access it through localhost.",
        )
    # Check the actual Host header as well as the request URL: an absolute-form target can give
    # request.url a different authority, and another domain can point at this machine.
    if not _has_local_host(request):
        return _error(
            403,
            "Deadline Cloud only accepts requests addressed to localhost or a loopback address.",
        )
    if request.content_type != "application/json":
        return _error(415, "Expected a JSON request.")
    try:
        body = await request.json()
    except ValueError:
        return _error(400, "The request body isn't valid JSON.")
    if not isinstance(body, dict):
        return _error(400, "The request body isn't a JSON object.")
    return body


async def _read_request(
    request: web.Request,
) -> tuple[dict[str, Any], dict[str, Any], Path] | web.Response:
    """Checks a request and returns its body, its API-format workflow and the job template."""
    body = await _read_body(request)
    if isinstance(body, web.Response):
        return body
    try:
        # Off the event loop: a large workflow mustn't hold up ComfyUI's server while it's read.
        workflow = await asyncio.to_thread(
            validate_api_workflow, body.get("workflow"), body.get("ui_workflow")
        )
        template = resolve_job_template()
    except SubmitError as e:
        return _error(400, str(e))
    return body, workflow, template


def _workflow_name(body: dict[str, Any]) -> str:
    name = str(body.get("name") or DEFAULT_WORKFLOW_NAME)
    return name[: -len(".json")] if name.lower().endswith(".json") else name


def _has_lists(workflow: dict[str, Any]) -> bool:
    """Whether the workflow has nodes whose items could run as separate tasks."""
    return any(
        isinstance(node, dict) and node.get("class_type") in (*SOURCE_NODES, COMBINE_VALUES)
        for node in workflow.values()
    )


# The node types whose lists couldn't be read, which are logged once.
_unreadable_lists: set[str] = set()


def _list_io(class_type: str) -> tuple[bool, tuple[bool, ...]]:
    """
    Whether a node type takes its inputs as whole lists, and which of its outputs are lists, as
    the node's INPUT_IS_LIST and OUTPUT_IS_LIST say.
    """
    try:
        import nodes
    except ImportError:
        return False, ()
    try:
        node_class = nodes.NODE_CLASS_MAPPINGS.get(class_type)
        if node_class is None:
            return False, ()
        outputs = getattr(node_class, "OUTPUT_IS_LIST", None) or ()
        return bool(getattr(node_class, "INPUT_IS_LIST", False)), tuple(map(bool, outputs))
    except Exception:
        if class_type not in _unreadable_lists:
            _unreadable_lists.add(class_type)
            logger.exception(
                "Deadline Cloud Submitter: couldn't read whether %s takes or makes lists",
                _log_value(class_type),
            )
        return False, ()


# The node types whose OUTPUT_NODE couldn't be read, which are logged once.
_unreadable_outputs: set[str] = set()


def _is_output_node(class_type: str) -> bool | None:
    """
    Whether ComfyUI runs a node type as an output, as its OUTPUT_NODE says, and so runs the nodes
    before it. None for a type this ComfyUI doesn't have, or whose OUTPUT_NODE can't be read,
    which may be one on the workers.
    """
    try:
        import nodes
    except ImportError:
        return None
    try:
        node_class = nodes.NODE_CLASS_MAPPINGS.get(class_type)
        if node_class is None:
            return None
        return getattr(node_class, "OUTPUT_NODE", False) is True
    except Exception:
        if class_type not in _unreadable_outputs:
            _unreadable_outputs.add(class_type)
            logger.exception(
                "Deadline Cloud Submitter: couldn't read whether %s is an output node",
                _log_value(class_type),
            )
        return None


# The node types whose inputs couldn't be read, which are logged once.
_unreadable_inputs: set[str] = set()


def _comfyui_input_types() -> InputTypes:
    """
    Reads the type of each input that this ComfyUI declares for a node, as its validate_inputs
    reads them: a V3 node's with the dynamic inputs it has. It reads none without ComfyUI's nodes
    module, and none of a node type it doesn't have or whose inputs can't be read. Each node type's
    INPUT_TYPES() is read once, so call it again for each workflow.
    """
    try:
        import nodes
    except ImportError:
        return lambda class_type, inputs: None
    # What gives a V3 node's inputs with the dynamic ones it has, given its INPUT_TYPES() and its
    # inputs, and the V3 node base class.
    finalize: Any = None
    v3_base: Any = None
    try:
        from comfy_api.internal import _ComfyNodeInternal
        from comfy_api.latest import _io

        finalize, v3_base = _io.get_finalized_class_inputs, _ComfyNodeInternal
    except (ImportError, AttributeError):
        # A ComfyUI from before V3 nodes, or one that moved them: a V3 node's INPUT_TYPES then
        # has its inputs without the dynamic ones.
        finalize = None
    # By node type: a V3 node's INPUT_TYPES(), which get_finalized_class_inputs copies rather than
    # changes, or the input types of another node, which don't depend on its inputs. None for a
    # node type that this ComfyUI doesn't have or whose INPUT_TYPES() raised.
    read: dict[str, tuple[bool, Any] | None] = {}

    def definition(class_type: str) -> tuple[bool, Any] | None:
        node_class = nodes.NODE_CLASS_MAPPINGS.get(class_type)
        if node_class is None:
            return None
        if finalize is not None and issubclass(node_class, v3_base):
            return True, node_class.INPUT_TYPES()
        return False, declared_input_types(node_class.INPUT_TYPES())

    def input_types(class_type: str, inputs: Any) -> dict[str, Any] | None:
        try:
            if class_type not in read:
                # Stays None when reading it raises, so it's read once either way.
                read[class_type] = None
                read[class_type] = definition(class_type)
            found = read[class_type]
            if found is None:
                return None
            is_v3, value = found
            return declared_input_types(finalize(value, inputs)[0]) if is_v3 else value
        except Exception as e:  # noqa: BLE001 - one node's definition mustn't stop the plan.
            if class_type not in _unreadable_inputs:
                _unreadable_inputs.add(class_type)
                logger.warning(
                    "Deadline Cloud Submitter: couldn't read the inputs of %s, so the job runs its "
                    "values as the workflow holds them: %s",
                    _log_value(class_type),
                    _log_value(e),
                )
            return None

    return input_types


def _check_prompt(prepared: _Prepared) -> None:
    """
    Writes the values of the workflow to submit as this ComfyUI reads them before it runs a
    prompt. The workers' comfy run checks the workflow before their ComfyUI sees it, and refuses
    values that ComfyUI converts, such as 0 or "" for a BOOLEAN, which a workflow saved before
    one of its nodes gained or lost a widget can hold. A failure submits the values as they are.
    """
    try:
        checked = check_prompt(prepared.tasks.workflow, _comfyui_input_types())
    except Exception:
        logger.exception("Deadline Cloud Submitter: couldn't read the workflow's values")
        return
    prepared.tasks.workflow = checked.workflow
    prepared.conversions = checked.conversions


def _prepare(
    body: dict[str, Any],
    workflow: dict[str, Any],
    template: Path,
    config: dict[str, Any],
    attachments: LocalAssets | None = None,
) -> _Prepared:
    """
    Plans the task lists, finds what the workflow needs attached and fills in the parameters.
    attachments is the panel's list of the input files the job attaches, when it's submitting.
    Raises SubmitError.
    """
    input_dir = Path(folder_paths.get_input_directory())
    job_template = read_job_template(template)
    # A folder's images can change after the panel read the workflow, so the tasks are for the
    # images that the job attaches.
    attached = (
        None if attachments is None else Attached.of(attachments.filenames, attachments.directories)
    )
    # A template without the TASK_VALUES line in its task script, or whose step has task
    # parameters of its own, runs the workflow as one task.
    tasks = plan_tasks(
        workflow,
        input_dir,
        _list_io,
        split=supports_tasks(job_template),
        attached=attached,
        is_output=_is_output_node,
    )
    prepared = _Prepared(tasks=tasks, conda_channels=resolve_conda_channels(config))
    # The job runs the workflow's values as this ComfyUI reads them, as a local run does, so the
    # warnings that read the job's workflow read them so too, such as 0 for save_output.
    _check_prompt(prepared)
    prepared.warnings.extend(tasks.warnings)
    # The job fails a task that saves nothing into the output folder, but only after it renders.
    if unsaved := unsaved_outputs_warning(tasks, _is_output_node):
        prepared.warnings.append(unsaved)
    prepared.values["OutputDir"] = folder_paths.get_output_directory()
    prepared.values["InputDir"] = str(input_dir)
    # A comfy package no newer than this ComfyUI, which the panel shows and the artist can change,
    # when the template's Conda Packages is plain comfy.
    conda_packages = next(
        (
            parameter.get("default")
            for parameter in job_template.get("parameterDefinitions") or []
            if isinstance(parameter, dict) and parameter.get("name") == "CondaPackages"
        ),
        None,
    )
    if conda_packages == "comfy":
        if COMFY_SPEC:
            prepared.values["CondaPackages"] = COMFY_SPEC
        elif warning := old_comfyui_warning(COMFYUI_VERSION):
            prepared.warnings.append(warning)
    # A template without Model Directory can't map attached models on the worker.
    prepared.attaches_models = template_defines_parameter(template, "ModelDirectory")
    if prepared.attaches_models:
        prepared.local_models, prepared.model_directories = _local_model_paths(
            body.get("ui_workflow"), workflow
        )
        prepared.found_models = {model_name(key) for key in prepared.local_models}
    prepared.embeddings = _local_embeddings(workflow, prepared.attaches_models)
    for embedding in prepared.embeddings.values():
        for key, path in embedding.files.items():
            prepared.local_models.setdefault(key, path)
            prepared.model_directories.setdefault(key, EMBEDDINGS)
    prepared.input_models, prepared.pack_models = _models_outside_model_folders(
        workflow, prepared.found_models
    )
    prepared.model_warnings = _model_warnings(workflow, prepared.local_models, prepared)
    prepared.warnings.extend(prepared.model_warnings)
    # A template without Custom Nodes Directory can't load attached packs on the worker.
    if template_defines_parameter(template, "CustomNodesDirectory"):
        installed = _installed_node_packs(workflow)
        prepared.local_nodes = local_node_packs(workflow, installed.dirs)
        prepared.installed_nodes = installed
        prepared.node_warnings = _node_warnings(installed, prepared.local_nodes)
        prepared.warnings.extend(prepared.node_warnings)
    return prepared


def _stage_prepared(
    prepared: _Prepared,
    workflow: dict[str, Any],
    bundle_dir: Path,
    attach_nodes: bool = True,
    template: Path | None = None,
) -> _Staged:
    """
    Attaches models from their original paths when the template supports mapped model roots.
    Older templates stage models into the bundle. Custom node packs are still staged; without
    attach_nodes, none are staged.
    """
    mapped = (
        attach_model_paths(
            prepared.local_models,
            prepared.model_directories,
            bundle_dir
            / ("template.json" if template.suffix.lower() == ".json" else "template.yaml"),
            # The folder types inside an attached folder are mapped too, such as Impact
            # Subpack's ultralytics_bbox inside ultralytics.
            getattr(folder_paths, "folder_names_and_paths", {}),
        )
        if template is not None
        else None
    )
    model_dir = bundle_dir / "local_models"
    staged = (
        mapped.filenames
        if mapped is not None
        else _stage_local_models(prepared.local_models, prepared.model_directories, model_dir)
    )
    if set(staged) != set(prepared.local_models):
        # The plan counted on attaching these, so warn about the ones that couldn't be.
        prepared.warnings = [w for w in prepared.warnings if w not in prepared.model_warnings]
        prepared.model_warnings = _model_warnings(workflow, staged, prepared)
        prepared.warnings.extend(prepared.model_warnings)

    node_dir = bundle_dir / "local_nodes"
    nodes = _stage_local_node_packs(prepared.local_nodes, node_dir) if attach_nodes else {}
    if not attach_nodes or set(nodes) != set(prepared.local_nodes):
        prepared.warnings = [w for w in prepared.warnings if w not in prepared.node_warnings]
        prepared.node_warnings = (
            _node_warnings(prepared.installed_nodes, nodes, prepared.removed_nodes)
            if attach_nodes and prepared.installed_nodes
            else []
        )
        prepared.warnings.extend(prepared.node_warnings)

    return _Staged(
        model_dir=model_dir if staged and mapped is None else None,
        node_dir=node_dir if nodes else None,
        filenames=[*staged.values(), *(path for path in nodes.values() if path.is_file())],
        directories=[path for path in nodes.values() if path.is_dir()],
        model_values=mapped.values if mapped is not None else {},
    )


def _stage_local_models(
    models: dict[str, Path], directories: dict[str, str], model_dir: Path
) -> dict[str, Path]:
    """Stages local models into the bundle. A failure still lets the submission go ahead."""
    if not models:
        return {}
    try:
        return stage_local_models(models, directories, model_dir)
    except Exception:
        logger.exception("Couldn't stage local models")
        return {}


def _stage_local_node_packs(packs: dict[str, Path], node_dir: Path) -> dict[str, Path]:
    """Stages local custom node packs into the bundle. A failure still lets the job submit."""
    if not packs:
        return {}
    try:
        return stage_local_node_packs(packs, node_dir)
    except Exception:
        logger.exception("Couldn't stage local custom node packs")
        return {}


def _node_warnings(
    installed: _InstalledNodes, staged_nodes: dict[str, Path], removed: set[str] | None = None
) -> list[str]:
    """
    A warning for custom nodes whose files couldn't be attached, and one for the nodes of the packs
    the artist removed.
    """
    removed = removed or set()
    missing: list[str] = []
    left_out: list[str] = []
    for class_type in sorted(installed.custom):
        pack = installed.dirs.get(class_type)
        if pack is not None and pack.name in staged_nodes:
            continue
        (left_out if pack is not None and pack.name in removed else missing).append(class_type)
    warnings = []
    if missing:
        warnings.append(
            f"The files of the custom nodes {', '.join(missing)} couldn't be attached. The job "
            "fails unless the workers already have them, for example in a custom nodes conda "
            "package."
        )
    if left_out:
        warnings.append(
            f"The custom nodes {', '.join(left_out)} aren't attached, since you removed their "
            "pack. The job fails unless the workers already have them, such as in a custom nodes "
            "conda package."
        )
    return warnings


def _model_warnings(
    workflow: dict[str, Any], attached: dict[str, Path], prepared: _Prepared
) -> list[str]:
    """
    Warnings for loaded models and named embeddings that aren't attached, one for each reason.
    attached is by model ID. Only a model with no file on this machine gets the advice to put it
    in the models folder. A model that the job attaches as an input file gets none. Nor does one
    that the workflow names only as a node's own choice, which no folder the node could list
    has, such as DWPose Estimator's: the submitter takes it that the pack provides it, such as by
    downloading it on the worker. One that's in a folder in the models folder that the node lists,
    which isn't a model folder, gets a warning that names the folder.
    """
    names = {model_name(key) for key in attached}
    unattached = [
        name
        for name in workflow_models(workflow)
        if name not in names
        and name not in prepared.input_models
        and name not in prepared.pack_models.provided
    ]
    embeddings = _embedding_warnings(attached, prepared)
    if not unattached:
        return embeddings
    fails = "The job fails unless the workers already have it."
    if not prepared.attaches_models:
        return [
            (
                f"{', '.join(unattached)} won't be attached, since the job template has no "
                f"ModelDirectory parameter to attach models through. {fails}"
            ),
            *embeddings,
        ]
    missing = [name for name in unattached if name not in prepared.found_models]
    unregistered: dict[Path, list[str]] = {}
    for name in missing:
        if (folder := prepared.pack_models.unregistered.get(name)) is not None:
            unregistered.setdefault(folder, []).append(name)
    missing = [name for name in missing if name not in prepared.pack_models.unregistered]
    removed = [name for name in unattached if name in prepared.removed_models]
    failed = [
        name
        for name in unattached
        if name in prepared.found_models and name not in prepared.removed_models
    ]
    warnings = []
    if missing:
        warnings.append(
            f"{', '.join(missing)} won't be attached. Put it in this machine's ComfyUI models "
            "folder so that the job attaches it. Otherwise, the job fails unless the workers "
            "already have it."
        )
    for folder, listed in sorted(unregistered.items()):
        warnings.append(
            f"{', '.join(listed)} won't be attached, since it's in {_folder_label(folder)}, which "
            f"isn't one of ComfyUI's model folders. {fails}"
        )
    if removed:
        warnings.append(
            f"{', '.join(removed)} won't be attached, since you removed it under Attachments. "
            f"{fails}"
        )
    if failed:
        warnings.append(
            f"{', '.join(failed)} won't be attached, since it couldn't be copied into the job "
            f"bundle. {fails}"
        )
    return [*warnings, *embeddings]


def _embedding_warnings(attached: dict[str, Path], prepared: _Prepared) -> list[str]:
    """
    Warnings for the embeddings the prompts name that aren't attached, one for each reason. On
    the worker, ComfyUI leaves an embedding it doesn't find out of the prompt, and says so only in
    its server's log.
    """
    skipped = "ComfyUI on the workers leaves it out of the prompt unless they already have it."
    template: list[str] = []
    missing: list[str] = []
    unsearched: list[str] = []
    removed: list[str] = []
    failed: list[str] = []
    warnings: list[str] = []
    for name, embedding in prepared.embeddings.items():
        if any(key in attached for key in embedding.files):
            continue
        shown = embedding_label(name)
        if not prepared.attaches_models:
            template.append(shown)
        elif not embedding.files and embedding.refused:
            warnings.append(
                f"{shown} won't be attached, since a link in the embeddings folder leads to its "
                f"file on this machine, {embedding_files_label(embedding.refused)}, and only a file whose "
                "name ends in a model extension, such as .safetensors or .pt, is attached through "
                f"a link. {skipped}"
            )
        elif not embedding.files and embedding.capitals:
            files = embedding_files_label(embedding.capitals)
            spelled = (
                f"its files on this machine, {files}, are"
                if len(embedding.capitals) > 1
                else f"its file on this machine, {files}, is"
            )
            warnings.append(
                f"{shown} won't be attached, since {spelled} spelled with other capitals, and "
                "ComfyUI on the workers, which run Linux, tells capitals apart. Write the name as "
                f"the file is spelled so that the job attaches it. {skipped}"
            )
        elif not embedding.files and embedding.unsearched:
            unsearched.append(shown)
        elif not embedding.files:
            missing.append(shown)
        elif all(model_name(key) in prepared.removed_models for key in embedding.files):
            removed.append(shown)
        else:
            failed.append(shown)
    if template:
        warnings.append(
            f"{', '.join(template)} won't be attached, since the job template has no "
            f"ModelDirectory parameter to attach models through. {skipped}"
        )
    if missing:
        warnings.append(
            f"{', '.join(missing)} won't be attached. Put it in this machine's ComfyUI "
            "embeddings folder so that the job attaches it. Otherwise, ComfyUI leaves it out of "
            "the prompt unless the workers already have it."
        )
    if unsearched:
        warnings.append(
            f"{', '.join(unsearched)} won't be attached, since it isn't in the first "
            f"{MAX_EMBEDDING_FOLDERS:,} folders of ComfyUI's embeddings folders, and the "
            f"submitter doesn't search more. {skipped}"
        )
    if removed:
        warnings.append(
            f"{', '.join(removed)} won't be attached, since you removed it under Attachments. "
            f"{skipped}"
        )
    if failed:
        warnings.append(
            f"{', '.join(failed)} won't be attached, since it couldn't be copied into the job "
            f"bundle. {skipped}"
        )
    return warnings


def _exclude_local_models(
    prepared: _Prepared,
    excluded: set[str],
    workflow: dict[str, Any],
) -> None:
    """
    Leaves out the local models the artist removed, by model ID, and warns about them like any
    others. A name on its own, from a panel older than model IDs, leaves out every model of that
    name.
    """
    # Only an entry that matches no model ID is a name on its own.
    names = excluded - set(prepared.local_models)
    kept = {
        key: path
        for key, path in prepared.local_models.items()
        if key not in excluded and model_name(key) not in names
    }
    if kept == prepared.local_models:
        return
    prepared.removed_models = {
        model_name(key) for key in prepared.local_models if key not in kept
    } - {model_name(key) for key in kept}
    prepared.local_models = kept
    prepared.warnings = [w for w in prepared.warnings if w not in prepared.model_warnings]
    prepared.model_warnings = _model_warnings(workflow, prepared.local_models, prepared)
    prepared.warnings.extend(prepared.model_warnings)


def _exclude_local_nodes(prepared: _Prepared, excluded: set[str]) -> None:
    """Leaves out the custom node packs the artist removed, by name, and warns about them."""
    removed = excluded & set(prepared.local_nodes)
    if not removed:
        return
    prepared.removed_nodes = removed
    prepared.local_nodes = {
        name: path for name, path in prepared.local_nodes.items() if name not in removed
    }
    prepared.warnings = [w for w in prepared.warnings if w not in prepared.node_warnings]
    prepared.node_warnings = (
        _node_warnings(prepared.installed_nodes, prepared.local_nodes, removed)
        if prepared.installed_nodes
        else []
    )
    prepared.warnings.extend(prepared.node_warnings)


def _local_model_paths(
    ui_workflow: Any, api_workflow: dict[str, Any]
) -> tuple[dict[str, Path], dict[str, str]]:
    """Local files for the models the workflow loads. A failed lookup finds none."""
    try:
        return find_workflow_local_models(
            ui_workflow, api_workflow, folder_paths.folder_names_and_paths
        )
    except Exception:
        logger.exception("Couldn't resolve local models")
        return {}, {}


def _models_outside_model_folders(
    workflow: dict[str, Any], found: set[str]
) -> tuple[set[str], PackModels]:
    """
    The models that the job attaches as input files, as input_file_models finds them, and those
    that the workflow names only as its nodes' own choices, which no model folder on this
    machine has, as pack_provided_models finds them, whether or not the job template can attach
    models. found is the models this machine has a file for in a model folder, which are
    neither. A failed lookup finds none, so each model gets its warning.
    """
    if set(workflow_models(workflow)) <= found:
        return set(), PackModels()
    try:
        file_inputs = _file_inputs(workflow)
        folders = folder_paths.folder_names_and_paths
        inputs = input_file_models(
            workflow,
            file_inputs,
            input_dir=folder_paths.get_input_directory(),
            output_dir=folder_paths.get_output_directory(),
            temp_dir=folder_paths.get_temp_directory(),
            model_folders=folders,
        )
        if not file_inputs:
            return inputs, PackModels()
        listed = listing_folders(getattr(folder_paths, "models_dir", None), folders)
        return inputs, pack_provided_models(workflow, file_inputs, folders, listed)
    except Exception:
        logger.exception("Couldn't find which models aren't in a model folder")
        return set(), PackModels()


def _folder_label(folder: Path) -> str:
    """How a warning names a folder in the models folder that a node lists models from."""
    return f"{folder.parent.name}/{folder.name}"


def _local_embeddings(workflow: dict[str, Any], attaches_models: bool) -> dict[str, LocalEmbedding]:
    """
    The embeddings the workflow's prompts name, with this machine's files for each when the job
    template can attach models. A failed lookup finds none, so each gets a warning.
    """
    try:
        return find_workflow_local_embeddings(
            workflow, folder_paths.folder_names_and_paths if attaches_models else {}
        )
    except Exception:
        logger.exception("Couldn't resolve the embeddings the prompts name")
        return find_workflow_local_embeddings(workflow, {})


def _job_embedding_names(prepared: _Prepared) -> dict[str, str]:
    """For with_embedding_names: each embedding name in the prompts that this machine has."""
    return {
        name: new for found in prepared.embeddings.values() for name, new in found.names.items()
    }


def _file_inputs(workflow: dict[str, Any]) -> dict[str, frozenset[str]] | None:
    """The file inputs of the workflow's node types, as ComfyUI's node definitions mark them."""
    try:
        import nodes
    except ImportError:
        # get_local_assets then reads only ComfyUI's own loaders.
        return None
    return workflow_file_inputs(workflow, nodes.NODE_CLASS_MAPPINGS)


def _local_assets(workflow: dict[str, Any]) -> LocalAssets:
    """
    The input files the workflow's file inputs and folder loaders load, inside ComfyUI's input,
    output and temp folders. A folder loader's folder is attached as the files in it. A copy of
    a model that its node loads from a model folder isn't.
    """
    return get_local_assets(
        workflow,
        input_dir=folder_paths.get_input_directory(),
        output_dir=folder_paths.get_output_directory(),
        temp_dir=folder_paths.get_temp_directory(),
        file_inputs=_file_inputs(workflow),
        model_folders=getattr(folder_paths, "folder_names_and_paths", None),
    )


def _save_asset_references(
    workflow: dict[str, Any],
    bundle_dir: Path,
    assets: LocalAssets | None = None,
    extra_filenames: Iterable[Path] | None = None,
    extra_directories: Iterable[Path] | None = None,
) -> None:
    """
    Saves the workflow's local input files, and the staged models and custom node packs in
    extra_filenames and extra_directories, to asset_references.yaml next to the job template.
    """
    try:
        chosen = assets if assets is not None else _local_assets(workflow)
        if extra_filenames:
            chosen.filenames = sorted(set(chosen.filenames).union(extra_filenames))
        if extra_directories:
            chosen.directories = sorted(set(chosen.directories).union(extra_directories))
        write_asset_references(chosen, bundle_dir / "asset_references.yaml")
    except Exception:
        # The submitter still works without the references. The artist can add files in the
        # panel's Attachments, under Advanced settings.
        logger.exception("Couldn't save asset_references.yaml")


def _submissions_dir() -> Path:
    return Path(folder_paths.get_user_directory()) / "deadline_submissions"


def _remove_bundle(bundle_dir: Path | None) -> None:
    """
    Deletes a submission's job bundle, with its copies of models. Deadline Cloud has the job, and
    job attachments has its files, so the bundle isn't needed.
    """
    if bundle_dir is not None and (bundle_dir / SUBMISSION_MARKER).is_file():
        _delete_bundle(bundle_dir)


def _delete_bundle(bundle_dir: Path) -> None:
    """
    Deletes a marked bundle. What can't be deleted, such as a file another program has open, is
    marked again, so a later sweep tries again.
    """
    shutil.rmtree(bundle_dir, ignore_errors=True)
    if bundle_dir.exists():
        logger.warning("Couldn't delete all of the job bundle %s", _log_value(bundle_dir))
        try:
            write_private_text(bundle_dir / SUBMISSION_MARKER, "")
        except OSError:
            logger.warning("Couldn't mark %s to delete later", _log_value(bundle_dir))


def _remove_old_submissions(submissions_dir: Path, age: float = OLD_SUBMISSION_AGE) -> None:
    """Deletes submissions' bundles older than age seconds, such as from a failed submission."""
    cutoff = time.time() - age
    try:
        bundles = list(submissions_dir.iterdir())
    except OSError:
        return
    for bundle_dir in bundles:
        try:
            marker = bundle_dir / SUBMISSION_MARKER
            if marker.is_file() and marker.stat().st_mtime < cutoff:
                _delete_bundle(bundle_dir)
        except OSError:
            logger.warning("Couldn't delete the old job bundle %s", _log_value(bundle_dir))


def _start(coroutine) -> None:
    task = asyncio.create_task(coroutine)
    _watchers.add(task)
    task.add_done_callback(_watchers.discard)


def _plan(body: dict[str, Any], workflow: dict[str, Any], template: Path) -> dict[str, Any]:
    """Works out the panel's plan. It reads files, so it runs in a thread. Raises SubmitError."""
    prepared = _prepare(body, workflow, template, load_config())
    job_template = read_job_template(template)
    assets = _local_assets(workflow)
    return {
        "name": _workflow_name(body),
        "template": template.name,
        "parameters": job_template.get("parameterDefinitions", []),
        "values": prepared.values,
        "queueValues": (
            {CONDA_CHANNELS_PARAMETER: prepared.conda_channels} if prepared.conda_channels else {}
        ),
        # The warning, also in warnings, that lists run in pairs, which the popover shows whole.
        "pairingWarning": prepared.tasks.pairing_warning,
        "attachments": {
            "filenames": [str(path) for path in assets.filenames],
            "directories": [str(path) for path in assets.directories],
            # Each folder loader's folder with the files attached from it, which filenames lists
            # too, so the panel shows a folder as one row.
            "folders": [
                {"path": str(folder), "files": [str(path) for path in files]}
                for folder, files in sorted(
                    getattr(assets, "folders", {}).items(), key=lambda item: str(item[0])
                )
            ],
        },
        # Attached when submitting.
        "localModels": [
            {
                "id": key,
                "name": model_name(key),
                "directory": prepared.model_directories.get(key),
                "path": str(path),
            }
            for key, path in prepared.local_models.items()
        ],
        "hostRequirements": template_host_requirements(job_template),
        # Attached when submitting, unless the artist turns off Attach Custom Nodes.
        "localNodes": [_local_node(name, path) for name, path in prepared.local_nodes.items()],
        # With the inputs the workflow names that aren't attached, such as an absolute path, and
        # why lists run in one task.
        "warnings": [*prepared.warnings, *assets.warnings],
        "nodeWarnings": prepared.node_warnings,
    }


def _local_node(name: str, path: Path) -> dict[str, Any]:
    """A custom node pack for the panel to list, with its size and file count."""
    size = node_pack_size(path)
    return {
        "name": name,
        "path": str(path),
        "size": size.bytes,
        "files": size.files,
        "counted": size.complete,
    }


# One plan runs at a time, and one replaced by a newer plan from the same tab while it waits
# doesn't run, so slow storage can't pile up work.
_plan_lock = asyncio.Lock()
# The latest plan request of each tab, by client ID.
_plan_requests: dict[str | None, int] = {}


@PromptServer.instance.routes.post("/deadline/plan")
async def plan_submission(request: web.Request) -> web.Response:
    """Returns what the panel shows for the workflow."""
    checked = await _read_request(request)
    if isinstance(checked, web.Response):
        return checked
    body, workflow, template = checked
    client_id = _client_id(body)
    this_request = _plan_requests.get(client_id, 0) + 1
    _plan_requests[client_id] = this_request
    async with _plan_lock:
        if _plan_requests.get(client_id) != this_request:
            return _error(409, "A newer plan replaced this one.")
        try:
            # Checking files can be slow on network storage, which mustn't hold up ComfyUI's server.
            plan = await asyncio.to_thread(_plan, body, workflow, template)
        except SubmitError as e:
            return _error(400, str(e))
        finally:
            if _plan_requests.get(client_id) == this_request:
                del _plan_requests[client_id]
    return web.json_response(plan)


async def _bridge_process(command: str, cli: str | None = None) -> asyncio.subprocess.Process:
    """
    Starts bridge.py with ComfyUI's Python and the installer's dependencies when they're for this
    Python, or otherwise with the Python of the Deadline Cloud CLI, or of the configured one when
    cli isn't given. Raises SubmitError.
    """
    # -I keeps this extension's modules and PYTHONPATH out of the bridge's environment.
    if _uses_installed_dependencies():
        # -S leaves ComfyUI's own packages out, so the bridge imports only the installed ones.
        python = sys.executable
        arguments = ["-I", "-S", str(BRIDGE), "--dependencies", str(INSTALLED_DEPENDENCIES)]
    else:
        try:
            python = resolve_cli_python(cli or resolve_deadline_cli(load_config()))
        except SubmitError as e:
            raise SubmitError(_without_installed_dependencies(str(e)))
        arguments = ["-I", str(BRIDGE)]
    try:
        return await asyncio.create_subprocess_exec(
            python,
            *arguments,
            command,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except OSError as e:
        raise SubmitError(f"Couldn't run the Deadline Cloud bridge with {python}: {e}")


def _parse_event(line: bytes) -> dict[str, Any] | None:
    try:
        event = json.loads(line)
    except ValueError:
        return None
    return event if isinstance(event, dict) and isinstance(event.get("event"), str) else None


async def _stop(process: asyncio.subprocess.Process) -> None:
    """
    Kills a child whose output can't be read any more, and waits for it. asyncio waits for the
    pipes to close as well as the process to exit, so the unread rest of stdout is read too.
    """
    if process.returncode is None:
        process.kill()
    if process.stdout is not None:
        try:
            while await process.stdout.read(1 << 16):
                pass
        except (OSError, ValueError) as e:
            logger.debug("Couldn't read the rest of a stopped process's output: %s", e)
    await process.wait()


def _bridge_failure(events: list[dict[str, Any]], stderr: bytes, returncode: int | None) -> str:
    for event in events:
        if event["event"] == "error":
            return str(event.get("message"))
    errors = stderr.decode(errors="replace").strip()
    logger.error(
        "The Deadline Cloud bridge exited with code %s:\n    %s",
        returncode,
        _log_block(_redact_aws(errors)),
    )
    last_line = next((line for line in reversed(errors.splitlines()) if line.strip()), "")
    return f"The Deadline Cloud library failed. {last_line.strip()}".strip()


async def _run_bridge(command: str, request: dict[str, Any], timeout: float) -> dict[str, Any]:
    """Runs one bridge command and returns its result. Raises SubmitError."""
    process = await _bridge_process(command)
    try:
        stdout, stderr = await asyncio.wait_for(
            process.communicate((json.dumps(request) + "\n").encode()), timeout
        )
    except TimeoutError:
        process.kill()
        await process.wait()
        raise SubmitError(f"The Deadline Cloud library took longer than {timeout:g} seconds.")
    events = [event for event in map(_parse_event, stdout.splitlines()) if event]
    for event in events:
        if event["event"] == "result" and isinstance(event.get("data"), dict):
            return event["data"]
    raise SubmitError(_bridge_failure(events, stderr, process.returncode))


@PromptServer.instance.routes.post("/deadline/cloud/{command}")
async def call_deadline_cloud(request: web.Request) -> web.Response:
    """Runs a Deadline Cloud library call for the panel."""
    command = request.match_info["command"]
    if command not in CLOUD_COMMANDS:
        return _error(404, f"There's no Deadline Cloud command {command!r}.")
    body = await _read_body(request)
    if isinstance(body, web.Response):
        return body
    try:
        region = _farm_region(body)
        if command == "set-defaults":
            # Only the checked IDs and region reach the CLI config, which the IDs also name
            # sections of.
            body = {**_default_ids(body), **({"region": region} if region else {})}
    except SubmitError as e:
        return _error(400, str(e))
    try:
        result = await _run_bridge(
            command, body, LOGIN_TIMEOUT if command == "login" else BRIDGE_TIMEOUT
        )
    except SubmitError as e:
        return _error(502, str(e))
    return web.json_response(result)


# The defaults the panel saves to the Deadline Cloud CLI config, by request key: each one's
# resource type and ID. The config names sections after the farm ID, so an ID with "]" or a line
# break would add sections or keys of its own.
_DEFAULT_IDS = {
    "farmId": ("farm", re.compile(r"farm-[0-9a-f]{32}")),
    "queueId": ("queue", re.compile(r"queue-[0-9a-f]{32}")),
    "storageProfileId": ("storage profile", re.compile(r"sp-[0-9a-f]{32}")),
}


def _default_ids(body: dict[str, Any]) -> dict[str, str]:
    """
    The farm, queue and storage profile IDs to save as the defaults, each checked before any is
    saved. An empty string clears that default. Raises SubmitError.
    """
    ids: dict[str, str] = {}
    for key, (kind, pattern) in _DEFAULT_IDS.items():
        if key not in body:
            continue
        value = body[key]
        if not isinstance(value, str) or (value and not pattern.fullmatch(value)):
            raise SubmitError(f"{key} must be a Deadline Cloud {kind} ID, or empty to clear it.")
        ids[key] = value
    return ids


# An AWS region name, such as us-west-2: a host name label, as botocore checks it.
_REGION = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?")


def _farm_region(body: dict[str, Any]) -> str | None:
    """
    The AWS region the library listed the chosen farm in, or None if the panel didn't send one.
    The library calls the farm there, and a default's is saved in the CLI config. Raises
    SubmitError.
    """
    region = body.get("region")
    if region is None:
        return None
    if not isinstance(region, str) or not _REGION.fullmatch(region):
        raise SubmitError("region must be an AWS region name, such as us-west-2.")
    return region


def _model_ids(value: Any) -> set[str]:
    """The local models the artist chose not to attach. Raises SubmitError."""
    if value is None:
        return set()
    if not isinstance(value, list) or not all(isinstance(name, str) for name in value):
        raise SubmitError("excludedModels must be a list of model IDs.")
    return set(value)


def _pack_names(value: Any) -> set[str]:
    """The custom node packs the artist chose not to attach. Raises SubmitError."""
    if value is None:
        return set()
    if not isinstance(value, list) or not all(isinstance(name, str) for name in value):
        raise SubmitError("excludedNodes must be a list of custom node pack names.")
    return set(value)


def _string_map(value: Any, what: str) -> dict[str, Any]:
    """Checks a {name: value} object of parameter values or job settings. Raises SubmitError."""
    if value is None:
        return {}
    if not isinstance(value, dict) or not all(
        isinstance(item, (str, int, float, bool)) or item is None for item in value.values()
    ):
        raise SubmitError(f"{what} must be an object of strings and numbers.")
    return {str(key): item for key, item in value.items() if item is not None}


def _attachments(value: Any) -> LocalAssets | None:
    """The input files and folders the artist chose to attach. Raises SubmitError."""
    if value is None:
        return None
    if not isinstance(value, dict):
        raise SubmitError("attachments must be an object.")
    paths = {}
    for key in ("filenames", "directories"):
        listed = value.get(key, [])
        if not isinstance(listed, list) or not all(isinstance(path, str) for path in listed):
            raise SubmitError(f"attachments.{key} must be a list of paths.")
        paths[key] = sorted({Path(path) for path in listed if path.strip()})
    return LocalAssets(paths["filenames"], paths["directories"])


@dataclass
class _Bundle:
    """A job bundle that's ready to submit, with its job parameter values."""

    bundle_dir: Path
    workflow_path: Path
    values: dict[str, Any]
    warnings: list[str]


def _hidden_paths(definitions: list[Any]) -> set[str]:
    """The job template's PATH parameters that its user interface hides."""
    return {
        str(definition.get("name"))
        for definition in definitions
        if isinstance(definition, dict)
        and definition.get("type") == "PATH"
        and (definition.get("userInterface") or {}).get("control") == "HIDDEN"
    }


def _attaches_nodes(definitions: list[Any], parameters: dict[str, Any]) -> bool:
    """
    Whether the job loads the attached custom node packs: the panel's Attach Custom Nodes, or the
    job template's default, read as OpenJD reads a BOOL. A template without it attaches them.
    """
    definition = next(
        (d for d in definitions if isinstance(d, dict) and d.get("name") == ATTACH_NODES),
        {},
    )
    value = parameters.get(ATTACH_NODES, definition.get("default", True))
    return parse_bool(value) is not False


async def _build_bundle(
    body: dict[str, Any],
    workflow: dict[str, Any],
    template: Path,
    config: dict[str, Any],
    submission: bool = True,
) -> _Bundle:
    """
    Creates the job bundle from the panel's values. A bundle for a submission is marked, to delete
    when the submission is done. Raises SubmitError.
    """
    parameters = _string_map(body.get("parameters"), "parameters")
    assets = _attachments(body.get("attachments"))
    excluded_models = _model_ids(body.get("excludedModels"))
    excluded_nodes = _pack_names(body.get("excludedNodes"))
    requirements = host_requirements(body.get("hostRequirements"))
    description = job_description(body.get("description"))
    definitions = read_job_template(template).get("parameterDefinitions") or []
    # Refused before anything is prepared, staged or copied for the job.
    check_parameter_values(definitions, parameters)

    prepared = await asyncio.to_thread(_prepare, body, workflow, template, config, assets)
    tasks = prepared.tasks
    defined = {parameter.get("name") for parameter in definitions if isinstance(parameter, dict)}
    bundle_dir, workflow_path = create_job_bundle(
        template,
        # On Windows, with its model names written with /, as the workers list them, and the
        # embeddings this machine has named as the workers load them.
        with_embedding_names(
            with_forward_slash_model_names(tasks.workflow), _job_embedding_names(prepared)
        ),
        _workflow_name(body),
        _submissions_dir(),
        requirements=requirements,
        description=description,
        edit=(
            (lambda job_template: add_task_parameters(job_template, tasks))
            if tasks.parameters
            else None
        ),
    )
    # Marked before the models are staged, so a bundle left by a crash while copying them is
    # still deleted.
    if submission:
        try:
            write_private_text(bundle_dir / SUBMISSION_MARKER, "")
        except OSError:
            logger.warning("Couldn't mark %s to delete after submitting", _log_value(bundle_dir))
    _exclude_local_models(prepared, excluded_models, workflow)
    _exclude_local_nodes(prepared, excluded_nodes)
    # The job ignores attached packs with Attach Custom Nodes off, so they aren't uploaded.
    attach_nodes = _attaches_nodes(definitions, parameters)
    # Copying models and custom nodes can take a while when the bundle is on another volume.
    staged = await asyncio.to_thread(
        _stage_prepared, prepared, workflow, bundle_dir, attach_nodes, template
    )
    if assets is None:
        # A request without the panel's list attaches what the workflow's file inputs name, and
        # warns about what they name that isn't attached.
        try:
            assets = await asyncio.to_thread(_local_assets, workflow)
        except Exception:
            # _save_asset_references tries again, and saves the bundle without them if it can't.
            logger.exception("Couldn't find the workflow's input files")
        else:
            prepared.warnings.extend(assets.warnings)
    await asyncio.to_thread(
        _save_asset_references, workflow, bundle_dir, assets, staged.filenames, staged.directories
    )

    # The artist's values win over the ones the submitter fills in, except the workflow file. The
    # library rejects parameters that neither the job template nor the queue defines.
    filled = {key: value for key, value in prepared.values.items() if key in defined}
    # The submitter sets the job template's hidden paths, such as Model Directory and Custom Nodes
    # Directory, which the panel doesn't show. A request's own value could point the job's
    # custom nodes at any folder on the workers, or mark every path as known to the library.
    hidden = _hidden_paths(definitions)
    shown = {key: value for key, value in parameters.items() if key not in hidden}
    values = {**filled, **shown, "WorkflowFile": str(workflow_path)}
    # Attached files are only mapped through these directories, so they win over the panel's values.
    if staged.model_dir is not None:
        values["ModelDirectory"] = str(staged.model_dir)
    if staged.node_dir is not None:
        values["CustomNodesDirectory"] = str(staged.node_dir)
    # Generated mapped roots cannot be overridden by values supplied by the panel.
    values.update(staged.model_values)
    return _Bundle(bundle_dir, workflow_path, values, prepared.warnings)


@PromptServer.instance.routes.post("/deadline/bundle")
async def save_bundle(request: web.Request) -> web.Response:
    """
    Creates the job bundle and saves its parameter values, to submit later with `deadline bundle
    submit`.
    """
    checked = await _read_request(request)
    if isinstance(checked, web.Response):
        return checked
    body, workflow, template = checked
    try:
        settings = _string_map(body.get("settings"), "settings")
        check_job_settings(settings)
        # A saved bundle is kept: it's submitted later, from this folder.
        bundle = await _build_bundle(body, workflow, template, load_config(), submission=False)
    except SubmitError as e:
        return _error(400, str(e))
    values: list[dict[str, Any]] = [
        {"name": key, "value": str(value)} for key, value in bundle.values.items()
    ]
    # The library passes these to CreateJob as they are, so the numbers stay numbers.
    values.extend(
        {"name": f"deadline:{key}", "value": settings[key]}
        for key in SAVED_JOB_SETTINGS
        if settings.get(key) not in (None, "")
    )
    write_private_text(
        bundle.bundle_dir / "parameter_values.yaml",
        yaml.safe_dump({"parameterValues": values}, sort_keys=False),
    )
    return web.json_response({"job_bundle": str(bundle.bundle_dir), "warnings": bundle.warnings})


@PromptServer.instance.routes.post("/deadline/jobs")
async def submit_job(request: web.Request) -> web.Response:
    """
    Creates the job bundle and submits it in the background. The panel follows its progress over the
    websocket.
    """
    checked = await _read_request(request)
    if isinstance(checked, web.Response):
        return checked
    body, workflow, template = checked
    client_id = _client_id(body)
    if client_id is None:
        return _error(400, "A valid browser clientId is required to submit a job.")
    name = _workflow_name(body)
    farm_id, queue_id = body.get("farmId"), body.get("queueId")
    if not (isinstance(farm_id, str) and farm_id and isinstance(queue_id, str) and queue_id):
        return _error(400, "Choose a farm and a queue.")
    try:
        config = load_config()
        settings = _string_map(body.get("settings"), "settings")
        check_job_settings(settings)
        region = _farm_region(body)
    except SubmitError as e:
        return _error(400, str(e))
    # The installer's dependencies submit without the Deadline Cloud CLI.
    cli = await _bridge_cli(config)
    if isinstance(cli, web.Response):
        return cli
    try:
        bundle = await _build_bundle(body, workflow, template, config)
    except SubmitError as e:
        return _error(400, str(e))
    # A server that runs for weeks also deletes old bundles, not only when ComfyUI starts.
    _start(asyncio.to_thread(_remove_old_submissions, _submissions_dir()))

    settings.setdefault("name", f"ComfyUI - {name}")
    # A missing input file stops the submission rather than leaving it out of the job.
    settings["requirePathsExist"] = True
    submission = {
        "bundleDir": str(bundle.bundle_dir),
        "farmId": farm_id,
        "queueId": queue_id,
        "parameters": {key: str(value) for key, value in bundle.values.items()},
        "settings": settings,
    }
    storage_profile = body.get("storageProfileId")
    if isinstance(storage_profile, str):
        submission["storageProfileId"] = storage_profile
    if region:
        submission["region"] = region
    try:
        process = await _bridge_process("submit", cli)
    except SubmitError as e:
        return _error(500, str(e))
    # A bridge that already exited is reported by _watch_submission, like any other failure.
    await _write_line(process, submission)

    # The panel sends its own ID, so it can match events sent before this response reaches it.
    requested_id = body.get("submissionId")
    if (
        isinstance(requested_id, str)
        and _SUBMISSION_ID.fullmatch(requested_id)
        and requested_id not in _submissions
    ):
        submission_id = requested_id
    else:
        submission_id = uuid.uuid4().hex
    _submissions[submission_id] = _Submission(
        str(settings["name"]),
        process,
        client_id=client_id,
        bundle_dir=bundle.bundle_dir,
    )
    logger.info(
        "Submitting %s to Deadline Cloud from %s",
        _log_value(name),
        _log_value(bundle.bundle_dir),
    )
    _start(_watch_submission(submission_id))
    return web.json_response(
        {
            "submissionId": submission_id,
            "job_bundle": str(bundle.bundle_dir),
            "workflow_file": str(bundle.workflow_path),
            "warnings": bundle.warnings,
        },
        status=202,
    )


async def _watch_submission(submission_id: str) -> None:
    """Relays a submission's progress to the panel and reports how it ended."""
    submission = _submissions[submission_id]
    process = submission.process
    assert process.stdout is not None and process.stderr is not None
    base = {"submissionId": submission_id, "name": submission.name}
    events = []
    result = None
    # Read stderr while reading stdout. A child that fills the stderr pipe blocks before it closes
    # stdout, so reading stderr only after stdout ends would wait forever.
    stderr_task = asyncio.create_task(process.stderr.read())
    try:
        try:
            async for line in process.stdout:
                event = _parse_event(line)
                if event is None:
                    continue
                events.append(event)
                kind = event["event"]
                data = {key: value for key, value in event.items() if key != "event"}
                if kind in ("progress", "message"):
                    _send(PROGRESS_EVENT, {**base, **data, "kind": kind}, submission.client_id)
                elif kind == "confirm":
                    # The answer has to name this prompt, so an earlier prompt's can't answer it.
                    prompt_id = secrets.token_hex(16)
                    submission.prompt_id = prompt_id
                    confirm = {**base, **data, "promptId": prompt_id}
                    _send(CONFIRM_EVENT, confirm, submission.client_id)
                    submission.timers.append(
                        asyncio.create_task(
                            _decline_unanswered(submission_id, submission, prompt_id)
                        )
                    )
                elif kind == "creating":
                    submission.creating = True
                elif kind == "created":
                    ids = {key: event.get(key) for key in ("jobId", "farmId", "queueId")}
                    checked = {
                        key: value
                        for key, value in ids.items()
                        if isinstance(value, str) and _RESOURCE_ID.fullmatch(value)
                    }
                    if len(checked) == len(ids):
                        submission.created = checked
                elif kind == "result":
                    result = event.get("data")
            stderr = await stderr_task
            await process.wait()
        except Exception as e:
            # Any failure, such as a line over the limit, still stops the bridge and ends the
            # panel's submission.
            logger.exception("Couldn't read the submission of %s", _log_value(submission.name))
            await _stop(process)
            message = f"Couldn't read the Deadline Cloud library's output: {e}"
            events.insert(0, {"event": "error", "message": message})
            stderr = b""
    finally:
        stderr_task.cancel()
        for timer in submission.timers:
            timer.cancel()
        submission.prompt_id = None
        _submissions.pop(submission_id, None)

    # A job the bridge created is reported even when Cancel came too late to stop it.
    if isinstance(result, dict) and result.get("jobId"):
        logger.info(
            "Submitted %s to Deadline Cloud as %s",
            _log_value(submission.name),
            _log_value(result["jobId"]),
        )
        submitted = {**base, **result, "status": "SUBMITTED"}
        _send(SUBMITTED_EVENT, submitted, submission.client_id)
        await asyncio.to_thread(_remove_bundle, submission.bundle_dir)
    elif submission.created:
        # CreateJob made the job, so it runs, but something after it failed, such as waiting for
        # the job or a post-submission hook.
        error = _bridge_failure(events, stderr, process.returncode)
        logger.warning(
            "Submitted %s to Deadline Cloud as %s, but the submission didn't finish: %s",
            _log_value(submission.name),
            _log_value(submission.created["jobId"]),
            _log_block(_redact_aws(str(error))),
        )
        submitted = {
            **base,
            **submission.created,
            "status": "SUBMITTED",
            "warning": f"The job was created, but the submission didn't finish: {error}",
        }
        _send(SUBMITTED_EVENT, submitted, submission.client_id)
        await asyncio.to_thread(_remove_bundle, submission.bundle_dir)
    elif submission.canceled:
        canceled: dict[str, Any] = {**base, "status": "CANCELED"}
        if submission.creating:
            # Cancel came as CreateJob was sent, so the job may exist.
            canceled["warning"] = (
                "The job may have been created before the submission stopped. Check Deadline "
                "Cloud monitor."
            )
        _send(SUBMITTED_EVENT, canceled, submission.client_id)
        await asyncio.to_thread(_remove_bundle, submission.bundle_dir)
    else:
        # A failed submission's bundle is kept for a day, to look into or submit again.
        error = _bridge_failure(events, stderr, process.returncode)
        logger.error(
            "Couldn't submit %s to Deadline Cloud: %s",
            _log_value(submission.name),
            _log_block(_redact_aws(str(error))),
        )
        _send(SUBMITTED_EVENT, {**base, "status": "FAILED", "error": error}, submission.client_id)


async def _write_line(process: asyncio.subprocess.Process, data: dict[str, Any]) -> bool:
    """Sends the bridge a JSON line. Returns False when it has already exited."""
    assert process.stdin is not None
    try:
        process.stdin.write((json.dumps(data) + "\n").encode())
        await process.stdin.drain()
    except (BrokenPipeError, ConnectionResetError):
        return False
    return True


async def _decline_unanswered(submission_id: str, submission: _Submission, prompt_id: str) -> None:
    """Declines the bridge's confirmation prompt_id if it's still unanswered after the timeout."""
    await asyncio.sleep(CONFIRM_TIMEOUT)
    if (
        _submissions.get(submission_id) is not submission
        or submission.canceled
        or submission.prompt_id != prompt_id
    ):
        return
    logger.warning(
        "Nobody answered the confirmation of %s within %g seconds, so it isn't submitted.",
        _log_value(submission.name),
        CONFIRM_TIMEOUT,
    )
    # A late answer to it gets a 409, like any other answer to a prompt that isn't pending.
    submission.prompt_id = None
    await _write_line(submission.process, {"accept": False})


def _running_submission(body: dict[str, Any]) -> _Submission | web.Response:
    submission = _submissions.get(str(body.get("submissionId")))
    if submission is None:
        return _error(404, "That submission isn't running.")
    return submission


@PromptServer.instance.routes.post("/deadline/jobs/confirm")
async def confirm_submission(request: web.Request) -> web.Response:
    """Answers the submission's pending confirmation, which the request names by its promptId."""
    body = await _read_body(request)
    if isinstance(body, web.Response):
        return body
    submission = _running_submission(body)
    if isinstance(submission, web.Response):
        return submission
    if _client_id(body) != submission.client_id:
        return _error(403, "Only the browser tab that started this submission can confirm it.")
    # Only true is a yes. Checked before the prompt is claimed, so a bad answer leaves it pending.
    accept = body.get("accept")
    if not isinstance(accept, bool):
        return _error(400, "accept must be true or false.")
    prompt_id = body.get("promptId")
    if submission.canceled or prompt_id is None or prompt_id != submission.prompt_id:
        return _error(
            409,
            "That submission has no pending confirmation with that promptId. It was answered, or "
            "declined because nobody answered it in time.",
        )
    # Claim this prompt before yielding to the bridge, so another answer cannot queue behind it.
    submission.prompt_id = None
    if not await _write_line(submission.process, {"accept": accept}):
        return _error(404, "That submission isn't running.")
    return web.json_response({})


@PromptServer.instance.routes.post("/deadline/jobs/cancel")
async def cancel_submission(request: web.Request) -> web.Response:
    """Stops a submission. A job it already created stays."""
    body = await _read_body(request)
    if isinstance(body, web.Response):
        return body
    submission = _running_submission(body)
    if isinstance(submission, web.Response):
        return submission
    if _client_id(body) != submission.client_id:
        return _error(403, "Only the browser tab that started this submission can cancel it.")
    if submission.creating:
        return _error(
            409,
            "The job is already being created, so it can't be canceled here. Cancel it in "
            "Deadline Cloud monitor once it appears.",
        )
    submission.canceled = True
    try:
        submission.process.kill()
    except ProcessLookupError:
        # It already exited. _watch_submission reports how it ended.
        pass
    return web.json_response({})


_picker_lock = asyncio.Lock()


@PromptServer.instance.routes.post("/deadline/choose")
async def choose_paths(request: web.Request) -> web.Response:
    """Opens a native file or folder dialog on the ComfyUI machine and returns the chosen paths."""
    body = await _read_body(request)
    if isinstance(body, web.Response):
        return body
    kind = body.get("kind")
    if kind not in PICKER_KINDS:
        return _error(400, f"kind must be one of {', '.join(PICKER_KINDS)}.")
    command = picker_command(kind)
    if command is None:
        return _error(
            501,
            "There's no file dialog on the ComfyUI machine. On Linux, install zenity.",
        )
    if _picker_lock.locked():
        return _error(409, "A file dialog is already open on the ComfyUI machine.")
    async with _picker_lock:
        try:
            process = await asyncio.create_subprocess_exec(
                *command,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
            )
            stdout, _ = await process.communicate()
        except OSError as e:
            return _error(500, f"Couldn't open the file dialog: {e}")
    # Canceling the dialog exits with an error and prints nothing.
    paths = [line.strip() for line in stdout.decode(errors="replace").splitlines()]
    if process.returncode != 0:
        paths = []
    return web.json_response({"paths": [str(Path(path)) for path in paths if path]})


def _name_local_run(json_data: Any) -> Any:
    """
    Gives each Save node of a queued prompt a file name prefix for each run of its lists, with
    the values a Deadline Cloud task adds, so a local run's outputs are named like the farm's. A
    prompt the submitter or a job's task script already changed, and any error, leave it as it is,
    as does a ComfyUI without core Create List, which makes the prefixes.
    """
    try:
        prompt = json_data.get("prompt") if isinstance(json_data, dict) else None
        if not isinstance(prompt, dict) or not _has_lists(prompt):
            return json_data
        if any(
            str(key).startswith("deadline_")
            for node in prompt.values()
            if isinstance(node, dict) and isinstance(node.get("_meta"), dict)
            for key in node["_meta"]
        ):
            return json_data
        # ComfyUI's nodes module, which has loaded by the time prompts are queued.
        if CREATE_LIST not in getattr(sys.modules.get("nodes"), "NODE_CLASS_MAPPINGS", {}):
            return json_data
        named = name_local_outputs(
            prompt, folder_paths.get_input_directory(), _list_io, _is_output_node
        )
    except SubmitError as e:
        # The node reports it when the prompt runs.
        logger.debug("Deadline Cloud Submitter: not naming the outputs: %s", _log_value(e))
        return json_data
    except Exception:
        logger.exception("Deadline Cloud Submitter: couldn't name the outputs of the run")
        return json_data
    if named is not None:
        json_data["prompt"] = named
    return json_data


# ComfyUI has had this hook since #765 (August 2023), before its first release.
PromptServer.instance.add_on_prompt_handler(_name_local_run)


# Deletes old bundles in the background, so ComfyUI's start doesn't wait on slow storage.
threading.Thread(
    target=lambda: _remove_old_submissions(_submissions_dir()),
    name="deadline-old-submissions",
    daemon=True,
).start()
