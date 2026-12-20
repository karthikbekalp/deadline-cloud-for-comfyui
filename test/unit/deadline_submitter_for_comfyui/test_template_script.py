# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
"""
Runs the comfy-cli job template's task script with a stand-in `comfy` command. The script runs
comfy-cli twice: once to print the workflow in API format, and once to run it, which the stand-in
saves for the test to read. Also runs the part of the server environment's Enter script that
writes extra_model_paths.yaml.
"""

import argparse
import copy
import http.server
import io
import json
import os
import re
import shlex
import signal
import socket
import stat
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path
from typing import Any

import pytest
import yaml
from openjd.model import SymbolTable, decode_job_template

from deadline.comfyui_submitter import submit, tasks

from .test_prompt_worker_watch import (
    COMFYUI_MAIN,
    DOWNLOADED,
    NO_ONNXRUNTIME,
    PACKS,
    STOPPED,
    WATCH,
    watch_source,
)
from .test_tasks import (
    LOADER,
    LONG_FIELDS,
    LONG_LINE,
    combine,
    create_list,
    float_list,
    int_values,
    items,
    job_tasks,
    long_combinations,
    long_values,
    prefixes,
    sampler,
    text_values,
)

pytestmark = pytest.mark.skipif(os.name == "nt", reason="The stand-in comfy is a POSIX script")

TEMPLATE = yaml.safe_load(submit.JOB_TEMPLATE.read_text())
PARSED_TEMPLATE = decode_job_template(template=TEMPLATE, supported_extensions=["EXPR"])


def _closed_port() -> int:
    """A loopback port nothing listens on, so the task script's requests to its ComfyUI fail
    rather than reach a ComfyUI running on this machine."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


CLOSED_PORT = _closed_port()


def environment_values(
    tmp_path: Path,
    raw_parameters: dict[str, str] | None = None,
    job_template: dict | None = None,
    /,
    **parameters: str,
) -> dict[str, str]:
    """Resolve the job environment's variables as OpenJD does, without editing script source."""
    document = job_template if job_template is not None else TEMPLATE
    parsed = (
        decode_job_template(template=document, supported_extensions=["EXPR"])
        if job_template is not None
        else PARSED_TEMPLATE
    )
    values = {p["name"]: str(p.get("default", "")) for p in document["parameterDefinitions"]}
    values.update(parameters)
    symbols = SymbolTable(source={"Session.WorkingDirectory": str(tmp_path)})
    for parameter, value in values.items():
        symbols["Param." + parameter] = value
        symbols["RawParam." + parameter] = (raw_parameters or {}).get(parameter, value)
    assert parsed.jobEnvironments is not None
    [environment] = parsed.jobEnvironments
    assert environment.variables is not None
    return {name: value.resolve(symtab=symbols) for name, value in environment.variables.items()}


def server_log_reader() -> str | None:
    """The ServerLog file that the server environment copies into the session, if it has one."""
    [environment] = TEMPLATE["jobEnvironments"]
    files = [f for f in environment["script"]["embeddedFiles"] if f["name"] == "ServerLog"]
    return files[0]["data"] if files else None


# Where comfy launch --background writes ComfyUI's log, in the session.
COMFYUI_LOG = Path("ComfyUI", "user", "comfyui_8188.log")


def comfyui_log(session: Path, logged_before: bytes = b"", port: int = 8188) -> Path:
    """
    Sets up a session as the server environment leaves it: the log of ComfyUI on port, which holds
    logged_before, which the server environment already showed, and the session's copy of the
    ServerLog file, which reads on from there.
    """
    log = session / COMFYUI_LOG.with_name(f"comfyui_{port}.log")
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_bytes(logged_before)
    reader = server_log_reader()
    if reader is not None:
        (session / "comfyui_server_log.py").write_text(reader, encoding="utf-8")
    state = {"path": str(log), "offset": len(logged_before)}
    (session / "comfyui-server-log.json").write_text(json.dumps(state), encoding="utf-8")
    return log


# What the stand-in comfy run reports as the workflow runs, and comfyui's lines in a task's log.
PROGRESS = '"value": 3, "max": 4'
COMFYUI = "comfyui: "


# A process that comfy starts, which keeps comfy's output open after comfy exits.
LINGERING_CHILD = """import sys, time
end = time.monotonic() + 60
while time.monotonic() < end:
    if sys.argv[1]:
        print(sys.argv[1], file=sys.stderr, flush=True)
    time.sleep(0.1)
"""


def end_child(tmp_path: Path) -> None:
    """Stops the process that the stand-in comfy left running, if it did."""
    pid = tmp_path / "child.pid"
    if pid.exists():
        try:
            os.kill(int(pid.read_text()), signal.SIGTERM)
        except OSError:
            pass


def task_command(
    tmp_path: Path,
    workflow: dict,
    values: dict[str, str] | None = None,
    *,
    mode: str = "",
    workflow_timeout: int = 3600,
    port: int = CLOSED_PORT,
    output_name: str = "image.png",
    output_dir_name: str = "out",
    mapped_output_dir: str | None = None,
    command_output: str = "",
    command_stderr: str = "",
    command_error: str = "",
    input_dir: Path | None = None,
    server_log: bytes | None = None,
    logged_before: bytes | None = None,
    stream: bool = False,
    lingering_child: str | None = None,
    patches: dict[str, str] | None = None,
    log_port: int = 8188,
) -> tuple[list[str], dict[str, str]]:
    """
    The command and environment that run the task script with the task's values, by task
    parameter. The stand-in comfy prints JSON with non-ASCII text unescaped, as comfy-cli does,
    and logs its arguments to calls.jsonl. When it runs a workflow, it also writes folders.json:
    what each Load Image (from Folder) node's folder, in the session's input folder, holds then,
    by node ID. mode changes what it does: "no-envelope" prints no envelope, "hang" never
    finishes the run, "progress-hang" reports progress and then never finishes, and
    "preview-hang" never finishes printing the workflow. Those that never finish write their
    process ID to comfy.pid. "server" runs the workflow on the stand-in ComfyUI that
    run_enter(comfyui=...) started on port, as comfy run --wait does. input_dir is the job's mapped
    input directory.

    With logged_before, the session starts with a ComfyUI log that holds it, which the server
    environment showed, as comfyui_log() sets it up. Without it, the task runs in the session
    as the last one left it. The stand-in adds server_log to the log as it runs the workflow.
    With stream, the stand-in waits up to 10 s for its progress, and the first line of
    server_log, to show in task.log, which the test writes the task's output to as OpenJD reads
    it, and fails the run if they don't.

    With lingering_child, the stand-in's comfy run starts a process that outlives it, with its
    stdout and stderr, and writes its process ID to child.pid. The process prints
    lingering_child, when it isn't empty, to stderr every 0.1 s, for 60 s. end_child() stops it.
    patches adds code to the task script, before the text it's keyed by. log_port is the port
    of the ComfyUI whose log the session has.
    """
    for name in ("bin", output_dir_name, "run"):
        (tmp_path / name).mkdir(exist_ok=True)
    # The session's input folder, which the server environment makes for a job that splits a
    # Load Image (from Folder).
    (tmp_path / "comfyui" / "input").mkdir(parents=True, exist_ok=True)
    workflow_file = tmp_path / "workflow_api.json"
    workflow_file.write_text(json.dumps(workflow))
    if logged_before is not None:
        comfyui_log(tmp_path, logged_before, port=log_port)
    log = tmp_path / COMFYUI_LOG.with_name(f"comfyui_{log_port}.log")
    first_line = (server_log or b"").split(b"\n")[0].decode("utf-8", "replace")
    ran = tmp_path / "ran.json"
    stand_in = tmp_path / "comfy.py"
    # It doesn't flush what it prints: the task makes comfy's output unbuffered.
    stand_in.write_text(textwrap.dedent(f"""\
        import json, os, sys, time
        sys.stdout.reconfigure(encoding="utf-8")
        args = sys.argv
        with open({str(tmp_path / "calls.jsonl")!r}, "a", encoding="utf-8") as log:
            log.write(json.dumps(args[1:]) + "\\n")
        workflow = json.load(open(args[args.index("--workflow") + 1], encoding="utf-8"))
        def emit(event):
            print(json.dumps(event, ensure_ascii=False))
        def log_to_comfyui():
            if {server_log!r}:
                with open({str(log)!r}, "ab") as f:
                    f.write({server_log!r})
        def shown(text):
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                with open({str(tmp_path / "task.log")!r}, encoding="utf-8", errors="replace") as f:
                    if text in f.read():
                        return True
                time.sleep(0.1)
            return False
        def hang():
            open({str(tmp_path / "comfy.pid")!r}, "w").write(str(os.getpid()))
            time.sleep(60)
        if {lingering_child!r} is not None and "--print-prompt" not in args:
            import subprocess
            child = subprocess.Popen(
                [sys.executable, "-c", {LINGERING_CHILD!r}, {lingering_child!r}],
                stdout=sys.stdout, stderr=sys.stderr,
            )
            open({str(tmp_path / "child.pid")!r}, "w").write(str(child.pid))
        if {mode!r} == "no-envelope":
            print("not json")
        elif "--print-prompt" in args and {mode!r} == "preview-hang":
            emit({{"type": "log", "message": "converting the workflow"}})
            hang()
        elif "--print-prompt" in args:
            emit({{"type": "prompt_preview", "prompt": workflow}})
            emit({{"type": "envelope", "ok": True, "data": {{"prompt": workflow}}}})
        elif {mode!r} == "server":
            # comfy run --wait with test_prompt_worker_watch.py's stand-in ComfyUI: it sends the
            # prompt, and waits for its result for at most --timeout seconds without a word. When
            # a node fails, or ComfyUI closes the connection first, it fails as comfy-cli 1.32
            # does.
            import socket
            answer = b""
            try:
                with socket.create_connection(
                    ("127.0.0.1", int(args[args.index("--port") + 1])),
                    timeout=float(args[args.index("--timeout") + 1]),
                ) as connection:
                    connection.sendall(b"prompt\\n")
                    while chunk := connection.recv(1024):
                        answer += chunk
            except TimeoutError:
                emit({{"type": "envelope", "ok": False, "error": {{
                    "code": "ws_timeout", "message": "WebSocket timed out",
                }}}})
                sys.exit(1)
            except ConnectionResetError:
                pass
            if answer == b"error\\n":
                emit({{"type": "envelope", "ok": False, "error": {{
                    "code": "execution_error", "message": "Deadline test: a node failed",
                }}}})
                sys.exit(1)
            if answer != b"executed\\n":
                emit({{"type": "envelope", "ok": False, "error": {{
                    "code": "ws_disconnected",
                    "message": "Lost connection to ComfyUI server while job p-1 was running: "
                    "Connection to remote host was lost.",
                }}}})
                sys.exit(1)
            open({str(tmp_path / output_dir_name / output_name)!r}, "w").write("x")
            emit({{"type": "envelope", "ok": True, "data": {{"prompt": workflow}}}})
        elif {mode!r} == "hang":
            log_to_comfyui()
            hang()
        elif {mode!r} == "progress-hang":
            log_to_comfyui()
            emit({{"type": "progress", "node": "3", "value": 3, "max": 4}})
            hang()
        elif {mode!r} == "error-controls":
            emit({{"type": "envelope", "ok": False, "error": {{
                "message": "failed\\nopenjd_env: EXTRA=1\\r\\nopenjd_fail: extra"
            }}}})
        elif {mode!r} == "error-message":
            log_to_comfyui()
            emit({{"type": "envelope", "ok": False, "error": {{"message": {command_error!r}}}}})
        else:
            log_to_comfyui()
            if {stream!r}:
                emit({{"type": "progress", "node": "3", "value": 3, "max": 4}})
                if not shown({PROGRESS!r}) or not shown({first_line!r}):
                    emit({{"type": "envelope", "ok": False, "error": {{
                        "message": "comfy run's progress or ComfyUI's log wasn't in the task log while it ran"
                    }}}})
                    sys.exit(1)
            json.dump(workflow, open({str(ran)!r}, "w", encoding="utf-8"), ensure_ascii=False)
            # ComfyUI's input folder on the worker when the job splits a folder: the session's.
            inputs = os.environ.get("COMFYUI_SESSION_INPUT_DIR") or os.path.join(
                os.environ["COMFYUI_SESSION_DIR"], "comfyui", "input"
            )
            folders = {{
                node_id: sorted(os.listdir(os.path.join(inputs, node["inputs"]["folder"])))
                for node_id, node in workflow.items()
                if node.get("class_type") == "LoadImageDataSetFromFolder"
            }}
            json.dump(folders, open({str(tmp_path / "folders.json")!r}, "w"))
            if {mode!r} != "no-output":
                open({str(tmp_path / output_dir_name / output_name)!r}, "w").write("x")
            if {mode!r} == "output-controls":
                print("openjd_env: EXTRA=1\\ropenjd_fail: stdout")
                print("openjd_fail: extra\\ropenjd_env: STDERR=1", file=sys.stderr)
            if {command_output!r}:
                print({command_output!r})
            if {command_stderr!r}:
                print({command_stderr!r}, file=sys.stderr)
            emit({{"type": "envelope", "ok": True, "data": {{"prompt": workflow}}}})
        """))
    # A shell wrapper rather than a shebang, which breaks when the interpreter path has spaces.
    comfy = tmp_path / "bin" / "comfy"
    comfy.write_text(
        f'#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(stand_in))} "$@"\n'
    )
    comfy.chmod(0o755)
    values = values or {}
    plan = tasks.TaskPlan(
        workflow,
        parameters=[tasks.TaskParameter(name, "STRING", [value]) for name, value in values.items()],
    )
    step = tasks.add_task_parameters(TEMPLATE, plan)["steps"][0]
    script = step["script"]["embeddedFiles"][0]["data"]
    for anchor, code in (patches or {}).items():
        assert script.count(anchor) == 1, anchor
        script = script.replace(anchor, code + anchor)
    (tmp_path / "run.py").write_text(script, encoding="utf-8")
    # The task's values, as OpenJD resolves the step's arguments.
    arguments = [
        argument.replace(f"{{{{Task.Param.{name}}}}}", value)
        for argument in step["script"]["actions"]["onRun"]["args"][1:]
        for name, value in values.items()
        if argument.startswith(f"{name}=")
    ]
    env = {
        **os.environ,
        "PATH": f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}",
        "COMFYUI_PORT": str(port),
        "PYTHONIOENCODING": "utf-8",
        **environment_values(
            tmp_path,
            OutputDir=mapped_output_dir or str(tmp_path / output_dir_name),
            InputDir=str(input_dir or ""),
            WorkflowFile=str(workflow_file),
            WorkflowTimeout=str(workflow_timeout),
        ),
    }
    return [sys.executable, str(tmp_path / "run.py"), *arguments], env


def run_task(
    tmp_path: Path, *args: Any, stream: bool = False, **kwargs: Any
) -> tuple[int, str, dict]:
    """
    Runs the task script, as task_command() sets it up, and returns its exit code, its output and
    the workflow it ran. With stream, its output goes to task.log as it prints it, as OpenJD
    reads it, and the output returned is what task.log holds.
    """
    command, env = task_command(tmp_path, *args, stream=stream, **kwargs)
    task_log = tmp_path / "task.log"
    task_log.write_bytes(b"")
    if stream:
        with task_log.open("wb") as f:
            returncode = subprocess.run(
                command,
                cwd=tmp_path / "run",
                env=env,
                stdout=f,
                stderr=subprocess.STDOUT,
                check=False,
            ).returncode
        output = task_log.read_text(encoding="utf-8")
    else:
        completed = subprocess.run(
            command,
            cwd=tmp_path / "run",
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        returncode, output = completed.returncode, completed.stdout + completed.stderr
    ran = tmp_path / "ran.json"
    workflow_ran = json.loads(ran.read_text(encoding="utf-8")) if ran.exists() else {}
    ran.unlink(missing_ok=True)
    return returncode, output, workflow_ran


def without_named_marker(workflow: dict) -> dict:
    """The workflow without the marker the task script gives each Save node it names, which
    tells the Deadline Cloud extension, on a worker that has it, not to name them again."""
    workflow = copy.deepcopy(workflow)
    for node in workflow.values():
        meta = node.get("_meta")
        if isinstance(meta, dict) and meta.pop("deadline_named", None) is True and not meta:
            del node["_meta"]
    return workflow


def comfy_calls(tmp_path: Path) -> list[list[str]]:
    """The arguments of each comfy command the task script ran."""
    lines = (tmp_path / "calls.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def openjd_log_records(output: str) -> list[str]:
    """Model OpenJD's bounded reads, which can turn a long physical line into several records."""
    stream = io.StringIO(output)
    return list(iter(lambda: stream.readline(64 * 1000), ""))


def assert_bounded_diagnostics(output: str, *, failures: int = 0, environments: int = 0) -> None:
    records = openjd_log_records(output)
    assert all(len(record) <= 4096 for record in records)
    assert len([record for record in records if record.startswith("openjd_fail:")]) == failures
    assert len([record for record in records if record.startswith("openjd_env:")]) == environments


def enter_script(end: str | None = None) -> str:
    """The server environment's Enter script, or its prefix, without source substitutions."""
    [environment] = TEMPLATE["jobEnvironments"]
    [enter] = [f for f in environment["script"]["embeddedFiles"] if f["name"] == "Enter"]
    data = enter["data"]
    return data if end is None else data[: data.index(end)]


def write_model_paths(
    tmp_path: Path,
    model_directory: Path | None = None,
    conda_nodes: Path | None = None,
    custom_nodes_directory: Path | None = None,
    attach_nodes: bool = True,
) -> Any:
    """
    Runs the part of the Enter script that writes extra_model_paths.yaml, and returns the config
    it wrote.
    """
    script = enter_script("# ComfyUI can't read an empty")
    result = subprocess.run(
        ["bash", "-c", "set -euo pipefail\n" + script],
        env={
            "PATH": os.environ["PATH"],
            **environment_values(
                tmp_path,
                ModelDirectory=str(model_directory or ""),
                CustomNodesDirectory=str(custom_nodes_directory or ""),
                AttachCustomNodes="true" if attach_nodes else "false",
            ),
            **({"COMFYUI_CUSTOM_NODES_DIR": str(conda_nodes)} if conda_nodes else {}),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return yaml.safe_load((tmp_path / "extra_model_paths.yaml").read_text())


def test_original_model_roots_use_mapped_paths_on_the_worker(tmp_path):
    """The generated config uses translated PATH parameters, never raw workstation paths."""
    from deadline.comfyui_submitter.model_paths import attach_model_paths

    template = tmp_path / "template.yaml"
    template.write_text(submit.JOB_TEMPLATE.read_text())
    models = {}
    directories = {}
    for folder, name in (
        ("checkpoints", "nested/shared.safetensors"),
        ("loras", "shared.safetensors"),
    ):
        source = tmp_path / "workstation" / folder / name
        source.parent.mkdir(parents=True)
        source.write_bytes(folder.encode())
        models[f"{folder}/{name}"] = source
        directories[f"{folder}/{name}"] = folder
    result = attach_model_paths(models, directories, template)
    assert result is not None
    document = yaml.safe_load(template.read_text())
    mapped = {}
    raw = {}
    for index, folder in enumerate(("checkpoints", "loras")):
        target = tmp_path / 'worker models "quoted" 雪' / folder
        target.mkdir(parents=True)
        mapped[f"ComfyModelRoot{index}"] = str(target)
        raw[f"ComfyModelRoot{index}"] = rf"X:\workstation\models\{folder}"
    environment = environment_values(tmp_path, raw, document, **mapped)
    subprocess.run(
        ["bash", "-c", "set -euo pipefail\n" + enter_script("# ComfyUI can't read an empty")],
        env={"PATH": os.environ["PATH"], **environment},
        capture_output=True,
        text=True,
        check=True,
    )
    config = json.loads((tmp_path / "extra_model_paths.yaml").read_text())
    assert config == {
        f"attached_model_root_{index}": {folder: mapped[f"ComfyModelRoot{index}"]}
        for index, folder in enumerate(("checkpoints", "loras"))
    }
    assert all(value not in json.dumps(config) for value in raw.values())


def test_folder_types_inside_a_model_root_are_mapped_on_the_worker(tmp_path):
    """
    Impact Subpack lists bbox/face_yolov8m.pt from ultralytics_bbox and loads it through
    ultralytics, so the worker maps both. Only bbox/ is attached, so segm/ isn't on the worker.
    """
    from deadline.comfyui_submitter.model_paths import attach_model_paths

    template = tmp_path / "template.yaml"
    template.write_text(submit.JOB_TEMPLATE.read_text())
    root = tmp_path / "workstation" / "ultralytics"
    face = root / "bbox" / "face_yolov8m.pt"
    face.parent.mkdir(parents=True)
    face.write_bytes(b"synthetic model")
    (root / "segm").mkdir()
    folders = {
        "ultralytics_bbox": ([str(root / "bbox")], {".pt"}),
        "ultralytics_segm": ([str(root / "segm")], {".pt"}),
        "ultralytics": ([str(root)], {".pt"}),
    }
    key = "ultralytics/bbox/face_yolov8m.pt"
    assert attach_model_paths({key: face}, {key: "ultralytics"}, template, folders) is not None
    document = yaml.safe_load(template.read_text())
    # The root's own test has a quoted name, which a Windows run of this one can't make.
    worker = tmp_path / "worker models 雪" / "ultralytics"
    (worker / "bbox").mkdir(parents=True)
    environment = environment_values(
        tmp_path, {"ComfyModelRoot0": str(root)}, document, ComfyModelRoot0=str(worker)
    )
    subprocess.run(
        ["bash", "-c", "set -euo pipefail\n" + enter_script("# ComfyUI can't read an empty")],
        env={"PATH": os.environ["PATH"], **environment},
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads((tmp_path / "extra_model_paths.yaml").read_text()) == {
        "attached_model_root_0": {"ultralytics": str(worker)},
        "attached_model_root_1": {"ultralytics_bbox": f"{worker}/bbox"},
    }


def test_model_paths_map_every_attached_model_folder(tmp_path):
    """Folders outside the common ones, such as style_models, are mapped too."""
    attached = tmp_path / "attached models"
    for folder in (attached / "loras", attached / "style_models"):
        folder.mkdir(parents=True)
    # Not a model folder type name, so it's left out rather than written as a YAML key.
    (attached / "bad: name").mkdir()
    assert write_model_paths(tmp_path, attached) == {
        "model_directory": {
            "base_path": str(attached),
            "loras": "loras/",
            "style_models": "style_models/",
        },
    }


def test_model_paths_leave_out_folders_comfyui_reads_as_settings_or_code(tmp_path):
    """An attached custom_nodes model folder would load as code, even with Attach Custom Nodes off."""
    attached = tmp_path / "attached models"
    for name in ("loras", "custom_nodes", "base_path", "is_default"):
        (attached / name).mkdir(parents=True)
    assert write_model_paths(tmp_path, attached) == {
        "model_directory": {"base_path": str(attached), "loras": "loras/"},
    }


def test_model_paths_are_empty_without_models_or_conda_custom_nodes(tmp_path):
    """The file stays empty, and the Enter script then doesn't pass it to ComfyUI."""
    assert write_model_paths(tmp_path) is None
    assert write_model_paths(tmp_path, tmp_path / "missing") is None


def test_model_paths_add_the_conda_environments_custom_nodes(tmp_path):
    conda_nodes = tmp_path / "conda custom_nodes"
    conda_nodes.mkdir()
    assert write_model_paths(tmp_path, conda_nodes=conda_nodes) == {
        "conda_custom_nodes": {"custom_nodes": str(conda_nodes)}
    }


def test_model_paths_add_the_attached_custom_nodes(tmp_path):
    attached = tmp_path / "attached nodes"
    (attached / "studio-nodes").mkdir(parents=True)
    assert write_model_paths(tmp_path, custom_nodes_directory=attached) == {
        "attached_custom_nodes": {"custom_nodes": str(attached)}
    }


def test_model_paths_leave_out_attached_custom_nodes_when_attaching_is_off(tmp_path):
    """The workers then provide every custom node, for example from a conda package."""
    attached = tmp_path / "attached nodes"
    (attached / "studio-nodes").mkdir(parents=True)
    assert write_model_paths(tmp_path, custom_nodes_directory=attached, attach_nodes=False) is None


def test_the_job_log_lists_the_attached_custom_nodes(tmp_path):
    """The names come from the bundle, so they're written as diagnostics, not OpenJD commands."""
    attached = tmp_path / "attached nodes"
    (attached / "studio-nodes").mkdir(parents=True)
    (attached / "openjd_fail: x").mkdir()
    result = subprocess.run(
        ["bash", "-c", "set -euo pipefail\n" + enter_script("# ComfyUI can't read an empty")],
        env={
            "PATH": os.environ["PATH"],
            **environment_values(tmp_path, CustomNodesDirectory=str(attached)),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        "comfy: Attached custom nodes: 'openjd_fail: x', 'studio-nodes'"
    ]


def model_path_args(
    tmp_path: Path,
    extra: str = "",
    conda_nodes: Path | None = None,
    model_directory: Path | None = None,
) -> list[str]:
    """The extra model paths arguments the Enter script passes to ComfyUI."""
    script = enter_script("# Keep ComfyUI's data out")
    result = subprocess.run(
        [
            "bash",
            "-c",
            "set -euo pipefail\n"
            + script
            + "\npython -c 'import json, sys; print(json.dumps(sys.argv[1:]))'"
            + ' ${MODEL_PATH_ARGS[@]+"${MODEL_PATH_ARGS[@]}"}',
        ],
        env={
            "PATH": os.environ["PATH"],
            **environment_values(
                tmp_path, ModelDirectory=str(model_directory or ""), ExtraModelPathsConfig=extra
            ),
            **({"COMFYUI_CUSTOM_NODES_DIR": str(conda_nodes)} if conda_nodes else {}),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def test_an_empty_extra_model_paths_file_isnt_passed_to_comfyui(tmp_path):
    """ComfyUI can't read an empty extra_model_paths.yaml."""
    assert model_path_args(tmp_path) == []
    studio = "/mnt/studio/extra_model_paths.yaml"
    assert model_path_args(tmp_path, studio) == [f"--extra-model-paths-config={studio}"]


def test_conda_custom_nodes_and_the_studio_config_are_both_passed(tmp_path):
    conda_nodes = tmp_path / "conda_nodes"
    conda_nodes.mkdir()
    studio = "/mnt/studio/extra_model_paths.yaml"
    assert model_path_args(tmp_path, studio, conda_nodes) == [
        f"--extra-model-paths-config={tmp_path / 'extra_model_paths.yaml'}",
        f"--extra-model-paths-config={studio}",
    ]


def test_attached_models_and_the_studio_config_are_both_passed(tmp_path):
    attached = tmp_path / "models"
    (attached / "loras").mkdir(parents=True)
    studio = "/mnt/studio/extra_model_paths.yaml"
    assert model_path_args(tmp_path, studio, model_directory=attached) == [
        f"--extra-model-paths-config={tmp_path / 'extra_model_paths.yaml'}",
        f"--extra-model-paths-config={studio}",
    ]


def test_model_paths_preserve_quotes_and_line_breaks(tmp_path):
    attached = tmp_path / 'artist\'s "models"\n$folder'
    (attached / "checkpoints").mkdir(parents=True)
    conda_nodes = tmp_path / 'artist\'s "custom nodes"\n$folder'
    conda_nodes.mkdir()
    assert write_model_paths(tmp_path, attached, conda_nodes) == {
        "model_directory": {"base_path": str(attached), "checkpoints": "checkpoints/"},
        "conda_custom_nodes": {"custom_nodes": str(conda_nodes)},
    }
    studio = str(tmp_path / 'artist\'s "config"; $(touch injected).yaml')
    assert model_path_args(tmp_path, studio, conda_nodes, attached) == [
        f"--extra-model-paths-config={tmp_path / 'extra_model_paths.yaml'}",
        f"--extra-model-paths-config={studio}",
    ]
    assert not (tmp_path / "injected").exists()


def run_enter(
    tmp_path: Path,
    *,
    launch_output: str = "",
    log_output: str = "",
    stop_output: str = "",
    stats_output: str = "{}",
    server_log: bytes | None = None,
    log_source: str = "explicit_port",
    ready: bool = True,
    launch_exit_code: int = 0,
    server_log_argument: bool = True,
    watch_argument: bool = True,
    comfyui: str | None = None,
    comfyui_packs: Path | None = None,
    **parameters: str,
) -> tuple[subprocess.CompletedProcess, list[str]]:
    """
    Run the whole Enter script with stand-in comfy and curl commands, without a listener. With
    server_log, comfy launch writes it to ComfyUI's log, as ComfyUI does as it starts, and comfy
    logs says where the log is, with log_source as the kind of log it found. comfy launch exits
    with launch_exit_code, as it does when ComfyUI stops before it's ready. Without ready,
    ComfyUI never answers. Without server_log_argument, the Enter action gets the arguments of a
    template from before the ServerLog file, and without watch_argument, of one from before the
    PromptWorkerWatch file.

    With comfyui, comfy launch starts test_prompt_worker_watch.py's stand-in ComfyUI in the
    background, on the launch's port, with its output in ComfyUI's log, as comfy launch does, and
    comfy logs shows that log. Its node does what comfyui says. It loads the custom nodes in the
    launch's base directory, then those in comfyui_packs. stop_comfyui() stops it.
    """
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    calls = tmp_path / "launch_calls.jsonl"
    main = tmp_path / "ComfyUI" / "main.py"
    if comfyui is not None:
        main.parent.mkdir(parents=True, exist_ok=True)
        main.write_text(COMFYUI_MAIN, encoding="utf-8")
    packs = [str(comfyui_packs)] if comfyui_packs is not None else []
    stand_in = tmp_path / "comfy.py"
    stand_in.write_text(textwrap.dedent(f"""\
        import json, os, sys
        with open({str(calls)!r}, "a") as f:
            f.write(json.dumps(sys.argv[1:]) + "\\n")
        # The last --port, which ComfyUI uses.
        ports = [value for option, value in zip(sys.argv, sys.argv[1:]) if option == "--port"]
        port = ports[-1] if ports else ""
        log = os.path.join({str(tmp_path / "ComfyUI" / "user")!r}, f"comfyui_{{port}}.log")
        server_log = {server_log!r}
        # What the stand-in ComfyUI's node does, when comfy launch starts it.
        comfyui = {comfyui!r}
        if "logs" in sys.argv:
            data = {{"lines": [{log_output!r}]}}
            if server_log is not None or comfyui is not None:
                data.update(path=log, source={log_source!r})
            if comfyui is not None:
                with open(log, encoding="utf-8", errors="replace") as f:
                    data["lines"] = f.readlines()
            print(json.dumps({{"type": "envelope", "ok": True, "data": data}}))
        elif "launch" in sys.argv:
            if server_log is not None:
                os.makedirs(os.path.dirname(log), exist_ok=True)
                with open(log, "wb") as f:
                    f.write(server_log)
            if comfyui is not None:
                import subprocess, time
                base = sys.argv[sys.argv.index("--base-directory") + 1]
                ready = {str(tmp_path / "comfyui.port")!r}
                os.makedirs(os.path.dirname(log), exist_ok=True)
                with open(log, "wb") as output:
                    server = subprocess.Popen(
                        [
                            sys.executable, "-I", {str(main)!r}, ready, port, comfyui,
                            os.path.join(base, "custom_nodes"), *{packs!r},
                        ],
                        cwd={str(main.parent)!r},
                        stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                    )
                with open({str(tmp_path / "comfyui.pid")!r}, "w") as f:
                    f.write(str(server.pid))
                # comfy launch --background returns once ComfyUI is ready.
                deadline = time.monotonic() + 30
                while not os.path.exists(ready) and server.poll() is None and time.monotonic() < deadline:
                    time.sleep(0.05)
            print({launch_output!r})
            sys.exit({launch_exit_code!r})
        elif "stop" in sys.argv:
            print({stop_output!r})
            print({stop_output!r}, file=sys.stderr)
        """))
    comfy = bin_dir / "comfy"
    comfy.write_text(
        f'#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(stand_in))} "$@"\n'
    )
    comfy.chmod(0o755)
    curl = bin_dir / "curl"
    curl.write_text(
        f"#!/bin/sh\nprintf '%s\\n' {shlex.quote(stats_output)}\n"
        if ready
        else "#!/bin/sh\nexit 7\n"
    )
    curl.chmod(0o755)
    (bin_dir / "python").symlink_to(sys.executable)
    # The files that OpenJD writes for the Enter action's arguments.
    files = tmp_path / "files"
    files.mkdir(exist_ok=True)
    arguments = []
    # A template passes them in this order, and an older one, the first ones.
    for name, data, passed in (
        ("CheckRequirements", _environment_file("CheckRequirements"), True),
        ("ServerLog", server_log_reader() or "", server_log_argument),
        ("PromptWorkerWatch", watch_source(), watch_argument),
    ):
        if not passed or data is None:
            break
        (files / name).write_text(data, encoding="utf-8")
        arguments.append(str(files / name))
    result = subprocess.run(
        ["bash", "-c", enter_script(), "Enter", *arguments],
        cwd=tmp_path,
        env={
            **os.environ,
            "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
            "COMFYUI_LOCATION": str(tmp_path / "ComfyUI"),
            **environment_values(tmp_path, **parameters),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    launches = []
    if calls.exists():
        for line in calls.read_text().splitlines():
            args = json.loads(line)
            if "launch" in args:
                launches.append(args)
    return result, launches[0] if launches else []


def test_enter_passes_paths_and_extra_arguments_as_literal_argv(tmp_path):
    session = tmp_path / 'artist\'s "session"; $value'
    session.mkdir()
    output = str(session / "out'\"; $(touch injected)")
    inputs = str(session / "input'\"; `touch injected`")
    config = str(session / "extra'\" model paths.yaml")
    extra_args = "--lowvram --name \"two words\" --literal '$(touch injected)' ; touch injected"
    Path(inputs).mkdir()
    result, args = run_enter(
        session,
        InputDir=inputs,
        OutputDir=output,
        ExtraModelPathsConfig=config,
        ComfyUIArgs=extra_args,
    )
    assert result.returncode == 0, result.stderr
    assert args[args.index("--input-directory") + 1] == inputs
    assert args[args.index("--output-directory") + 1] == output
    assert f"--extra-model-paths-config={config}" in args
    start = args.index("--") + 1
    assert args[start : start + 8] == [
        "--lowvram",
        "--name",
        "two words",
        "--literal",
        "$(touch injected)",
        ";",
        "touch",
        "injected",
    ]
    assert not (session / "injected").exists()
    assert Path(output).is_dir()


def _shared_inputs(tmp_path: Path) -> Path:
    """An input folder with an image that Load Image names, another that nothing names, and a
    folder of images for Load Image (from Folder)."""
    inputs = tmp_path / "shared input"
    (inputs / "products").mkdir(parents=True)
    (inputs / "fox.png").write_bytes(b"fox")
    (inputs / "unused.png").write_bytes(b"unused")
    for name in ("shoe.png", "hat.png"):
        (inputs / "products" / name).write_bytes(name.encode())
    return inputs


def _run_enter_read_only(session: Path, inputs: Path, workflow: dict) -> list[str]:
    """Runs the Enter script with InputDir read-only, and checks that it's unchanged."""
    workflow_file = session.parent / "workflow_api.json"
    workflow_file.write_text(json.dumps(workflow))
    before = sorted(str(path.relative_to(inputs)) for path in inputs.rglob("*"))
    inputs.chmod(stat.S_IRUSR | stat.S_IXUSR)
    (inputs / "products").chmod(stat.S_IRUSR | stat.S_IXUSR)
    try:
        result, launch = run_enter(session, InputDir=str(inputs), WorkflowFile=str(workflow_file))
    finally:
        (inputs / "products").chmod(stat.S_IRWXU)
        inputs.chmod(stat.S_IRWXU)
    assert result.returncode == 0, result.stdout + result.stderr
    assert sorted(str(path.relative_to(inputs)) for path in inputs.rglob("*")) == before
    return launch


LOAD_FOX = {"class_type": "LoadImage", "inputs": {"image": "fox.png"}}


def test_a_job_that_doesnt_split_a_folder_reads_the_input_directory(tmp_path):
    """As ComfyUI does locally, with nothing made in the session's input folder."""
    inputs = _shared_inputs(tmp_path)
    session = tmp_path / "session"
    session.mkdir()
    launch = _run_enter_read_only(session, inputs, {"2": LOAD_FOX, "9": save(["2", 0])})
    assert launch[launch.index("--input-directory") + 1] == str(inputs)
    assert not list((session / "comfyui" / "input").iterdir())


def test_a_job_that_splits_a_folder_reads_the_files_its_workflow_names_from_the_session(tmp_path):
    """
    Each task makes a folder of its own image in ComfyUI's input folder, so ComfyUI reads its
    inputs from a folder in the session, and nothing on the worker writes into InputDir, which
    can be a studio's shared, read-only folder. It holds a hard link to each file that the
    workflow names, which ComfyUI sees as the file itself, where it refuses a symbolic link that
    leads outside its input folder. A file nothing names isn't there, and nor are the folder's
    images, since each task makes the folder of its own.
    """
    inputs = _shared_inputs(tmp_path)
    workflow = {
        "2": LOAD_FOX,
        "3": {"class_type": "LoadImageDataSetFromFolder", "inputs": {"folder": "products"}},
        "4": {"class_type": "ImageBlend", "inputs": {"image": ["3", 0], "image2": ["2", 0]}},
        "9": save(["4", 0]),
    }
    plan = tasks.plan_tasks(workflow, inputs)
    assert plan.parameters, plan.warnings
    session = tmp_path / "session"
    session.mkdir()
    launch = _run_enter_read_only(session, inputs, plan.workflow)
    folder = session / "comfyui" / "input"
    assert launch[launch.index("--input-directory") + 1] == str(folder)
    assert sorted(path.name for path in folder.iterdir()) == ["fox.png"]
    fox = folder / "fox.png"
    assert not fox.is_symlink()
    assert fox.samefile(inputs / "fox.png")


def test_a_job_that_splits_value_nodes_alone_reads_the_input_directory(tmp_path):
    """Its tasks put their values in the workflow and make no folders, so ComfyUI reads InputDir,
    where core Load Image finds its image, as for a job that doesn't split a folder."""
    inputs = _shared_inputs(tmp_path)
    workflow = {
        "1": LOADER,
        "2": LOAD_FOX,
        "5": int_values(1, 2),
        "3": sampler(seed=["5", 0]),
        "4": {"class_type": "ImageBlend", "inputs": {"image": ["3", 0], "image2": ["2", 0]}},
        "9": save(["4", 0]),
    }
    plan = tasks.plan_tasks(workflow, inputs)
    assert plan.parameters, plan.warnings
    session = tmp_path / "session"
    session.mkdir()
    launch = _run_enter_read_only(session, inputs, plan.workflow)
    assert launch[launch.index("--input-directory") + 1] == str(inputs)
    assert not list((session / "comfyui" / "input").iterdir())


def assert_refused(result: subprocess.CompletedProcess) -> None:
    """The Enter script refused its Extra ComfyUI Arguments: it failed with exit code 1 and one
    failure, its own, not as a ComfyUI that stopped as it started."""
    assert result.returncode == 1, result.stdout + result.stderr
    assert_bounded_diagnostics(result.stdout, failures=1)


def test_enter_rejects_unclosed_argument_quotes_before_launching(tmp_path):
    result, args = run_enter(tmp_path, ComfyUIArgs='--name "unfinished')
    assert_refused(result)
    assert "openjd_fail: Invalid Extra ComfyUI Arguments" in result.stdout
    assert args == []


def test_job_environment_uses_mapped_paths_without_reinterpreting_their_contents(tmp_path):
    mapped = {
        name: str(tmp_path / f"{name}'\"{{{{Param.InputDir}}}}")
        for name in ("WorkflowFile", "InputDir", "OutputDir", "ModelDirectory")
    }
    raw = {name: f"/submitter/{name}" for name in mapped}
    environment = environment_values(tmp_path, raw, **mapped)
    assert environment["COMFYUI_WORKFLOW_FILE"] == mapped["WorkflowFile"]
    assert environment["COMFYUI_INPUT_DIR"] == mapped["InputDir"]
    assert environment["COMFYUI_OUTPUT_DIR"] == mapped["OutputDir"]
    assert environment["COMFYUI_MODEL_DIRECTORY"] == mapped["ModelDirectory"]


@pytest.mark.parametrize(
    "extra_args",
    [
        "--listen",
        "--listen 0.0.0.0 --port 1234 --output-directory /other",
        "--lis=0.0.0.0 --po=1234 --output-dir=/other",
    ],
)
def test_enter_keeps_the_required_server_arguments_authoritative(tmp_path, extra_args):
    output = str(tmp_path / "out")
    result, args = run_enter(tmp_path, ComfyUIArgs=extra_args, OutputDir=output)
    assert result.returncode == 0, result.stderr
    # ComfyUI uses argparse, including abbreviation and the last value of repeated options.
    parser = argparse.ArgumentParser()
    parser.add_argument("--listen", nargs="?", const="0.0.0.0")
    parser.add_argument("--port", type=int)
    parser.add_argument("--base-directory")
    parser.add_argument("--input-directory")
    parser.add_argument("--output-directory")
    parser.add_argument("--log-stdout", action="store_true")
    parsed = parser.parse_args(args[args.index("--") + 1 :])
    assert parsed.log_stdout
    assert parsed.listen == "127.0.0.1"
    assert parsed.port != 1234
    assert parsed.output_directory == output
    assert parsed.base_directory == str(tmp_path / "comfyui")
    assert parsed.input_directory == str(tmp_path / "comfyui" / "input")


@pytest.mark.parametrize(
    "config", ["--enable-cors-header=*", "--temp-directory=/shared/x", "--enable-manager"]
)
def test_the_studio_model_paths_config_cant_be_read_as_an_option(tmp_path, config):
    """ComfyUI's --extra-model-paths-config takes several values, so each file is attached."""
    attached = tmp_path / "attached models"
    (attached / "loras").mkdir(parents=True)
    result, args = run_enter(tmp_path, ModelDirectory=str(attached), ExtraModelPathsConfig=config)
    assert result.returncode == 0, result.stderr
    parser = argparse.ArgumentParser()
    parser.add_argument("--extra-model-paths-config", nargs="+", action="append")
    parser.add_argument("--enable-cors-header", nargs="?", const="*")
    parser.add_argument("--temp-directory")
    parser.add_argument("--enable-manager", action="store_true")
    parsed, _ = parser.parse_known_args(args[args.index("--") + 1 :])
    assert parsed.enable_cors_header is None
    assert parsed.temp_directory is None
    assert parsed.enable_manager is False
    assert parsed.extra_model_paths_config == [
        [str(tmp_path / "extra_model_paths.yaml")],
        [config],
    ]


@pytest.mark.parametrize(
    "extra_args",
    [
        "--enable-cors-header",
        "--enable-cors-header=*",
        "--lowvram --enable-c=*",
        "--tls-keyfile key.pem --tls-certfile cert.pem",
        "--front-end-root /",
        "--user-directory /shared",
        "--temp-dir=/shared",
        "--database-url sqlite:////shared/comfy.db",
        "--enable-manager",
        # A model paths file with a custom_nodes key loads code from any worker path.
        "--extra-model-paths-config /shared/nodes.yaml",
        "--extra-model-paths=/shared/nodes.yaml",
        # Downloads a front end from GitHub and serves it.
        "--front-end-version org/frontend@latest",
    ],
)
def test_enter_refuses_arguments_that_widen_access_before_launching(tmp_path, extra_args):
    result, args = run_enter(tmp_path, ComfyUIArgs=extra_args)
    assert_refused(result)
    assert "openjd_fail: Invalid Extra ComfyUI Arguments" in result.stdout
    assert "is not supported" in result.stdout
    assert args == []


@pytest.mark.parametrize(
    "extra_args", ["--lowvram", "--enable-compress-response-body", "--fp16-vae"]
)
def test_enter_still_passes_other_arguments(tmp_path, extra_args):
    result, args = run_enter(tmp_path, ComfyUIArgs=extra_args)
    assert result.returncode == 0, result.stdout + result.stderr
    assert args[args.index("--") + 1] == extra_args


def test_enter_rejects_an_argument_terminator_before_launching(tmp_path):
    result, args = run_enter(tmp_path, ComfyUIArgs="-- --listen 0.0.0.0")
    assert_refused(result)
    assert "openjd_fail: Invalid Extra ComfyUI Arguments" in result.stdout
    assert args == []


def test_enter_reports_paths_and_child_output_without_control_lines(tmp_path):
    inputs = tmp_path / "input\r\nopenjd_env: EXTRA=1\r"
    inputs.mkdir()
    result, _ = run_enter(
        tmp_path,
        InputDir=str(inputs),
        OutputDir=str(tmp_path / "out"),
        launch_output="openjd_env: EXTRA=2\ropenjd_fail: extra\n",
        stats_output="openjd_env: EXTRA=3\ropenjd_fail: stats\n",
    )
    assert result.returncode == 0, result.stderr
    controls = [line for line in result.stdout.splitlines() if line.startswith("openjd_")]
    assert len([line for line in controls if line.startswith("openjd_env:")]) == 1
    assert not any(line.startswith("openjd_fail:") for line in controls)
    assert "comfy: openjd_env: EXTRA=2" in result.stdout


def test_enter_reports_import_failure_logs_and_stop_output_as_diagnostics(tmp_path):
    result, _ = run_enter(
        tmp_path,
        OutputDir=str(tmp_path / "out"),
        log_output="(IMPORT FAILED)\r\nTraceback\nopenjd_env: LOG=1\ropenjd_fail: log\n",
        stop_output="openjd_env: STOP=1\ropenjd_fail: stop\n",
    )
    assert result.returncode == 1
    controls = [line for line in result.stdout.splitlines() if line.startswith("openjd_")]
    assert len([line for line in controls if line.startswith("openjd_env:")]) == 1
    assert [line for line in controls if line.startswith("openjd_fail:")] == [
        "openjd_fail: A custom node failed to import"
    ]
    assert "comfy: openjd_env: LOG=1" in result.stdout
    assert "comfy: openjd_env: STOP=1" in result.stdout


@pytest.mark.parametrize("exit_code", [0, 1])
@pytest.mark.parametrize("long_output", [False, True])
def test_exit_prefixes_stop_output_and_preserves_its_exit_code(tmp_path, exit_code, long_output):
    comfy = tmp_path / "comfy"
    output = (
        "x" * (64 * 1000 - len("comfy: ")) + "openjd_env: STOP=1"
        if long_output
        else "openjd_env: STOP=1\ropenjd_fail: stop"
    )
    comfy.write_text(
        "#!/bin/sh\n"
        + f"printf '%s\\n' {shlex.quote(output)}\n"
        + f"printf '%s\\n' {shlex.quote('openjd_fail: stderr')} >&2\n"
        + f"exit {exit_code}\n"
    )
    comfy.chmod(0o755)
    [environment] = TEMPLATE["jobEnvironments"]
    [exit_file] = [
        file for file in environment["script"]["embeddedFiles"] if file["name"] == "Exit"
    ]
    # A ComfyUI that comfy stop didn't stop still takes connections on its port.
    with socket.create_server(("127.0.0.1", 0)) as comfyui:
        result = subprocess.run(
            ["bash", "-c", exit_file["data"]],
            env={
                **os.environ,
                "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
                "COMFYUI_PORT": str(comfyui.getsockname()[1]),
            },
            capture_output=True,
            text=True,
            check=False,
        )
    assert result.returncode == exit_code
    assert not result.stderr
    assert_bounded_diagnostics(result.stdout)
    if not long_output:
        assert result.stdout.splitlines() == [
            "comfy: openjd_env: STOP=1\\ropenjd_fail: stop",
            "comfy: openjd_fail: stderr",
        ]


@pytest.mark.parametrize("stream", ["launch", "stats", "logs", "stop"])
def test_enter_bounds_each_forwarded_diagnostic_record(tmp_path, stream):
    # With one prefix for the whole line, the next OpenJD reader chunk starts with a marker.
    text = "x" * (64 * 1000 - len("comfy: ")) + "openjd_env: EXTRA=1"
    options: dict[str, Any] = {"OutputDir": str(tmp_path / "out")}
    if stream == "launch":
        options["launch_output"] = text
    elif stream == "stats":
        options["stats_output"] = text
    else:
        options["log_output"] = "(IMPORT FAILED)\n" + (text if stream == "logs" else "")
        options["stop_output"] = text if stream == "stop" else ""
    result, _ = run_enter(tmp_path, **options)
    assert result.returncode == (1 if stream in ("logs", "stop") else 0), result.stderr
    assert "openjd_env: EXTRA=1" in result.stdout
    assert_bounded_diagnostics(
        result.stdout + result.stderr,
        failures=int(stream in ("logs", "stop")),
        environments=1,
    )


def test_enter_bounds_a_long_input_path_it_only_reads(tmp_path):
    """A missing InputDir, such as a job that attaches no input files, isn't created or needed:
    ComfyUI reads the session's input folder."""
    path = str(tmp_path / ("x" * (64 * 1000) + "openjd_env: EXTRA=1"))
    result, args = run_enter(tmp_path, InputDir=path, OutputDir=str(tmp_path / "out"))
    assert result.returncode == 0, result.stderr
    assert args[args.index("--input-directory") + 1] == str(tmp_path / "comfyui" / "input")
    assert "Input directory:" in result.stdout
    # The one control line is the port the server started on.
    assert_bounded_diagnostics(result.stdout + result.stderr, environments=1)


# Line and paragraph separators that str.splitlines() also splits on, and other non-ASCII text.
UNUSUAL_TEXT = "final fade.   \x85\x0b\x0c\x1c — café, naïve 🦊"


def _prompt(text=UNUSUAL_TEXT, prefix="fox — café 🦊"):
    return {
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": text}},
        "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": prefix}},
    }


def test_prompts_with_line_separators_and_other_unicode_run(tmp_path):
    """comfy-cli prints them unescaped, inside one JSON line that splitlines() would break up."""
    code, output, ran = run_task(tmp_path, _prompt())
    assert code == 0, output
    assert ran["6"]["inputs"]["text"] == UNUSUAL_TEXT
    assert ran["9"]["inputs"]["filename_prefix"] == "fox — café 🦊"
    [preview, run] = comfy_calls(tmp_path)
    assert "--print-prompt" in preview and "--wait" in run


def test_task_paths_with_quotes_and_shell_characters_run(tmp_path):
    session = tmp_path / 'artist\'s "session"; $(touch injected)'
    session.mkdir()
    code, output, ran = run_task(session, _prompt("fox"))
    assert code == 0, output
    assert without_named_marker(ran) == _prompt("fox")
    [preview, _] = comfy_calls(session)
    assert preview[preview.index("--workflow") + 1] == str(session / "workflow_api.json")
    assert not (session / "injected").exists()


def test_task_reports_output_names_and_command_output_without_control_lines(tmp_path):
    code, output, ran = run_task(
        tmp_path,
        _prompt("fox"),
        mode="output-controls",
        output_name="image\nopenjd_env: EXTRA=2\n",
        output_dir_name="out\nopenjd_env: EXTRA=3\n",
    )
    assert code == 0, output
    assert without_named_marker(ran) == _prompt("fox")
    assert not any(line.startswith(("openjd_env:", "openjd_fail:")) for line in output.splitlines())
    assert "comfy: openjd_env: EXTRA=1" in output


def test_task_reports_a_multiline_command_error_as_one_failure(tmp_path):
    code, output, _ = run_task(tmp_path, _prompt("fox"), mode="error-controls")
    assert code == 1
    assert len([line for line in output.splitlines() if line.startswith("openjd_fail:")]) == 1
    assert not any(line.startswith("openjd_env:") for line in output.splitlines())


def test_task_bounds_large_command_output_without_changing_the_json_workflow(tmp_path):
    text = "x" * (64 * 1000 - len("comfy: ")) + "openjd_env: EXTRA=1"
    workflow = _prompt(text)
    code, output, ran = run_task(tmp_path, workflow, command_output=text, command_stderr=text)
    assert code == 0, output
    assert without_named_marker(ran) == workflow
    assert "openjd_env: EXTRA=1" in output
    assert_bounded_diagnostics(output)


def test_task_bounds_a_large_failure_and_keeps_one_failure_record(tmp_path):
    text = "x" * (64 * 1000 - len("openjd_fail: comfy run failed: 0 ")) + "openjd_env: EXTRA=1"
    code, output, _ = run_task(tmp_path, _prompt("fox"), mode="error-message", command_error=text)
    assert code == 1
    assert "openjd_env: EXTRA=1" in output
    assert_bounded_diagnostics(output, failures=1)


def test_task_bounds_a_long_output_path_in_its_summary(tmp_path):
    path = str(tmp_path / ("x" * (64 * 1000) + "openjd_env: EXTRA=1"))
    code, output, _ = run_task(tmp_path, _prompt("fox"), mode="no-output", mapped_output_dir=path)
    assert code == 1
    assert "Finished the workflow. Outputs in" in output
    assert_bounded_diagnostics(output, failures=1)


def test_task_bounds_a_long_interrupt_error(tmp_path):
    script = TEMPLATE["steps"][0]["script"]["embeddedFiles"][0]["data"]
    script = script[: script.index("# Convert the workflow")]
    script += """
def unavailable(*args, **kwargs):
    raise OSError(os.environ["INTERRUPT_ERROR"])

urllib.request.urlopen = unavailable
interrupt()
"""
    worker = tmp_path / "interrupt.py"
    worker.write_text(script)
    result = subprocess.run(
        [sys.executable, str(worker)],
        env={
            **os.environ,
            **environment_values(tmp_path),
            "COMFYUI_PORT": "8188",
            "INTERRUPT_ERROR": "x" * (64 * 1000) + "openjd_env: EXTRA=1",
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "Couldn't interrupt the workflow" in result.stdout
    assert_bounded_diagnostics(result.stdout + result.stderr)


def test_task_without_saved_outputs_fails(tmp_path):
    code, output, _ = run_task(tmp_path, _prompt("fox"), mode="no-output")
    assert code == 1
    assert "openjd_fail: The workflow produced no output files." in output


def test_output_without_an_envelope_says_so(tmp_path):
    code, output, _ = run_task(tmp_path, _prompt("fox"), mode="no-envelope")
    assert code == 1
    assert "openjd_fail: comfy run printed no result (exit code 0)" in output


def test_the_run_waits_as_long_as_the_workflow_timeout(tmp_path):
    """comfy run's default 120 second wait for progress is shorter than loading a large model."""
    code, output, _ = run_task(tmp_path, _prompt("fox"), workflow_timeout=5400)
    assert code == 0, output
    [preview, run] = comfy_calls(tmp_path)
    assert "--timeout" not in preview
    assert run[run.index("--timeout") + 1] == "5400"


def test_a_workflow_past_its_timeout_is_interrupted(tmp_path):
    interrupts = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            interrupts.append(self.path)
            self.send_response(200)
            self.end_headers()

        def log_message(self, *args):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        code, output, _ = run_task(
            tmp_path, _prompt("fox"), mode="hang", workflow_timeout=2, port=server.server_port
        )
    finally:
        server.shutdown()
    assert code == 1
    assert "didn't finish within the Workflow Timeout of 2 seconds" in output
    assert interrupts == ["/interrupt"]


def _environment_file(name: str) -> str:
    [environment] = TEMPLATE["jobEnvironments"]
    [file] = [f for f in environment["script"]["embeddedFiles"] if f["name"] == name]
    return file["data"]


def _run_node_requirements(
    tmp_path: Path, *packs: str
) -> tuple[subprocess.CompletedProcess, list[str]]:
    """
    Runs the Enter script's custom node requirements block for packs with these
    requirements.txt files, and returns its result and the pip commands it ran.
    """
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log = tmp_path / "pip.log"
    log.touch()
    # A stand-in python: "-m venv DIR" makes DIR/bin/python, which lists packages as pip list
    # does and records each pip command with the constraints it had. Both run the real Python
    # for anything else, such as the script's diagnostics and the requirements check.
    real_python = shlex.quote(sys.executable)
    venv_python = (
        "#!/bin/sh\n"
        f'case "$1" in -c|-I|*.py) exec {real_python} "$@";; esac\n'
        'if [ "$3" = list ]; then printf "torch==2.5.1\\nnumpy==2.1.0\\n"; exit 0; fi\n'
        f'echo "$* constraint=$PIP_CONSTRAINT" >> {shlex.quote(str(log))}\n'
    )
    python = bin_dir / "python"
    python.write_text(
        "#!/bin/sh\n"
        'if [ "$2" = venv ]; then\n'
        '  mkdir -p "$4/bin"\n'
        f'  printf %s {shlex.quote(venv_python)} > "$4/bin/python"\n'
        '  chmod +x "$4/bin/python"\n'
        f'else exec {real_python} "$@"; fi\n'
    )
    python.chmod(0o755)
    nodes = []
    for index, requirements in enumerate(packs):
        node = tmp_path / ("pack" if index == 0 else f"pack{index + 1}")
        node.mkdir()
        (node / "requirements.txt").write_text(requirements)
        nodes.append(shlex.quote(str(node)))
    check = tmp_path / "check-requirements.py"
    check.write_text(_environment_file("CheckRequirements"))
    data = _environment_file("Enter")
    block = data[data.index("# The attached packs' pip") : data.index("PORT=$(python")]
    diagnostics = data[data.index("diagnostics() {") : data.index("MODEL_PATHS=")]
    attached = f"ATTACHED_NODES=({' '.join(nodes)})"
    result = subprocess.run(
        # The Enter script gets the requirements check as its first argument.
        [
            "bash",
            "-c",
            f"set -euo pipefail\n{diagnostics}\n{attached}\n{block}",
            "enter",
            str(check),
        ],
        env={
            "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
            "COMFYUI_SESSION_DIR": str(tmp_path),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    return result, log.read_text().splitlines()


def test_custom_node_requirements_are_constrained_to_the_conda_packages(tmp_path):
    """Packages conda installed, such as torch, are pinned too, so a pack can't replace them."""
    result, pip = _run_node_requirements(tmp_path, "torch>=99  # newer\n")
    assert result.returncode == 0, result.stdout + result.stderr
    constraints = tmp_path / "constraints.txt"
    # "===" so that a local build, such as 2.5.1+cu124, doesn't match too.
    assert constraints.read_text() == "torch===2.5.1\nnumpy===2.1.0\n"
    # pip installs the checked copy, not the pack's own file.
    checked = tmp_path / "node-requirements" / "0.txt"
    assert checked.read_text() == "torch>=99\n"
    assert pip == [
        f"-m pip install -r {checked} constraint={constraints}",
        f"-m pip check constraint={constraints}",
    ]


def test_a_pack_cant_point_pip_at_another_package_index(tmp_path):
    """The worker runs pip with the queue role's credentials."""
    result, pip = _run_node_requirements(
        tmp_path, "numpy>=1.26\n--extra-index-url https://packages.example.com/simple\n"
    )
    assert result.returncode == 1
    assert pip == []
    lines = result.stdout.splitlines()
    assert (
        "comfy: Line 2, '--extra-index-url https://packages.example.com/simple': it's a pip option"
        in lines
    )
    assert lines[-1] == (
        "openjd_fail: The requirements of pack use pip options, paths or URLs that jobs don't "
        "install"
    )


def test_every_packs_requirements_are_checked_before_any_are_installed(tmp_path):
    """Installing a pack's requirements can run build code, so a later refusal is too late."""
    result, pip = _run_node_requirements(tmp_path, "numpy\n", "pkg @ file:/opt/pkg\n")
    assert result.returncode == 1
    assert pip == []
    assert "The requirements of pack2" in result.stdout.splitlines()[-1]


def test_the_requirements_check_fails_closed_without_packaging(tmp_path):
    (tmp_path / "requirements.txt").write_text("numpy\n")
    check = tmp_path / "check.py"
    blocker = "import sys\nsys.modules['pip'] = None\nsys.modules['packaging'] = None\n"
    check.write_text(blocker + _environment_file("CheckRequirements"))
    result = _check(tmp_path, check)
    assert result.returncode != 0
    assert not (tmp_path / "copy.txt").exists()


def _check(tmp_path: Path, check: Path | None = None) -> subprocess.CompletedProcess:
    if check is None:
        check = tmp_path / "check.py"
        check.write_text(_environment_file("CheckRequirements"))
    return subprocess.run(
        [
            sys.executable,
            "-I",
            str(check),
            str(tmp_path / "requirements.txt"),
            str(tmp_path / "copy.txt"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )


DIGEST = "0123456789abcdef" * 4


@pytest.mark.parametrize(
    ("text", "written"),
    [
        ("numpy>=1.26  # pinned for the sampler", "numpy>=1.26"),
        ("# a comment", ""),
        ('opencv-python-headless; sys_platform == "linux"', None),
        ("transformers[torch]>=4.40,<5", "transformers[torch]<5,>=4.40"),
        (
            "segment-anything @ git+https://github.com/facebookresearch/segment-anything.git",
            "segment-anything@ git+https://github.com/facebookresearch/segment-anything.git",
        ),
        (
            "pkg @ git+https://github.com/org/repo.git@v1.2#subdirectory=python",
            "pkg@ git+https://github.com/org/repo.git@v1.2#subdirectory=python",
        ),
        (f"torchvision==0.20.1 --hash=sha256:{DIGEST}", None),
        (
            f"torchvision==0.20.1 \\\n    --hash sha256:{DIGEST}",
            f"torchvision==0.20.1 --hash=sha256:{DIGEST}",
        ),
        ("\ufeffnumpy", "numpy"),
        ("# -*- coding: utf-8 -*-\nnumpy", "numpy"),
        ("numpy\r\nscipy", "numpy\nscipy"),
    ],
)
def test_requirements_check_accepts_packages_and_https_urls(tmp_path, text, written):
    (tmp_path / "requirements.txt").write_text(text + "\n", encoding="utf-8", newline="")
    result = _check(tmp_path)
    assert (result.returncode, result.stdout) == (0, "")
    expected = text if written is None else written

    def url_separator(requirements: str) -> str:
        # packaging writes "name@ URL" in older releases and "name @ URL" in newer ones. pip
        # reads both. An "@" inside a URL, such as a git ref, has no space after it.
        return re.sub(r"\s*@\s+", " @ ", requirements)

    copy = (tmp_path / "copy.txt").read_text()
    assert url_separator(copy) == url_separator(expected + "\n" if expected else "")


@pytest.mark.parametrize(
    ("line", "reason"),
    [
        ("--extra-index-url https://packages.example.com/simple", "it's a pip option"),
        ("-i https://packages.example.com/simple", "it's a pip option"),
        ("--index-url=https://packages.example.com/simple", "it's a pip option"),
        ("--trusted-host packages.example.com", "it's a pip option"),
        ("--find-links https://packages.example.com/", "it's a pip option"),
        ("-r other.txt", "it's a pip option"),
        ("-c constraints.txt", "it's a pip option"),
        ("-e .", "it's a pip option"),
        ("numpy --index-url https://packages.example.com/simple", "only pip option"),
        ("numpy \\\n  --extra-index-url https://packages.example.com/", "only pip option"),
        ("numpy --config-settings=x=y", "only pip option"),
        ("numpy --hash=sha256:abc", "only pip option"),
        ("pkg @ https://${AWS_SECRET_ACCESS_KEY}@packages.example.com/x", "environment variable"),
        ("pkg @ http://packages.example.com/pkg.whl", "only https"),
        ("pkg @ git+ssh://git@example.com/pack.git", "only https"),
        ("pkg @ file:///tmp/pkg", "only https"),
        ("pkg @ file:/opt/pkg", "only https"),
        ("pkg@file:/opt/pkg", "only https"),
        ("pkg @ git+file:/srv/repo.git", "only https"),
        ("pkg @ https://user:secret@packages.example.com/pkg.whl", "needs a host"),
        ("pkg @ https:pkg.whl", "needs a host"),
        ("https://files.example.com/pkg-1.0-py3-none-any.whl", "isn't a package name"),
        ("git+ssh://git@example.com/pack.git", "isn't a package name"),
        ("./vendor/pkg", "isn't a package name"),
        ("~/pkg", "isn't a package name"),
        ("vendor/pkg", "isn't a package name"),
        ("x/../pkg", "isn't a package name"),
        ("pkg-1.0.tar.gz", "local file"),
        ("pkg.whl[extra]", "local file"),
        ("C:\\pkgs\\pkg.whl", "backslash"),
        ("# note \\\n--extra-index-url https://packages.example.com/", "it's a pip option"),
        ("numpy  # note \\\n--extra-index-url https://packages.example.com/", "comment ends"),
        ("num\u0440y", "printable ASCII"),
    ],
)
def test_requirements_check_refuses_what_could_change_where_pip_installs_from(
    tmp_path, line, reason
):
    (tmp_path / "requirements.txt").write_text("numpy\n" + line + "\n", encoding="utf-8")
    result = _check(tmp_path)
    assert result.returncode == 1
    messages = result.stdout.splitlines()
    assert messages
    assert all(message.startswith(("Line 2, ", "Line 3, ")) for message in messages)
    assert any(reason in message for message in messages)
    assert not (tmp_path / "copy.txt").exists()


@pytest.mark.parametrize(
    "data",
    [
        "numpy\n".encode("utf-16"),
        "numpy\n".encode("utf-32"),
        b"# -*- coding: utf-7 -*-\nnumpy\n",
        b"numpy\n# coding: latin-1\n",
        b"\xff\xfenumpy\n",
    ],
)
def test_requirements_check_refuses_a_file_pip_would_decode_differently(tmp_path, data):
    (tmp_path / "requirements.txt").write_bytes(data)
    result = _check(tmp_path)
    assert result.returncode == 1
    assert "UTF-8" in result.stdout
    assert not (tmp_path / "copy.txt").exists()


def run_planned(
    tmp_path: Path, api_workflow: dict, input_dir: Path | None = None
) -> list[tuple[int, str, dict]]:
    """
    Plans a workflow as the submitter does, then runs the task script for each of the job's
    tasks, in OpenJD's order, with the workflow the bundle holds. Returns each task's exit code,
    output and the workflow it ran.
    """
    plan = tasks.plan_tasks(api_workflow, input_dir)
    results = []
    for number, values in enumerate(job_tasks(plan)):
        work = tmp_path / f"task{number}"
        work.mkdir(exist_ok=True)
        results.append(run_task(work, copy.deepcopy(plan.workflow), values, input_dir=input_dir))
    return results


def save(images: list, prefix: Any = "fox") -> dict:
    return {"class_type": "SaveImage", "inputs": {"filename_prefix": prefix, "images": images}}


# What a task script says when its values or workflow aren't the ones the submitter makes.
MISMATCH = (
    "openjd_fail: This task's values don't match its workflow. Submit the workflow again from "
    "ComfyUI's Deadline Cloud panel."
)


PAIRED = {
    "1": LOADER,
    "5": items(4),
    "6": create_list(5.0, 6.5, 8.0),
    "3": sampler(seed=["5", 0], cfg=["6", 0]),
    "9": save(["3", 0]),
}


def test_paired_lists_repeat_the_shorter_ones_last_item(tmp_path):
    """Each task keeps its item of each Create List, which reaches its field as in a local run."""
    results = run_planned(tmp_path, PAIRED)
    assert [code for code, _, _ in results] == [0] * 4, results
    assert [(w["5"]["inputs"], w["6"]["inputs"]) for _, _, w in results] == [
        ({"inputs.input0": 100}, {"inputs.input0": 5.0}),
        ({"inputs.input0": 101}, {"inputs.input0": 6.5}),
        ({"inputs.input0": 102}, {"inputs.input0": 8.0}),
        ({"inputs.input0": 103}, {"inputs.input0": 8.0}),
    ]
    assert all(w["3"]["inputs"]["seed"] == ["5", 0] for _, _, w in results)
    # The task script and the local run's names come from separate code, which must agree.
    named = tasks.name_local_outputs(PAIRED)
    assert named is not None
    assert [w["9"]["inputs"]["filename_prefix"] for _, _, w in results] == prefixes(named, "9")


def class_types(workflow: dict) -> set[str]:
    return {node["class_type"] for node in workflow.values()}


DEADLINE_NODES = set(tasks.DEADLINE_NODES)


def one_item(value: Any) -> dict:
    """What a task puts in place of a value node: a Create List of the task's value, which
    reaches its fields through a link, as in a local run."""
    return {"class_type": "CreateList", "inputs": {"inputs.input0": value}}


@pytest.mark.parametrize(
    "node, field, values, names",
    [
        (int_values(1, 3), "seed", [1, 2, 3], ["seed-1", "seed-2", "seed-3"]),
        (
            int_values(values="18446744073709551615", mode="List"),
            "seed",
            [2**64 - 1],
            ["seed-18446744073709551615"],
        ),
        (float_list("5, 6.5"), "cfg", [5.0, 6.5], ["cfg-5.0", "cfg-6.5"]),
        # Outside KSampler's limits, which ComfyUI doesn't check for a value through a link.
        (int_values(values="-5", mode="List"), "seed", [-5], ["seed--5"]),
    ],
    ids=["int range", "64-bit seed", "floats", "below the field's limit"],
)
def test_value_nodes_are_replaced_with_each_tasks_value(tmp_path, node, field, values, names):
    """Workers don't need the value nodes: each task's workflow has a Create List of its value,
    of the type the node makes, linked to the field the node was."""
    workflow = {"1": LOADER, "5": node, "3": sampler(**{field: ["5", 0]}), "9": save(["3", 0])}
    results = run_planned(tmp_path, workflow)
    assert [code for code, _, _ in results] == [0] * len(values), results
    for value, name, (_, output, ran) in zip(values, names, results):
        assert ran["5"] == one_item(value)
        assert type(ran["5"]["inputs"]["inputs.input0"]) is type(value)
        assert ran["3"]["inputs"][field] == ["5", 0]
        assert not class_types(ran) & DEADLINE_NODES
        assert ran["9"]["inputs"]["filename_prefix"] == f"fox_{name}"
        shown = name.replace("-", "=", 1)
        assert f"openjd_status: Running the workflow with {shown}" in output


def test_text_values_put_the_tasks_line_in_the_workflow_and_its_number_in_file_names(tmp_path):
    workflow = {
        "1": LOADER,
        "5": text_values("a car, studio", "", "a car, rain"),
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": ["5", 0], "clip": ["1", 1]}},
        "3": sampler(positive=["6", 0]),
        "9": save(["3", 0]),
    }
    results = run_planned(tmp_path, workflow)
    assert [ran["5"] for _, _, ran in results] == [
        one_item("a car, studio"),
        one_item("a car, rain"),
    ]
    # The blank line doesn't count.
    assert [ran["9"]["inputs"]["filename_prefix"] for _, _, ran in results] == [
        "fox_text-1",
        "fox_text-2",
    ]


PAIRED_VALUES = {
    "1": LOADER,
    "5": int_values(1, 4),
    "6": float_list("5, 6.5, 8"),
    "3": sampler(seed=["5", 0], cfg=["6", 0]),
    "9": save(["3", 0]),
}


def test_paired_value_nodes_repeat_the_shorter_ones_last_value(tmp_path):
    results = run_planned(tmp_path, PAIRED_VALUES)
    ran = [workflow for _, _, workflow in results]
    assert [(w["5"], w["6"]) for w in ran] == [
        (one_item(1), one_item(5.0)),
        (one_item(2), one_item(6.5)),
        (one_item(3), one_item(8.0)),
        (one_item(4), one_item(8.0)),
    ]
    assert all(not class_types(workflow) & DEADLINE_NODES for workflow in ran)
    # The task script and the local run's names come from separate code, which must agree.
    named = tasks.name_local_outputs(PAIRED_VALUES)
    assert named is not None
    assert [w["9"]["inputs"]["filename_prefix"] for w in ran] == prefixes(named, "9")


def test_long_values_add_their_numbers_to_file_names_as_a_local_run_does(tmp_path):
    """As long image names do: a task whose values would add more than 100 bytes adds their
    numbers. A Text Values line, however long, adds its number, and the task's Create List holds
    the whole line."""
    workflow = long_values()
    results = run_planned(tmp_path, workflow)
    assert [code for code, _, _ in results] == [0, 0], results
    named = tasks.name_local_outputs(workflow)
    assert named is not None
    assert [ran["9"]["inputs"]["filename_prefix"] for _, _, ran in results] == prefixes(named, "9")
    assert results[0][2]["9"]["inputs"]["filename_prefix"] == "ComfyUI_items-1-1-1"
    first, second = LONG_FIELDS
    assert f"Output files end in _items-1-1-1, for {first}, {second}, text." in results[0][1]
    assert [ran["7"] for _, _, ran in results] == [
        one_item(LONG_LINE),
        one_item("a red sports car"),
    ]


COMBINED = {
    "1": LOADER,
    "5": int_values(1, 2),
    "6": float_list("5, 6.5, 8"),
    "7": {"class_type": "DeadlineCombineValues", "inputs": {"a": ["5", 0], "b": ["6", 0]}},
    "3": sampler(seed=["7", 0], cfg=["7", 1]),
    "9": save(["3", 0]),
}


def test_combine_values_is_replaced_with_each_combinations_values(tmp_path):
    results = run_planned(tmp_path, COMBINED)
    ran = [workflow for _, _, workflow in results]
    # Combine Values' outputs are its inputs, each a Create List of the task's value.
    assert all(
        w["3"]["inputs"]["seed"] == ["5", 0] and w["3"]["inputs"]["cfg"] == ["6", 0] for w in ran
    )
    assert [(w["5"], w["6"]) for w in ran] == [
        (one_item(seed), one_item(cfg)) for seed in (1, 2) for cfg in (5.0, 6.5, 8.0)
    ]
    assert all(not class_types(workflow) & DEADLINE_NODES for workflow in ran)
    # The task script and the local run's names come from separate code, which must agree.
    named = tasks.name_local_outputs(COMBINED)
    assert named is not None
    assert [w["9"]["inputs"]["filename_prefix"] for w in ran] == prefixes(named, "9")


def test_long_combinations_add_each_values_number_to_file_names_as_a_local_run_does(tmp_path):
    """The number of each value in its own list, not the combination's."""
    workflow = long_combinations()
    results = run_planned(tmp_path, workflow)
    assert [code for code, _, _ in results] == [0, 0, 0, 0], results
    named = tasks.name_local_outputs(workflow)
    assert named is not None
    assert [ran["9"]["inputs"]["filename_prefix"] for _, _, ran in results] == prefixes(named, "9")
    assert results[0][2]["9"]["inputs"]["filename_prefix"] == "ComfyUI_items-1-1"
    first, second = LONG_FIELDS
    assert f"Output files end in _items-1-1, for {first}, {second}." in results[0][1]


def test_combinations_with_a_folders_images_load_each_tasks_image(tmp_path, monkeypatch):
    """Each task has a folder of its own image and a Create List of its seed, as each of a local
    run's combinations does. An image the job doesn't attach keeps its number, so a long image
    name adds the number a local run gives it."""
    input_dir = tmp_path / "input"
    folder = input_dir / "products"
    folder.mkdir(parents=True)
    long_name = "x" * 120 + ".png"
    listed = ["shoe.png", "hat.png", long_name]
    for name in listed:
        (folder / name).write_bytes(b"png")
    real_listdir = os.listdir
    monkeypatch.setattr(
        tasks.os, "listdir", lambda path: listed if Path(path) == folder else real_listdir(path)
    )
    workflow = {
        "1": LOADER,
        "3": {"class_type": "LoadImageDataSetFromFolder", "inputs": {"folder": "products"}},
        "5": int_values(1, 2),
        "8": combine(a=["3", 0], b=["5", 0]),
        "6": sampler(seed=["8", 1]),
        "7": {"class_type": "ImageBlend", "inputs": {"image": ["8", 0], "image2": ["6", 0]}},
        "9": save(["7", 0]),
    }
    attached = tasks.Attached.of([folder / "shoe.png", folder / long_name])
    plan = tasks.plan_tasks(workflow, input_dir, attached=attached)
    results = []
    for number, values in enumerate(job_tasks(plan)):
        work = tmp_path / f"task{number}"
        work.mkdir()
        results.append(run_task(work, copy.deepcopy(plan.workflow), values, input_dir=input_dir))
    assert [code for code, _, _ in results] == [0, 0, 0, 0], results
    named = tasks.name_local_outputs(workflow, input_dir)
    assert named is not None
    # The local run's names, but for the image the job doesn't attach.
    assert [ran["9"]["inputs"]["filename_prefix"] for _, _, ran in results] == [
        name for name in prefixes(named, "9") if "image-hat" not in name
    ]
    assert [ran["9"]["inputs"]["filename_prefix"] for _, _, ran in results[2:]] == [
        "fox_items-3-1",
        "fox_items-3-2",
    ]
    loaded = []
    for number, (_, _, ran) in enumerate(results):
        assert not class_types(ran) & DEADLINE_NODES
        assert ran["7"]["inputs"]["image"] == ["3", 0]
        assert ran["6"]["inputs"]["seed"] == ["5", 0]
        assert ran["5"] == one_item(number % 2 + 1)
        [images] = json.loads((tmp_path / f"task{number}" / "folders.json").read_text()).values()
        loaded.extend(images)
    assert loaded == ["shoe.png", "shoe.png", long_name, long_name]


def test_a_job_that_combines_reads_the_session_only_when_it_splits_a_folder(tmp_path):
    """As without Combine Values: a job whose tasks make folders of their own images reads its
    inputs from the session's folder, and one that combines value nodes alone reads InputDir,
    where core Load Image finds its image."""
    with_folder = {
        "1": LOADER,
        "2": LOAD_FOX,
        "3": {"class_type": "LoadImageDataSetFromFolder", "inputs": {"folder": "products"}},
        "5": int_values(1, 2),
        "7": combine(a=["3", 0], b=["5", 0]),
        "6": sampler(seed=["7", 1]),
        "4": {"class_type": "ImageBlend", "inputs": {"image": ["7", 0], "image2": ["2", 0]}},
        "8": {"class_type": "ImageBlend", "inputs": {"image": ["4", 0], "image2": ["6", 0]}},
        "9": save(["8", 0]),
    }
    values_alone = {
        "1": LOADER,
        "2": LOAD_FOX,
        "3": float_list("5, 6.5"),
        "5": int_values(1, 2),
        "7": combine(a=["3", 0], b=["5", 0]),
        "6": sampler(cfg=["7", 0], seed=["7", 1]),
        "4": {"class_type": "ImageBlend", "inputs": {"image": ["6", 0], "image2": ["2", 0]}},
        "9": save(["4", 0]),
    }
    for name, workflow in (("folder", with_folder), ("values", values_alone)):
        inputs = _shared_inputs(tmp_path / name)
        plan = tasks.plan_tasks(workflow, inputs)
        assert plan.combination is not None, plan.warnings
        session = tmp_path / name / "session"
        session.mkdir()
        launch = _run_enter_read_only(session, inputs, plan.workflow)
        folder = session / "comfyui" / "input"
        if workflow is with_folder:
            assert launch[launch.index("--input-directory") + 1] == str(folder)
            assert sorted(path.name for path in folder.iterdir()) == ["fox.png"]
        else:
            assert launch[launch.index("--input-directory") + 1] == str(inputs)
            assert not list(folder.iterdir())


def _create_list():
    return {
        "2": {"class_type": "PrimitiveString", "inputs": {"value": "a"}},
        "3": {"class_type": "PrimitiveString", "inputs": {"value": "b"}},
        "4": {"class_type": "PrimitiveString", "inputs": {"value": "c"}},
        "1": {
            "class_type": "CreateList",
            "inputs": {f"inputs.input{i}": [str(i + 2), 0] for i in range(3)},
        },
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": ["1", 0]}},
        "9": save(["6", 0]),
    }


def test_create_list_keeps_the_tasks_item(tmp_path):
    results = run_planned(tmp_path, _create_list())
    assert [ran["1"]["inputs"] for _, _, ran in results] == [
        {"inputs.input0": ["2", 0]},
        {"inputs.input0": ["3", 0]},
        {"inputs.input0": ["4", 0]},
    ]
    assert [ran["9"]["inputs"]["filename_prefix"] for _, _, ran in results] == [
        "fox_text-1",
        "fox_text-2",
        "fox_text-3",
    ]


def test_create_list_counts_inputs_numbered_with_ascii_digits_alone(tmp_path):
    """The submitter counts them that way, so an input numbered with other digits isn't an item."""
    plan = tasks.plan_tasks(_create_list())
    plan.workflow["1"]["inputs"]["inputs.input\u0660"] = ["hidden", 0]
    code, output, ran = run_task(tmp_path, plan.workflow, {"text": "3"})
    assert code == 0, output
    assert ran["1"]["inputs"] == {"inputs.input0": ["4", 0], "inputs.input\u0660": ["hidden", 0]}


def _folder(tmp_path: Path) -> tuple[dict, Path]:
    input_dir = tmp_path / "input"
    (input_dir / "products").mkdir(parents=True)
    for name in ("shoe.png", "hat.jpg"):
        (input_dir / "products" / name).write_bytes(b"png")
    # As in the approved mock: Upscale Image By's image field names the folder's list.
    workflow = {
        "3": {"class_type": "LoadImageDataSetFromFolder", "inputs": {"folder": "products"}},
        "4": {"class_type": "ImageScaleBy", "inputs": {"image": ["3", 0], "scale_by": 2.0}},
        "9": save(["4", 0]),
    }
    return workflow, input_dir


def test_folders_load_a_folder_of_the_tasks_image_named_by_its_file_name(tmp_path):
    """Load Image (from Folder) stays, so the task loads its image as a local run does, such as
    without the EXIF rotation that Load Image applies. Its folder holds only the task's image
    while the workflow runs, and is gone once the task ends. InputDir, which can be a studio's
    shared, read-only folder, is only read, and folders a killed task left are removed."""
    workflow, input_dir = _folder(tmp_path)
    stale = tmp_path / "task0" / "comfyui" / "input" / ".deadline-task-killed"
    stale.mkdir(parents=True)
    for folder in (input_dir / "products", input_dir):
        folder.chmod(stat.S_IRUSR | stat.S_IXUSR)
    try:
        results = run_planned(tmp_path, workflow, input_dir)
    finally:
        for folder in (input_dir, input_dir / "products"):
            folder.chmod(stat.S_IRWXU)
    assert [code for code, _, _ in results] == [0, 0], results
    loaded = {}
    for number, (_, _, ran) in enumerate(results):
        assert ran["3"]["class_type"] == "LoadImageDataSetFromFolder"
        assert set(ran["3"]["inputs"]) == {"folder"}
        [images] = json.loads((tmp_path / f"task{number}" / "folders.json").read_text()).values()
        [image] = images
        loaded[image] = ran
        # A folder of its own in the input directory, which ComfyUI loads from.
        assert not Path(ran["3"]["inputs"]["folder"]).is_absolute()
        assert ".." not in Path(ran["3"]["inputs"]["folder"]).parts
    assert sorted(loaded) == ["hat.jpg", "shoe.png"]
    assert loaded["shoe.png"]["9"]["inputs"]["filename_prefix"] == "fox_image-shoe"
    assert loaded["hat.jpg"]["9"]["inputs"]["filename_prefix"] == "fox_image-hat"
    # The task's folders were in the session's input folder, and they're removed when each task
    # ends.
    for number in range(len(results)):
        session_inputs = tmp_path / f"task{number}" / "comfyui" / "input"
        assert not list(session_inputs.iterdir())
    assert sorted(path.name for path in input_dir.iterdir()) == ["products"]
    assert sorted(path.name for path in (input_dir / "products").iterdir()) == [
        "hat.jpg",
        "shoe.png",
    ]


def test_long_image_names_add_their_numbers_to_file_names_as_a_local_run_does(
    tmp_path, monkeypatch
):
    """File names can be at most 255 bytes, so a task whose items would add more than 100 bytes
    adds their numbers instead, as a local run does. An image the job doesn't attach, which links
    outside the input folder, keeps its number, so the images after it keep theirs."""
    input_dir = tmp_path / "input"
    folder = input_dir / "products"
    folder.mkdir(parents=True)
    long_name = "x" * 120 + ".png"
    for name in ("shoe.png", long_name):
        (folder / name).write_bytes(b"png")
    (tmp_path / "out.png").write_bytes(b"png")
    (folder / "out.png").symlink_to(tmp_path / "out.png")
    listed = ["shoe.png", "out.png", long_name]
    real_listdir = os.listdir
    monkeypatch.setattr(
        tasks.os, "listdir", lambda path: listed if Path(path) == folder else real_listdir(path)
    )
    workflow = {
        "3": {"class_type": "LoadImageDataSetFromFolder", "inputs": {"folder": "products"}},
        "9": save(["3", 0]),
    }
    local = tasks.name_local_outputs(workflow, input_dir)
    assert local is not None
    # Connected straight to Save Image's images, the list is named images.
    assert prefixes(local, "9") == ["fox_images-shoe", "fox_images-out", "fox_items-3"]
    results = run_planned(tmp_path, workflow, input_dir)
    assert [code for code, _, _ in results] == [0, 0], results
    assert [ran["9"]["inputs"]["filename_prefix"] for _, _, ran in results] == [
        "fox_images-shoe",
        "fox_items-3",
    ]
    assert "Output files end in _items-3, for images." in results[1][1]


def test_value_nodes_matched_with_a_folder_put_the_tasks_value_and_image_in_it(tmp_path):
    """Each task has a Create List of its value, and a folder of its own image, matched one to one
    as a local run matches them."""
    workflow, input_dir = _folder(tmp_path)
    workflow.update(
        {
            "1": LOADER,
            "5": int_values(1, 2),
            "6": sampler(seed=["5", 0]),
            "7": {"class_type": "ImageBlend", "inputs": {"image": ["4", 0], "image2": ["6", 0]}},
            "9": save(["7", 0]),
        }
    )
    results = run_planned(tmp_path, workflow, input_dir)
    assert [code for code, _, _ in results] == [0, 0], results
    named = tasks.name_local_outputs(workflow, input_dir)
    assert named is not None
    assert [ran["9"]["inputs"]["filename_prefix"] for _, _, ran in results] == prefixes(named, "9")
    images = []
    for number, (_, _, ran) in enumerate(results):
        assert ran["5"] == one_item(number + 1)
        assert not class_types(ran) & DEADLINE_NODES
        [loaded] = json.loads((tmp_path / f"task{number}" / "folders.json").read_text()).values()
        images.extend(loaded)
    assert sorted(images) == ["hat.jpg", "shoe.png"]


def test_a_folder_image_missing_from_the_input_directory_fails_the_task(tmp_path):
    """Such as one the job didn't attach."""
    workflow, input_dir = _folder(tmp_path)
    plan = tasks.plan_tasks(workflow, input_dir)
    (input_dir / "products" / "shoe.png").unlink()
    code, output, ran = run_task(tmp_path, plan.workflow, {"image": "shoe"}, input_dir=input_dir)
    assert code == 1
    assert (
        "openjd_fail: This task's image isn't in the job's input files: products/shoe.png" in output
    )
    assert ran == {}


def test_a_canceled_task_is_asked_to_stop_first():
    """Canceling notifies the task, which stops its workflow and removes its folder, before it's
    killed."""
    [step] = TEMPLATE["steps"]
    cancelation = step["script"]["actions"]["onRun"]["cancelation"]
    assert cancelation["mode"] == "NOTIFY_THEN_TERMINATE"
    assert 0 < cancelation["notifyPeriodInSeconds"] <= 120


UNVARIED = {
    "1": LOADER,
    "5": items(3),
    "3": sampler(seed=["5", 0]),
    "9": save(["3", 0], "Varied"),
    "4": sampler(seed=7),
    "10": save(["4", 0], "Still"),
}


def test_a_save_node_no_list_reaches_is_saved_by_the_first_task_alone(tmp_path):
    """A local run saves it once, with its own name, so the job saves it once too."""
    results = run_planned(tmp_path, UNVARIED)
    assert [code for code, _, _ in results] == [0, 0, 0], results
    first, *others = [ran for _, _, ran in results]
    assert first["10"]["inputs"]["filename_prefix"] == "Still"
    assert all("10" not in ran for ran in others)
    assert [ran["9"]["inputs"]["filename_prefix"] for _, _, ran in results] == [
        "Varied_seed-1",
        "Varied_seed-2",
        "Varied_seed-3",
    ]


def test_one_task_workflows_run_their_lists_whole(tmp_path):
    """Lists in branches that never meet: each Create List keeps every item, and nothing's
    named."""
    workflow = {
        "1": LOADER,
        "5": items(2),
        "3": sampler(seed=["5", 0]),
        "9": save(["3", 0], "BranchA"),
        "6": create_list("x", "y", "z"),
        "7": {"class_type": "CLIPTextEncode", "inputs": {"text": ["6", 0]}},
        "4": sampler(positive=["7", 0]),
        "10": save(["4", 0], "BranchB"),
    }
    [(code, output, ran)] = run_planned(tmp_path, workflow)
    assert code == 0, output
    assert ran["5"]["inputs"] == items(2)["inputs"]
    assert ran["6"]["inputs"] == create_list("x", "y", "z")["inputs"]
    assert ran["9"]["inputs"]["filename_prefix"] == "BranchA"
    assert ran["10"]["inputs"]["filename_prefix"] == "BranchB"
    assert "Running the workflow with the workflow" in output


def test_one_task_workflows_run_without_the_value_nodes(tmp_path):
    """Lists in branches that never meet: the bundle holds Create Lists, and nothing's named."""
    workflow = {
        "1": LOADER,
        "5": int_values(1, 2),
        "3": sampler(seed=["5", 0]),
        "9": save(["3", 0], "BranchA"),
        "6": text_values("x", "y", "z"),
        "7": {"class_type": "CLIPTextEncode", "inputs": {"text": ["6", 0]}},
        "4": sampler(positive=["7", 0]),
        "10": save(["4", 0], "BranchB"),
    }
    [(code, output, ran)] = run_planned(tmp_path, workflow)
    assert code == 0, output
    assert not class_types(ran) & DEADLINE_NODES
    assert ran["5"]["inputs"] == create_list(1, 2)["inputs"]
    assert ran["6"]["inputs"] == create_list("x", "y", "z")["inputs"]
    assert ran["9"]["inputs"]["filename_prefix"] == "BranchA"
    assert ran["10"]["inputs"]["filename_prefix"] == "BranchB"
    assert "Running the workflow with the workflow" in output


def _run_script(tmp_path: Path, *arguments: str) -> subprocess.CompletedProcess:
    script = tmp_path / "run.py"
    script.write_text(TEMPLATE["steps"][0]["script"]["embeddedFiles"][0]["data"], encoding="utf-8")
    return subprocess.run(
        [sys.executable, str(script), *arguments],
        env={
            **os.environ,
            "PYTHONIOENCODING": "utf-8",
            **environment_values(tmp_path, OutputDir=str(tmp_path)),
            "COMFYUI_PORT": str(CLOSED_PORT),
        },
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )


@pytest.mark.parametrize(
    "arguments",
    [["seed"], ["=2"], ["1seed=2"], ["se ed=2"], ["seed\n=2"], ["Ünicode=1"], ["seed=1", "seed=2"]],
)
def test_the_task_refuses_an_argument_that_isnt_a_task_parameter_and_value(tmp_path, arguments):
    """The task's values come in as arguments, which the script reads as data, never as code."""
    result = _run_script(tmp_path, *arguments)
    assert result.returncode == 1
    assert result.stdout == MISMATCH + "\n"


def test_values_can_have_any_characters(tmp_path):
    """A folder image's name is a STRING value, which the script compares as data."""
    workflow, input_dir = _folder(tmp_path)
    (input_dir / "products" / "a=b; $(x) 'q'.png").write_bytes(b"png")
    results = run_planned(tmp_path, workflow, input_dir)
    assert all(code == 0 for code, _, _ in results), results
    loaded = [
        json.loads((tmp_path / f"task{number}" / "folders.json").read_text())["3"]
        for number in range(len(results))
    ]
    assert ["a=b; $(x) 'q'.png"] in loaded


def _seeds_plan() -> tasks.TaskPlan:
    return tasks.plan_tasks(
        {"1": LOADER, "5": items(3), "3": sampler(seed=["5", 0]), "9": save(["3", 0])}
    )


def _without_marks(plan: tasks.TaskPlan) -> dict:
    del plan.workflow["5"]["_meta"]
    return plan.workflow


def _using_output_c(plan: tasks.TaskPlan) -> dict:
    """A Combine Values whose output c is used, though its input c isn't connected."""
    plan.workflow["3"]["inputs"]["steps"] = ["7", 2]
    return plan.workflow


def _with_file(plan: tasks.TaskPlan, image: Any) -> dict:
    """A folder task whose image isn't a path in the input directory, which Load Image would
    read from elsewhere on the worker."""
    plan.workflow["3"]["_meta"][tasks.FILES_META] = [image, image]
    return plan.workflow


@pytest.mark.parametrize(
    "workflow, values",
    [
        # A value that isn't one of the list's, such as an item it doesn't have.
        (lambda tmp_path: _seeds_plan().workflow, {"seed": "4"}),
        (lambda tmp_path: tasks.plan_tasks(PAIRED).workflow, {"seed": "1", "cfg": "4"}),
        # Or 5 for a Float Values' 5.0.
        (lambda tmp_path: tasks.plan_tasks(PAIRED_VALUES).workflow, {"seed": "1", "cfg": "5"}),
        # No value for a list the workflow splits.
        (lambda tmp_path: tasks.plan_tasks(PAIRED).workflow, {"seed": "1"}),
        # A value for a list the workflow doesn't have, which would otherwise run whole.
        (lambda tmp_path: _without_marks(_seeds_plan()), {"seed": "2"}),
        # Combine Values' output whose input isn't connected, which the submitter refuses.
        (
            lambda tmp_path: _using_output_c(tasks.plan_tasks(COMBINED)),
            {"seed": "1", "cfg": "5.0"},
        ),
        *[
            (
                lambda tmp_path, image=image: _with_file(
                    tasks.plan_tasks(*_folder(tmp_path)), image
                ),
                {"image": "shoe"},
            )
            for image in (
                "/home/artist/ComfyUI/input/cats/a.png",
                "\\\\server\\share\\a.png",
                "C:/input/cats/a.png",
                "cats/../../secret.png",
                "cats//a.png",
                "",
                7,
            )
        ],
    ],
)
def test_a_task_whose_values_dont_match_its_workflow_fails(tmp_path, workflow, values):
    """Such as an edited job bundle, or a workflow submitted another way."""
    code, output, ran = run_task(tmp_path, workflow(tmp_path), values)
    assert code == 1
    assert MISMATCH in output
    assert ran == {}


def test_issue10_a_task_runs_the_values_the_submitter_wrote_as_they_are(tmp_path):
    """
    The submitter writes the job's workflow with its values as the artist's ComfyUI reads them, so
    the task script converts none, and needs no node definitions. A list's value for the task
    reaches what it feeds through a link, from the Create List that takes the value node's place,
    which comfy run doesn't check as a value.
    """
    workflow = {
        "1": LOADER,
        "5": int_values(1, 2),
        "3": sampler(seed=["5", 0], cfg=7.5),
        "40": {
            "class_type": "ADE_AnimateDiffSamplingSettings",
            "inputs": {"batch_offset": 0, "noise_type": "FreeNoise", "adapt_denoise_steps": False},
        },
        "9": save(["3", 0]),
    }
    plan = tasks.plan_tasks(workflow)
    [parameter] = plan.parameters
    code, output, ran = run_task(tmp_path, plan.workflow, {parameter.name: "2"})
    assert code == 0, output
    assert ran["40"] == plan.workflow["40"]
    assert ran["3"]["inputs"] == {"seed": ["5", 0], "cfg": 7.5, "model": ["1", 0]}
    assert ran["5"] == {"class_type": "CreateList", "inputs": {"inputs.input0": 2}}
    assert type(ran["5"]["inputs"]["inputs.input0"]) is int


def _object_info_server(answer: bytes = b"{}"):
    """A stand-in for the worker's ComfyUI, which says it has no node of any type."""
    requests: list[str] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append(self.path)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(answer)

        def log_message(self, *args):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, requests


def test_a_value_node_left_in_the_workflow_fails_on_a_worker_without_it(tmp_path):
    """A workflow that didn't come from the submitter can still have the nodes in it."""
    workflow = {
        "1": LOADER,
        "5": int_values(1, 3),
        "3": sampler(seed=["5", 0]),
        "9": save(["3", 0]),
    }
    server, _ = _object_info_server()
    try:
        code, output, _ = run_task(tmp_path, workflow, port=server.server_port)
    finally:
        server.shutdown()
    assert code == 1
    assert MISMATCH in output


def test_a_combine_values_left_in_the_workflow_fails_on_a_worker_without_it(tmp_path):
    """A workflow that didn't come from the submitter can still have the node in it."""
    workflow = {
        "1": LOADER,
        "5": {"class_type": "PrimitiveInt", "inputs": {"value": 3}},
        "7": {"class_type": "DeadlineCombineValues", "inputs": {"a": ["5", 0]}},
        "3": sampler(seed=["7", 0]),
        "9": save(["3", 0]),
    }
    server, _ = _object_info_server()
    try:
        code, output, _ = run_task(tmp_path, workflow, port=server.server_port)
    finally:
        server.shutdown()
    assert code == 1
    assert MISMATCH in output


def test_a_wired_prefix_gets_the_tasks_values_through_concatenate_text(tmp_path):
    """The task can't add its values to a prefix wired from another node, so ComfyUI adds them."""
    workflow = {
        "1": LOADER,
        "5": items(2),
        "3": sampler(seed=["5", 0]),
        "20": {"class_type": "PrimitiveString", "inputs": {"value": "fox"}},
        "9": save(["3", 0], ["20", 0]),
    }
    [_, (code, output, prompt)] = run_planned(tmp_path, workflow)
    assert code == 0, output
    assert prompt["9"]["inputs"]["filename_prefix"] == ["deadline_prefix_9", 0]
    assert prompt["deadline_prefix_9"] == {
        "class_type": "StringConcatenate",
        "inputs": {"string_a": ["20", 0], "string_b": "_seed-2", "delimiter": ""},
    }


def test_a_wired_prefix_needs_concatenate_text_on_the_worker(tmp_path):
    """A worker whose ComfyUI is older than Concatenate Text fails the task with a clear message."""
    plan = tasks.plan_tasks(
        {
            "1": LOADER,
            "5": items(2),
            "3": sampler(seed=["5", 0]),
            "20": {"class_type": "PrimitiveString", "inputs": {"value": "fox"}},
            "9": save(["3", 0], ["20", 0]),
        }
    )
    server, requests = _object_info_server()
    try:
        code, output, _ = run_task(tmp_path, plan.workflow, {"seed": "2"}, port=server.server_port)
    finally:
        server.shutdown()
    assert code == 1
    assert requests == ["/object_info/StringConcatenate"]
    assert "needs ComfyUI 0.3.35 or later on the worker" in output


# What rgthree's Power Lora Loader prints for a LoRA it can't find, and ComfyUI logs for an
# embedding it can't find, with their terminal colors. Neither fails the workflow.
SKIPPED_LORA = (
    b'\x1b[33m[rgthree-comfy][Power Lora Loader]\x1b[0m Lora "detail-tweaker.safetensors" not'
    b" found, skipping.\x1b[0m\n"
)
MISSING_EMBEDDING = (
    b"\x1b[33m[WARNING]\x1b[0m warning, embedding:easynegative does not exist, ignoring\n"
)


def comfyui_lines(output: str) -> list[str]:
    """The lines of ComfyUI's log in a task's output."""
    return [line[len(COMFYUI) :] for line in output.splitlines() if line.startswith(COMFYUI)]


def test_issue18_a_task_that_succeeds_shows_what_comfyui_warned_about(tmp_path):
    """A workflow that ran without a LoRA or an embedding still succeeds, so the log is the only
    place that says so."""
    server_log = (
        b"got prompt\n" + SKIPPED_LORA + MISSING_EMBEDDING + b"Prompt executed in 2.51 seconds\n"
    )
    code, output, _ = run_task(tmp_path, _prompt("fox"), logged_before=b"", server_log=server_log)
    assert code == 0, output
    assert comfyui_lines(output) == [
        "got prompt",
        '[rgthree-comfy][Power Lora Loader] Lora "detail-tweaker.safetensors" not found, skipping.',
        "[WARNING] warning, embedding:easynegative does not exist, ignoring",
        "Prompt executed in 2.51 seconds",
    ]
    # Before the task's outputs, and with comfy run's own lines unchanged.
    assert output.index("comfyui: Prompt executed") < output.index("Finished the workflow")
    assert any(
        json.loads(line[len("comfy: ") :]).get("type") == "envelope"
        for line in output.splitlines()
        if line.startswith("comfy: {")
    )
    assert_bounded_diagnostics(output)


def test_issue18_a_failed_task_logs_the_comfyui_servers_log(tmp_path):
    """controlnet_aux's lazily imported timm, as ComfyUI logs it, reaches the session log."""
    code, output, _ = run_task(
        tmp_path,
        _prompt("fox"),
        mode="error-message",
        command_error="Prompt execution failed",
        logged_before=b"",
        server_log=b"ModuleNotFoundError: No module named 'timm'\nopenjd_fail: from the log\n",
    )
    assert code == 1
    assert "No module named 'timm'" in output, output
    # Above the task's failure, which it explains.
    assert output.index("No module named 'timm'") < output.index("openjd_fail: comfy run failed")
    # The log is the pack's text, so it's diagnostics, never OpenJD commands.
    assert "comfyui: openjd_fail: from the log" in output
    assert_bounded_diagnostics(output, failures=1)


def test_issue18_a_timed_out_task_logs_the_comfyui_servers_log(tmp_path):
    code, output, _ = run_task(
        tmp_path,
        _prompt("fox"),
        mode="hang",
        workflow_timeout=2,
        logged_before=b"",
        server_log=b"No onnxruntime backend found.\n",
    )
    assert code == 1
    assert "comfyui: No onnxruntime backend found." in output, output
    assert output.index("No onnxruntime backend found.") < output.index(
        "openjd_fail: The workflow didn't finish within the Workflow Timeout of 2 seconds."
    )
    assert_bounded_diagnostics(output, failures=1)
    # comfy run is stopped, not left to wait for the workflow.
    assert_ended(int((tmp_path / "comfy.pid").read_text()))


def test_issue18_comfyuis_log_reaches_the_task_log_while_the_workflow_runs(tmp_path):
    """The stand-in waits up to 10 s for what it logged to show in the task's output, and fails
    the run if it doesn't."""
    code, output, _ = run_task(
        tmp_path,
        _prompt("fox"),
        logged_before=b"",
        server_log=b"Requested to load SDXL\n",
        stream=True,
    )
    assert code == 0, output
    assert output.index("comfyui: Requested to load SDXL") < output.index("Finished the workflow")


def test_issue18_each_action_shows_what_comfyui_logged_since_the_last_one(tmp_path):
    """The server environment showed ComfyUI's start-up. Each task shows what ComfyUI logged
    after the last task, and the Exit script the rest, so each line shows once. ComfyUI still
    takes connections on its port when the Exit script starts."""
    startup = b"[Impact Subpack] ultralytics_bbox: /models/ultralytics/bbox\n"
    with socket.create_server(("127.0.0.1", 0)) as comfyui:
        port = comfyui.getsockname()[1]
        code, first, _ = run_task(
            tmp_path,
            _prompt("fox"),
            logged_before=startup,
            server_log=b"first task\n",
            log_port=port,
        )
        assert code == 0, first
        assert comfyui_lines(first) == ["first task"]
        code, second, _ = run_task(
            tmp_path,
            _prompt("fox"),
            output_name="second.png",
            server_log=b"second task\n",
            log_port=port,
        )
        assert code == 0, second
        assert comfyui_lines(second) == ["second task"]
        log = tmp_path / COMFYUI_LOG.with_name(f"comfyui_{port}.log")
        with log.open("ab") as f:
            f.write(b"after the last task\n")
        size = log.stat().st_size
        result = run_exit(tmp_path, port=port)
    assert result.returncode == 0, result.stdout + result.stderr
    assert comfyui_lines(result.stdout) == ["after the last task"]
    saved = json.loads((tmp_path / "comfyui-server-log.json").read_text(encoding="utf-8"))
    assert saved == {"path": str(log), "offset": size}
    # Then, with ComfyUI stopped, the log is removed.
    assert not log.exists()


def test_issue18_a_task_without_the_sessions_log_reader_runs_as_before(tmp_path):
    """A session whose ComfyUI log wasn't found, for one, has no saved place to read from."""
    code, output, _ = run_task(tmp_path, _prompt("fox"))
    assert code == 0, output
    assert not comfyui_lines(output)
    assert "ComfyUI's log" not in output


def test_issue27_comfy_runs_output_reaches_the_task_log_while_it_runs(tmp_path):
    """The stand-in waits up to 10 s for its progress line to show in the task's output, written
    to a file as OpenJD reads a pipe, and fails the run if it doesn't."""
    code, output, _ = run_task(tmp_path, _prompt("fox"), stream=True)
    assert code == 0, output
    assert output.index(PROGRESS) < output.index("Finished the workflow"), output


def test_issue27_a_timed_out_runs_output_is_kept(tmp_path):
    """The TimeoutExpired branch dropped what comfy run printed: here, how far the sampler got
    before the run stopped."""
    code, output, _ = run_task(tmp_path, _prompt("fox"), mode="progress-hang", workflow_timeout=2)
    assert code == 1
    assert "didn't finish within the Workflow Timeout of 2 seconds" in output, output
    assert PROGRESS in output, output


def _wait_for(path: Path, text: str, timeout: float = 30) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists() and text in path.read_text(encoding="utf-8", errors="replace"):
            return
        time.sleep(0.1)
    raise AssertionError(f"{text!r} isn't in {path}")


def assert_ended(pid: int) -> None:
    """The process has ended: the task stopped comfy, rather than leave it running."""
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


def cancel_task(tmp_path: Path, text: str, *args: Any, **kwargs: Any) -> tuple[int, str, float]:
    """
    Runs the task script, as task_command() sets it up, and cancels it as Deadline Cloud does once
    text is in its log: with SIGTERM (NOTIFY_THEN_TERMINATE). Returns its exit code, its log, and
    how many seconds it took to end after the SIGTERM.
    """
    command, env = task_command(tmp_path, *args, **kwargs)
    task_log = tmp_path / "task.log"
    with task_log.open("wb") as f:
        process = subprocess.Popen(
            command, cwd=tmp_path / "run", env=env, stdout=f, stderr=subprocess.STDOUT
        )
        try:
            _wait_for(task_log, text)
            canceled = time.monotonic()
            process.send_signal(signal.SIGTERM)
            returncode = process.wait(60)
            took = time.monotonic() - canceled
        finally:
            process.kill()
    return returncode, task_log.read_text(encoding="utf-8"), took


def test_issue18_a_canceled_task_logs_the_comfyui_servers_log(tmp_path):
    """Deadline Cloud cancels a task with SIGTERM, then waits 30 s before it kills it. The task
    stops comfy run, and shows the rest of what it and ComfyUI printed."""
    code, output, _ = cancel_task(
        tmp_path,
        PROGRESS,
        _prompt("fox"),
        mode="progress-hang",
        logged_before=b"",
        server_log=b"No onnxruntime backend found.\n",
    )
    assert code == 1
    assert output.splitlines()[-1] == "openjd_fail: The task was canceled.", output
    assert "comfyui: No onnxruntime backend found." in output
    # comfy run is stopped, not left to wait for the workflow.
    assert_ended(int((tmp_path / "comfy.pid").read_text()))
    assert_bounded_diagnostics(output, failures=1)


def test_issue18_a_canceled_task_ends_well_within_the_notify_period(tmp_path):
    """Deadline Cloud kills a canceled task 30 s after it asks it to stop, and then the task can't
    say that it was canceled, or show the rest of ComfyUI's log. Here ComfyUI takes the request
    to interrupt the workflow and never answers it."""
    with socket.socket() as hung:
        # Connections wait to be accepted, and never are.
        hung.bind(("127.0.0.1", 0))
        hung.listen(8)
        code, output, took = cancel_task(
            tmp_path,
            PROGRESS,
            _prompt("fox"),
            mode="progress-hang",
            port=hung.getsockname()[1],
            logged_before=b"",
            server_log=b"Requested to load SDXL\n",
        )
    assert code == 1
    assert took < 15, output
    assert "comfy: Couldn't interrupt the workflow" in output
    assert "comfyui: Requested to load SDXL" in output
    assert output.splitlines()[-1] == "openjd_fail: The task was canceled.", output
    assert_ended(int((tmp_path / "comfy.pid").read_text()))


def test_issue18_a_task_canceled_as_it_prepares_the_workflow_stops_comfy(tmp_path):
    """The preview run, which converts the workflow, runs comfy too."""
    code, output, _ = cancel_task(
        tmp_path,
        "converting the workflow",
        _prompt("fox"),
        mode="preview-hang",
        logged_before=b"",
    )
    assert code == 1, output
    assert output.splitlines()[-1] == "openjd_fail: The task was canceled.", output
    assert_ended(int((tmp_path / "comfy.pid").read_text()))
    assert_bounded_diagnostics(output, failures=1)


@pytest.mark.parametrize("slow", ["each line", "the result"])
def test_issue27_a_slow_task_log_doesnt_lose_comfy_runs_result(tmp_path, slow):
    """The task's log can take what the task prints slowly, as when OpenJD's reader falls behind.
    comfy run has exited by then, and printed its result: the task still reads it, rather than
    fail with "comfy run printed no result"."""
    lines = [f"line {number}" for number in range(12)]
    command, env = task_command(tmp_path, _prompt("fox"), command_output="\n".join(lines))
    script = tmp_path / "run.py"
    text = script.read_text(encoding="utf-8")
    anchor = "\n# The task's values or workflow aren't the ones"
    # 0.5 s for each of comfy run's lines, or 6 s for its result, both longer than the 5 s that the
    # task waits for comfy's pipes to close.
    slow_log = textwrap.dedent(f"""
        task_log_takes = diagnostic
        results = []


        def diagnostic(text, **kwargs):
            if {slow!r} == "each line" and str(text).startswith("line "):
                time.sleep(0.5)
            if {slow!r} == "the result" and '"type": "envelope"' in str(text):
                results.append(text)
                if len(results) == 2:
                    time.sleep(6)
            task_log_takes(text, **kwargs)
        """)
    assert text.count(anchor) == 1
    script.write_text(text.replace(anchor, slow_log + anchor), encoding="utf-8")
    result = subprocess.run(
        command,
        cwd=tmp_path / "run",
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "comfy: line 11" in output
    assert output.index("comfy: line 11") < output.index("Finished the workflow")


def test_issue27_a_lot_of_comfy_runs_output_on_stderr_doesnt_stop_it(tmp_path):
    """comfy run can print more to stderr than a pipe holds before it prints its result."""
    stderr = "\n".join(f"warning {number:04d} " + "x" * 1000 for number in range(1100))
    assert len(stderr) > 1 << 20
    code, output, _ = run_task(tmp_path, _prompt("fox"), command_stderr=stderr)
    assert code == 0, output[-2000:]
    assert "comfy: warning 1099 " in output
    assert "Finished the workflow" in output


def test_issue27_a_process_that_keeps_comfy_runs_output_open_doesnt_hold_the_task(tmp_path):
    """comfy run has exited and printed its result, but a process it started still has its output
    open: the task waits a few seconds for the rest of comfy run's output, then goes on."""
    started = time.monotonic()
    try:
        code, output, _ = run_task(tmp_path, _prompt("fox"), lingering_child="")
    finally:
        end_child(tmp_path)
    took = time.monotonic() - started
    assert code == 0, output
    assert "Finished the workflow" in output
    assert took < 10, output


# In the task script: after say() and diagnostic(), and after the cancel handler.
BEFORE_COMFY = "\n# The task's values or workflow aren't the ones"
BEFORE_CANCELS = "# From before the workflow's preview, which runs comfy too.\n"


def test_issue18_a_cancel_whose_step_fails_still_ends_the_task(tmp_path):
    """The handler ends the task, whatever its steps raise. Here the last one raises what the
    task's wait for comfy catches, so the task would otherwise carry on, as if comfy had ended."""
    failing = textwrap.dedent("""\
        def stop_server_log(timeout=10):
            raise subprocess.TimeoutExpired("comfyui_server_log.py", timeout)


        """)
    code, output, _ = cancel_task(
        tmp_path,
        PROGRESS,
        _prompt("fox"),
        mode="progress-hang",
        logged_before=b"",
        patches={BEFORE_CANCELS: failing},
    )
    assert code == 1, output
    assert "Traceback" not in output, output
    assert "printed no result" not in output, output
    assert_ended(int((tmp_path / "comfy.pid").read_text()))


def test_issue18_a_canceled_task_ends_in_time_however_long_each_step_could_take(tmp_path):
    """Each of the handler's steps waits at most a few seconds, here all of them: comfy run's
    output stays open, and a process it started keeps printing, ComfyUI doesn't answer, and the
    task's log takes ComfyUI's log slowly."""
    slow_log = textwrap.dedent("""
        task_log_takes = diagnostic


        def diagnostic(text, **kwargs):
            if str(text).startswith("slow "):
                time.sleep(0.5)
            task_log_takes(text, **kwargs)
        """)
    server_log = "".join(f"slow line {number}\n" for number in range(100)).encode()
    try:
        with socket.socket() as hung:
            hung.bind(("127.0.0.1", 0))
            hung.listen(8)
            code, output, took = cancel_task(
                tmp_path,
                PROGRESS,
                _prompt("fox"),
                mode="progress-hang",
                port=hung.getsockname()[1],
                logged_before=b"",
                server_log=server_log,
                lingering_child="slow output of a process that comfy run started",
                patches={BEFORE_COMFY: slow_log},
            )
    finally:
        end_child(tmp_path)
    assert code == 1, output
    # comfy run's stop, ComfyUI's interrupt and the log's stop: 2 + 5 + 5 seconds at most.
    assert took < 15, output
    assert "comfy: Couldn't interrupt the workflow" in output
    assert "openjd_fail: The task was canceled." in output
    assert_ended(int((tmp_path / "comfy.pid").read_text()))


def test_issue18_a_task_canceled_as_comfy_starts_stops_it(tmp_path):
    """Deadline Cloud can cancel the task right after it starts comfy, before the threads that
    read comfy's output start."""
    started = tmp_path / "readers-started"
    pid = tmp_path / "comfy.pid"
    slow_start = textwrap.dedent(f"""
        start_thread = threading.Thread.start


        def start_slowly(thread):
            # The first time comfy's readers start, once comfy is running, so it has its pid.
            if getattr(thread._target, "__name__", "") == "read" and not os.path.exists({str(started)!r}):
                open({str(started)!r}, "w").close()
                while not os.path.exists({str(pid)!r}):
                    time.sleep(0.05)
                say("starting comfy's readers")
                time.sleep(5)
            start_thread(thread)


        threading.Thread.start = start_slowly
        """)
    code, output, _ = cancel_task(
        tmp_path,
        "starting comfy's readers",
        _prompt("fox"),
        mode="preview-hang",
        logged_before=b"",
        patches={BEFORE_COMFY: slow_start},
    )
    assert code == 1, output
    assert output.splitlines()[-1] == "openjd_fail: The task was canceled.", output
    assert_ended(int(pid.read_text()))


def test_issue27_a_worker_whose_locale_isnt_utf8_still_shows_comfy_runs_output(tmp_path):
    """comfy run prints a prompt's text unescaped. Where the task's output can't encode it, the
    task prints it escaped, rather than lose the line, and comfy run's result after it."""
    command, env = task_command(tmp_path, _prompt())
    result = subprocess.run(
        command,
        cwd=tmp_path / "run",
        env={**env, "PYTHONIOENCODING": "ascii", "PYTHONUTF8": "0"},
        capture_output=True,
        check=False,
    )
    output = (result.stdout + result.stderr).decode("ascii")
    assert result.returncode == 0, output
    assert "fox \\u2014 caf\\xe9 \\U0001f98a" in output
    assert "Finished the workflow" in output


def run_exit(
    session: Path,
    stop_exit_code: int = 0,
    stop_log: str = "",
    port: int = 8188,
    stop_output: str = "stopped",
    stop_command: str = "",
) -> subprocess.CompletedProcess:
    """Runs the server environment's Exit script for ComfyUI on port, with a stand-in comfy stop
    that runs the shell command stop_command, prints stop_output and exits with stop_exit_code,
    within the action's 120 s timeout. ComfyUI logs stop_log as it stops. A ComfyUI that's still
    running takes connections on its port: the test holds it open."""
    bin_dir = session / "exit-bin"
    bin_dir.mkdir(exist_ok=True)
    comfy = bin_dir / "comfy"
    log = shlex.quote((session / COMFYUI_LOG.with_name(f"comfyui_{port}.log")).as_posix())
    logs = f"printf %s {shlex.quote(stop_log)} >> {log}\n" if stop_log else ""
    comfy.write_text(
        f"#!/bin/sh\n{stop_command}\necho {shlex.quote(stop_output)}\n{logs}exit {stop_exit_code}\n"
    )
    comfy.chmod(0o755)
    if not (bin_dir / "python").exists():
        (bin_dir / "python").symlink_to(sys.executable)
    return subprocess.run(
        ["bash", "-c", _environment_file("Exit")],
        env={
            **os.environ,
            "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
            "COMFYUI_PORT": str(port),
            "COMFYUI_SESSION_DIR": str(session),
            "COMFYUI_LOCATION": str(session / COMFYUI_LOG.parent.parent),
        },
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
        timeout=120,
    )


@pytest.mark.parametrize("exit_code", [0, 1])
def test_issue18_exit_shows_the_rest_of_comfyuis_log_before_it_stops_comfyui(tmp_path, exit_code):
    """Once ComfyUI is stopped, it shows what ComfyUI logged as it stopped, then removes the log.
    A comfy stop that fails, while ComfyUI still takes connections on its port, leaves it, as
    ComfyUI is still running."""
    with socket.create_server(("127.0.0.1", 0)) as comfyui:
        port = comfyui.getsockname()[1]
        log = comfyui_log(tmp_path, b"shown by the last task\n", port=port)
        with log.open("ab") as f:
            f.write(b"\x1b[32m[INFO]\x1b[0m after the last task\nopenjd_env: LOG=1\n")
        result = run_exit(tmp_path, exit_code, stop_log="Stopping the pack's worker\n", port=port)
    assert result.returncode == exit_code, result.stdout + result.stderr
    assert result.stdout.splitlines() == [
        "comfyui: [INFO] after the last task",
        "comfyui: openjd_env: LOG=1",
        "comfy: stopped",
        *([] if exit_code else ["comfyui: Stopping the pack's worker"]),
    ]
    assert log.exists() == bool(exit_code)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="Windows has no FIFOs")
def test_issue18_exit_stops_comfyui_when_a_fifo_is_in_place_of_its_log(tmp_path):
    """Opening a FIFO that nothing writes to waits for a writer, until the action's timeout."""
    with socket.create_server(("127.0.0.1", 0)) as comfyui:
        port = comfyui.getsockname()[1]
        log = comfyui_log(tmp_path, port=port)
        log.unlink()
        os.mkfifo(log)  # type: ignore[attr-defined]
        result = run_exit(tmp_path, port=port)
    assert result.returncode == 0
    # Before and after comfy stop.
    [error, stopped, again] = result.stdout.splitlines()
    assert error.startswith("comfy: Couldn't show the rest of ComfyUI's log:")
    assert stopped == "comfy: stopped"
    assert again == error
    # Only a file is removed.
    assert stat.S_ISFIFO(log.lstat().st_mode)


def test_issue18_exit_stops_comfyui_when_the_log_cant_be_read(tmp_path):
    with socket.create_server(("127.0.0.1", 0)) as comfyui:
        port = comfyui.getsockname()[1]
        comfyui_log(tmp_path, port=port).unlink()
        result = run_exit(tmp_path, port=port)
    assert result.returncode == 0
    # Before and after comfy stop.
    [error, stopped, again] = result.stdout.splitlines()
    assert error.startswith("comfy: Couldn't show the rest of ComfyUI's log:")
    assert stopped == "comfy: stopped"
    assert again == error


# What ComfyUI prints as it starts, with Impact Pack's start-up line in ComfyUI's colors.
STARTUP_LOG = (
    b"Checkpoint files will always be loaded safely.\n"
    b"\x1b[32m[INFO]\x1b[0m [Impact Subpack] ultralytics_bbox: /models/ultralytics/bbox\n"
    b"openjd_fail: from a pack\n"
    b"Import times for custom nodes:\n"
    b"   0.4 seconds: /session/comfyui/custom_nodes/ComfyUI-Impact-Pack\n"
)


def test_issue18_enter_shows_what_comfyui_printed_as_it_started(tmp_path):
    result, args = run_enter(tmp_path, OutputDir=str(tmp_path / "out"), server_log=STARTUP_LOG)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "--log-stdout" in args
    log = tmp_path / "ComfyUI" / "user" / f"comfyui_{args[args.index('--port') + 1]}.log"
    assert f"comfy: ComfyUI's log, from {str(log)!r}:" in result.stdout
    assert comfyui_lines(result.stdout) == [
        "Checkpoint files will always be loaded safely.",
        "[INFO] [Impact Subpack] ultralytics_bbox: /models/ultralytics/bbox",
        "openjd_fail: from a pack",
        "Import times for custom nodes:",
        "   0.4 seconds: /session/comfyui/custom_nodes/ComfyUI-Impact-Pack",
    ]
    # After the port, so OpenJD has it however the log ends.
    assert result.stdout.index("openjd_env: COMFYUI_PORT=") < result.stdout.index(COMFYUI)
    assert_bounded_diagnostics(result.stdout + result.stderr, environments=1)
    # Where the session's tasks read on from, with the session's copy of the reader.
    saved = json.loads((tmp_path / "comfyui-server-log.json").read_text(encoding="utf-8"))
    assert saved == {"path": str(log), "offset": len(STARTUP_LOG)}
    assert (tmp_path / "comfyui_server_log.py").read_text(encoding="utf-8") == server_log_reader()


def test_issue18_enter_shows_comfyuis_log_when_it_doesnt_start(tmp_path):
    result, _ = run_enter(
        tmp_path,
        OutputDir=str(tmp_path / "out"),
        ServerStartTimeout="1",
        ready=False,
        server_log=b"Traceback (most recent call last):\nRuntimeError: No CUDA GPUs are available\n",
    )
    assert result.returncode == 1
    assert "comfyui: RuntimeError: No CUDA GPUs are available" in result.stdout
    assert (
        result.stdout.splitlines()[-1] == "openjd_fail: The ComfyUI server didn't start within 1s"
    )


def test_issue18_enter_shows_comfyuis_log_when_it_stops_as_it_starts(tmp_path):
    """comfy launch --background returns once ComfyUI is ready, or has stopped, and then it exits
    with 1, and prints only the end of ComfyUI's log."""
    result, _ = run_enter(
        tmp_path,
        OutputDir=str(tmp_path / "out"),
        launch_exit_code=1,
        launch_output="Execution error: failed to launch ComfyUI",
        server_log=(
            b"Traceback (most recent call last):\n"
            b"RuntimeError: Found no NVIDIA driver on your system.\n"
        ),
    )
    assert result.returncode == 1
    assert "comfy: Execution error: failed to launch ComfyUI" in result.stdout
    assert "comfyui: RuntimeError: Found no NVIDIA driver on your system." in result.stdout
    assert result.stdout.splitlines()[-1] == (
        "openjd_fail: ComfyUI stopped before it was ready. See the log above."
    )
    # No port for the session's tasks, which don't run.
    assert_bounded_diagnostics(result.stdout + result.stderr, failures=1)


def test_issue18_enter_shows_an_import_error_once(tmp_path):
    """The log that the Enter script shows has the import error, so it isn't shown again above the
    failure."""
    log = (
        b"Traceback (most recent call last):\n"
        b"ModuleNotFoundError: No module named 'timm'\n"
        b"Cannot import /session/custom_nodes/comfyui_controlnet_aux module for custom nodes\n"
        b"   0.0 seconds (IMPORT FAILED): /session/custom_nodes/comfyui_controlnet_aux\n"
    )
    result, _ = run_enter(
        tmp_path, OutputDir=str(tmp_path / "out"), server_log=log, log_output=log.decode()
    )
    assert result.returncode == 1
    assert result.stdout.count("No module named 'timm'") == 1, result.stdout
    assert "comfyui: ModuleNotFoundError: No module named 'timm'" in result.stdout
    assert result.stdout.splitlines()[-1] == "openjd_fail: A custom node failed to import"


def test_issue18_enter_runs_without_the_log_reader_from_an_older_template(tmp_path):
    """A custom job template made from one before ComfyUI's log was shown passes the Enter script
    only the CheckRequirements file."""
    result, _ = run_enter(
        tmp_path,
        OutputDir=str(tmp_path / "out"),
        server_log=STARTUP_LOG,
        server_log_argument=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "openjd_env: COMFYUI_PORT=" in result.stdout
    assert not comfyui_lines(result.stdout)
    assert not (tmp_path / "comfyui_server_log.py").exists()


def test_issue18_enter_shows_only_the_log_of_comfyui_on_its_port(tmp_path):
    """comfy logs falls back to another log, such as ComfyUI-Manager's comfyui.log, when it
    finds none for the port."""
    result, _ = run_enter(
        tmp_path,
        OutputDir=str(tmp_path / "out"),
        server_log=b"another server's log\n",
        log_source="fallback_unsuffixed",
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "another server's log" not in result.stdout
    assert "comfy logs didn't say where the log of ComfyUI on port" in result.stdout
    assert not (tmp_path / "comfyui-server-log.json").exists()


def stop_comfyui(tmp_path: Path) -> None:
    """Stops the stand-in ComfyUI that run_enter(comfyui=...) started, if it's still running."""
    pid = tmp_path / "comfyui.pid"
    if pid.exists():
        try:
            os.kill(int(pid.read_text()), signal.SIGTERM)
        except OSError:
            pass


def serving(port: int) -> bool:
    """Whether ComfyUI still takes connections on its port."""
    try:
        socket.create_connection(("127.0.0.1", port), timeout=5).close()
        return True
    except OSError:
        return False


def comfyui_port(entered: subprocess.CompletedProcess) -> int:
    """The port of the ComfyUI that the Enter script started, which it gives the session's tasks."""
    found = re.search(r"^openjd_env: COMFYUI_PORT=(\d+)$", entered.stdout, re.MULTILINE)
    assert found, entered.stdout + entered.stderr
    return int(found[1])


def comfyuis_custom_nodes(args: list[str]) -> argparse.Namespace:
    """The launch's custom node options, as ComfyUI's parser reads them (cli_args.py:220-221)."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--disable-all-custom-nodes", action="store_true")
    parser.add_argument("--whitelist-custom-nodes", type=str, nargs="+", default=[])
    parsed, _ = parser.parse_known_args(args[args.index("--") + 1 :])
    return parsed


def test_issue24_enter_puts_the_prompt_worker_watch_in_comfyuis_custom_nodes(tmp_path):
    """ComfyUI loads its base directory's custom_nodes before the packs' folders, and all of them
    before it starts its prompt worker."""
    result, args = run_enter(tmp_path, OutputDir=str(tmp_path / "out"))
    assert result.returncode == 0, result.stdout + result.stderr
    custom_nodes = Path(args[args.index("--base-directory") + 1], "custom_nodes")
    assert (custom_nodes / WATCH).read_text(encoding="utf-8") == watch_source()
    # ComfyUI loads every custom node, the watch too, so the launch is as it was.
    assert comfyuis_custom_nodes(args).whitelist_custom_nodes == []


@pytest.mark.parametrize(
    ("extra_args", "allowed"),
    [
        ("--disable-all-custom-nodes", [WATCH]),
        (
            "--disable-all-custom-nodes --whitelist-custom-nodes ComfyUI_essentials rgthree-comfy",
            [WATCH, "ComfyUI_essentials", "rgthree-comfy"],
        ),
        (
            "--whitelist-custom-nodes=ComfyUI_essentials --lowvram --disable-all",
            [WATCH, "ComfyUI_essentials"],
        ),
        # Without --disable-all-custom-nodes, --whitelist-custom-nodes does nothing, and the
        # watch loads.
        ("--whitelist-custom-nodes ComfyUI_essentials", ["ComfyUI_essentials"]),
    ],
)
def test_issue24_comfyui_loads_the_watch_when_the_extra_arguments_disable_custom_nodes(
    tmp_path, extra_args, allowed
):
    """With --disable-all-custom-nodes, ComfyUI loads only the custom nodes that its last
    --whitelist-custom-nodes names, by their names in a custom_nodes folder."""
    result, args = run_enter(tmp_path, OutputDir=str(tmp_path / "out"), ComfyUIArgs=extra_args)
    assert result.returncode == 0, result.stdout + result.stderr
    parsed = comfyuis_custom_nodes(args)
    assert parsed.disable_all_custom_nodes == ("--disable-all" in extra_args)
    assert parsed.whitelist_custom_nodes == allowed
    # The extra arguments are passed as they are.
    start = args.index("--") + 1
    assert args[start : start + len(shlex.split(extra_args))] == shlex.split(extra_args)


def test_issue24_enter_runs_without_the_watch_from_an_older_template(tmp_path):
    """A custom job template made from one before the watch passes the Enter script only the
    CheckRequirements and ServerLog files."""
    result, args = run_enter(
        tmp_path,
        OutputDir=str(tmp_path / "out"),
        ComfyUIArgs="--disable-all-custom-nodes",
        watch_argument=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert not (tmp_path / "comfyui" / "custom_nodes" / WATCH).exists()
    assert comfyuis_custom_nodes(args).whitelist_custom_nodes == []


def test_issue24_a_dead_prompt_worker_fails_the_task_before_the_workflow_timeout(tmp_path):
    """
    essentials' rembg calls sys.exit(1) in a node when it can't import onnxruntime, which ends
    ComfyUI's prompt worker. The Enter script launches the stand-in ComfyUI, which loads the watch
    from where the script put it. The task's comfy run waits as comfy-cli does, until ComfyUI
    answers or closes the connection, and at most the Workflow Timeout. Then the session's Exit
    script finds that ComfyUI has already stopped.
    """
    try:
        entered, _ = run_enter(tmp_path, OutputDir=str(tmp_path / "out"), comfyui="exit")
        assert entered.returncode == 0, entered.stdout + entered.stderr
        port = comfyui_port(entered)
        started = time.monotonic()
        code, output, _ = run_task(
            tmp_path, _prompt("fox"), mode="server", port=port, workflow_timeout=20
        )
        took = time.monotonic() - started
        # ComfyUI has stopped, so the worker's GPU is free.
        stopped = not serving(port)
        # comfy stop would find nothing listening on the port, and fail, as comfy-cli does.
        exited = run_exit(
            tmp_path, 1, port=port, stop_output=f"Nothing is listening on port {port}."
        )
    finally:
        stop_comfyui(tmp_path)
    assert exited.returncode == 0, exited.stdout + exited.stderr
    assert "ComfyUI had already stopped." in exited.stdout.splitlines()
    assert "Nothing is listening" not in exited.stdout
    assert not (tmp_path / COMFYUI_LOG.with_name(f"comfyui_{port}.log")).exists()
    assert code == 1, output
    assert took < 10, f"The task waited {took:.0f} s for a prompt that couldn't run."
    assert "didn't finish within the Workflow Timeout" not in output, output
    assert stopped
    # Why, in ComfyUI's log, above the task's failure.
    shown = comfyui_lines(output)
    assert NO_ONNXRUNTIME in shown, output
    assert STOPPED + "SystemExit: 1" in shown, output
    assert shown[-1] == "SystemExit: 1", output
    assert output.index(STOPPED) < output.index("openjd_fail: comfy run failed: ws_disconnected")
    assert_bounded_diagnostics(output, failures=1)


@pytest.mark.parametrize("pack", [None, "exit"])
def test_issue24_comfyui_runs_the_sessions_tasks_while_its_prompt_worker_runs(tmp_path, pack):
    """The watch leaves ComfyUI running for each workflow that its prompt worker runs, and when a
    pack's thread calls sys.exit(1) as ComfyUI loads the pack."""
    packs = None
    if pack is not None:
        packs = tmp_path / "packs"
        packs.mkdir()
        (packs / "a_pack.py").write_text(PACKS[pack], encoding="utf-8")
    try:
        entered, _ = run_enter(
            tmp_path, OutputDir=str(tmp_path / "out"), comfyui="ok", comfyui_packs=packs
        )
        assert entered.returncode == 0, entered.stdout + entered.stderr
        port = comfyui_port(entered)
        outputs = []
        for name in ("first.png", "second.png"):
            code, output, _ = run_task(
                tmp_path, _prompt("fox"), mode="server", port=port, output_name=name
            )
            assert code == 0, output
            outputs.append(output)
        still_serving = serving(port)
    finally:
        stop_comfyui(tmp_path)
    assert still_serving
    for output in outputs:
        assert "comfyui: Prompt executed in 0.01 seconds" in output, output
        assert "Finished the workflow" in output
        assert STOPPED not in output
    if pack is not None:
        assert "comfyui: Deadline test: the pack's thread Thread-1 (watch_the_pack) ends" in (
            entered.stdout
        )
    assert STOPPED not in entered.stdout


@pytest.mark.parametrize(
    "extra_args",
    [
        "--disable-all-custom-nodes --whitelist-custom-nodes",
        "--disable-all-custom-nodes=yes",
        # An ambiguous option, which older Pythons' argparse refuses by exiting.
        "--disable-all-custom-nodes --=x",
    ],
)
def test_issue24_extra_arguments_that_comfyui_refuses_are_passed_as_they_are(tmp_path, extra_args):
    """ComfyUI refuses them as it starts, and logs why, as before."""
    result, args = run_enter(tmp_path, OutputDir=str(tmp_path / "out"), ComfyUIArgs=extra_args)
    assert result.returncode == 0, result.stdout + result.stderr
    start = args.index("--") + 1
    assert args[start : start + len(extra_args.split())] == extra_args.split()
    assert args.count("--whitelist-custom-nodes") == extra_args.count("--whitelist-custom-nodes")


@pytest.mark.parametrize(
    "extra_args",
    [
        *(
            f"--disable-all-custom-nodes --whitelist-custom-nodes={option}"
            for option in (
                "--enable-cors-header",
                "--enable-manager",
                "--extra-model-paths-config=/shared/other.yaml",
                "--front-end-root=/shared/site",
                "--listen",
            )
        ),
        # Without --disable-all-custom-nodes, nothing is passed on, but the rule is the same.
        "--whitelist-custom-nodes=--listen",
    ],
)
def test_issue24_a_custom_node_name_cant_be_an_option(tmp_path, extra_args):
    """
    With "=", --whitelist-custom-nodes takes a name that starts with "-". The launcher passes each
    name on as an argument of its own, where ComfyUI would read it as an option that the refused
    options' check never saw: --whitelist-custom-nodes=--listen would serve ComfyUI on every
    interface. So the Enter script refuses it, and doesn't start ComfyUI.
    """
    result, args = run_enter(tmp_path, OutputDir=str(tmp_path / "out"), ComfyUIArgs=extra_args)
    assert result.returncode == 1, result.stdout + result.stderr
    assert (
        "openjd_fail: Invalid Extra ComfyUI Arguments: a custom node that "
        "--whitelist-custom-nodes names can't start with '-'"
    ) in result.stdout.splitlines()
    assert args == []


def test_issue24_the_templates_values_come_after_the_watchs_custom_nodes(tmp_path):
    """The watch's --whitelist-custom-nodes passes on the names that the extra arguments give,
    so the template's required values come after it, last, as ComfyUI's parser uses an option's
    last value."""
    output = str(tmp_path / "out")
    result, args = run_enter(
        tmp_path,
        OutputDir=output,
        ComfyUIArgs=(
            "--disable-all-custom-nodes --whitelist-custom-nodes ComfyUI_essentials "
            "--listen 0.0.0.0 --port 1234 --output-directory /other --base-directory /other"
        ),
    )
    assert result.returncode == 0, result.stdout + result.stderr
    # As ComfyUI's parser reads them (cli_args.py), past the options it has that these don't.
    parser = argparse.ArgumentParser()
    parser.add_argument("--listen", nargs="?", const="0.0.0.0,::")
    parser.add_argument("--port", type=int)
    parser.add_argument("--base-directory")
    parser.add_argument("--input-directory")
    parser.add_argument("--output-directory")
    parser.add_argument("--log-stdout", action="store_true")
    parser.add_argument("--disable-all-custom-nodes", action="store_true")
    parser.add_argument("--whitelist-custom-nodes", nargs="+", default=[])
    tail = args[args.index("--") + 1 :]
    parsed, _ = parser.parse_known_args(tail)
    assert parsed.listen == "127.0.0.1"
    assert parsed.port == comfyui_port(result) != 1234
    assert Path(parsed.base_directory) == tmp_path / "comfyui"
    assert Path(parsed.input_directory) == tmp_path / "comfyui" / "input"
    assert parsed.output_directory == output
    assert parsed.log_stdout
    assert parsed.whitelist_custom_nodes == [WATCH, "ComfyUI_essentials"]
    last = len(tail) - 1 - tail[::-1].index("--whitelist-custom-nodes")
    assert tail[last:] == [
        "--whitelist-custom-nodes",
        WATCH,
        "ComfyUI_essentials",
        "--listen",
        "127.0.0.1",
        "--port",
        str(parsed.port),
        "--base-directory",
        parsed.base_directory,
        "--input-directory",
        parsed.input_directory,
        "--output-directory",
        output,
        "--log-stdout",
    ]


def test_issue24_exit_succeeds_when_comfyui_has_already_stopped(tmp_path):
    """The watch stops ComfyUI when its prompt worker stops, and then nothing listens on its port.
    comfy stop would say so, and fail, so the Exit script doesn't run it. It shows the rest of
    ComfyUI's log, removes it, and succeeds."""
    with socket.create_server(("127.0.0.1", 0)) as was_comfyui:
        port = was_comfyui.getsockname()[1]
    log = comfyui_log(tmp_path, b"shown by the last task\n", port=port)
    with log.open("ab") as f:
        f.write(STOPPED.encode() + b"SystemExit: 1\n")
    result = run_exit(tmp_path, 1, port=port, stop_output=f"Nothing is listening on port {port}.")
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.splitlines() == [
        "comfyui: " + STOPPED + "SystemExit: 1",
        "ComfyUI had already stopped.",
    ]
    assert not log.exists()


def test_issue24_exit_fails_when_comfy_stop_fails_after_comfyui_closes_its_port(tmp_path):
    """
    comfy stop can stop ComfyUI's server, which closes its port, and still fail, such as with
    comfy-cli's stop_failed when a child process of ComfyUI's outlives it. ComfyUI might still be
    running, then, so the Exit script fails, and keeps the log, as before the watch.
    """
    comfyui = socket.create_server(("127.0.0.1", 0))
    port = comfyui.getsockname()[1]

    def serve() -> None:
        """Takes connections on ComfyUI's port until comfy stop says "stop", then closes it, and
        only then the connection, so comfy stop finds the port closed."""
        while True:
            try:
                connection, _ = comfyui.accept()
            except OSError:
                return
            with connection:
                try:
                    stop = connection.recv(4) == b"stop"
                except OSError:
                    stop = False
                if stop:
                    comfyui.close()
                    return

    server = threading.Thread(target=serve, daemon=True)
    server.start()
    # The stand-in comfy stop's: ComfyUI's server stops, and closes its port.
    stop_server = (
        "import socket, sys\n"
        "connection = socket.create_connection(('127.0.0.1', int(sys.argv[1])))\n"
        "connection.sendall(b'stop')\n"
        "try:\n"
        "    connection.recv(1)\n"
        "except OSError:\n"
        "    pass\n"
    )
    try:
        log = comfyui_log(tmp_path, b"shown by the last task\n", port=port)
        with log.open("ab") as f:
            f.write(b"after the last task\n")
        result = run_exit(
            tmp_path,
            1,
            port=port,
            stop_output=f"Failed to stop pid 4242 on port {port}.",
            stop_command=f"python -c {shlex.quote(stop_server)} {port}",
        )
        server.join(10)
    finally:
        comfyui.close()
    assert not server.is_alive()
    assert result.returncode == 1, result.stdout + result.stderr
    assert result.stdout.splitlines() == [
        "comfyui: after the last task",
        f"comfy: Failed to stop pid 4242 on port {port}.",
    ]
    assert log.exists()


def test_issue11_enter_makes_comfyuis_models_folder_in_the_session(tmp_path):
    """ComfyUI's models folder is its base directory's models (folder_paths.py:23), which ComfyUI
    doesn't make. The base directory is in the session's folder, which the worker deletes."""
    result, args = run_enter(tmp_path, OutputDir=str(tmp_path / "out"))
    assert result.returncode == 0, result.stdout + result.stderr
    base = Path(args[args.index("--base-directory") + 1])
    assert base.parent == tmp_path
    assert (base / "models").is_dir()
    # Only the folder. ComfyUI's model folders in it stay missing, as in any new base directory,
    # and no pack's folder is made for it, so the next test shows that a pack can make its own.
    assert list((base / "models").iterdir()) == []


def test_issue11_a_node_makes_a_folder_in_comfyuis_models_folder(tmp_path):
    """
    AdvancedLivePortrait's nodes make models/liveportrait with os.mkdir, without its parents, and
    download their models into it. The stand-in ComfyUI's node does the same, in the base
    directory that the Enter script launched it with.
    """
    try:
        entered, _ = run_enter(tmp_path, OutputDir=str(tmp_path / "out"), comfyui="models")
        assert entered.returncode == 0, entered.stdout + entered.stderr
        code, output, _ = run_task(
            tmp_path, _prompt("fox"), mode="server", port=comfyui_port(entered)
        )
    finally:
        stop_comfyui(tmp_path)
    assert code == 0, output
    assert "comfyui: Prompt executed in 0.01 seconds" in output, output
    assert (tmp_path / "comfyui" / "models" / "liveportrait" / DOWNLOADED).is_file()


def test_issue11_a_node_that_fails_fails_the_task_with_comfy_runs_execution_error(tmp_path):
    """Without the models folder, the previous test's node raises FileNotFoundError, which ComfyUI
    catches: the prompt fails, ComfyUI runs on, and comfy run fails with execution_error."""
    try:
        entered, _ = run_enter(tmp_path, OutputDir=str(tmp_path / "out"), comfyui="error")
        assert entered.returncode == 0, entered.stdout + entered.stderr
        port = comfyui_port(entered)
        code, output, _ = run_task(tmp_path, _prompt("fox"), mode="server", port=port)
        still_serving = serving(port)
    finally:
        stop_comfyui(tmp_path)
    assert code == 1, output
    assert "comfy run failed: execution_error" in output, output
    assert "comfyui: !!! Exception during processing !!! Deadline test: a node's error" in output
    assert "ws_disconnected" not in output, output
    assert STOPPED not in output, output
    assert still_serving
    assert_bounded_diagnostics(output, failures=1)
