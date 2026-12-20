# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
"""
Tests for the /deadline routes. ComfyUI's `server` and `folder_paths` modules are replaced with
stubs, and a fake `deadline` CLI and a fake bridge.py stand in for the Deadline Cloud tools.
"""

import asyncio
import copy
import functools
import importlib
import json
import os
import platform
import re
import shlex
import sys
import textwrap
import time
import types
from pathlib import Path
from typing import Any

import pytest
import yaml
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

import deadline.comfyui_submitter.get_local_assets as local_assets
from deadline.comfyui_submitter import submit
from deadline.comfyui_submitter.prompt_check import check_prompt

pytestmark = pytest.mark.skipif(os.name == "nt", reason="The fake CLI is a POSIX shell script")

WORKFLOW = {
    "3": {"class_type": "KSampler", "inputs": {"seed": 5, "model": ["4", 0]}},
    "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "m.safetensors"}},
    "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": "comfyui"}},
}


class FakePromptServer:
    instance: "FakePromptServer"

    def __init__(self):
        self.routes = web.RouteTableDef()
        self.events: list[tuple[str, dict]] = []
        # The client each event went to, or None for every client.
        self.sids: list[str | None] = []
        # What ComfyUI calls with each queued prompt's request.
        self.prompt_handlers: list = []

    def add_on_prompt_handler(self, handler):
        self.prompt_handlers.append(handler)

    def send_sync(self, event, data, sid=None):
        self.events.append((event, data))
        self.sids.append(sid)


@pytest.fixture
def comfy(monkeypatch, tmp_path):
    prompt_server = FakePromptServer()
    FakePromptServer.instance = prompt_server
    monkeypatch.setitem(sys.modules, "server", types.SimpleNamespace(PromptServer=FakePromptServer))
    monkeypatch.setitem(
        sys.modules,
        "folder_paths",
        types.SimpleNamespace(
            get_user_directory=lambda: str(tmp_path / "user"),
            get_output_directory=lambda: str(tmp_path / "output"),
            get_input_directory=lambda: str(tmp_path / "input"),
            get_temp_directory=lambda: str(tmp_path / "temp"),
            models_dir=str(tmp_path / "models"),
            folder_names_and_paths={
                "checkpoints": ([str(tmp_path / "models" / "checkpoints")], {".safetensors"}),
                "vae": ([str(tmp_path / "models" / "vae")], {".safetensors"}),
                "loras": ([str(tmp_path / "models" / "loras")], {".safetensors"}),
            },
        ),
    )
    # No ComfyUI version, so jobs keep the template's Conda Packages unless a test sets COMFY_SPEC.
    monkeypatch.setitem(sys.modules, "comfyui_version", None)
    monkeypatch.delitem(sys.modules, "deadline.comfyui_submitter.routes", raising=False)
    routes = importlib.import_module("deadline.comfyui_submitter.routes")
    # Tests read the bundle after submitting, so it's kept. test_submitted_bundles_are_deleted
    # covers deleting it.
    remove_bundle = routes._remove_bundle
    monkeypatch.setattr(routes, "_remove_bundle", lambda bundle_dir: None)
    for var in (
        submit.TEMPLATE_ENV_VAR,
        submit.CONDA_CHANNELS_ENV_VAR,
    ):
        monkeypatch.delenv(var, raising=False)
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"conda_channels": "s3://bucket/Conda/Default conda-forge"}))
    monkeypatch.setenv(submit.CONFIG_ENV_VAR, str(config))
    return types.SimpleNamespace(
        routes=routes, server=prompt_server, tmp_path=tmp_path, remove_bundle=remove_bundle
    )


def fake_cli(
    monkeypatch,
    tmp_path: Path,
    stdout: str,
    exit_code: int = 0,
    stderr: str = "",
    version: str = "0.61.0",
    stderr_noise: int = 0,
) -> Path:
    args_file = tmp_path / "cli-args.json"
    script = tmp_path / "fake_deadline.py"
    script.write_text(textwrap.dedent(f"""\
            import json, sys
            if sys.argv[1:] == ["--version"]:
                print("deadline, version {version}")
                sys.exit(0)
            json.dump(sys.argv[1:], open({str(args_file)!r}, "w"))
            sys.stderr.write("x" * {stderr_noise})
            sys.stderr.flush()
            print({stdout!r})
            print({stderr!r}, file=sys.stderr)
            sys.exit({exit_code})
            """))
    # A shell wrapper rather than a shebang, which breaks when the interpreter path has spaces.
    cli = tmp_path / "deadline"
    cli.write_text(
        f'#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(script))} "$@"\n'
    )
    cli.chmod(0o755)
    monkeypatch.setenv(submit.CLI_ENV_VAR, str(cli))
    return args_file


async def post(comfy, body, remote="127.0.0.1", content_type="application/json"):
    @web.middleware
    async def set_remote(request, handler):
        return await handler(request.clone(remote=remote))

    app = web.Application(middlewares=[set_remote])
    app.add_routes(comfy.server.routes)
    async with TestClient(TestServer(app)) as client:
        if isinstance(body, dict):
            body = {"farmId": "farm-1", "queueId": "queue-1", "clientId": "tab-1", **body}
        data = json.dumps(body) if not isinstance(body, str) else body
        response = await client.post(
            "/deadline/jobs", data=data, headers={"Content-Type": content_type}
        )
        result = response.status, await response.json()
        await asyncio.gather(*comfy.routes._watchers)
        return result


def run(coro):
    return asyncio.run(coro)


def fake_tools(monkeypatch, tmp_path: Path) -> Path:
    """A fake CLI and bridge.py, where submitting creates job-1. Returns the bridge's requests."""
    fake_cli(monkeypatch, tmp_path, "")
    return fake_bridge(monkeypatch, tmp_path, {"submit": [result({"jobId": "job-1"})]})


def sent_parameters(requests: Path) -> dict[str, str]:
    return bridge_requests(requests)[0]["request"]["parameters"]


def test_jobs_fills_in_the_workflow_parameters(comfy, monkeypatch):
    requests = fake_tools(monkeypatch, comfy.tmp_path)

    status, body = run(post(comfy, {"workflow": WORKFLOW, "name": "portrait.json"}))

    assert status == 202
    bundle_dir = Path(body["job_bundle"])
    assert bundle_dir.parent == comfy.tmp_path / "user" / "deadline_submissions"
    assert bundle_dir.name.endswith("_portrait")
    assert (bundle_dir / "template.yaml").read_text() == submit.JOB_TEMPLATE.read_text()
    workflow_file = Path(body["workflow_file"])
    assert workflow_file == bundle_dir / "portrait_api.json"
    assert json.loads(workflow_file.read_text()) == WORKFLOW

    request = bridge_requests(requests)[0]["request"]
    assert request["bundleDir"] == str(bundle_dir)
    assert request["settings"]["name"] == "ComfyUI - portrait"
    parameters = request["parameters"]
    assert parameters["WorkflowFile"] == str(workflow_file)
    assert parameters["OutputDir"] == str(comfy.tmp_path / "output")
    assert parameters["InputDir"] == str(comfy.tmp_path / "input")


def test_jobs_reports_an_unreadable_job_template(comfy, monkeypatch):
    template = comfy.tmp_path / "studio.yaml"
    template.write_text("steps: [\n  unclosed\n")
    monkeypatch.setenv(submit.TEMPLATE_ENV_VAR, str(template))
    fake_tools(monkeypatch, comfy.tmp_path)
    status, body = run(post(comfy, {"workflow": WORKFLOW}))
    assert status == 400
    assert "Couldn't read the job template" in body["error"]


def test_jobs_rejects_old_cli(comfy, monkeypatch):
    args_file = fake_cli(monkeypatch, comfy.tmp_path, "", version="0.60.3")
    status, body = run(post(comfy, {"workflow": WORKFLOW}))
    assert status == 400
    assert "version 0.60.3" in body["error"]
    assert "0.61.0" in body["error"]
    assert not args_file.exists()
    # A rejected version isn't cached, so an upgrade takes effect without restarting ComfyUI.
    assert comfy.routes._cli_versions == {}


def test_jobs_caches_cli_version(comfy, monkeypatch):
    fake_tools(monkeypatch, comfy.tmp_path)
    run(post(comfy, {"workflow": WORKFLOW}))
    assert list(comfy.routes._cli_versions.values()) == ["deadline, version 0.61.0\n"]


def test_jobs_rejects_remote_clients(comfy, monkeypatch):
    fake_tools(monkeypatch, comfy.tmp_path)
    status, body = run(post(comfy, {"workflow": WORKFLOW}, remote="10.0.0.5"))
    assert status == 403
    assert "only accepts requests" in body["error"]


@pytest.mark.parametrize(
    ("remote", "headers", "status"),
    [
        ("127.0.0.1", {}, 200),
        ("::1", {}, 200),
        ("10.0.0.5", {}, 403),
        # A reverse proxy on this machine connects from loopback on behalf of other browsers.
        ("127.0.0.1", {"X-Forwarded-For": "10.0.0.5"}, 403),
        ("127.0.0.1", {"Forwarded": "for=10.0.0.5"}, 403),
        ("127.0.0.1", {"X-Real-IP": "10.0.0.5"}, 403),
        ("127.0.0.1", {"X-Forwarded-Host": "comfy.example"}, 403),
        ("127.0.0.1", {"X-Forwarded-Proto": "https"}, 403),
        ("127.0.0.1", {"Via": "1.1 proxy"}, 403),
        ("127.0.0.1", {"CF-Connecting-IP": "10.0.0.5"}, 403),
        ("127.0.0.1", {"True-Client-IP": "10.0.0.5"}, 403),
        ("127.0.0.1", {"X-Client-IP": "10.0.0.5"}, 403),
        # Another website's page, in a browser on this machine, when CORS is turned on.
        ("127.0.0.1", {"Sec-Fetch-Site": "cross-site"}, 403),
        ("127.0.0.1", {"Sec-Fetch-Site": "same-origin"}, 200),
        # A page on another port of this machine, such as a dev server, is "same-site".
        ("127.0.0.1", {"Sec-Fetch-Site": "same-site"}, 403),
        # Typed into the address bar or sent by a tool, not by another page.
        ("127.0.0.1", {"Sec-Fetch-Site": "none"}, 200),
        ("127.0.0.1", {"Host": "localhost:8188"}, 200),
        ("::1", {"Host": "[::1]:8188"}, 200),
        # A website that points its own name at 127.0.0.1 (DNS rebinding) is same-origin.
        (
            "127.0.0.1",
            {"Host": "attacker.example:8188", "Sec-Fetch-Site": "same-origin"},
            403,
        ),
        ("127.0.0.1", {"Host": "attacker.example:8188"}, 403),
        # These can be resolved through DNS, so a website can point them at this machine.
        ("127.0.0.1", {"Host": "comfy.localhost:8188"}, 403),
        ("127.0.0.1", {"Host": "localhost.:8188"}, 403),
        ("127.0.0.1", {"Host": "LOCALHOST:8188"}, 200),
        ("127.0.0.1", {"Host": "[invalid]:8188"}, 403),
        ("127.0.0.1", {"Host": "user@localhost:8188"}, 403),
        ("127.0.0.1", {"Host": "localhost:invalid"}, 403),
        ("127.0.0.1", {"Host": "localhost:65536"}, 403),
    ],
)
@pytest.mark.parametrize("path", ["/deadline/plan", "/deadline/jobs/cancel"])
def test_routes_only_answer_allowed_browsers(comfy, path, remote, headers, status):
    body = {"workflow": WORKFLOW, "submissionId": "a" * 32}
    got, response = run(call(comfy, path, body, remote=remote, headers=headers))
    if status == 403:
        assert got == 403
        assert any(text in response["error"] for text in ("websites", "only accepts"))
    else:
        # Cancel answers 404 for a submission that isn't running, past the access check.
        assert got == (200 if path == "/deadline/plan" else 404)


@pytest.mark.parametrize(
    ("origin", "host", "status"),
    [
        ("http://localhost:8188", "localhost:8188", 200),
        ("http://LOCALHOST:8188", "localhost:8188", 200),
        ("http://localhost", "localhost:80", 200),
        ("http://[::1]:8188", "[::1]:8188", 200),
        ("http://attacker.example:8188", "localhost:8188", 403),
        ("http://localhost:8000", "localhost:8188", 403),
        ("https://localhost:8188", "localhost:8188", 403),
        ("http://127.0.0.1:8188", "localhost:8188", 403),
        ("null", "localhost:8188", 403),
        ("", "localhost:8188", 403),
        ("not a URL", "localhost:8188", 403),
        ("http://[invalid]:8188", "localhost:8188", 403),
        ("http://localhost:invalid", "localhost:8188", 403),
        ("http://user@localhost:8188", "localhost:8188", 403),
        ("http://localhost:8188/path", "localhost:8188", 403),
        ("http://localhost:8188?query=value", "localhost:8188", 403),
        ("http://localhost:8188#fragment", "localhost:8188", 403),
        ("http://localhost:8188 http://attacker.example", "localhost:8188", 403),
    ],
)
@pytest.mark.parametrize("fetch_site", [None, "same-origin", "none"])
@pytest.mark.parametrize("path", ["/deadline/plan", "/deadline/jobs/cancel"])
def test_routes_check_origin_even_without_fetch_metadata(
    comfy, path, origin, host, status, fetch_site
):
    headers = {"Host": host, "Origin": origin}
    if fetch_site is not None:
        headers["Sec-Fetch-Site"] = fetch_site
    got, response = run(
        call(comfy, path, {"workflow": WORKFLOW, "submissionId": "a" * 32}, headers=headers)
    )
    if status == 403:
        assert got == 403
        assert "websites" in response["error"]
    else:
        assert got == (200 if path == "/deadline/plan" else 404)


@pytest.mark.parametrize("fetch_site", [None, "same-origin", "none"])
@pytest.mark.parametrize(
    "path",
    [
        "/deadline/plan",
        "/deadline/bundle",
        "/deadline/jobs",
        "/deadline/jobs/confirm",
        "/deadline/jobs/cancel",
        "/deadline/cloud/farms",
        "/deadline/choose",
    ],
)
def test_routes_reject_other_origins_with_a_local_host(comfy, path, fetch_site):
    # A local proxy can rewrite Host and omit forwarding headers while preserving Origin.
    headers = {"Host": "127.0.0.1:8188", "Origin": "http://other.example"}
    if fetch_site is not None:
        headers["Sec-Fetch-Site"] = fetch_site
    status, response = run(
        call(
            comfy,
            path,
            {"workflow": WORKFLOW, "submissionId": "a" * 32},
            remote="127.0.0.1",
            headers=headers,
        )
    )
    assert status == 403
    assert "websites" in response["error"]


def test_routes_reject_multiple_origins(comfy):
    status, response = run(
        call(
            comfy,
            "/deadline/plan",
            {"workflow": WORKFLOW},
            headers=[
                ("Host", "localhost:8188"),
                ("Origin", "http://localhost:8188"),
                ("Origin", "http://attacker.example"),
            ],
        )
    )
    assert status == 403
    assert "websites" in response["error"]


@pytest.mark.parametrize(
    "values",
    [
        ("same-origin", "cross-site"),
        ("cross-site", "same-origin"),
        ("none", "same-origin"),
        ("same-origin", "same-origin"),
    ],
)
def test_routes_reject_duplicate_fetch_metadata(comfy, values):
    status, response = run(
        call(
            comfy,
            "/deadline/plan",
            {"workflow": WORKFLOW},
            headers=[("Sec-Fetch-Site", value) for value in values],
        )
    )
    assert status == 403
    assert "websites" in response["error"]


@pytest.mark.parametrize(
    ("host", "target_host", "status"),
    [
        ("localhost:8188", "localhost:8188", 200),
        ("LOCALHOST:8188", "localhost:8188", 200),
        ("other.example:8188", "localhost:8188", 403),
        ("localhost:8188", "other.example:8188", 403),
        ("localhost:8188", "127.0.0.1:8188", 403),
        ("user@localhost:8188", "localhost:8188", 403),
        (None, "localhost:8188", 403),
    ],
)
def test_routes_validate_host_with_an_absolute_request_target(comfy, host, target_host, status):
    """The URL's authority cannot hide a different or malformed Host header."""

    async def request():
        app = web.Application()
        app.add_routes(comfy.server.routes)
        async with TestServer(app) as server:
            reader, writer = await asyncio.open_connection(server.host, server.port)
            body = json.dumps({"workflow": WORKFLOW}).encode()
            version = "1.0" if host is None else "1.1"
            host_header = "" if host is None else f"Host: {host}\r\n"
            headers = (
                f"POST http://{target_host}/deadline/plan HTTP/{version}\r\n"
                f"{host_header}"
                "Content-Type: application/json\r\n"
                f"Content-Length: {len(body)}\r\n"
                "Connection: close\r\n\r\n"
            ).encode()
            try:
                writer.write(headers + body)
                await writer.drain()
                response = await asyncio.wait_for(reader.read(), 5)
            finally:
                writer.close()
                await writer.wait_closed()
            header_block, _, response_body = response.partition(b"\r\n\r\n")
            return int(header_block.split()[1]), json.loads(response_body)

    got, response = run(request())
    assert got == status
    if status == 403:
        assert "only accepts requests addressed" in response["error"]


def test_jobs_requires_json(comfy, monkeypatch):
    fake_tools(monkeypatch, comfy.tmp_path)
    status, _ = run(post(comfy, {"workflow": WORKFLOW}, content_type="text/plain"))
    assert status == 415


def test_jobs_rejects_invalid_json(comfy, monkeypatch):
    fake_tools(monkeypatch, comfy.tmp_path)
    status, body = run(post(comfy, "{not json"))
    assert status == 400
    assert "valid JSON" in body["error"]


def test_jobs_rejects_ui_format_workflow(comfy, monkeypatch):
    fake_tools(monkeypatch, comfy.tmp_path)
    status, body = run(post(comfy, {"workflow": {"nodes": [], "links": []}}))
    assert status == 400
    assert "UI format" in body["error"]


def test_jobs_reports_missing_cli(comfy, monkeypatch):
    monkeypatch.delenv(submit.CLI_ENV_VAR, raising=False)
    monkeypatch.setenv("PATH", str(comfy.tmp_path))
    status, body = run(post(comfy, {"workflow": WORKFLOW}))
    assert status == 400
    assert f'"deadline[gui]{submit.CLI_VERSION_RANGE}"' in body["error"]


def test_jobs_rejects_a_body_that_isnt_an_object(comfy, monkeypatch):
    status, body = run(post(comfy, "[1]"))
    assert (status, body) == (400, {"error": "The request body isn't a JSON object."})


def test_jobs_attaches_the_folders_the_workflow_loads(comfy, monkeypatch):
    """A folder loader's folder is attached as the images in it, not as the whole folder."""
    cats = comfy.tmp_path / "input" / "cats"
    cats.mkdir(parents=True)
    for name in ("a.png", "b.png"):
        (cats / name).write_text("png")
    workflow = {
        **WORKFLOW,
        "2": {"class_type": "LoadImageDataSetFromFolder", "inputs": {"folder": "cats"}},
    }
    fake_tools(monkeypatch, comfy.tmp_path)
    _, body = run(post(comfy, {"workflow": workflow}))
    references = yaml.safe_load((Path(body["job_bundle"]) / "asset_references.yaml").read_text())
    inputs = references["assetReferences"]["inputs"]
    assert {str(cats / "a.png"), str(cats / "b.png")} <= set(inputs["filenames"])
    assert inputs["directories"] == []


def fake_bridge(monkeypatch, tmp_path: Path, responses: dict) -> Path:
    """
    Stands in for the CLI's Python running bridge.py. Each command prints its lines from
    responses, and "confirm" waits for an answer on stdin. The requests are saved to a file.
    """
    requests = tmp_path / "bridge-requests.jsonl"
    script = tmp_path / "fake_bridge.py"
    script.write_text(textwrap.dedent(f"""\
            import json, sys, time
            command = sys.argv[-1]
            request = json.loads(sys.stdin.readline())
            with open({str(requests)!r}, "a") as f:
                f.write(json.dumps({{"argv": sys.argv[1:], "request": request}}) + "\\n")
            for line in {responses!r}.get(command, []):
                if line == "confirm":
                    print(json.dumps({{"event": "confirm", "message": "Upload?", "default": True}}))
                    sys.stdout.flush()
                    answer = json.loads(sys.stdin.readline())
                    if not answer["accept"]:
                        print(json.dumps({{"event": "error", "message": "Canceled"}}))
                        sys.exit(1)
                elif line == "hang":
                    time.sleep(60)
                elif line == "noisy":
                    # More than the OS pipe buffer and asyncio's read buffer hold.
                    sys.stderr.write("warning\\n" * 75000)
                    sys.stderr.flush()
                elif line == "crash":
                    print("Traceback: boom", file=sys.stderr)
                    sys.exit(1)
                else:
                    print(json.dumps(line))
                    sys.stdout.flush()
            """))
    python = tmp_path / "python"
    python.write_text(
        f'#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(script))} "$@"\n'
    )
    python.chmod(0o755)
    monkeypatch.setenv(submit.PYTHON_ENV_VAR, str(python))
    return requests


def bridge_requests(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


async def call(comfy, path, body, remote="127.0.0.1", headers=None):
    @web.middleware
    async def set_remote(request, handler):
        return await handler(request.clone(remote=remote))

    app = web.Application(middlewares=[set_remote])
    app.add_routes(comfy.server.routes)
    async with TestClient(TestServer(app)) as client:
        response = await client.post(path, json=body, headers=headers)
        result = response.status, await response.json()
        await asyncio.gather(*comfy.routes._watchers)
        return result


def result(data):
    return {"event": "result", "data": data}


async def wait_for_prompt(comfy, number=1):
    """Waits for the submission's confirmation prompt `number`, and returns what was sent for it."""
    for _ in range(200):
        prompts = [data for event, data in comfy.server.events if event == "deadline.confirm"]
        if len(prompts) >= number:
            return prompts[number - 1]
        await asyncio.sleep(0.05)
    raise AssertionError(f"Prompt {number} never arrived.")


def running_submission(comfy, monkeypatch, process, **fields):
    """Adds a running submission from the tab tab-1, as /deadline/jobs does."""
    submission = comfy.routes._Submission("fox", process, client_id="tab-1", **fields)
    monkeypatch.setitem(comfy.routes._submissions, "a" * 32, submission)
    return submission


def test_plan_lists_parameters_task_lists_and_attachments(comfy, monkeypatch):
    input_dir = comfy.tmp_path / "input"
    input_dir.mkdir()
    (input_dir / "fox.png").write_text("png")
    workflow: dict[str, Any] = copy.deepcopy(WORKFLOW)
    workflow["3"]["inputs"]["seed"] = ["10", 0]
    workflow["9"]["inputs"]["images"] = ["3", 0]
    workflow.update(
        {
            "2": {"class_type": "LoadImage", "inputs": {"image": "fox.png"}},
            "10": {"class_type": "CreateList", "inputs": {f"input{i}": i for i in range(4)}},
        }
    )
    status, body = run(call(comfy, "/deadline/plan", {"workflow": workflow, "name": "fox.json"}))
    assert status == 200
    assert body["name"] == "fox"
    assert body["template"] == "comfy_cli_job_template.yaml"
    names = [parameter["name"] for parameter in body["parameters"]]
    assert {"WorkflowFile", "OutputDir", "InputDir", "ExtraModelPathsConfig"} <= set(names)
    # The lists are task parameters, not job parameters the panel shows.
    assert not any(name.endswith("Items") for name in names)
    assert body["values"]["OutputDir"] == str(comfy.tmp_path / "output")
    assert body["values"]["InputDir"] == str(input_dir)
    assert body["queueValues"] == {"CondaChannels": "s3://bucket/Conda/Default conda-forge"}
    assert body["attachments"] == {
        "filenames": [str(input_dir / "fox.png")],
        "directories": [],
        "folders": [],
    }
    # Planning doesn't create a job bundle.
    assert not (comfy.tmp_path / "user" / "deadline_submissions").exists()


def test_plan_and_jobs_warn_about_inputs_that_arent_attached(comfy, monkeypatch):
    """An absolute path in a file input isn't attached, and the panel and the job say so."""
    elsewhere = comfy.tmp_path / "elsewhere.png"
    elsewhere.write_text("png")
    workflow = {**WORKFLOW, "5": {"class_type": "LoadImage", "inputs": {"image": str(elsewhere)}}}
    status, plan = run(call(comfy, "/deadline/plan", {"workflow": workflow}))
    assert status == 200
    assert plan["attachments"] == {"filenames": [], "directories": [], "folders": []}
    # A long path is shortened to its end in the message.
    [warning] = [warning for warning in plan["warnings"] if "elsewhere.png" in warning]
    assert "isn't attached" in warning

    fake_tools(monkeypatch, comfy.tmp_path)
    # A request without the panel's list finds the workflow's inputs itself, and warns too.
    status, body = run(call(comfy, "/deadline/jobs", {**JOB, "workflow": workflow}))
    assert status == 202
    assert warning in body["warnings"]
    # The panel sends the list it showed, with the warning, so the job doesn't repeat it.
    attachments: dict[str, list[str]] = {"filenames": [], "directories": []}
    status, body = run(
        call(comfy, "/deadline/jobs", {**JOB, "workflow": workflow, "attachments": attachments})
    )
    assert status == 202
    assert warning not in body["warnings"]


def test_plan_groups_a_folder_loaders_files_under_its_folder(comfy, monkeypatch):
    """The panel shows a folder loader's folder as one row, and filenames still has every file."""
    input_dir = comfy.tmp_path / "input"
    fox, cats, dogs = input_dir / "fox.png", input_dir / "cats", input_dir / "dogs"
    folders = {dogs: [dogs / "a.png"], cats: [cats / "a.png", cats / "b.png"]}
    assets = comfy.routes.LocalAssets(filenames=[fox, *folders[cats], *folders[dogs]])
    assets.folders = folders
    monkeypatch.setattr(comfy.routes, "_local_assets", lambda workflow: assets)
    status, plan = run(call(comfy, "/deadline/plan", {"workflow": WORKFLOW}))
    assert status == 200
    assert plan["attachments"] == {
        "filenames": [str(fox), str(cats / "a.png"), str(cats / "b.png"), str(dogs / "a.png")],
        "directories": [],
        # By folder path.
        "folders": [
            {"path": str(cats), "files": [str(cats / "a.png"), str(cats / "b.png")]},
            {"path": str(dogs), "files": [str(dogs / "a.png")]},
        ],
    }


def test_plan_reports_workflows_it_cant_submit(comfy):
    workflow = {**WORKFLOW, "10": {"inputs": {}}}
    status, body = run(call(comfy, "/deadline/plan", {"workflow": workflow}))
    assert status == 400
    assert body["error"].startswith("This ComfyUI can't convert node 10")


@pytest.mark.parametrize(
    ("node", "error"),
    [
        ({"class_type": ["KSampler"], "inputs": {}}, "Node 1 has no node type in the workflow."),
        ({"class_type": 5, "inputs": {}}, "Node 1 has no node type in the workflow."),
        ({"class_type": "", "inputs": {}}, "Node 1 has no node type in the workflow."),
        ({"class_type": "SaveImage", "inputs": "x"}, "Node 1 has inputs that aren't an object."),
        ({"class_type": "SaveImage", "inputs": [1]}, "Node 1 has inputs that aren't an object."),
    ],
)
@pytest.mark.parametrize("path", ["/deadline/plan", "/deadline/jobs"])
def test_malformed_workflows_get_a_400(comfy, monkeypatch, path, node, error):
    """Hand-made requests get a message, not a 500 from a TypeError or an AttributeError."""
    fake_tools(monkeypatch, comfy.tmp_path)
    request = {"workflow": {"1": node}, "farmId": "farm-1", "queueId": "queue-1"}
    status, body = run(call(comfy, path, request))
    assert status == 400
    assert body["error"].startswith(error)


def _list_into(meta: object) -> dict:
    """A Create List feeding a later node whose _meta is as given."""
    return {
        "1": {"class_type": "CreateList", "inputs": {"input0": "a", "input1": "b"}},
        "2": {"class_type": "SaveImage", "inputs": {"images": ["1", 0]}, "_meta": meta},
    }


@pytest.mark.parametrize(
    ("workflow", "error"),
    [
        (_list_into("Save Image"), "Node 2 has a _meta that isn't an object."),
        (_list_into(["Save Image"]), "Node 2 has a _meta that isn't an object."),
        (
            {
                "1": {
                    "class_type": "CreateList",
                    "inputs": {"input0": "a", "input" + "9" * 5000: "b"},
                }
            },
            "Create List 1 has an input numbered past 9 digits, which ComfyUI doesn't make.",
        ),
        (
            # An Arabic-Indic zero. The worker would have counted it as an item the panel didn't.
            {"1": {"class_type": "CreateList", "inputs": {"input0": "a", "input\u0660": "b"}}},
            (
                "Create List 1 has an input named input\u0660, numbered with digits that ComfyUI "
                "doesn't use."
            ),
        ),
    ],
)
@pytest.mark.parametrize("path", ["/deadline/plan", "/deadline/bundle", "/deadline/jobs"])
def test_malformed_lists_get_a_400_before_planning(comfy, monkeypatch, path, workflow, error):
    """Planning reads every node's _meta and each Create List input's number."""
    requests = fake_tools(monkeypatch, comfy.tmp_path)
    body = {**JOB, "workflow": workflow}
    status, response = run(call(comfy, path, body))
    assert (status, response["error"]) == (400, error)
    assert not requests.exists()


def test_lists_with_a_null_meta_still_plan(comfy, monkeypatch):
    fake_tools(monkeypatch, comfy.tmp_path)
    workflow = _list_into(None)
    workflow["2"]["inputs"]["filename_prefix"] = "fox"
    status, body = run(call(comfy, "/deadline/plan", {"workflow": workflow, "name": "x"}))
    assert status == 200, body
    status, body = run(call(comfy, "/deadline/bundle", {"workflow": workflow, "name": "x"}))
    assert status == 200, body
    space = _task_space(Path(body["job_bundle"]))
    assert space is not None
    [parameter] = space["taskParameterDefinitions"]
    assert parameter["range"] == [1, 2]


def test_cloud_runs_the_bridge_with_the_cli_python(comfy, monkeypatch):
    fake_cli(monkeypatch, comfy.tmp_path, "")
    farms = {"farms": [{"farmId": "farm-1", "displayName": "Render"}]}
    requests = fake_bridge(monkeypatch, comfy.tmp_path, {"farms": [result(farms)]})
    status, body = run(call(comfy, "/deadline/cloud/farms", {"region": "eu-west-2"}))
    assert (status, body) == (200, farms)
    [request] = bridge_requests(requests)
    assert request["argv"] == ["-I", str(comfy.routes.BRIDGE), "farms"]
    assert request["request"] == {"region": "eu-west-2"}


def write_dependencies(comfy, monkeypatch, python_versions: list[str] | None = None) -> Path:
    """The installer's dependencies folder, for this Python unless python_versions says otherwise."""
    dependencies = comfy.tmp_path / "dependencies"
    dependencies.mkdir()
    this_python = f"{sys.version_info.major}.{sys.version_info.minor}"
    description = {
        "python_versions": python_versions or [this_python],
        "platform": sys.platform,
        "machine": platform.machine(),
    }
    (dependencies / "bundle.json").write_text(json.dumps(description))
    monkeypatch.setattr(comfy.routes, "INSTALLED_DEPENDENCIES", dependencies)
    monkeypatch.setattr(comfy.routes, "DEPENDENCIES_DESCRIPTION", dependencies / "bundle.json")
    return dependencies


def installed_dependencies(comfy, monkeypatch, responses: dict) -> tuple[Path, Path]:
    """
    An installer's installation: the dependencies next to the extension, ComfyUI's Python running
    the fake bridge, and no Deadline Cloud CLI. Returns the dependencies and the bridge's requests.
    """
    dependencies = write_dependencies(comfy, monkeypatch)
    monkeypatch.setenv(submit.CLI_ENV_VAR, str(comfy.tmp_path / "missing-deadline"))
    requests = fake_bridge(monkeypatch, comfy.tmp_path, responses)
    monkeypatch.setattr(sys, "executable", os.environ[submit.PYTHON_ENV_VAR])
    return dependencies, requests


def test_cloud_runs_the_bridge_with_the_installed_dependencies(comfy, monkeypatch):
    farms = {"farms": [{"farmId": "farm-1", "displayName": "Render"}]}
    dependencies, requests = installed_dependencies(comfy, monkeypatch, {"farms": [result(farms)]})
    status, body = run(call(comfy, "/deadline/cloud/farms", {}))
    assert (status, body) == (200, farms)
    [request] = bridge_requests(requests)
    assert request["argv"] == [
        "-I",
        "-S",
        str(comfy.routes.BRIDGE),
        "--dependencies",
        str(dependencies),
        "farms",
    ]


def test_jobs_submits_with_the_installed_dependencies_without_the_cli(comfy, monkeypatch):
    dependencies, requests = installed_dependencies(
        comfy, monkeypatch, {"submit": [result({"jobId": "job-1"})]}
    )
    status, _ = run(call(comfy, "/deadline/jobs", JOB))
    assert status == 202
    [request] = bridge_requests(requests)
    assert request["argv"][-3:] == ["--dependencies", str(dependencies), "submit"]


def test_cloud_reports_library_errors(comfy, monkeypatch):
    fake_cli(monkeypatch, comfy.tmp_path, "")
    error = {"event": "error", "message": "The security token included in the request is expired"}
    fake_bridge(monkeypatch, comfy.tmp_path, {"farms": [error], "queues": ["crash"]})
    status, body = run(call(comfy, "/deadline/cloud/farms", {}))
    assert (status, body["error"]) == (502, error["message"])
    status, body = run(call(comfy, "/deadline/cloud/queues", {}))
    assert (status, body["error"]) == (502, "The Deadline Cloud library failed. Traceback: boom")


def test_cloud_times_out(comfy, monkeypatch):
    fake_cli(monkeypatch, comfy.tmp_path, "")
    fake_bridge(monkeypatch, comfy.tmp_path, {"status": ["hang"]})
    monkeypatch.setattr(comfy.routes, "BRIDGE_TIMEOUT", 0.5)
    status, body = run(call(comfy, "/deadline/cloud/status", {}))
    assert status == 502
    assert "longer than 0.5 seconds" in body["error"]


def test_cloud_only_runs_known_commands(comfy, monkeypatch):
    status, _ = run(call(comfy, "/deadline/cloud/submit", {}))
    assert status == 404
    status, _ = run(call(comfy, "/deadline/cloud/farms", {}, remote="10.0.0.5"))
    assert status == 403


DEFAULTS = {
    "farmId": "farm-" + "a" * 32,
    "queueId": "queue-" + "b" * 32,
    "storageProfileId": "sp-" + "c" * 32,
}


@pytest.mark.parametrize(
    "change",
    [
        {"farmId": "farm-x]\n[other"},
        {"queueId": "farm-" + "a" * 32},
        {"storageProfileId": "sp-1"},
        {"storageProfileId": None},
        {"farmId": 7},
    ],
)
def test_set_defaults_refuses_malformed_ids_before_saving_any(comfy, monkeypatch, change):
    """The CLI config names sections after the farm ID, so an ID can't add sections or keys."""
    fake_cli(monkeypatch, comfy.tmp_path, "")
    requests = fake_bridge(monkeypatch, comfy.tmp_path, {"set-defaults": [result({})]})
    status, body = run(call(comfy, "/deadline/cloud/set-defaults", {**DEFAULTS, **change}))
    assert status == 400
    assert "must be a Deadline Cloud" in body["error"]
    assert not requests.exists()


def test_set_defaults_saves_only_checked_ids_and_empty_resets(comfy, monkeypatch):
    fake_cli(monkeypatch, comfy.tmp_path, "")
    requests = fake_bridge(monkeypatch, comfy.tmp_path, {"set-defaults": [result({})]})
    body = {**DEFAULTS, "storageProfileId": "", "extra": "ignored"}
    status, _ = run(call(comfy, "/deadline/cloud/set-defaults", body))
    assert status == 200
    [request] = bridge_requests(requests)
    assert request["request"] == {**DEFAULTS, "storageProfileId": ""}


@pytest.mark.parametrize("command", ["queues", "queue", "set-defaults"])
def test_cloud_sends_the_farms_region(comfy, monkeypatch, command):
    fake_cli(monkeypatch, comfy.tmp_path, "")
    requests = fake_bridge(monkeypatch, comfy.tmp_path, {command: [result({})]})
    body = {**DEFAULTS, "region": "eu-west-1"}
    status, _ = run(call(comfy, f"/deadline/cloud/{command}", body))
    assert status == 200
    [request] = bridge_requests(requests)
    assert request["request"] == body


@pytest.mark.parametrize("command", ["queues", "queue", "set-defaults"])
@pytest.mark.parametrize(
    "region", ["eu-west-1\nfarm_id = farm-1", "eu-west-1]\n[other", "eu-west-1.example.com", "", 7]
)
def test_cloud_refuses_a_malformed_region(comfy, monkeypatch, command, region):
    """The bridge saves a default's region in the CLI config, and the library calls AWS there."""
    fake_cli(monkeypatch, comfy.tmp_path, "")
    requests = fake_bridge(monkeypatch, comfy.tmp_path, {command: [result({})]})
    status, body = run(call(comfy, f"/deadline/cloud/{command}", {**DEFAULTS, "region": region}))
    assert status == 400
    assert body["error"] == "region must be an AWS region name, such as us-west-2."
    assert not requests.exists()


def test_dependencies_for_another_python_fall_back_to_the_cli(comfy, monkeypatch):
    """ComfyUI's Python can't load compiled modules built for other versions, so the CLI's runs."""
    write_dependencies(comfy, monkeypatch, python_versions=["2.7"])
    fake_cli(monkeypatch, comfy.tmp_path, "")
    farms: dict[str, list] = {"farms": []}
    requests = fake_bridge(monkeypatch, comfy.tmp_path, {"farms": [result(farms)]})
    status, body = run(call(comfy, "/deadline/cloud/farms", {}))
    assert (status, body) == (200, farms)
    [request] = bridge_requests(requests)
    assert request["argv"] == ["-I", str(comfy.routes.BRIDGE), "farms"]


def test_dependencies_for_another_python_without_a_cli_say_why(comfy, monkeypatch):
    write_dependencies(comfy, monkeypatch, python_versions=["2.7", "2.8"])
    monkeypatch.delenv(submit.CLI_ENV_VAR, raising=False)
    monkeypatch.setenv("PATH", str(comfy.tmp_path))
    this_python = f"{sys.version_info.major}.{sys.version_info.minor}"
    status, body = run(call(comfy, "/deadline/cloud/farms", {}))
    assert status == 502
    assert f"are for Python 2.7 and 2.8 on {platform.machine()}" in body["error"]
    assert f"ComfyUI runs Python {this_python}" in body["error"]
    assert "CLI wasn't found" in body["error"]
    status, body = run(post(comfy, {"workflow": WORKFLOW}))
    assert status == 400
    assert "are for Python 2.7 and 2.8" in body["error"]


def test_dependencies_without_a_description_say_to_reinstall(comfy, monkeypatch):
    dependencies = write_dependencies(comfy, monkeypatch)
    (dependencies / "bundle.json").unlink()
    monkeypatch.setenv(submit.CLI_ENV_VAR, str(comfy.tmp_path / "missing-deadline"))
    status, body = run(call(comfy, "/deadline/cloud/farms", {}))
    assert status == 502
    assert "bundle.json is missing or invalid. Run the installer again." in body["error"]


def test_cloud_needs_the_cli_python(comfy, monkeypatch):
    monkeypatch.setenv(submit.PYTHON_ENV_VAR, str(comfy.tmp_path / "missing"))
    fake_cli(monkeypatch, comfy.tmp_path, "")
    status, body = run(call(comfy, "/deadline/cloud/farms", {}))
    assert status == 502
    assert "isn't an executable file" in body["error"]


JOB = {
    "workflow": WORKFLOW,
    "name": "fox",
    "farmId": "farm-1",
    "queueId": "queue-1",
    "storageProfileId": "sp-1",
    "clientId": "tab-1",
    "parameters": {"ComfyUIArgs": "", "CondaChannels": "s3://bucket/Conda/Default"},
    "settings": {"priority": 70, "targetTaskRunStatus": "SUSPENDED"},
}


async def submit_and_confirm(comfy, body, accept=True):
    """Submits through /deadline/jobs and answers the confirmation, by its ID, when it comes."""
    app = web.Application()
    app.add_routes(comfy.server.routes)
    async with TestClient(TestServer(app)) as client:
        response = await client.post("/deadline/jobs", json=body)
        status, result = response.status, await response.json()
        if status == 202:
            prompt = await wait_for_prompt(comfy)
            answer = await client.post(
                "/deadline/jobs/confirm",
                json={
                    "submissionId": result["submissionId"],
                    "clientId": body.get("clientId"),
                    "promptId": prompt["promptId"],
                    "accept": accept,
                },
            )
            assert answer.status == 200
        await asyncio.gather(*comfy.routes._watchers)
        return status, result


def test_jobs_submits_with_the_library(comfy, monkeypatch):
    fake_cli(monkeypatch, comfy.tmp_path, "")
    progress = {"event": "progress", "stage": "uploading", "progress": 50.0, "message": "1 of 2"}
    submitted = {"jobId": "job-1", "farmId": "farm-1", "queueId": "queue-1"}
    requests = fake_bridge(
        monkeypatch, comfy.tmp_path, {"submit": [progress, "confirm", result(submitted)]}
    )
    status, body = run(submit_and_confirm(comfy, JOB))
    assert status == 202
    bundle_dir = Path(body["job_bundle"])
    assert (bundle_dir / "asset_references.yaml").exists()

    [request] = bridge_requests(requests)
    assert request["argv"][-1] == "submit"
    sent = request["request"]
    assert sent["bundleDir"] == str(bundle_dir)
    assert (sent["farmId"], sent["queueId"], sent["storageProfileId"]) == (
        "farm-1",
        "queue-1",
        "sp-1",
    )
    # The panel didn't name the farm's region, so the library uses the one its config has.
    assert "region" not in sent
    assert sent["parameters"] == {
        "OutputDir": str(comfy.tmp_path / "output"),
        "InputDir": str(comfy.tmp_path / "input"),
        # The artist cleared Extra ComfyUI Arguments.
        "ComfyUIArgs": "",
        "CondaChannels": "s3://bucket/Conda/Default",
        "WorkflowFile": body["workflow_file"],
    }
    assert sent["settings"] == {
        "priority": 70,
        "targetTaskRunStatus": "SUSPENDED",
        "name": "ComfyUI - fox",
        "requirePathsExist": True,
    }

    events = comfy.server.events
    submission = {"submissionId": body["submissionId"], "name": "ComfyUI - fox"}
    assert len(events) == 3
    assert events[0] == (
        "deadline.progress",
        {
            **submission,
            "stage": "uploading",
            "progress": 50.0,
            "message": "1 of 2",
            "kind": "progress",
        },
    )
    # Each prompt has its own random ID, which the answer has to name.
    prompt_id = events[1][1]["promptId"]
    assert re.fullmatch(r"[0-9a-f]{32}", prompt_id)
    assert events[1] == (
        "deadline.confirm",
        {**submission, "message": "Upload?", "default": True, "promptId": prompt_id},
    )
    assert events[2] == (
        "deadline.submitted",
        {**submission, **submitted, "status": "SUBMITTED"},
    )
    assert comfy.routes._submissions == {}


def test_jobs_submits_to_the_farms_region(comfy, monkeypatch):
    requests = fake_tools(monkeypatch, comfy.tmp_path)
    status, _ = run(call(comfy, "/deadline/jobs", {**JOB, "region": "eu-west-1"}))
    assert status == 202
    [request] = bridge_requests(requests)
    assert request["request"]["region"] == "eu-west-1"
    status, body = run(call(comfy, "/deadline/jobs", {**JOB, "region": "eu-west-1]\n[other"}))
    assert (status, body["error"]) == (400, "region must be an AWS region name, such as us-west-2.")
    assert len(bridge_requests(requests)) == 1


def test_jobs_reports_a_declined_confirmation(comfy, monkeypatch):
    fake_cli(monkeypatch, comfy.tmp_path, "")
    fake_bridge(monkeypatch, comfy.tmp_path, {"submit": ["confirm"]})
    run(submit_and_confirm(comfy, JOB, accept=False))
    event, data = comfy.server.events[-1]
    assert (event, data["status"], data["error"]) == ("deadline.submitted", "FAILED", "Canceled")


def test_jobs_sends_only_the_parameters_the_template_defines(comfy, monkeypatch):
    template = comfy.tmp_path / "template.yaml"
    template.write_text(
        "specificationVersion: jobtemplate-2023-09\nname: x\n"
        "parameterDefinitions:\n- name: WorkflowFile\n  type: PATH\n"
        "steps:\n- name: s\n  script:\n    actions:\n      onRun:\n        command: 'true'\n"
    )
    monkeypatch.setenv(submit.TEMPLATE_ENV_VAR, str(template))
    fake_cli(monkeypatch, comfy.tmp_path, "")
    requests = fake_bridge(monkeypatch, comfy.tmp_path, {"submit": [result({"jobId": "job-1"})]})
    body = {**JOB, "parameters": {}}
    status, _ = run(call(comfy, "/deadline/jobs", body))
    assert status == 202
    assert list(bridge_requests(requests)[0]["request"]["parameters"]) == ["WorkflowFile"]


def test_jobs_keeps_the_templates_host_requirements_by_default(comfy, monkeypatch):
    requests = fake_tools(monkeypatch, comfy.tmp_path)
    status, response = run(call(comfy, "/deadline/jobs", {**JOB, "parameters": {}}))
    assert status == 202
    assert bridge_requests(requests)
    bundle = Path(response["job_bundle"])
    assert (bundle / "template.yaml").read_text() == submit.JOB_TEMPLATE.read_text()


@pytest.mark.parametrize("settings", [{}, {"requirePathsExist": False}])
def test_jobs_always_require_the_input_paths_to_exist(comfy, monkeypatch, settings):
    """A missing input file stops the submission, rather than the job running without it."""
    requests = fake_tools(monkeypatch, comfy.tmp_path)
    status, _ = run(call(comfy, "/deadline/jobs", {**JOB, "settings": settings}))
    assert status == 202
    assert bridge_requests(requests)[0]["request"]["settings"]["requirePathsExist"] is True


@pytest.fixture
def umask_022():
    previous = os.umask(0o022)
    yield
    os.umask(previous)


def test_bundles_are_only_readable_by_their_owner(comfy, monkeypatch, umask_022):
    """With the usual umask, files would be 0644 and folders 0755, readable by other users."""
    fake_tools(monkeypatch, comfy.tmp_path)
    submissions = comfy.tmp_path / "user" / "deadline_submissions"
    submissions.mkdir(parents=True, mode=0o755)
    status, response = run(call(comfy, "/deadline/jobs", {**JOB, "name": "fox"}))
    assert status == 202
    bundle = Path(response["job_bundle"])
    modes = {
        path.name: path.stat().st_mode & 0o777
        for path in (submissions, bundle, *bundle.iterdir())
        if not path.is_dir() or path in (submissions, bundle)
    }
    assert modes == {
        "deadline_submissions": 0o700,
        bundle.name: 0o700,
        "template.yaml": 0o600,
        "fox_api.json": 0o600,
        "asset_references.yaml": 0o600,
        ".deadline-submission": 0o600,
    }


def test_jobs_attaches_the_artists_files(comfy, monkeypatch):
    fake_cli(monkeypatch, comfy.tmp_path, "")
    fake_bridge(monkeypatch, comfy.tmp_path, {"submit": [result({"jobId": "job-1"})]})
    attachments = {"filenames": ["/a/fox.png", " "], "directories": ["/a/cats"]}
    status, body = run(call(comfy, "/deadline/jobs", {**JOB, "attachments": attachments}))
    assert status == 202
    references = yaml.safe_load((Path(body["job_bundle"]) / "asset_references.yaml").read_text())
    assert references["assetReferences"]["inputs"] == {
        "filenames": ["/a/fox.png"],
        "directories": ["/a/cats"],
    }


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ({"farmId": ""}, "Choose a farm and a queue."),
        ({"parameters": {"a": [1]}}, "parameters must be an object of strings and numbers."),
        ({"settings": "fast"}, "settings must be an object of strings and numbers."),
        ({"settings": {"priority": 101}}, "priority must be a whole number from 0 to 100."),
        ({"settings": {"priority": 2.5}}, "priority must be a whole number from 0 to 100."),
        (
            {"settings": {"maxFailedTasksCount": True}},
            "maxFailedTasksCount must be a whole number from 0 to 2147483647.",
        ),
        (
            {"settings": {"maxWorkerCount": 0}},
            "maxWorkerCount must be a whole number from 1 to 2147483647.",
        ),
        (
            {"settings": {"targetTaskRunStatus": "PAUSED"}},
            "targetTaskRunStatus must be READY or SUSPENDED.",
        ),
        *[
            (
                {"settings": {"name": name}},
                "The job name must be 1 to 128 characters, without {{, }} or control characters.",
            )
            for name in ("", "x" * 129, "fox {{Param.X}}", "fox\x07")
        ],
        (
            {"description": "one\x00two"},
            "The job description can't have control characters other than tabs and line breaks.",
        ),
        ({"attachments": []}, "attachments must be an object."),
        ({"attachments": {"filenames": "/a"}}, "attachments.filenames must be a list of paths."),
    ],
)
def test_jobs_rejects_bad_requests(comfy, monkeypatch, change, error):
    fake_cli(monkeypatch, comfy.tmp_path, "")
    status, body = run(call(comfy, "/deadline/jobs", {**JOB, **change}))
    assert (status, body) == (400, {"error": error})


def test_jobs_reports_a_bridge_crash(comfy, monkeypatch):
    fake_cli(monkeypatch, comfy.tmp_path, "")
    fake_bridge(monkeypatch, comfy.tmp_path, {"submit": ["crash"]})
    status, _ = run(call(comfy, "/deadline/jobs", JOB))
    assert status == 202
    _, data = comfy.server.events[-1]
    assert data["status"] == "FAILED"
    assert data["error"] == "The Deadline Cloud library failed. Traceback: boom"


@pytest.mark.parametrize(
    "requested, kept",
    [("a" * 32, True), ("not-an-id", False), (None, False), ("A" * 32, False)],
)
def test_jobs_use_the_panels_submission_id(comfy, monkeypatch, requested, kept):
    """The panel's ID lets it match events the server sends before it answers the request."""
    fake_cli(monkeypatch, comfy.tmp_path, "")
    fake_bridge(monkeypatch, comfy.tmp_path, {"submit": [result({"jobId": "job-1"})]})
    job = {**JOB, "submissionId": requested} if requested is not None else JOB
    status, body = run(call(comfy, "/deadline/jobs", job))
    assert status == 202
    assert (body["submissionId"] == requested) is kept
    assert re.fullmatch(r"[0-9a-f]{32}", body["submissionId"])
    assert all(data["submissionId"] == body["submissionId"] for _, data in comfy.server.events)


@pytest.mark.parametrize(
    "client",
    [
        {},
        {"clientId": None},
        {"clientId": ""},
        {"clientId": "../tab"},
        {"clientId": "tab 1"},
        {"clientId": "tab-1\n"},
        {"clientId": "a" * 129},
        {"clientId": 123},
        {"clientId": True},
        {"clientId": ["tab-1"]},
        {"clientId": {"tab": "1"}},
    ],
)
def test_jobs_requires_a_valid_client_before_starting_a_submission(comfy, client):
    job = {key: value for key, value in JOB.items() if key != "clientId"}
    status, response = run(call(comfy, "/deadline/jobs", {**job, **client}))
    assert status == 400
    assert "valid browser clientId" in response["error"]
    assert comfy.routes._submissions == {}
    assert comfy.routes._watchers == set()
    assert comfy.server.events == []
    assert not (comfy.tmp_path / "user" / "deadline_submissions").exists()


@pytest.mark.parametrize("client_id", ["tab-1", "tab_A-9", "a" * 128])
def test_jobs_send_events_only_to_the_submitting_tab(comfy, monkeypatch, client_id):
    """Another tab or browser on the server doesn't see the job, its prompts or its errors."""
    fake_cli(monkeypatch, comfy.tmp_path, "")
    events = [{"event": "progress", "value": 50}, "confirm", result({"jobId": "job-1"})]
    fake_bridge(monkeypatch, comfy.tmp_path, {"submit": events})
    job = {**JOB, "clientId": client_id}
    status, _ = run(submit_and_confirm(comfy, job))
    assert status == 202
    assert [event for event, _ in comfy.server.events] == [
        "deadline.progress",
        "deadline.confirm",
        "deadline.submitted",
    ]
    assert comfy.server.sids == [client_id] * 3


def test_jobs_reads_stderr_while_waiting_for_the_result(comfy, monkeypatch):
    """A bridge that fills its stderr pipe before printing its result still finishes."""
    fake_cli(monkeypatch, comfy.tmp_path, "")
    fake_bridge(monkeypatch, comfy.tmp_path, {"submit": ["noisy", result({"jobId": "job-1"})]})
    status, _ = run(asyncio.wait_for(call(comfy, "/deadline/jobs", JOB), 30))
    assert status == 202
    _, data = comfy.server.events[-1]
    assert (data["status"], data["jobId"]) == ("SUBMITTED", "job-1")


def test_jobs_can_be_canceled(comfy, monkeypatch):
    fake_cli(monkeypatch, comfy.tmp_path, "")
    fake_bridge(monkeypatch, comfy.tmp_path, {"submit": ["hang"]})

    async def submit_and_cancel():
        app = web.Application()
        app.add_routes(comfy.server.routes)
        async with TestClient(TestServer(app)) as client:
            response = await client.post("/deadline/jobs", json=JOB)
            submission_id = (await response.json())["submissionId"]
            canceled = await client.post(
                "/deadline/jobs/cancel",
                json={"submissionId": submission_id, "clientId": JOB["clientId"]},
            )
            assert canceled.status == 200
            await asyncio.gather(*comfy.routes._watchers)
            again = await client.post(
                "/deadline/jobs/cancel",
                json={"submissionId": submission_id, "clientId": JOB["clientId"]},
            )
            return again.status

    assert run(submit_and_cancel()) == 404
    event, data = comfy.server.events[-1]
    assert (event, data["status"]) == ("deadline.submitted", "CANCELED")


def created_event() -> dict:
    return {"event": "created", "jobId": JOB_ID, "farmId": FARM, "queueId": QUEUE}


def test_jobs_cant_be_canceled_once_the_job_is_being_created(comfy, monkeypatch):
    """Killing the bridge after CreateJob would hide a job that runs."""
    fake_cli(monkeypatch, comfy.tmp_path, "")
    fake_bridge(
        monkeypatch, comfy.tmp_path, {"submit": [{"event": "creating"}, created_event(), "hang"]}
    )

    async def submit_and_cancel():
        app = web.Application()
        app.add_routes(comfy.server.routes)
        async with TestClient(TestServer(app)) as client:
            response = await client.post("/deadline/jobs", json=JOB)
            submission_id = (await response.json())["submissionId"]
            for _ in range(200):
                if comfy.routes._submissions[submission_id].creating:
                    break
                await asyncio.sleep(0.05)
            canceled = await client.post(
                "/deadline/jobs/cancel",
                json={"submissionId": submission_id, "clientId": JOB["clientId"]},
            )
            body = await canceled.json()
            # Stop the stand-in, as the library finishing would.
            comfy.routes._submissions[submission_id].process.kill()
            await asyncio.gather(*comfy.routes._watchers)
            return canceled.status, body

    status, body = run(submit_and_cancel())
    assert status == 409
    assert "already being created" in body["error"]
    event, data = comfy.server.events[-1]
    assert (event, data["status"], data["jobId"]) == ("deadline.submitted", "SUBMITTED", JOB_ID)


def test_jobs_report_a_created_job_when_a_later_step_fails(comfy, monkeypatch):
    fake_cli(monkeypatch, comfy.tmp_path, "")
    failed = {"event": "error", "message": "Timed out waiting for the job"}
    fake_bridge(
        monkeypatch, comfy.tmp_path, {"submit": [{"event": "creating"}, created_event(), failed]}
    )
    status, _ = run(call(comfy, "/deadline/jobs", JOB))
    assert status == 202
    event, data = comfy.server.events[-1]
    assert event == "deadline.submitted"
    assert {key: data[key] for key in ("status", "jobId", "farmId", "queueId")} == {
        "status": "SUBMITTED",
        "jobId": JOB_ID,
        "farmId": FARM,
        "queueId": QUEUE,
    }
    assert "Timed out waiting for the job" in data["warning"]


@pytest.mark.parametrize(
    "created",
    [
        {"event": "created", "jobId": "job-1", "farmId": "farm-" + "1" * 32},
        {"event": "created", "jobId": "job-" + "3" * 32, "farmId": "farm\nx"},
        {"event": "created", "jobId": 7},
    ],
)
def test_jobs_ignore_a_created_event_without_deadline_ids(comfy, monkeypatch, created):
    fake_cli(monkeypatch, comfy.tmp_path, "")
    failed = {"event": "error", "message": "Boom"}
    fake_bridge(monkeypatch, comfy.tmp_path, {"submit": [created, failed]})
    run(call(comfy, "/deadline/jobs", JOB))
    assert comfy.server.events[-1][1]["status"] == "FAILED"


def test_resolve_cli_python_reads_the_shebang(tmp_path, monkeypatch):
    monkeypatch.delenv(submit.PYTHON_ENV_VAR, raising=False)
    python = tmp_path / "env" / "python3.11"
    python.parent.mkdir()
    python.write_text("")
    cli = tmp_path / "deadline"
    cli.write_text(f"#!{python}\nimport sys\n")
    assert submit.resolve_cli_python(str(cli)) == str(python)
    # pip's launcher for interpreter paths with spaces
    spaced = tmp_path / "my env" / "python"
    spaced.parent.mkdir()
    spaced.write_text("")
    cli.write_text(f"#!/bin/sh\n'''exec' \"{spaced}\" \"$0\" \"$@\"\n' '''\nimport sys\n")
    assert submit.resolve_cli_python(str(cli)) == str(spaced)


def test_resolve_cli_python_looks_next_to_the_cli(tmp_path, monkeypatch):
    monkeypatch.delenv(submit.PYTHON_ENV_VAR, raising=False)
    cli = tmp_path / "deadline"
    cli.write_text("#!/bin/sh\nexec something\n")
    with pytest.raises(submit.SubmitError, match="Couldn't find the Python"):
        submit.resolve_cli_python(str(cli))
    (tmp_path / "python").write_text("")
    assert submit.resolve_cli_python(str(cli)) == str(tmp_path / "python")
    assert submit.resolve_cli_python(str(tmp_path / "missing")) == str(tmp_path / "python")


def fake_picker(monkeypatch, comfy, stdout: str, exit_code: int = 0) -> None:
    script = f"import sys; sys.stdout.write({stdout!r}); sys.exit({exit_code})"
    monkeypatch.setattr(comfy.routes, "picker_command", lambda kind: [sys.executable, "-c", script])


def test_choose_returns_the_chosen_paths(comfy, monkeypatch):
    fake_picker(monkeypatch, comfy, "/a/fox.png\n/a/cat.png\n")
    status, body = run(call(comfy, "/deadline/choose", {"kind": "files"}))
    assert (status, body) == (200, {"paths": [str(Path("/a/fox.png")), str(Path("/a/cat.png"))]})


def test_choose_returns_nothing_when_canceled(comfy, monkeypatch):
    fake_picker(monkeypatch, comfy, "", exit_code=1)
    assert run(call(comfy, "/deadline/choose", {"kind": "folder"})) == (200, {"paths": []})


def test_choose_rejects_unknown_kinds_and_missing_dialogs(comfy, monkeypatch):
    status, _ = run(call(comfy, "/deadline/choose", {"kind": "rm -rf"}))
    assert status == 400
    monkeypatch.setattr(comfy.routes, "picker_command", lambda kind: None)
    status, body = run(call(comfy, "/deadline/choose", {"kind": "files"}))
    assert status == 501
    assert "zenity" in body["error"]


FARM = "farm-" + "1" * 32
QUEUE = "queue-" + "2" * 32
JOB_ID = "job-" + "3" * 32


@pytest.mark.parametrize(
    "value, expected",
    [
        ("fox", "fox"),
        ("fox\nINFO forged", "fox\\nINFO forged"),
        ("fox\r\nINFO forged", "fox\\r\\nINFO forged"),
        ("fox\rINFO forged", "fox\\rINFO forged"),
        (Path("a/b"), str(Path("a/b"))),
    ],
)
def test_log_value_escapes_line_breaks(comfy, value, expected):
    assert comfy.routes._log_value(value) == expected


def test_log_block_indents_continuation_lines(comfy):
    assert comfy.routes._log_block("a\nb\r\nc\rd") == "a\n    b\n    c\\rd"


def test_plans_run_one_at_a_time_off_the_event_loop(comfy, monkeypatch):
    import threading
    import time

    started = threading.Event()
    plan = comfy.routes._plan

    def slow_plan(*args):
        started.set()
        time.sleep(0.5)
        return plan(*args)

    monkeypatch.setattr(comfy.routes, "_plan", slow_plan)

    async def plan_three_times():
        app = web.Application()
        app.add_routes(comfy.server.routes)
        async with TestClient(TestServer(app)) as client:

            async def post_plan():
                response = await client.post("/deadline/plan", json={"workflow": WORKFLOW})
                return response.status

            first = asyncio.ensure_future(post_plan())
            await asyncio.to_thread(started.wait, 5)
            # The server still answers while the first plan works.
            begin = time.monotonic()
            other = await client.post("/deadline/choose", json={"kind": "bad"})
            answered_in = time.monotonic() - begin
            second = asyncio.ensure_future(post_plan())
            await asyncio.sleep(0.05)
            third = asyncio.ensure_future(post_plan())
            return other.status, answered_in, await asyncio.gather(first, second, third)

    other, answered_in, statuses = run(plan_three_times())
    assert other == 400
    assert answered_in < 0.4
    # The second plan waited behind the first, and the third replaced it.
    assert statuses == [200, 409, 200]
    assert comfy.routes._plan_requests == {}


def test_plan_from_another_tab_doesnt_replace_a_waiting_one(comfy, monkeypatch):
    import threading
    import time

    started = threading.Event()
    plan = comfy.routes._plan

    def slow_plan(*args):
        started.set()
        time.sleep(0.3)
        return plan(*args)

    monkeypatch.setattr(comfy.routes, "_plan", slow_plan)

    async def plan_from_two_tabs():
        app = web.Application()
        app.add_routes(comfy.server.routes)
        async with TestClient(TestServer(app)) as client:

            async def post_plan(client_id):
                body = {"workflow": WORKFLOW, "clientId": client_id}
                response = await client.post("/deadline/plan", json=body)
                return response.status

            first = asyncio.ensure_future(post_plan("tab-a"))
            await asyncio.to_thread(started.wait, 5)
            second = asyncio.ensure_future(post_plan("tab-b"))
            await asyncio.sleep(0.05)
            third = asyncio.ensure_future(post_plan("tab-c"))
            return await asyncio.gather(first, second, third)

    # Each tab's plan waits its turn; none replaces another tab's.
    assert run(plan_from_two_tabs()) == [200, 200, 200]
    assert comfy.routes._plan_requests == {}


def test_jobs_report_a_job_that_was_created_before_cancel_reached_it(comfy, monkeypatch):
    fake_cli(monkeypatch, comfy.tmp_path, "")
    submitted = {"jobId": "job-1", "farmId": "farm-1", "queueId": "queue-1"}
    requests = fake_bridge(monkeypatch, comfy.tmp_path, {"submit": [result(submitted), "hang"]})

    async def submit_then_cancel():
        app = web.Application()
        app.add_routes(comfy.server.routes)
        async with TestClient(TestServer(app)) as client:
            response = await client.post("/deadline/jobs", json=JOB)
            submission_id = (await response.json())["submissionId"]
            # The bridge has created the job and printed its result by the time Cancel arrives.
            for _ in range(200):
                if requests.exists():
                    break
                await asyncio.sleep(0.05)
            await asyncio.sleep(0.5)
            canceled = await client.post(
                "/deadline/jobs/cancel",
                json={"submissionId": submission_id, "clientId": JOB["clientId"]},
            )
            assert canceled.status == 200
            await asyncio.gather(*comfy.routes._watchers)

    run(submit_then_cancel())
    event, data = comfy.server.events[-1]
    assert (event, data["status"], data["jobId"]) == ("deadline.submitted", "SUBMITTED", "job-1")


def test_jobs_decline_a_confirmation_nobody_answers(comfy, monkeypatch):
    fake_cli(monkeypatch, comfy.tmp_path, "")
    fake_bridge(monkeypatch, comfy.tmp_path, {"submit": ["confirm", result({"jobId": "job-1"})]})
    monkeypatch.setattr(comfy.routes, "CONFIRM_TIMEOUT", 0.2)
    status, _ = run(post(comfy, JOB))
    assert status == 202
    event, data = comfy.server.events[-1]
    assert (event, data["status"], data["error"]) == ("deadline.submitted", "FAILED", "Canceled")
    assert comfy.routes._submissions == {}


def test_jobs_cancel_the_unanswered_confirmation_timer_when_the_submission_ends(comfy, monkeypatch):
    fake_cli(monkeypatch, comfy.tmp_path, "")
    fake_bridge(monkeypatch, comfy.tmp_path, {"submit": ["confirm", result({"jobId": "job-1"})]})
    run(submit_and_confirm(comfy, JOB))
    event, data = comfy.server.events[-1]
    assert (event, data["status"]) == ("deadline.submitted", "SUBMITTED")
    assert comfy.routes._watchers == set()


def test_jobs_accept_answers_to_successive_prompts(comfy, monkeypatch):
    fake_cli(monkeypatch, comfy.tmp_path, "")
    fake_bridge(
        monkeypatch, comfy.tmp_path, {"submit": ["confirm", "confirm", result({"jobId": "job-1"})]}
    )

    async def confirm_both_prompts():
        app = web.Application()
        app.add_routes(comfy.server.routes)
        async with TestClient(TestServer(app)) as client:
            response = await client.post("/deadline/jobs", json=JOB)
            assert response.status == 202
            submission_id = (await response.json())["submissionId"]

            async def answer(prompt, accept=True):
                body = {
                    "submissionId": submission_id,
                    "clientId": JOB["clientId"],
                    "promptId": prompt["promptId"],
                    "accept": accept,
                }
                return (await client.post("/deadline/jobs/confirm", json=body)).status

            first = await wait_for_prompt(comfy, 1)
            # A repeated answer to the first prompt is refused.
            statuses = [await answer(first), await answer(first)]
            second = await wait_for_prompt(comfy, 2)
            # So is a delayed one while the second is pending, which it doesn't answer.
            statuses += [await answer(first, accept=False), await answer(second)]
            await asyncio.gather(*comfy.routes._watchers)
            return statuses

    assert run(confirm_both_prompts()) == [200, 409, 409, 200]
    prompts = [data for event, data in comfy.server.events if event == "deadline.confirm"]
    assert len(prompts) == 2
    assert prompts[0]["promptId"] != prompts[1]["promptId"]
    assert comfy.server.events[-1][1]["status"] == "SUBMITTED"


class _RecordingProcess:
    """A bridge whose stdin records answers and yields while draining."""

    def __init__(self):
        self.answers = []
        self.stdin = self
        self.killed = False

    def write(self, data):
        self.answers.append(json.loads(data))

    async def drain(self):
        await asyncio.sleep(0)

    def kill(self):
        self.killed = True


def confirmation(prompt_id="p" * 32, accept=True, **change):
    """An answer to the prompt of running_submission's submission, from its tab."""
    return {
        "submissionId": "a" * 32,
        "clientId": "tab-1",
        "promptId": prompt_id,
        "accept": accept,
        **change,
    }


@pytest.mark.parametrize("canceled", [False, True])
def test_confirmation_timeouts_only_decline_the_current_pending_prompt(
    comfy, monkeypatch, canceled
):
    process = _RecordingProcess()
    submission = running_submission(
        comfy, monkeypatch, process, prompt_id="second", canceled=canceled
    )
    monkeypatch.setattr(comfy.routes, "CONFIRM_TIMEOUT", 0)
    # A timer for an earlier prompt must not send an answer to the current one.
    run(comfy.routes._decline_unanswered("a" * 32, submission, "first"))
    assert process.answers == []
    assert submission.prompt_id == "second"
    run(comfy.routes._decline_unanswered("a" * 32, submission, "second"))
    assert process.answers == ([] if canceled else [{"accept": False}])
    assert submission.prompt_id == ("second" if canceled else None)


def test_a_late_answer_to_a_declined_prompt_is_refused(comfy, monkeypatch):
    process = _RecordingProcess()
    submission = running_submission(comfy, monkeypatch, process, prompt_id="p" * 32)
    monkeypatch.setattr(comfy.routes, "CONFIRM_TIMEOUT", 0)
    run(comfy.routes._decline_unanswered("a" * 32, submission, "p" * 32))
    status, response = run(call(comfy, "/deadline/jobs/confirm", confirmation()))
    assert status == 409
    assert "no pending confirmation" in response["error"]
    assert process.answers == [{"accept": False}]


@pytest.mark.parametrize(
    ("pending", "answered"),
    [
        # No prompt is waiting, or an earlier prompt's ID, or none, answers another.
        (None, "p" * 32),
        ("q" * 32, "p" * 32),
        ("q" * 32, None),
        ("q" * 32, ""),
        ("q" * 32, 5),
        ("q" * 32, ["q" * 32]),
        ("q" * 32, "q" * 31),
    ],
)
def test_confirm_rejects_answers_without_their_pending_prompt(
    comfy, monkeypatch, pending, answered
):
    process = _RecordingProcess()
    submission = running_submission(comfy, monkeypatch, process, prompt_id=pending)
    status, response = run(call(comfy, "/deadline/jobs/confirm", confirmation(prompt_id=answered)))
    assert status == 409
    assert "no pending confirmation" in response["error"]
    assert process.answers == []
    assert submission.prompt_id == pending


@pytest.mark.parametrize("accept", ["yes", 1, 0, "true", None, [], {}])
def test_confirm_only_takes_true_or_false(comfy, monkeypatch, accept):
    """A truthy value isn't a yes, and a falsy one isn't a no. The prompt stays pending."""
    process = _RecordingProcess()
    submission = running_submission(comfy, monkeypatch, process, prompt_id="p" * 32)
    status, response = run(call(comfy, "/deadline/jobs/confirm", confirmation(accept=accept)))
    assert (status, response) == (400, {"error": "accept must be true or false."})
    assert process.answers == []
    assert submission.prompt_id == "p" * 32


def test_confirm_needs_accept(comfy, monkeypatch):
    process = _RecordingProcess()
    running_submission(comfy, monkeypatch, process, prompt_id="p" * 32)
    body = confirmation()
    del body["accept"]
    status, _ = run(call(comfy, "/deadline/jobs/confirm", body))
    assert status == 400
    assert process.answers == []


@pytest.mark.parametrize(
    "client",
    [
        {"clientId": "tab-2"},
        {"clientId": None},
        {"clientId": ""},
        {"clientId": "../tab"},
        {"clientId": "tab-1\n"},
        {"clientId": "a" * 129},
        {"clientId": 123},
        {"clientId": True},
        {"clientId": ["tab-1"]},
        {"clientId": {"tab": "1"}},
    ],
)
@pytest.mark.parametrize("path", ["/deadline/jobs/confirm", "/deadline/jobs/cancel"])
def test_submission_controls_reject_other_or_invalid_clients(comfy, monkeypatch, client, path):
    process = _RecordingProcess()
    submission = running_submission(comfy, monkeypatch, process, prompt_id="p" * 32)
    status, _ = run(call(comfy, path, confirmation(**client)))
    assert status == 403
    assert process.answers == []
    assert submission.prompt_id == "p" * 32
    assert submission.canceled is False
    assert process.killed is False


@pytest.mark.parametrize("path", ["/deadline/jobs/confirm", "/deadline/jobs/cancel"])
def test_submission_controls_reject_a_missing_client(comfy, monkeypatch, path):
    process = _RecordingProcess()
    submission = running_submission(comfy, monkeypatch, process, prompt_id="p" * 32)
    body = confirmation()
    del body["clientId"]
    status, _ = run(call(comfy, path, body))
    assert status == 403
    assert process.answers == []
    assert submission.prompt_id == "p" * 32
    assert process.killed is False


def test_confirm_only_answers_each_pending_prompt_once(comfy, monkeypatch):
    process = _RecordingProcess()
    submission = running_submission(comfy, monkeypatch, process)

    async def answer(prompt_id, accept=True):
        return await call(comfy, "/deadline/jobs/confirm", confirmation(prompt_id, accept))

    async def confirm_prompts():
        # An early answer is not saved for the first prompt.
        assert (await answer("first"))[0] == 409
        submission.prompt_id = "first"
        responses = await asyncio.gather(answer("first"), answer("first"))
        assert sorted(status for status, _ in responses) == [200, 409]
        # A repeated answer to an answered prompt.
        assert (await answer("first"))[0] == 409
        submission.prompt_id = "second"
        # A delayed answer to the first prompt doesn't answer the second.
        assert (await answer("first"))[0] == 409
        assert submission.prompt_id == "second"
        assert (await answer("second", accept=False))[0] == 200
        assert (await answer("second"))[0] == 409

    run(confirm_prompts())
    assert process.answers == [{"accept": True}, {"accept": False}]
    assert submission.prompt_id is None


def test_confirm_rejects_a_canceled_submission(comfy, monkeypatch):
    process = _RecordingProcess()
    running_submission(comfy, monkeypatch, process, prompt_id="p" * 32, canceled=True)
    status, _ = run(call(comfy, "/deadline/jobs/confirm", confirmation()))
    assert status == 409
    assert process.answers == []


class _ExitedProcess:
    """A bridge process that exited after it asked for a confirmation."""

    class _Stdin:
        def write(self, data):
            raise BrokenPipeError()

        async def drain(self):
            pass

    stdin = _Stdin()

    def kill(self):
        raise ProcessLookupError()


@pytest.mark.parametrize(
    ("path", "status"), [("/deadline/jobs/confirm", 404), ("/deadline/jobs/cancel", 200)]
)
def test_confirm_and_cancel_handle_a_bridge_that_already_exited(comfy, monkeypatch, path, status):
    running_submission(comfy, monkeypatch, _ExitedProcess(), prompt_id="p" * 32)
    got, response = run(call(comfy, path, confirmation()))
    assert got == status
    if status == 404:
        assert "isn't running" in response["error"]


def test_jobs_report_a_bridge_that_exits_before_reading_the_request(comfy, monkeypatch):
    fake_cli(monkeypatch, comfy.tmp_path, "")
    python = comfy.tmp_path / "python"
    python.write_text("#!/bin/sh\necho 'Traceback: boom' >&2\nexit 1\n")
    python.chmod(0o755)
    monkeypatch.setenv(submit.PYTHON_ENV_VAR, str(python))
    status, _ = run(post(comfy, JOB))
    assert status == 202
    event, data = comfy.server.events[-1]
    assert (event, data["status"]) == ("deadline.submitted", "FAILED")
    assert comfy.routes._submissions == {}


def test_a_hung_cli_version_check_is_killed(comfy, monkeypatch):
    pid_file = comfy.tmp_path / "pid"
    cli = comfy.tmp_path / "deadline"
    cli.write_text(f"#!/bin/sh\necho $$ > {shlex.quote(str(pid_file))}\nexec sleep 60\n")
    cli.chmod(0o755)
    monkeypatch.setattr(comfy.routes, "CLI_VERSION_TIMEOUT", 0.5)
    with pytest.raises(TimeoutError):
        run(comfy.routes._cli_version_output(str(cli)))
    with pytest.raises(ProcessLookupError):
        os.kill(int(pid_file.read_text()), 0)


def _use_legacy_model_template(comfy, monkeypatch):
    """An older studio template still expects the model tree inside the bundle."""
    document = yaml.safe_load(submit.JOB_TEMPLATE.read_text())
    document["jobEnvironments"][0]["variables"].pop("COMFYUI_MODEL_ROOTS")
    template = comfy.tmp_path / "legacy.yaml"
    template.write_text(yaml.safe_dump(document, sort_keys=False))
    monkeypatch.setenv(submit.TEMPLATE_ENV_VAR, str(template))


def test_jobs_submits_when_local_model_staging_fails(comfy, monkeypatch):
    _use_legacy_model_template(comfy, monkeypatch)
    fake_tools(monkeypatch, comfy.tmp_path)
    checkpoint = comfy.tmp_path / "models" / "checkpoints" / "m.safetensors"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"model")

    def fail(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(comfy.routes, "stage_local_models", fail)
    status, body = run(post(comfy, {"workflow": WORKFLOW}))
    assert status == 202
    assert len(body["warnings"]) == 1
    assert "m.safetensors won't be attached" in body["warnings"][0]
    # The model is in the models folder, so the warning gives the real reason.
    assert "couldn't be copied into the job bundle" in body["warnings"][0]
    assert "models folder" not in body["warnings"][0]


def test_save_asset_references_merges_staged_files_with_the_workflows_inputs(comfy):
    """The scanned input files are kept, models aren't scanned, and staged extras are added once."""
    image = comfy.tmp_path / "input" / "cat.png"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"png")
    model = comfy.tmp_path / "models" / "checkpoints" / "m.safetensors"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"model")
    workflow = {
        "1": {"class_type": "LoadImage", "inputs": {"image": "cat.png"}},
        "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "m.safetensors"}},
    }
    bundle = comfy.tmp_path / "bundle"
    bundle.mkdir()
    comfy.routes._save_asset_references(workflow, bundle, extra_filenames=[model, image])
    inputs = yaml.safe_load((bundle / "asset_references.yaml").read_text())["assetReferences"][
        "inputs"
    ]
    assert inputs == {"filenames": sorted([str(image), str(model)]), "directories": []}


def test_jobs_lists_local_models_in_asset_references(comfy, monkeypatch):
    """Every model the workflow loads is attached, whether or not its loader records a URL."""
    requests = fake_tools(monkeypatch, comfy.tmp_path)
    checkpoints = comfy.tmp_path / "models" / "checkpoints"
    checkpoints.mkdir(parents=True)
    local = checkpoints / "local.safetensors"
    local.write_bytes(b"model")
    (checkpoints / "other.safetensors").write_bytes(b"model")
    downloadable = checkpoints / "downloadable.safetensors"
    downloadable.write_bytes(b"model")
    ui_workflow = {
        "nodes": [
            {
                "type": "CheckpointLoaderSimple",
                "properties": {
                    "models": [
                        {"directory": "checkpoints", "name": "local.safetensors"},
                        {
                            "directory": "checkpoints",
                            "name": "downloadable.safetensors",
                            "url": "https://x.test/downloadable.safetensors",
                        },
                    ]
                },
            }
        ]
    }
    workflow = {
        "4": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": {"ckpt_name": "local.safetensors"},
        },
        "5": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": {"ckpt_name": "downloadable.safetensors"},
        },
        "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": "comfyui"}},
    }
    status, body = run(
        post(comfy, {"workflow": workflow, "ui_workflow": ui_workflow, "name": "mixed"})
    )
    assert status == 202
    bundle = Path(body["job_bundle"])
    written = json.loads(Path(body["workflow_file"]).read_text())
    assert written["4"]["inputs"]["ckpt_name"] == "local.safetensors"
    references = yaml.safe_load((bundle / "asset_references.yaml").read_text())
    assert references["assetReferences"]["inputs"]["filenames"] == [str(downloadable), str(local)]
    assert references["assetReferences"]["inputs"]["directories"] == []
    assert not (bundle / "local_models" / "checkpoints" / "other.safetensors").exists()
    parameters = sent_parameters(requests)
    assert parameters["ComfyModelRoot0"] == str(checkpoints)
    assert body["warnings"] == []


def test_model_directory_does_not_upload_its_contents():
    template = yaml.safe_load(submit.JOB_TEMPLATE.read_text())
    parameter = next(
        item for item in template["parameterDefinitions"] if item["name"] == "ModelDirectory"
    )
    assert parameter["dataFlow"] == "NONE"
    assert parameter["objectType"] == "DIRECTORY"


def test_jobs_warns_about_models_it_cant_attach(comfy, monkeypatch):
    fake_tools(monkeypatch, comfy.tmp_path)
    status, body = run(post(comfy, {"workflow": WORKFLOW}))
    assert status == 202
    assert len(body["warnings"]) == 1
    assert "m.safetensors won't be attached" in body["warnings"][0]
    # Only a model with no file on this machine gets the models folder advice.
    assert "Put it in this machine's ComfyUI models folder" in body["warnings"][0]


def _local_checkpoint(comfy, name="m.safetensors"):
    checkpoint = comfy.tmp_path / "models" / "checkpoints" / name
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"model")
    return checkpoint


def test_plan_lists_local_models_and_doesnt_warn_about_them(comfy, monkeypatch):
    fake_cli(monkeypatch, comfy.tmp_path, "")
    checkpoint = _local_checkpoint(comfy)
    status, body = run(call(comfy, "/deadline/plan", {"workflow": WORKFLOW, "name": "fox"}))
    assert status == 200
    assert body["localModels"] == [
        {
            "id": "checkpoints/m.safetensors",
            "name": "m.safetensors",
            "directory": "checkpoints",
            "path": str(checkpoint),
        }
    ]
    assert body["warnings"] == []
    # Planning doesn't stage anything.
    assert not (comfy.tmp_path / "user" / "deadline_submissions").exists()


def test_plan_warns_about_models_with_no_local_file(comfy, monkeypatch):
    fake_cli(monkeypatch, comfy.tmp_path, "")
    status, body = run(call(comfy, "/deadline/plan", {"workflow": WORKFLOW, "name": "fox"}))
    assert status == 200
    assert body["localModels"] == []
    assert "m.safetensors won't be attached" in body["warnings"][0]
    # The artist can act on it: the default template has no setting for models on the workers.
    assert "Put it in this machine's ComfyUI models folder" in body["warnings"][0]


def test_jobs_attaches_local_models_through_mapped_original_roots(comfy, monkeypatch):
    fake_cli(monkeypatch, comfy.tmp_path, "")
    checkpoint = _local_checkpoint(comfy)
    requests = fake_bridge(monkeypatch, comfy.tmp_path, {"submit": [result({"jobId": "job-1"})]})
    # The panel sends the hidden directory's empty default, and a file of the artist's own.
    body = {
        **JOB,
        "parameters": {"ModelDirectory": "", "ComfyModelRoot0": "/untrusted"},
        "attachments": {"filenames": ["/a/fox.png"], "directories": []},
    }
    status, response = run(call(comfy, "/deadline/jobs", body))
    assert status == 202
    assert response["warnings"] == []
    bundle = Path(response["job_bundle"])
    assert not (bundle / "local_models").exists()
    references = yaml.safe_load((bundle / "asset_references.yaml").read_text())
    assert references["assetReferences"]["inputs"]["filenames"] == sorted(
        ["/a/fox.png", str(checkpoint)]
    )
    sent = bridge_requests(requests)[0]["request"]["parameters"]
    assert sent["ComfyModelRoot0"] == str(checkpoint.parent)
    assert sent.get("ModelDirectory", "") == ""


def _node_definitions(monkeypatch, definitions: dict[str, Any]) -> None:
    """Stands in for ComfyUI's nodes module, with each node type's INPUT_TYPES(), or a class."""
    classes = {
        class_type: (
            definition
            if isinstance(definition, type)
            else type(class_type, (), {"INPUT_TYPES": classmethod(lambda cls, d=definition: d)})
        )
        for class_type, definition in definitions.items()
    }
    monkeypatch.setitem(
        sys.modules,
        "nodes",
        types.SimpleNamespace(NODE_CLASS_MAPPINGS=classes, LOADED_MODULE_DIRS={}),
    )


def _bundled_workflow(comfy, workflow: dict, **body: Any) -> dict:
    """The API workflow in the bundle that /deadline/bundle saves, which runs no Deadline tool."""
    status, response = run(
        call(comfy, "/deadline/bundle", {"workflow": workflow, "name": "fox", **body})
    )
    assert status == 200, response
    return json.loads((Path(response["job_bundle"]) / "fox_api.json").read_text())


# As in AnimateDiff-Evolved's Sample Settings and AdvancedLivePortrait, whose published samples
# hold 0 and "" for a BOOLEAN.
SAMPLE_SETTINGS = {
    "required": {
        "batch_offset": ("INT", {"default": 0}),
        "noise_type": (["default", "FreeNoise"],),
    },
    "optional": {
        "seed_override": ("INT", {"forceInput": True}),
        "adapt_denoise_steps": ("BOOLEAN", {"default": False}),
    },
}
LIVE_PORTRAIT = {
    "required": {
        "crop_factor": ("FLOAT", {"default": 1.7, "min": 1.5, "max": 2.5}),
        "tracking_src_vid": ("BOOLEAN", {"default": False}),
        "command": ("STRING", {"multiline": True, "default": ""}),
    },
    "optional": {"src_images": ("IMAGE",)},
}
KSAMPLER = {
    "required": {"model": ("MODEL",), "seed": ("INT", {"default": 0}), "cfg": ("FLOAT", {})}
}


class _SaveImage:
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"images": ("IMAGE",), "filename_prefix": ("STRING", {"default": "x"})},
            "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"},
        }


DEFINITIONS = {
    "ADE_AnimateDiffSamplingSettings": SAMPLE_SETTINGS,
    "AdvancedLivePortrait": LIVE_PORTRAIT,
    "KSampler": KSAMPLER,
    "SaveImage": _SaveImage,
}


def test_issue10_bundles_hold_values_as_comfyui_reads_them(comfy, monkeypatch):
    """
    ComfyUI converts each INT, FLOAT, STRING and BOOLEAN value with int(), float(), str() and
    bool() before it runs a prompt, so a local run takes 0 or "" for a BOOLEAN. The workers' comfy
    run refuses them ("expected BOOLEAN, got int"), so the job's workflow holds them as ComfyUI
    reads them.
    """
    _node_definitions(monkeypatch, DEFINITIONS)
    workflow: dict[str, Any] = {
        "3": {"class_type": "KSampler", "inputs": {"model": ["4", 0], "seed": "5", "cfg": True}},
        # A node type this ComfyUI doesn't have, which the workers may.
        "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "m.safetensors"}},
        "9": {"class_type": "SaveImage", "inputs": {"images": ["3", 0], "filename_prefix": 7}},
        "40": {
            "class_type": "ADE_AnimateDiffSamplingSettings",
            "inputs": {
                "batch_offset": 0.0,
                "noise_type": "FreeNoise",
                "seed_override": ["3", 0],
                "adapt_denoise_steps": 0,
            },
        },
        "41": {
            "class_type": "ADE_AnimateDiffSamplingSettings",
            "inputs": {"batch_offset": "2", "noise_type": "default", "adapt_denoise_steps": 1},
        },
        "28": {
            "class_type": "AdvancedLivePortrait",
            "inputs": {
                "crop_factor": {"__value__": "1.5"},
                "tracking_src_vid": "",
                "command": "",
                "src_images": ["9", 0],
            },
        },
        # Values that ComfyUI refuses, which the worker reports as a local run does.
        "29": {
            "class_type": "AdvancedLivePortrait",
            "inputs": {"crop_factor": "wide", "tracking_src_vid": True, "command": ["7"]},
        },
        "30": {"class_type": "KSampler", "inputs": {"model": ["4", 0], "seed": None, "cfg": "x"}},
        "50": {"class_type": "StudioSampler", "inputs": {"enabled": 0, "seed": "5"}},
    }
    expected = copy.deepcopy(workflow)
    expected["3"]["inputs"].update(seed=5, cfg=1.0)
    expected["9"]["inputs"]["filename_prefix"] = "7"
    expected["40"]["inputs"]["adapt_denoise_steps"] = False
    expected["41"]["inputs"].update(batch_offset=2, adapt_denoise_steps=True)
    expected["28"]["inputs"].update(crop_factor=1.5, tracking_src_vid=False)
    written = _bundled_workflow(comfy, workflow)
    assert written == expected
    assert written["40"]["inputs"]["adapt_denoise_steps"] is False
    assert written["41"]["inputs"]["adapt_denoise_steps"] is True
    # 0.0 for an INT is the same JSON number as 0, which comfy run takes.
    assert written["40"]["inputs"]["batch_offset"] == 0


def test_issue10_a_workflow_that_runs_as_tasks_holds_its_values_as_comfyui_reads_them(
    comfy, monkeypatch
):
    """Its lists stay marked for the task script, which puts each task's value in a Create List."""
    _node_definitions(monkeypatch, DEFINITIONS)
    workflow = _values_workflow(
        **{
            "40": {
                "class_type": "ADE_AnimateDiffSamplingSettings",
                "inputs": {"batch_offset": 0, "noise_type": "FreeNoise", "adapt_denoise_steps": ""},
            }
        }
    )
    workflow["3"]["inputs"]["cfg"] = "7.5"
    written = _bundled_workflow(comfy, workflow)
    assert written["3"]["inputs"] == {"seed": ["5", 0], "model": ["4", 0], "cfg": 7.5}
    assert written["5"]["class_type"] == "DeadlineIntValues"
    assert written["5"]["_meta"]["deadline_task"] == "seed"
    assert written["40"]["inputs"]["adapt_denoise_steps"] is False


def test_issue10_the_artists_workflow_is_left_as_it_is(comfy, monkeypatch):
    """Only the job's copy changes. The plan reads the workflow as the panel sent it."""
    _node_definitions(monkeypatch, DEFINITIONS)
    workflow = {
        **copy.deepcopy(WORKFLOW),
        "40": {
            "class_type": "ADE_AnimateDiffSamplingSettings",
            "inputs": {"batch_offset": 0, "noise_type": "FreeNoise", "adapt_denoise_steps": 0},
        },
    }
    original = copy.deepcopy(workflow)
    routes = comfy.routes
    template = submit.resolve_job_template()
    prepared = routes._prepare({"workflow": workflow}, workflow, template, submit.load_config())
    assert workflow == original
    assert prepared.tasks.workflow["40"]["inputs"]["adapt_denoise_steps"] is False
    assert [(c.node_id, c.input, c.value, c.converted) for c in prepared.conversions] == [
        ("40", "adapt_denoise_steps", 0, False)
    ]
    status, plan = run(call(comfy, "/deadline/plan", {"workflow": workflow, "name": "fox"}))
    assert status == 200, plan
    # The only warning is WORKFLOW's own, about its checkpoint: ComfyUI takes these values.
    [warning] = plan["warnings"]
    assert "m.safetensors" in warning


def _comfy_api(monkeypatch, finalize) -> type:
    """
    Stands in for ComfyUI's comfy_api, with V3 nodes' base class, which it returns. Without
    finalize, its _io has no get_finalized_class_inputs, as if ComfyUI had renamed it.
    """
    base = type("_ComfyNodeInternal", (), {})
    internal = types.SimpleNamespace(_ComfyNodeInternal=base)
    io_module = types.SimpleNamespace(
        **({} if finalize is None else {"get_finalized_class_inputs": finalize})
    )
    latest = types.SimpleNamespace(_io=io_module)
    api = types.SimpleNamespace(internal=internal, latest=latest)
    modules = {
        "comfy_api": api,
        "comfy_api.internal": internal,
        "comfy_api.latest": latest,
        "comfy_api.latest._io": io_module,
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    return base


def test_issue10_v3_nodes_are_read_with_the_dynamic_inputs_they_have(comfy, monkeypatch):
    """
    validate_inputs reads a V3 node's inputs from get_finalized_class_inputs, which adds those of
    the option a dynamic combo chose, named under the combo.
    """
    calls = []

    def finalize(definition, inputs, include_hidden=False):
        calls.append(dict(inputs))
        required = dict(definition["required"])
        required[f"mode.{inputs['mode']}"] = ("FLOAT", {})
        return {"required": required, "optional": {}}, None, {}

    base = _comfy_api(monkeypatch, finalize)
    dynamic: dict[str, Any] = {
        "required": {"mode": ("COMFY_DYNAMICCOMBO_V3", {}), "enabled": ("BOOLEAN",)}
    }
    _node_definitions(
        monkeypatch,
        {
            **DEFINITIONS,
            "StudioDynamic": type(
                "StudioDynamic", (base,), {"INPUT_TYPES": classmethod(lambda cls: dynamic)}
            ),
            "StudioLegacy": {"required": {"enabled": ("BOOLEAN",)}},
        },
    )
    workflow = {
        **copy.deepcopy(WORKFLOW),
        "20": {
            "class_type": "StudioDynamic",
            "inputs": {"mode": "a", "mode.a": "0.5", "mode.b": "x", "enabled": 0},
        },
        "21": {"class_type": "StudioDynamic", "inputs": {"mode": "b", "mode.b": True}},
        "22": {"class_type": "StudioLegacy", "inputs": {"enabled": ""}},
    }
    written = _bundled_workflow(comfy, workflow)
    assert written["20"]["inputs"] == {"mode": "a", "mode.a": 0.5, "mode.b": "x", "enabled": False}
    assert written["21"]["inputs"] == {"mode": "b", "mode.b": 1.0}
    assert written["22"]["inputs"] == {"enabled": False}
    assert calls == [workflow["20"]["inputs"], workflow["21"]["inputs"]]


def test_issue10_a_node_whose_inputs_cant_be_read_keeps_its_values(comfy, monkeypatch, caplog):
    class Broken:
        @classmethod
        def INPUT_TYPES(cls):
            raise RuntimeError("its models folder is missing")

    _node_definitions(monkeypatch, {**DEFINITIONS, "Broken": Broken})
    workflow = {
        **copy.deepcopy(WORKFLOW),
        "20": {"class_type": "Broken", "inputs": {"enabled": 0}},
        "21": {"class_type": "Broken", "inputs": {"enabled": ""}},
        "40": {
            "class_type": "ADE_AnimateDiffSamplingSettings",
            "inputs": {"batch_offset": 0, "noise_type": "FreeNoise", "adapt_denoise_steps": 0},
        },
    }
    with caplog.at_level("WARNING", logger=comfy.routes.logger.name):
        written = _bundled_workflow(comfy, workflow)
    assert written["20"]["inputs"] == {"enabled": 0}
    assert written["21"]["inputs"] == {"enabled": ""}
    assert written["40"]["inputs"]["adapt_denoise_steps"] is False
    # Once for the node type.
    assert caplog.text.count("couldn't read the inputs of Broken, so the job runs its values") == 1


def test_issue10_v3_nodes_are_read_as_declared_when_comfyui_moved_their_dynamic_inputs(
    comfy, monkeypatch
):
    """
    Without get_finalized_class_inputs, a V3 node's INPUT_TYPES() still has its other inputs, so
    their values are read as ComfyUI reads them, as are other nodes'.
    """
    base = _comfy_api(monkeypatch, None)
    _node_definitions(
        monkeypatch,
        {
            **DEFINITIONS,
            "StudioV3": type(
                "StudioV3",
                (base,),
                {"INPUT_TYPES": classmethod(lambda cls: {"required": {"enabled": ("BOOLEAN",)}})},
            ),
        },
    )
    workflow = {
        **copy.deepcopy(WORKFLOW),
        "20": {"class_type": "StudioV3", "inputs": {"enabled": 0}},
        "40": {
            "class_type": "ADE_AnimateDiffSamplingSettings",
            "inputs": {"batch_offset": 0, "noise_type": "FreeNoise", "adapt_denoise_steps": ""},
        },
    }
    written = _bundled_workflow(comfy, workflow)
    assert written["20"]["inputs"]["enabled"] is False
    assert written["40"]["inputs"]["adapt_denoise_steps"] is False


def test_issue10_each_node_types_definition_is_read_once_for_a_workflow(comfy, monkeypatch):
    """
    Some packs' INPUT_TYPES() list folders, such as Video Combine's formats, so each node type's
    is read once for a workflow. A V3 node still gets the dynamic inputs of its own inputs.
    """
    read: list[str] = []
    finalized: list[dict] = []

    def finalize(definition, inputs, include_hidden=False):
        finalized.append(dict(inputs))
        return definition, None, {}

    base = _comfy_api(monkeypatch, finalize)

    def node_type(name: str, definition: dict, *bases: type) -> type:
        def input_types(cls):
            read.append(name)
            return definition

        return type(name, bases, {"INPUT_TYPES": classmethod(input_types)})

    flag = {"required": {"enabled": ("BOOLEAN",)}}
    _node_definitions(
        monkeypatch,
        {"StudioV1": node_type("StudioV1", flag), "StudioV3": node_type("StudioV3", flag, base)},
    )
    workflow = {
        "1": {"class_type": "StudioV1", "inputs": {"enabled": 0}},
        "2": {"class_type": "StudioV1", "inputs": {"enabled": 1}},
        "3": {"class_type": "StudioV3", "inputs": {"enabled": ""}},
        "4": {"class_type": "StudioV3", "inputs": {"enabled": "on"}},
        "5": {"class_type": "Elsewhere", "inputs": {"enabled": 0}},
    }
    checked = check_prompt(workflow, comfy.routes._comfyui_input_types())
    # As JSON, since 0 == False.
    enabled = [checked.workflow[key]["inputs"]["enabled"] for key in "12345"]
    assert json.dumps(enabled) == "[false, true, false, true, 0]"
    assert read == ["StudioV1", "StudioV3"]
    assert finalized == [workflow["3"]["inputs"], workflow["4"]["inputs"]]
    # The next workflow reads them again, so a pack's changed folders count.
    check_prompt(workflow, comfy.routes._comfyui_input_types())
    assert read == ["StudioV1", "StudioV3"] * 2


def test_issue10_a_node_type_whose_definition_raises_is_read_once(comfy, monkeypatch, caplog):
    read = []

    class Broken:
        @classmethod
        def INPUT_TYPES(cls):
            read.append("Broken")
            raise RuntimeError("its models folder is missing")

    _node_definitions(monkeypatch, {"Broken": Broken, **DEFINITIONS})
    workflow = {
        "1": {"class_type": "Broken", "inputs": {"enabled": 0}},
        "2": {"class_type": "Broken", "inputs": {"enabled": ""}},
        "3": {"class_type": "KSampler", "inputs": {"seed": "5"}},
    }
    with caplog.at_level("WARNING", logger=comfy.routes.logger.name):
        checked = check_prompt(workflow, comfy.routes._comfyui_input_types())
    assert read == ["Broken"]
    assert checked.workflow["1"] == workflow["1"] and checked.workflow["2"] == workflow["2"]
    assert checked.workflow["3"]["inputs"] == {"seed": 5}
    assert caplog.text.count("couldn't read the inputs of Broken") == 1


class _VideoCombine:
    """VideoHelperSuite's Video Combine, which declares save_output a BOOLEAN."""

    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "filename_prefix": ("STRING", {"default": "AnimateDiff"}),
                "save_output": ("BOOLEAN", {"default": True}),
            }
        }


@pytest.mark.parametrize("save_output, warns", [(0, True), ("", True), (1, False), ("x", False)])
def test_issue10_the_plan_warns_when_save_output_is_off_as_comfyui_reads_it(
    comfy, monkeypatch, save_output, warns
):
    """
    ComfyUI reads 0 or "" for save_output as off, so Video Combine saves into the temp folder and
    the job fails once it renders. The warning reads the values as the job runs them.
    """
    # The checkpoint loader is known, so it's known not to save.
    loader = {"required": {"ckpt_name": (["m.safetensors"],)}}
    _node_definitions(
        monkeypatch,
        {**DEFINITIONS, "CheckpointLoaderSimple": loader, "VHS_VideoCombine": _VideoCombine},
    )
    combine = _video_combine(True)
    combine["inputs"]["save_output"] = save_output
    workflow = _rendered(n9=combine)
    status, plan = run(call(comfy, "/deadline/plan", {"workflow": workflow, "name": "fox"}))
    assert status == 200, plan
    others = [w for w in plan["warnings"] if "m.safetensors" not in w]
    off = NOTHING_SAVED.format(
        "Video Combine #9 (save_output is off)", _TURN_ON.format("Video Combine #9")
    )
    assert others == ([off] if warns else [])
    assert _bundled_workflow(comfy, workflow)["9"]["inputs"]["save_output"] is (not warns)


@pytest.mark.parametrize("system", ["win32", "linux", "darwin"])
def test_bundles_name_windows_models_as_the_workers_list_them(comfy, monkeypatch, system):
    """
    ComfyUI on Windows lists a model in a subfolder as SD1.5\\3d\\x.safetensors, and the Linux
    workers as SD1.5/3d/x.safetensors. On Linux and macOS, \\ can be part of a file name.
    """
    monkeypatch.setattr(
        comfy.routes,
        "with_forward_slash_model_names",
        lambda workflow: submit.with_forward_slash_model_names(workflow, system),
    )
    checkpoint = _local_checkpoint(comfy, "SD1.5/3d/disney.safetensors")
    workflow: dict[str, Any] = {
        **WORKFLOW,
        "4": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": {"ckpt_name": "SD1.5\\3d\\disney.safetensors"},
        },
        "5": {
            "class_type": "Power Lora Loader (rgthree)",
            "inputs": {"lora_1": {"on": True, "lora": "styles\\ink.safetensors", "strength": 1}},
        },
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": "a \\(red\\) fox"}},
        "7": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": {"ckpt_name": "C:\\models\\x.safetensors"},
        },
        "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": "renders\\shot"}},
    }
    expected = {key: copy.deepcopy(node["inputs"]) for key, node in workflow.items()}
    if system == "win32":
        expected["4"]["ckpt_name"] = "SD1.5/3d/disney.safetensors"
        expected["5"]["lora_1"]["lora"] = "styles/ink.safetensors"
    status, response = run(call(comfy, "/deadline/bundle", {"workflow": workflow, "name": "fox"}))
    assert status == 200, response
    bundle = Path(response["job_bundle"])
    written = json.loads((bundle / "fox_api.json").read_text())
    assert {key: node["inputs"] for key, node in written.items()} == expected
    # The model is attached from the same file either way, and its folder type's root is the one
    # that the worker finds SD1.5/3d/disney.safetensors in.
    references = yaml.safe_load((bundle / "asset_references.yaml").read_text())
    assert references["assetReferences"]["inputs"]["filenames"] == [str(checkpoint)]
    saved = yaml.safe_load((bundle / "parameter_values.yaml").read_text())["parameterValues"]
    values = {item["name"]: item["value"] for item in saved}
    assert values["ComfyModelRoot0"] == str(checkpoint.parents[2])


def _local_lora(comfy, name):
    lora = comfy.tmp_path / "models" / "loras" / name
    lora.parent.mkdir(parents=True, exist_ok=True)
    lora.write_bytes(b"lora")
    return lora


# rgthree's Power Lora Loader holds each LoRA in a dict, and loads it only while "on" is true.
def _power_lora_loader(**loras: dict) -> dict:
    return {"class_type": "Power Lora Loader (rgthree)", "inputs": {"model": ["4", 0], **loras}}


def test_plan_attaches_models_in_nested_inputs_and_warns_about_missing_ones(comfy, monkeypatch):
    fake_cli(monkeypatch, comfy.tmp_path, "")
    lora = _local_lora(comfy, "krea2/turbo.safetensors")
    workflow = {
        **WORKFLOW,
        # With /, so that this tests the nesting on every OS, not the \\ of a Windows name.
        "25": _power_lora_loader(
            lora_1={"on": True, "lora": "krea2/turbo.safetensors", "strength": 1},
            lora_2={"on": True, "lora": "gone.safetensors", "strength": 1},
            # Switched off, so the job doesn't need it.
            lora_3={"on": False, "lora": "off.safetensors", "strength": 1},
        ),
    }
    status, plan = run(call(comfy, "/deadline/plan", {"workflow": workflow, "name": "fox"}))
    assert status == 200, plan
    assert plan["localModels"] == [
        {
            "id": "loras/krea2/turbo.safetensors",
            "name": "krea2/turbo.safetensors",
            "directory": "loras",
            "path": str(lora),
        }
    ]
    # The LoRA that's switched off isn't loaded, so it doesn't get a warning.
    assert plan["warnings"] == [
        (
            "gone.safetensors, m.safetensors won't be attached. Put it in this machine's ComfyUI "
            "models folder so that the job attaches it. Otherwise, the job fails unless the "
            "workers already have it."
        )
    ]


def test_bundles_attach_nested_models_by_the_name_the_job_loads_on_windows(comfy, monkeypatch):
    """
    The job's workflow names the LoRA krea2/turbo.safetensors, and the loras folder it's attached
    from is the root the worker finds that name in.
    """
    monkeypatch.setattr(
        comfy.routes,
        "with_forward_slash_model_names",
        lambda workflow: submit.with_forward_slash_model_names(workflow, "win32"),
    )
    lora = _local_lora(comfy, "krea2/turbo.safetensors")
    _local_lora(comfy, "krea2/off.safetensors")
    workflow = {
        **WORKFLOW,
        "19": _power_lora_loader(
            lora_1={"on": False, "lora": "krea2\\off.safetensors", "strength": 0.25}
        ),
        "25": _power_lora_loader(
            lora_1={"on": True, "lora": "krea2\\turbo.safetensors", "strength": 1}
        ),
    }
    status, response = run(call(comfy, "/deadline/bundle", {"workflow": workflow, "name": "fox"}))
    assert status == 200, response
    bundle = Path(response["job_bundle"])
    written = json.loads((bundle / "fox_api.json").read_text())
    assert written["25"]["inputs"]["lora_1"]["lora"] == "krea2/turbo.safetensors"
    assert written["19"]["inputs"]["lora_1"]["lora"] == "krea2/off.safetensors"
    # The LoRA that's switched off isn't attached, even though this machine has it.
    references = yaml.safe_load((bundle / "asset_references.yaml").read_text())
    assert references["assetReferences"]["inputs"]["filenames"] == [str(lora)]
    template = yaml.safe_load((bundle / "template.yaml").read_text())
    [roots] = [
        environment["variables"]["COMFYUI_MODEL_ROOTS"]
        for environment in template["jobEnvironments"]
        if "COMFYUI_MODEL_ROOTS" in (environment.get("variables") or {})
    ]
    assert json.loads(roots) == [["loras", "COMFYUI_MODEL_ROOT_0"]]
    saved = yaml.safe_load((bundle / "parameter_values.yaml").read_text())["parameterValues"]
    values = {item["name"]: item["value"] for item in saved}
    assert values["ComfyModelRoot0"] == str(lora.parents[1])
    # Only WORKFLOW's own checkpoint, which this machine doesn't have.
    assert [w for w in response["warnings"] if "won't be attached" in w] == [
        (
            "m.safetensors won't be attached. Put it in this machine's ComfyUI models folder so "
            "that the job attaches it. Otherwise, the job fails unless the workers already have it."
        )
    ]


MISSING_CHECKPOINT = (
    "m.safetensors won't be attached. Put it in this machine's ComfyUI models folder so that the "
    "job attaches it. Otherwise, the job fails unless the workers already have it."
)
# Impact Pack 01's negative prompt, which a local run reads easynegative and badhandv4 from.
NEGATIVE = "embedding:easynegative, (embedding:badhandv4:1.2), lowres, embedding:missingneg"


def _local_embeddings(comfy, *names: str) -> list[Path]:
    """ComfyUI's embeddings folder, with these files in it."""
    root = comfy.tmp_path / "models" / "embeddings"
    comfy.routes.folder_paths.folder_names_and_paths["embeddings"] = (
        [str(root)],
        {".safetensors", ".pt", ".bin"},
    )
    files = [root / name for name in names]
    for path in files:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"embedding")
    return files


def _negative_prompt(text: str = NEGATIVE) -> dict[str, Any]:
    return {
        **WORKFLOW,
        "7": {"class_type": "CLIPTextEncode", "inputs": {"text": text, "clip": ["4", 1]}},
    }


def test_plan_attaches_embeddings_named_in_prompts_and_warns_about_missing_ones(comfy):
    """
    A local run loads embedding:easynegative and embedding:badhandv4 from the embeddings folder.
    On a worker without them, ComfyUI leaves them out, and says so only in its server's log.
    """
    easynegative, badhand = _local_embeddings(comfy, "easynegative.safetensors", "badhandv4.pt")
    status, plan = run(
        call(comfy, "/deadline/plan", {"workflow": _negative_prompt(), "name": "fox"})
    )
    assert status == 200, plan
    assert plan["localModels"] == [
        {
            "id": "embeddings/badhandv4.pt",
            "name": "badhandv4.pt",
            "directory": "embeddings",
            "path": str(badhand),
        },
        {
            "id": "embeddings/easynegative.safetensors",
            "name": "easynegative.safetensors",
            "directory": "embeddings",
            "path": str(easynegative),
        },
    ]
    assert plan["warnings"] == [
        MISSING_CHECKPOINT,
        (
            "embedding:missingneg won't be attached. Put it in this machine's ComfyUI embeddings "
            "folder so that the job attaches it. Otherwise, ComfyUI leaves it out of the prompt "
            "unless the workers already have it."
        ),
    ]


def test_plan_doesnt_warn_about_prompts_without_embeddings(comfy):
    _local_embeddings(comfy, "easynegative.safetensors")
    workflow = _negative_prompt("a fox, text embedding model, Embedding:easynegative, lowres")
    status, plan = run(call(comfy, "/deadline/plan", {"workflow": workflow, "name": "fox"}))
    assert status == 200, plan
    assert plan["localModels"] == []
    assert plan["warnings"] == [MISSING_CHECKPOINT]


def test_bundles_attach_embeddings_through_a_model_root(comfy):
    """
    On the worker, ComfyUI's embeddings folder is the attached one, so it loads each embedding by
    the name in the prompt, which the job's workflow keeps as it is.
    """
    easynegative, badhand = _local_embeddings(comfy, "easynegative.safetensors", "styles/bad.pt")
    workflow = _negative_prompt("embedding:easynegative, embedding:styles/bad, embedding:bad")
    original = copy.deepcopy(workflow)
    status, response = run(call(comfy, "/deadline/bundle", {"workflow": workflow, "name": "fox"}))
    assert status == 200, response
    bundle = Path(response["job_bundle"])
    references = yaml.safe_load((bundle / "asset_references.yaml").read_text())
    assert references["assetReferences"]["inputs"]["filenames"] == sorted(
        [str(easynegative), str(badhand)]
    )
    # One root for both, the one ComfyUI on the worker searches, with the folders inside it.
    assert _mapped_model_folders(bundle) == {"embeddings": [str(easynegative.parent)]}
    written = json.loads((bundle / "fox_api.json").read_text())
    assert written["7"] == original["7"]
    assert workflow == original
    assert response["warnings"] == [MISSING_CHECKPOINT]


def _embeddings_on(comfy, monkeypatch, platform: str) -> None:
    """The panel's embedding lookup, as on platform."""
    monkeypatch.setattr(
        comfy.routes,
        "find_workflow_local_embeddings",
        functools.partial(local_assets.find_workflow_local_embeddings, platform=platform),
    )


def _folder_link(link: Path, target: Path) -> None:
    """A link to a folder: a directory junction on Windows, which needs no privilege."""
    if sys.platform == "win32":
        import _winapi

        _winapi.CreateJunction(str(target), str(link))
    else:
        link.symlink_to(target, target_is_directory=True)


def test_bundles_rewrite_only_the_embeddings_this_machine_has(comfy, monkeypatch):
    """
    The job's copy names each embedding this machine has as the workers load it, and nothing
    else: text that isn't a prompt can look like one.
    """
    named: list = []

    def written(workflow, names):
        named.append(names)
        return submit.with_embedding_names(workflow, names)

    monkeypatch.setattr(comfy.routes, "with_embedding_names", written)
    _local_embeddings(comfy, "easynegative.safetensors")
    workflow = _negative_prompt("embedding:easynegative, embedding:gone\\x, a \\(red\\) fox")
    status, response = run(call(comfy, "/deadline/bundle", {"workflow": workflow, "name": "fox"}))
    assert status == 200, response
    assert named == [{"easynegative": "easynegative"}]
    written_workflow = json.loads((Path(response["job_bundle"]) / "fox_api.json").read_text())
    assert written_workflow["7"] == workflow["7"]


def test_bundles_warn_about_an_embedding_the_artist_removed(comfy):
    easynegative, _ = _local_embeddings(comfy, "easynegative.safetensors", "badhandv4.pt")
    body = {
        "workflow": _negative_prompt(),
        "name": "fox",
        "excludedModels": ["embeddings/badhandv4.pt"],
    }
    status, response = run(call(comfy, "/deadline/bundle", body))
    assert status == 200, response
    bundle = Path(response["job_bundle"])
    references = yaml.safe_load((bundle / "asset_references.yaml").read_text())
    assert references["assetReferences"]["inputs"]["filenames"] == [str(easynegative)]
    assert response["warnings"] == [
        MISSING_CHECKPOINT,
        (
            "embedding:missingneg won't be attached. Put it in this machine's ComfyUI embeddings "
            "folder so that the job attaches it. Otherwise, ComfyUI leaves it out of the prompt "
            "unless the workers already have it."
        ),
        (
            "embedding:badhandv4 won't be attached, since you removed it under Attachments. "
            "ComfyUI on the workers leaves it out of the prompt unless they already have it."
        ),
    ]


def test_old_templates_stage_embeddings_in_the_bundle(comfy, monkeypatch):
    """An older template's ModelDirectory lists each folder in it, embeddings too."""
    _use_legacy_model_template(comfy, monkeypatch)
    [easynegative] = _local_embeddings(comfy, "easynegative.safetensors")
    workflow = _negative_prompt("embedding:easynegative")
    status, response = run(call(comfy, "/deadline/bundle", {"workflow": workflow, "name": "fox"}))
    assert status == 200, response
    staged = Path(response["job_bundle"]) / "local_models" / "embeddings" / easynegative.name
    assert staged.samefile(easynegative)
    assert response["warnings"] == [MISSING_CHECKPOINT]


def test_bundles_warn_about_an_embedding_that_cant_be_staged(comfy, monkeypatch):
    _use_legacy_model_template(comfy, monkeypatch)
    _local_embeddings(comfy, "easynegative.safetensors")

    def fail(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(comfy.routes, "stage_local_models", fail)
    workflow = _negative_prompt("embedding:easynegative")
    status, response = run(call(comfy, "/deadline/bundle", {"workflow": workflow, "name": "fox"}))
    assert status == 200, response
    assert response["warnings"] == [
        MISSING_CHECKPOINT,
        (
            "embedding:easynegative won't be attached, since it couldn't be copied into the job "
            "bundle. ComfyUI on the workers leaves it out of the prompt unless they already have "
            "it."
        ),
    ]


def test_plan_warns_about_embeddings_when_the_template_cant_attach_models(comfy, monkeypatch):
    template = comfy.tmp_path / "template.yaml"
    template.write_text(
        "specificationVersion: jobtemplate-2023-09\nname: x\n"
        "parameterDefinitions:\n- name: WorkflowFile\n  type: PATH\n"
        "steps:\n- name: s\n  script:\n    actions:\n      onRun:\n        command: 'true'\n"
    )
    monkeypatch.setenv(submit.TEMPLATE_ENV_VAR, str(template))
    _local_embeddings(comfy, "easynegative.safetensors")
    workflow = _negative_prompt("embedding:easynegative")
    status, plan = run(call(comfy, "/deadline/plan", {"workflow": workflow, "name": "fox"}))
    assert status == 200, plan
    assert plan["localModels"] == []
    assert plan["warnings"][1:] == [
        (
            "embedding:easynegative won't be attached, since the job template has no "
            "ModelDirectory parameter to attach models through. ComfyUI on the workers leaves it "
            "out of the prompt unless they already have it."
        )
    ]


def test_plan_warns_about_an_embedding_named_with_other_capitals_on_linux(comfy, monkeypatch):
    """Like the workers, ComfyUI on Linux doesn't load embedding:EasyNegative either."""
    _embeddings_on(comfy, monkeypatch, "linux")
    _local_embeddings(comfy, "easynegative.safetensors")
    workflow = _negative_prompt("embedding:EasyNegative, lowres")
    status, plan = run(call(comfy, "/deadline/plan", {"workflow": workflow, "name": "fox"}))
    assert status == 200, plan
    assert plan["localModels"] == []
    assert plan["warnings"] == [
        MISSING_CHECKPOINT,
        (
            "embedding:EasyNegative won't be attached, since its file on this machine, "
            "easynegative.safetensors, is spelled with other capitals, and ComfyUI on the "
            "workers, which run Linux, tells capitals apart. Write the name as the file is "
            "spelled so that the job attaches it. ComfyUI on the workers leaves it out of the "
            "prompt unless they already have it."
        ),
    ]


@pytest.mark.parametrize("system", ["win32", "darwin"])
def test_bundles_name_an_embedding_as_its_file_is_spelled_on_windows_and_macos(
    comfy, monkeypatch, system
):
    """
    ComfyUI on Windows and macOS loads embedding:EasyNegative from easynegative.safetensors, so
    the job attaches it, and its copy names it as the workers load it. ComfyUI doesn't make the
    name into tokens of the prompt, so the image is the same.
    """
    _embeddings_on(comfy, monkeypatch, system)
    [easynegative] = _local_embeddings(comfy, "easynegative.safetensors")
    workflow = _negative_prompt("(embedding:EasyNegative:1.2), embedding:EASYNEGATIVE, lowres")
    original = copy.deepcopy(workflow)
    status, response = run(call(comfy, "/deadline/bundle", {"workflow": workflow, "name": "fox"}))
    assert status == 200, response
    bundle = Path(response["job_bundle"])
    references = yaml.safe_load((bundle / "asset_references.yaml").read_text())
    assert references["assetReferences"]["inputs"]["filenames"] == [str(easynegative)]
    written = json.loads((bundle / "fox_api.json").read_text())
    assert written["7"]["inputs"]["text"] == (
        "(embedding:easynegative:1.2), embedding:easynegative, lowres"
    )
    assert workflow == original
    assert response["warnings"] == [MISSING_CHECKPOINT]


def test_plan_warns_about_an_embedding_that_a_link_leads_out_to(comfy):
    """A link in the embeddings folder can lead anywhere, so only model files come through it."""
    _local_embeddings(comfy, "easynegative.safetensors")
    home = comfy.tmp_path / "home"
    (home / ".aws").mkdir(parents=True)
    (home / ".aws" / "credentials").write_text("[default]")
    _folder_link(comfy.tmp_path / "models" / "embeddings" / "linked", home)
    workflow = _negative_prompt("embedding:credentials, lowres")
    status, plan = run(call(comfy, "/deadline/plan", {"workflow": workflow, "name": "fox"}))
    assert status == 200, plan
    assert plan["localModels"] == []
    assert plan["warnings"] == [
        MISSING_CHECKPOINT,
        (
            "embedding:credentials won't be attached, since a link in the embeddings folder "
            "leads to its file on this machine, linked/.aws/credentials, and only a file whose "
            "name ends in a model extension, such as .safetensors or .pt, is attached through a "
            "link. ComfyUI on the workers leaves it out of the prompt unless they already have "
            "it."
        ),
    ]


def test_plan_doesnt_say_to_add_an_embedding_it_didnt_search_for(comfy, monkeypatch):
    """Past the folders it searches, a missing name can be in the ones it didn't."""
    monkeypatch.setattr(local_assets, "MAX_EMBEDDING_FOLDERS", 2)
    monkeypatch.setattr(comfy.routes, "MAX_EMBEDDING_FOLDERS", 2)
    _local_embeddings(comfy, "a/easynegative.safetensors", "b/later.pt")
    workflow = _negative_prompt("embedding:easynegative, embedding:later, embedding:missingneg")
    status, plan = run(call(comfy, "/deadline/plan", {"workflow": workflow, "name": "fox"}))
    assert status == 200, plan
    assert [model["id"] for model in plan["localModels"]] == [
        "embeddings/a/easynegative.safetensors"
    ]
    assert plan["warnings"] == [
        MISSING_CHECKPOINT,
        (
            "embedding:later, embedding:missingneg won't be attached, since it isn't in the "
            "first 2 folders of ComfyUI's embeddings folders, and the submitter doesn't search "
            "more. ComfyUI on the workers leaves it out of the prompt unless they already have "
            "it."
        ),
    ]


def test_plan_warns_about_every_embedding_when_it_cant_look_them_up(comfy, monkeypatch):
    lookup = comfy.routes.find_workflow_local_embeddings

    def fail(workflow, folders):
        if folders:
            raise OSError("the disk went away")
        return lookup(workflow, folders)

    monkeypatch.setattr(comfy.routes, "find_workflow_local_embeddings", fail)
    _local_embeddings(comfy, "easynegative.safetensors")
    workflow = _negative_prompt("embedding:easynegative, embedding:badhandv4")
    status, plan = run(call(comfy, "/deadline/plan", {"workflow": workflow, "name": "fox"}))
    assert status == 200, plan
    assert plan["localModels"] == []
    assert plan["warnings"] == [
        MISSING_CHECKPOINT,
        (
            "embedding:badhandv4, embedding:easynegative won't be attached. Put it in this "
            "machine's ComfyUI embeddings folder so that the job attaches it. Otherwise, ComfyUI "
            "leaves it out of the prompt unless the workers already have it."
        ),
    ]


def test_bundles_keep_the_other_copy_of_an_embedding_the_artist_removed_one_of(comfy):
    """ComfyUI loads either copy of an embedding in two folders, so the other is enough."""
    _, styles = _local_embeddings(comfy, "badhandv4.pt", "styles/badhandv4.pt")
    body: dict[str, Any] = {
        "workflow": _negative_prompt("embedding:badhandv4"),
        "name": "fox",
        "excludedModels": ["embeddings/badhandv4.pt"],
    }
    status, response = run(call(comfy, "/deadline/bundle", body))
    assert status == 200, response
    bundle = Path(response["job_bundle"])
    references = yaml.safe_load((bundle / "asset_references.yaml").read_text())
    assert references["assetReferences"]["inputs"]["filenames"] == [str(styles)]
    assert response["warnings"] == [MISSING_CHECKPOINT]
    # With both removed, it isn't attached.
    body["excludedModels"].append("embeddings/styles/badhandv4.pt")
    status, response = run(call(comfy, "/deadline/bundle", body))
    assert status == 200, response
    assert response["warnings"][1:] == [
        (
            "embedding:badhandv4 won't be attached, since you removed it under Attachments. "
            "ComfyUI on the workers leaves it out of the prompt unless they already have it."
        )
    ]


def _onnx_folder(comfy, *names: str) -> Path:
    """
    The onnx folder type, which Impact Pack registers for .onnx files (impact_pack.py:55), with
    these files in it. ONNXDetectorProvider lists its models from it.
    """
    root = comfy.tmp_path / "models" / "onnx"
    comfy.routes.folder_paths.folder_names_and_paths["onnx"] = ([str(root)], {".onnx"})
    for name in names:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(b"onnx")
    return root


def _onnx_detector(model_name: str) -> dict[str, Any]:
    """WORKFLOW, with Impact Pack's ONNXDetectorProvider in place of its checkpoint loader."""
    return {
        **WORKFLOW,
        "4": {"class_type": "ONNXDetectorProvider", "inputs": {"model_name": model_name}},
    }


def test_plan_attaches_onnx_models_from_their_folder(comfy, monkeypatch):
    """
    Impact 05: the model wasn't attached and nothing warned, so on the worker "the server reports
    0 installed options for model_name". As ComfyUI lists the folder, the model is one of the
    node's choices, and it's attached as any other model is.
    """
    model = _onnx_folder(comfy, "yolov8n-face-lindevs.onnx") / "yolov8n-face-lindevs.onnx"
    _node_definitions(
        monkeypatch,
        {"ONNXDetectorProvider": {"required": {"model_name": (["yolov8n-face-lindevs.onnx"],)}}},
    )
    workflow = _onnx_detector("yolov8n-face-lindevs.onnx")
    status, plan = run(call(comfy, "/deadline/plan", {"workflow": workflow, "name": "fox"}))
    assert status == 200, plan
    assert plan["localModels"] == [
        {
            "id": "onnx/yolov8n-face-lindevs.onnx",
            "name": "yolov8n-face-lindevs.onnx",
            "directory": "onnx",
            "path": str(model),
        }
    ]
    assert plan["warnings"] == []


def test_bundles_warn_about_an_onnx_model_the_artist_removed(comfy, monkeypatch):
    """It's one of the node's choices, but it's in a model folder, so the job needs it."""
    _onnx_folder(comfy, "yolov8n-face-lindevs.onnx")
    _node_definitions(
        monkeypatch,
        {"ONNXDetectorProvider": {"required": {"model_name": (["yolov8n-face-lindevs.onnx"],)}}},
    )
    body = {
        "workflow": _onnx_detector("yolov8n-face-lindevs.onnx"),
        "name": "fox",
        "excludedModels": ["onnx/yolov8n-face-lindevs.onnx"],
    }
    status, response = run(call(comfy, "/deadline/bundle", body))
    assert status == 200, response
    references = yaml.safe_load(
        (Path(response["job_bundle"]) / "asset_references.yaml").read_text()
    )
    assert references["assetReferences"]["inputs"]["filenames"] == []
    assert response["warnings"] == [
        (
            "yolov8n-face-lindevs.onnx won't be attached, since you removed it under Attachments. "
            "The job fails unless the workers already have it."
        )
    ]


def test_plan_warns_about_onnx_models_with_no_local_file(comfy, monkeypatch):
    _onnx_folder(comfy, "other.onnx")
    # ComfyUI lists the folder, where the model isn't, so it isn't one of the node's choices.
    _node_definitions(
        monkeypatch, {"ONNXDetectorProvider": {"required": {"model_name": (["other.onnx"],)}}}
    )
    workflow = _onnx_detector("yolov8n-face-lindevs.onnx")
    status, plan = run(call(comfy, "/deadline/plan", {"workflow": workflow, "name": "fox"}))
    assert status == 200, plan
    assert plan["localModels"] == []
    assert plan["warnings"] == [
        MISSING_CHECKPOINT.replace("m.safetensors", "yolov8n-face-lindevs.onnx")
    ]


def test_bundles_attach_onnx_models_by_the_name_the_job_loads_on_windows(comfy, monkeypatch):
    """ComfyUI on Windows lists an ONNX model in a subfolder with \\, and the workers with /."""
    monkeypatch.setattr(
        comfy.routes,
        "with_forward_slash_model_names",
        lambda workflow: submit.with_forward_slash_model_names(workflow, "win32"),
    )
    root = _onnx_folder(comfy, "faces/yolov8n-face-lindevs.onnx")
    workflow = _onnx_detector("faces\\yolov8n-face-lindevs.onnx")
    status, response = run(call(comfy, "/deadline/bundle", {"workflow": workflow, "name": "fox"}))
    assert status == 200, response
    bundle = Path(response["job_bundle"])
    written = json.loads((bundle / "fox_api.json").read_text())
    assert written["4"]["inputs"]["model_name"] == "faces/yolov8n-face-lindevs.onnx"
    references = yaml.safe_load((bundle / "asset_references.yaml").read_text())
    assert references["assetReferences"]["inputs"]["filenames"] == [
        str(root / "faces" / "yolov8n-face-lindevs.onnx")
    ]
    # The worker's onnx folder type is the attached folder, where it lists that name.
    assert _mapped_model_folders(bundle) == {"onnx": [str(root)]}
    assert response["warnings"] == []


# As comfyui_controlnet_aux's DWPose Estimator offers its models (node_wrappers/dwpose.py:54-72)
# and segment-anything-2's loader its own (nodes.py:23-32): fixed names they download. DW_POSE is
# DWPose Estimator's default pose model.
DW_POSE = "dw-ll_ucoco_384_bs5.torchscript.pt"
DW_PREPROCESSOR = {
    "required": {"image": ("IMAGE",)},
    "optional": {
        "bbox_detector": (
            ["None", "yolox_l.torchscript.pt", "yolox_l.onnx", "yolo_nas_l_fp16.onnx"],
            {"default": "yolox_l.onnx"},
        ),
        "pose_estimator": (
            [DW_POSE, "dw-ll_ucoco_384.onnx", "dw-ll_ucoco.onnx"],
            {"default": DW_POSE},
        ),
    },
}
SAM2_LOADER = {
    "required": {
        "model": (["sam2_hiera_base_plus.safetensors", "sam2_hiera_small.safetensors"],),
        "segmentor": (["single_image", "video", "automaskgenerator"],),
    }
}


@pytest.mark.parametrize("template", ["supplied", "without ModelDirectory"])
def test_fixed_choices_that_the_pack_downloads_dont_warn(comfy, monkeypatch, template):
    """
    controlnet_aux 03 and KJNodes 04 and 05: the advice to put these in the models folder can't
    work. The packs download them on the worker, into folders that the submitter doesn't attach
    models from, even after a local run. A checkpoint that's really missing isn't one of its
    loader's choices, since ComfyUI lists the folder, so it still warns.
    """
    if template != "supplied":
        no_models = comfy.tmp_path / "template.yaml"
        no_models.write_text(
            "specificationVersion: jobtemplate-2023-09\nname: x\n"
            "parameterDefinitions:\n- name: WorkflowFile\n  type: PATH\n"
            "steps:\n- name: s\n  script:\n    actions:\n      onRun:\n        command: 'true'\n"
        )
        monkeypatch.setenv(submit.TEMPLATE_ENV_VAR, str(no_models))
    # Where a local run left them: in controlnet_aux's annotators folder type, by repository,
    # and in models/sam2, which isn't a folder type.
    annotators = comfy.tmp_path / "custom_nodes" / "comfyui_controlnet_aux" / "ckpts"
    comfy.routes.folder_paths.folder_names_and_paths["annotators"] = ([str(annotators)], set())
    _onnx_folder(comfy)
    for path in (
        annotators / "hr16" / "DWPose-TorchScript-BatchSize5" / DW_POSE,
        annotators / "yzd-v" / "DWPose" / "yolox_l.onnx",
        comfy.tmp_path / "models" / "sam2" / "sam2_hiera_small.safetensors",
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"model")
    _node_definitions(
        monkeypatch,
        {
            "DWPreprocessor": DW_PREPROCESSOR,
            "DownloadAndLoadSAM2Model": SAM2_LOADER,
            # As ComfyUI lists the checkpoints folder, where m.safetensors isn't.
            "CheckpointLoaderSimple": {"required": {"ckpt_name": (["other.safetensors"],)}},
        },
    )
    workflow = {
        **WORKFLOW,
        "28": {
            "class_type": "DWPreprocessor",
            "inputs": {"bbox_detector": "yolox_l.onnx", "pose_estimator": DW_POSE},
        },
        "106": {
            "class_type": "DownloadAndLoadSAM2Model",
            "inputs": {"model": "sam2_hiera_small.safetensors", "segmentor": "single_image"},
        },
    }
    status, plan = run(call(comfy, "/deadline/plan", {"workflow": workflow, "name": "fox"}))
    assert status == 200, plan
    assert plan["localModels"] == []
    assert plan["warnings"] == [
        (
            MISSING_CHECKPOINT
            if template == "supplied"
            else (
                "m.safetensors won't be attached, since the job template has no ModelDirectory "
                "parameter to attach models through. The job fails unless the workers already "
                "have it."
            )
        )
    ]


def test_bundles_dont_warn_about_fixed_choices_that_the_pack_downloads(comfy, monkeypatch):
    """The job's warnings are the plan's, and the job doesn't attach the pack's models."""
    _node_definitions(
        monkeypatch,
        {
            "DWPreprocessor": DW_PREPROCESSOR,
            "CheckpointLoaderSimple": {"required": {"ckpt_name": (["other.safetensors"],)}},
        },
    )
    workflow = {
        **WORKFLOW,
        "28": {
            "class_type": "DWPreprocessor",
            "inputs": {"bbox_detector": "yolox_l.onnx", "pose_estimator": "dw-ll_ucoco.onnx"},
        },
    }
    status, response = run(call(comfy, "/deadline/bundle", {"workflow": workflow, "name": "fox"}))
    assert status == 200, response
    assert response["warnings"] == [MISSING_CHECKPOINT]
    references = yaml.safe_load(
        (Path(response["job_bundle"]) / "asset_references.yaml").read_text()
    )
    assert references["assetReferences"]["inputs"]["filenames"] == []
    written = json.loads((Path(response["job_bundle"]) / "fox_api.json").read_text())
    assert written["28"]["inputs"]["bbox_detector"] == "yolox_l.onnx"


def _checkpoint(comfy) -> None:
    """WORKFLOW's checkpoint, so that the model warnings are about the other models."""
    path = comfy.tmp_path / "models" / "checkpoints" / "m.safetensors"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"m")


def _files(root: Path, *names: str) -> None:
    for name in names:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(b"x")


def test_plan_warns_about_models_a_node_lists_from_another_folder(comfy, monkeypatch):
    """
    comfy_mtb's face restoration and face swap loaders list models/face_restore and
    models/insightface, which aren't folder types (nodes/faceenhance.py:22-75, faceswap.py:56-75).
    The job can't attach their models, and on the worker the node lists an empty folder.
    """
    _checkpoint(comfy)
    _files(
        comfy.tmp_path / "models", "face_restore/GFPGANv1.4.pth", "insightface/inswapper_128.onnx"
    )
    _node_definitions(
        monkeypatch,
        {
            "MTB_LoadFaceEnhanceModel": {
                "required": {
                    "model_name": (["GFPGANv1.4.pth"], {"default": "None"}),
                    "upscale": ("INT", {"default": 1}),
                }
            },
            "MTB_LoadFaceSwapModel": {
                "required": {"faceswap_model": (["inswapper_128.onnx"], {"default": "None"})}
            },
        },
    )
    workflow = {
        **WORKFLOW,
        "5": {
            "class_type": "MTB_LoadFaceEnhanceModel",
            "inputs": {"model_name": "GFPGANv1.4.pth", "upscale": 1},
        },
        "6": {
            "class_type": "MTB_LoadFaceSwapModel",
            "inputs": {"faceswap_model": "inswapper_128.onnx"},
        },
    }
    status, plan = run(call(comfy, "/deadline/plan", {"workflow": workflow, "name": "fox"}))
    assert status == 200, plan
    assert [model["id"] for model in plan["localModels"]] == ["checkpoints/m.safetensors"]
    assert plan["warnings"] == [
        (
            f"{name} won't be attached, since it's in models/{folder}, which isn't one of "
            "ComfyUI's model folders. The job fails unless the workers already have it."
        )
        for name, folder in (
            ("GFPGANv1.4.pth", "face_restore"),
            ("inswapper_128.onnx", "insightface"),
        )
    ]


def test_plan_attaches_model_files_a_node_lists_from_the_input_folder(comfy, monkeypatch):
    """
    Impact's ImageReceiver lists every file in the input folder (impact_pack.py:2449), and a
    node can list the input folder's .pt files. The node loads them from there, so they're
    attached as input files, with no model warning.
    """
    _checkpoint(comfy)
    inputs = comfy.tmp_path / "input"
    _files(inputs, "face.onnx", "fox.png", "poses.pt")
    _node_definitions(
        monkeypatch,
        {
            "ImageReceiver": {
                "required": {
                    "image": (["face.onnx", "fox.png", "poses.pt"],),
                    "link_id": ("INT", {"default": 0}),
                }
            },
            "LoadPoseTensor": {"required": {"file": (["poses.pt"],)}},
        },
    )
    workflow = {
        **WORKFLOW,
        "5": {"class_type": "ImageReceiver", "inputs": {"image": "face.onnx", "link_id": 0}},
        "6": {"class_type": "LoadPoseTensor", "inputs": {"file": "poses.pt"}},
    }
    status, plan = run(call(comfy, "/deadline/plan", {"workflow": workflow, "name": "fox"}))
    assert status == 200, plan
    assert plan["attachments"]["filenames"] == [str(inputs / "face.onnx"), str(inputs / "poses.pt")]
    assert [model["id"] for model in plan["localModels"]] == ["checkpoints/m.safetensors"]
    assert plan["warnings"] == []


def test_bundles_attach_an_uploaded_onnx_file_as_an_input_file(comfy, monkeypatch):
    """A file input's value names a file in the input folder, whatever its extension."""
    _checkpoint(comfy)
    _files(comfy.tmp_path / "input", "custom.onnx")
    _node_definitions(
        monkeypatch,
        {"LoadOnnxUpload": {"required": {"file": (["custom.onnx"], {"file_upload": True})}}},
    )
    workflow = {
        **WORKFLOW,
        "5": {"class_type": "LoadOnnxUpload", "inputs": {"file": "custom.onnx"}},
    }
    status, response = run(call(comfy, "/deadline/bundle", {"workflow": workflow, "name": "fox"}))
    assert status == 200, response
    references = yaml.safe_load(
        (Path(response["job_bundle"]) / "asset_references.yaml").read_text()
    )
    assert str(comfy.tmp_path / "input" / "custom.onnx") in (
        references["assetReferences"]["inputs"]["filenames"]
    )
    assert response["warnings"] == []


def test_plan_warns_about_a_choice_named_with_its_folder_in_front(comfy, monkeypatch):
    """
    Impact Subpack lists bbox/face_yolov8m.pt from ultralytics_bbox, here a folder on other
    storage, while models/ultralytics is empty. The model is in a model folder, so it isn't the
    pack's, but it isn't attached: the worker's ultralytics_bbox is the attached ultralytics
    folder's bbox.
    """
    _checkpoint(comfy)
    nas = comfy.tmp_path / "nas" / "bbox"
    _files(nas, "face_yolov8m.pt")
    paths = comfy.routes.folder_paths.folder_names_and_paths
    paths["ultralytics_bbox"] = ([str(nas)], {".pt"})
    paths["ultralytics"] = ([str(comfy.tmp_path / "models" / "ultralytics")], {".pt"})
    _node_definitions(
        monkeypatch,
        {"UltralyticsDetectorProvider": {"required": {"model_name": (["bbox/face_yolov8m.pt"],)}}},
    )
    workflow = {
        **WORKFLOW,
        "5": {
            "class_type": "UltralyticsDetectorProvider",
            "inputs": {"model_name": "bbox/face_yolov8m.pt"},
        },
    }
    status, plan = run(call(comfy, "/deadline/plan", {"workflow": workflow, "name": "fox"}))
    assert status == 200, plan
    assert plan["warnings"] == [MISSING_CHECKPOINT.replace("m.safetensors", "bbox/face_yolov8m.pt")]


@pytest.mark.parametrize("failing", ["input_file_models", "pack_provided_models"])
def test_plan_keeps_model_warnings_when_the_lookup_fails(comfy, monkeypatch, caplog, failing):
    """
    A failed lookup finds no models that the packs provide or that the job attaches as input
    files, so each model keeps its warning.
    """
    _node_definitions(monkeypatch, {"DWPreprocessor": DW_PREPROCESSOR})

    def fail(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(comfy.routes, failing, fail)
    workflow = {
        **WORKFLOW,
        "28": {
            "class_type": "DWPreprocessor",
            "inputs": {"bbox_detector": "yolox_l.onnx", "pose_estimator": DW_POSE},
        },
    }
    with caplog.at_level("ERROR", logger=comfy.routes.logger.name):
        status, plan = run(call(comfy, "/deadline/plan", {"workflow": workflow, "name": "fox"}))
    assert status == 200, plan
    assert plan["warnings"] == [
        MISSING_CHECKPOINT.replace("m.safetensors", f"{DW_POSE}, m.safetensors, yolox_l.onnx")
    ]
    assert "Couldn't find which models aren't in a model folder" in caplog.text


def _without_model_directory(comfy, monkeypatch) -> None:
    """A job template without ModelDirectory, which can't attach models."""
    path = comfy.tmp_path / "template.yaml"
    path.write_text(
        "specificationVersion: jobtemplate-2023-09\nname: x\n"
        "parameterDefinitions:\n- name: WorkflowFile\n  type: PATH\n"
        "steps:\n- name: s\n  script:\n    actions:\n      onRun:\n        command: 'true'\n"
    )
    monkeypatch.setenv(submit.TEMPLATE_ENV_VAR, str(path))


@pytest.mark.parametrize("template", ["supplied", "without ModelDirectory"])
@pytest.mark.parametrize(
    "checkpoints",
    [["m.safetensors", "other.safetensors"], ["m.safetensors"]],
    ids=["two checkpoints", "one checkpoint"],
)
def test_plan_doesnt_attach_a_models_copy_in_the_input_folder(
    comfy, monkeypatch, template, checkpoints
):
    """
    CheckpointLoaderSimple lists the checkpoints folder, and loads its model from there, so a copy
    in the input folder isn't attached, whatever the template: it would be uploaded, and
    downloaded by every session, for a loader that never reads it. With one checkpoint, the
    loader can't show which folder it lists, so it's taken to list the checkpoints folder.
    """
    if template != "supplied":
        _without_model_directory(comfy, monkeypatch)
    _checkpoint(comfy)
    _files(comfy.tmp_path / "models" / "checkpoints", *checkpoints)
    _files(comfy.tmp_path / "input", "m.safetensors")
    _node_definitions(
        monkeypatch, {"CheckpointLoaderSimple": {"required": {"ckpt_name": (checkpoints,)}}}
    )
    status, plan = run(call(comfy, "/deadline/plan", {"workflow": WORKFLOW, "name": "fox"}))
    assert status == 200, plan
    assert plan["attachments"]["filenames"] == []
    if template == "supplied":
        assert [model["id"] for model in plan["localModels"]] == ["checkpoints/m.safetensors"]
        assert plan["warnings"] == []
    else:
        assert plan["localModels"] == []
        assert plan["warnings"] == [
            (
                "m.safetensors won't be attached, since the job template has no ModelDirectory "
                "parameter to attach models through. The job fails unless the workers already "
                "have it."
            )
        ]


def test_bundles_attach_a_models_copy_only_when_its_node_lists_the_input_folder(comfy, monkeypatch):
    """
    Without the panel's list, the bundle attaches the input files as the plan does: not the
    checkpoint's copy, but a choice that only the input folder has, such as when a node offers
    the input folder's files beside fixed names, with no warning.
    """
    _checkpoint(comfy)
    inputs = comfy.tmp_path / "input"
    _files(inputs, "m.safetensors", "mine.pt")
    _node_definitions(
        monkeypatch,
        {
            "CheckpointLoaderSimple": {
                "required": {"ckpt_name": (["m.safetensors", "other.safetensors"],)}
            },
            "MergedLoader": {"required": {"model": (["default.pt", "mine.pt"],)}},
        },
    )
    workflow = {**WORKFLOW, "5": {"class_type": "MergedLoader", "inputs": {"model": "mine.pt"}}}
    status, response = run(call(comfy, "/deadline/bundle", {"workflow": workflow, "name": "fox"}))
    assert status == 200, response
    references = yaml.safe_load(
        (Path(response["job_bundle"]) / "asset_references.yaml").read_text()
    )["assetReferences"]["inputs"]["filenames"]
    assert str(inputs / "mine.pt") in references
    assert str(inputs / "m.safetensors") not in references
    assert str(comfy.tmp_path / "models" / "checkpoints" / "m.safetensors") in references
    assert response["warnings"] == []


def test_plan_attaches_a_model_file_beside_a_choice_that_a_link_leads_out_to(comfy, monkeypatch):
    """
    A node that lists the input folder, links unresolved, offers face.onnx and the file that a
    link there leads out to. face.onnx is attached as an input file, so it gets no warning.
    """
    _checkpoint(comfy)
    inputs = comfy.tmp_path / "input"
    _files(inputs, "face.onnx")
    _files(comfy.tmp_path / "elsewhere", "other.onnx")
    _folder_link(inputs / "linked", comfy.tmp_path / "elsewhere")
    _node_definitions(
        monkeypatch,
        {"RecursiveInputLoader": {"required": {"model": (["face.onnx", "linked/other.onnx"],)}}},
    )
    workflow = {
        **WORKFLOW,
        "5": {"class_type": "RecursiveInputLoader", "inputs": {"model": "face.onnx"}},
    }
    status, plan = run(call(comfy, "/deadline/plan", {"workflow": workflow, "name": "fox"}))
    assert status == 200, plan
    assert plan["attachments"]["filenames"] == [str(inputs / "face.onnx")]
    assert plan["warnings"] == []


def _image_receiver(comfy, monkeypatch) -> dict:
    """
    Impact's ImageReceiver, which lists every file in the input folder: face.onnx and fox.png.
    models/onnx has face.onnx too. Returns the workflow.
    """
    _checkpoint(comfy)
    _files(comfy.tmp_path / "input", "face.onnx", "fox.png")
    _files(comfy.tmp_path / "models" / "onnx", "face.onnx")
    comfy.routes.folder_paths.folder_names_and_paths["onnx"] = (
        [str(comfy.tmp_path / "models" / "onnx")],
        {".onnx"},
    )
    _node_definitions(
        monkeypatch,
        {
            "ImageReceiver": {
                "required": {
                    "image": (["face.onnx", "fox.png"],),
                    "link_id": ("INT", {"default": 0}),
                }
            }
        },
    )
    return {
        **WORKFLOW,
        "5": {"class_type": "ImageReceiver", "inputs": {"image": "face.onnx", "link_id": 0}},
    }


@pytest.mark.parametrize("template", ["supplied", "without ModelDirectory"])
def test_plan_attaches_a_model_file_that_a_node_lists_from_the_input_folder_beside_images(
    comfy, monkeypatch, template
):
    """
    The node's only model file is in a model folder too, but its images show that it lists the
    input folder. The worker's node reads the input copy, so that's attached, with no warning
    about face.onnx, whatever the template.
    """
    if template != "supplied":
        _without_model_directory(comfy, monkeypatch)
    workflow = _image_receiver(comfy, monkeypatch)
    status, plan = run(call(comfy, "/deadline/plan", {"workflow": workflow, "name": "fox"}))
    assert status == 200, plan
    assert plan["attachments"]["filenames"] == [str(comfy.tmp_path / "input" / "face.onnx")]
    assert not any("face.onnx" in warning for warning in plan["warnings"])


def test_bundles_attach_a_model_file_that_a_node_lists_from_the_input_folder_beside_images(
    comfy, monkeypatch
):
    """Without the panel's list, the bundle attaches the input copy as the plan does."""
    workflow = _image_receiver(comfy, monkeypatch)
    status, response = run(call(comfy, "/deadline/bundle", {"workflow": workflow, "name": "fox"}))
    assert status == 200, response
    references = yaml.safe_load(
        (Path(response["job_bundle"]) / "asset_references.yaml").read_text()
    )["assetReferences"]["inputs"]["filenames"]
    assert str(comfy.tmp_path / "input" / "face.onnx") in references
    assert response["warnings"] == []


def test_plan_attaches_an_input_file_that_a_model_folder_has_only_by_its_base_name(
    comfy, monkeypatch
):
    """
    models/onnx has face.onnx, but the node lists faces/face.onnx, and model discovery attaches
    only onnx/faces/face.onnx. So the input copy is attached, with no advice to put the model in
    a model folder.
    """
    _checkpoint(comfy)
    inputs = comfy.tmp_path / "input"
    _files(inputs, "faces/face.onnx")
    _files(comfy.tmp_path / "models" / "onnx", "face.onnx")
    comfy.routes.folder_paths.folder_names_and_paths["onnx"] = (
        [str(comfy.tmp_path / "models" / "onnx")],
        {".onnx"},
    )
    _node_definitions(monkeypatch, {"FaceLoader": {"required": {"model": (["faces/face.onnx"],)}}})
    workflow = {
        **WORKFLOW,
        "5": {"class_type": "FaceLoader", "inputs": {"model": "faces/face.onnx"}},
    }
    status, plan = run(call(comfy, "/deadline/plan", {"workflow": workflow, "name": "fox"}))
    assert status == 200, plan
    assert plan["attachments"]["filenames"] == [str(inputs / "faces" / "face.onnx")]
    assert [model["id"] for model in plan["localModels"]] == ["checkpoints/m.safetensors"]
    assert plan["warnings"] == []


def test_plan_warns_once_about_a_model_file_that_a_link_leads_out_to(comfy, monkeypatch):
    """
    The input scan's warning says why the file isn't attached. The input folder isn't a folder
    that the node lists models from, so there's no warning that it isn't a model folder.
    """
    _checkpoint(comfy)
    _files(comfy.tmp_path / "elsewhere", "face.onnx")
    (comfy.tmp_path / "input").mkdir(parents=True, exist_ok=True)
    _folder_link(comfy.tmp_path / "input" / "linked", comfy.tmp_path / "elsewhere")
    _node_definitions(
        monkeypatch,
        {
            "ImageReceiver": {
                "required": {
                    "image": (["linked/face.onnx"],),
                    "link_id": ("INT", {"default": 0}),
                }
            }
        },
    )
    workflow = {
        **WORKFLOW,
        "5": {"class_type": "ImageReceiver", "inputs": {"image": "linked/face.onnx", "link_id": 0}},
    }
    status, plan = run(call(comfy, "/deadline/plan", {"workflow": workflow, "name": "fox"}))
    assert status == 200, plan
    assert plan["attachments"]["filenames"] == []
    assert plan["warnings"] == [
        (
            "Node 5 loads 'linked/face.onnx', which links outside ComfyUI's input folder, so it "
            "isn't attached. Add it with Add files… if the job needs it."
        )
    ]


def _impact_folders(comfy) -> Path:
    """
    Impact-Subpack's folder types: it lists ultralytics_bbox and ultralytics_segm, and loads
    through ultralytics, their parent (subpack_nodes.py:9-11, 23-25, 32). Returns ultralytics.
    """
    root = comfy.tmp_path / "models" / "ultralytics"
    extensions = {".pt", ".pth", ".safetensors"}
    comfy.routes.folder_paths.folder_names_and_paths.update(
        {
            "ultralytics_bbox": ([str(root / "bbox")], extensions),
            "ultralytics_segm": ([str(root / "segm")], extensions),
            "ultralytics": ([str(root)], extensions),
        }
    )
    return root


def _mapped_model_folders(bundle: Path) -> dict[str, list[str]]:
    """
    Each folder type the worker's extra model paths get, with the submitted paths it maps to,
    as the template's Enter script reads COMFYUI_MODEL_ROOTS after OpenJD resolves its variables.
    """
    [environment] = yaml.safe_load((bundle / "template.yaml").read_text())["jobEnvironments"]
    variables = environment["variables"]
    saved = yaml.safe_load((bundle / "parameter_values.yaml").read_text())["parameterValues"]
    values = {item["name"]: item["value"] for item in saved}
    folders: dict[str, list[str]] = {}
    for folder, variable in json.loads(variables["COMFYUI_MODEL_ROOTS"]):
        mapped = re.fullmatch(r"\{\{Param\.(\w+)\}\}(?:/(.+))?", variables[variable])
        assert mapped, variables[variable]
        subfolder = mapped[2].split("/") if mapped[2] else []
        folders.setdefault(folder, []).append(str(Path(values[mapped[1]], *subfolder)))
    return folders


@pytest.mark.parametrize(
    "model", ["bbox/face_yolov8m.pt", "segm/person_yolov8m-seg.pt"], ids=["bbox", "segm"]
)
def test_folder_types_inside_an_attached_root_are_mapped_on_the_worker(comfy, model):
    """
    UltralyticsDetectorProvider lists bbox/face_yolov8m.pt from ultralytics_bbox, but the file is
    found as ultralytics/bbox/face_yolov8m.pt. With only ultralytics mapped, the worker's list was
    empty: "the server reports 0 installed options for model_name".
    """
    root = _impact_folders(comfy)
    for name in ("bbox/face_yolov8m.pt", "segm/person_yolov8m-seg.pt"):
        (root / name).parent.mkdir(parents=True)
        (root / name).write_bytes(b"model")
    workflow = {
        **WORKFLOW,
        "4": {"class_type": "UltralyticsDetectorProvider", "inputs": {"model_name": model}},
    }
    status, response = run(call(comfy, "/deadline/bundle", {"workflow": workflow, "name": "fox"}))
    assert status == 200, response
    bundle = Path(response["job_bundle"])
    assert _mapped_model_folders(bundle) == {
        "ultralytics": [str(root)],
        "ultralytics_bbox": [str(root / "bbox")],
        "ultralytics_segm": [str(root / "segm")],
    }
    # Attached once, from its one root.
    references = yaml.safe_load((bundle / "asset_references.yaml").read_text())
    assert references["assetReferences"]["inputs"]["filenames"] == [str(root / model)]
    saved = yaml.safe_load((bundle / "parameter_values.yaml").read_text())["parameterValues"]
    assert [item["name"] for item in saved if "ModelRoot" in item["name"]] == ["ComfyModelRoot0"]
    assert response["warnings"] == []


def test_old_templates_still_stage_models_in_the_bundle(comfy, monkeypatch):
    _use_legacy_model_template(comfy, monkeypatch)
    fake_tools(monkeypatch, comfy.tmp_path)
    checkpoint = _local_checkpoint(comfy)
    status, response = run(post(comfy, {"workflow": WORKFLOW}))
    assert status == 202
    bundle = Path(response["job_bundle"])
    staged = bundle / "local_models" / "checkpoints" / "m.safetensors"
    assert staged.samefile(checkpoint)
    inputs = yaml.safe_load((bundle / "asset_references.yaml").read_text())["assetReferences"][
        "inputs"
    ]
    assert inputs["filenames"] == [str(staged)]


def test_repeat_submissions_attach_the_same_original_model_path(comfy, monkeypatch):
    """Deleting a submitted bundle cannot delete a model needed by the next submission."""
    fake_tools(monkeypatch, comfy.tmp_path)
    checkpoint = _local_checkpoint(comfy)
    bundles = []
    for _ in range(2):
        status, response = run(post(comfy, {"workflow": WORKFLOW}))
        assert status == 202
        bundle = Path(response["job_bundle"])
        bundles.append(bundle)
        inputs = yaml.safe_load((bundle / "asset_references.yaml").read_text())["assetReferences"][
            "inputs"
        ]
        assert inputs["filenames"] == [str(checkpoint)]
        comfy.remove_bundle(bundle)
        assert not bundle.exists()
        assert checkpoint.is_file()
    assert bundles[0] != bundles[1]


def test_jobs_doesnt_attach_a_local_model_the_artist_removed(comfy, monkeypatch):
    fake_cli(monkeypatch, comfy.tmp_path, "")
    _local_checkpoint(comfy)
    requests = fake_bridge(monkeypatch, comfy.tmp_path, {"submit": [result({"jobId": "job-1"})]})
    body = {**JOB, "parameters": {"ModelDirectory": ""}, "excludedModels": ["m.safetensors"]}
    status, response = run(call(comfy, "/deadline/jobs", body))
    assert status == 202
    assert len(response["warnings"]) == 1
    assert "m.safetensors won't be attached" in response["warnings"][0]
    # It's in the models folder: the artist removed it, as the panel's own warning says.
    assert "since you removed it under Attachments" in response["warnings"][0]
    assert "models folder" not in response["warnings"][0]
    bundle = Path(response["job_bundle"])
    assert not (bundle / "local_models").exists()
    references = yaml.safe_load((bundle / "asset_references.yaml").read_text())
    assert not references["assetReferences"]["inputs"]["filenames"]
    # Nothing is staged, so the job keeps the template's empty Model Directory.
    assert bridge_requests(requests)[0]["request"]["parameters"].get("ModelDirectory", "") == ""


def test_jobs_attaches_the_local_models_the_artist_kept(comfy, monkeypatch):
    fake_cli(monkeypatch, comfy.tmp_path, "")
    _local_checkpoint(comfy)
    fake_bridge(monkeypatch, comfy.tmp_path, {"submit": [result({"jobId": "job-1"})]})
    body = {**JOB, "parameters": {}, "excludedModels": ["other.safetensors"]}
    status, response = run(call(comfy, "/deadline/jobs", body))
    assert status == 202
    assert response["warnings"] == []
    bundle = Path(response["job_bundle"])
    inputs = yaml.safe_load((bundle / "asset_references.yaml").read_text())["assetReferences"][
        "inputs"
    ]
    assert inputs["filenames"] == [str(comfy.tmp_path / "models" / "checkpoints" / "m.safetensors")]


@pytest.mark.parametrize("excluded", ["m.safetensors", [1], {"m.safetensors": True}])
def test_jobs_rejects_bad_excluded_models(comfy, monkeypatch, excluded):
    fake_cli(monkeypatch, comfy.tmp_path, "")
    fake_bridge(monkeypatch, comfy.tmp_path, {})
    status, response = run(
        call(comfy, "/deadline/jobs", {**JOB, "parameters": {}, "excludedModels": excluded})
    )
    assert status == 400
    assert "excludedModels" in response["error"]


def test_jobs_keeps_the_artists_model_directory_when_nothing_is_attached(comfy, monkeypatch):
    """A studio template that shows Model Directory lets the artist choose it."""
    template = yaml.safe_load(submit.JOB_TEMPLATE.read_text())
    for definition in template["parameterDefinitions"]:
        if definition["name"] == "ModelDirectory":
            definition["userInterface"] = {"control": "CHOOSE_DIRECTORY"}
    studio = comfy.tmp_path / "studio.yaml"
    studio.write_text(yaml.safe_dump(template, sort_keys=False))
    monkeypatch.setenv(submit.TEMPLATE_ENV_VAR, str(studio))
    fake_cli(monkeypatch, comfy.tmp_path, "")
    requests = fake_bridge(monkeypatch, comfy.tmp_path, {"submit": [result({"jobId": "job-1"})]})
    body = {**JOB, "parameters": {"ModelDirectory": "/shared/models"}}
    status, _ = run(call(comfy, "/deadline/jobs", body))
    assert status == 202
    sent = bridge_requests(requests)[0]["request"]["parameters"]
    assert sent["ModelDirectory"] == "/shared/models"


def test_jobs_ignore_hidden_paths_from_the_request(comfy, monkeypatch):
    """The panel doesn't show them, and a custom nodes folder of any path would load as code."""
    fake_cli(monkeypatch, comfy.tmp_path, "")
    requests = fake_bridge(monkeypatch, comfy.tmp_path, {"submit": [result({"jobId": "job-1"})]})
    parameters = {
        "CustomNodesDirectory": "/tmp",
        "ModelDirectory": "/",
        "InputDir": "/elsewhere",
        "OutputDir": "/renders",
    }
    status, _ = run(call(comfy, "/deadline/jobs", {**JOB, "parameters": parameters}))
    assert status == 202
    sent = bridge_requests(requests)[0]["request"]["parameters"]
    assert "CustomNodesDirectory" not in sent
    assert "ModelDirectory" not in sent
    # The inputs come from ComfyUI's input directory.
    assert sent["InputDir"] == str(comfy.tmp_path / "input")
    # Paths the panel shows are still the artist's.
    assert sent["OutputDir"] == "/renders"


def test_jobs_warns_about_each_unattached_model_with_its_own_reason(comfy, monkeypatch):
    fake_cli(monkeypatch, comfy.tmp_path, "")
    _local_checkpoint(comfy)
    fake_bridge(monkeypatch, comfy.tmp_path, {"submit": [result({"jobId": "job-1"})]})
    workflow = {
        **WORKFLOW,
        "5": {"class_type": "LoraLoader", "inputs": {"lora_name": "gone.safetensors"}},
    }
    body = {**JOB, "workflow": workflow, "excludedModels": ["checkpoints/m.safetensors"]}
    status, response = run(call(comfy, "/deadline/jobs", body))
    assert status == 202
    missing = [w for w in response["warnings"] if "gone.safetensors" in w]
    removed = [w for w in response["warnings"] if "m.safetensors won't" in w]
    assert len(missing) == len(removed) == 1
    assert "Put it in this machine's ComfyUI models folder" in missing[0]
    assert "since you removed it under Attachments" in removed[0]
    assert "models folder" not in removed[0]


def test_jobs_warns_when_a_planned_local_model_cant_be_staged(comfy, monkeypatch):
    _use_legacy_model_template(comfy, monkeypatch)
    fake_cli(monkeypatch, comfy.tmp_path, "")
    _local_checkpoint(comfy)
    requests = fake_bridge(monkeypatch, comfy.tmp_path, {"submit": [result({"jobId": "job-1"})]})

    def fail(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(comfy.routes, "stage_local_models", fail)
    status, response = run(call(comfy, "/deadline/jobs", {**JOB, "parameters": {}}))
    assert status == 202
    assert len(response["warnings"]) == 1
    assert "m.safetensors won't be attached" in response["warnings"][0]
    assert "couldn't be copied into the job bundle" in response["warnings"][0]
    assert "models folder" not in response["warnings"][0]
    assert "ModelDirectory" not in bridge_requests(requests)[0]["request"]["parameters"]


def test_templates_without_model_directory_dont_attach_local_models(comfy, monkeypatch):
    template = comfy.tmp_path / "template.yaml"
    template.write_text(
        "specificationVersion: jobtemplate-2023-09\nname: x\n"
        "parameterDefinitions:\n- name: WorkflowFile\n  type: PATH\n"
        "steps:\n- name: s\n  script:\n    actions:\n      onRun:\n        command: 'true'\n"
    )
    monkeypatch.setenv(submit.TEMPLATE_ENV_VAR, str(template))
    requests = fake_tools(monkeypatch, comfy.tmp_path)
    _local_checkpoint(comfy)
    status, body = run(post(comfy, {"workflow": WORKFLOW}))
    assert status == 202
    assert "m.safetensors won't be attached" in body["warnings"][0]
    # The file is on this machine; it's the template that can't attach it.
    assert "the job template has no ModelDirectory parameter" in body["warnings"][0]
    assert "models folder" not in body["warnings"][0]
    assert not (Path(body["job_bundle"]) / "local_models").exists()
    assert "ModelDirectory" not in sent_parameters(requests)


@pytest.mark.parametrize(
    ("responses", "kept"), [([result({"jobId": "job-1"})], False), (["crash"], True)]
)
def test_submitted_bundles_are_deleted(comfy, monkeypatch, responses, kept):
    """A job's bundle, with its models, isn't needed once the job exists. A failed one is kept."""
    monkeypatch.setattr(comfy.routes, "_remove_bundle", comfy.remove_bundle)
    fake_cli(monkeypatch, comfy.tmp_path, "")
    checkpoint = _local_checkpoint(comfy)
    fake_bridge(monkeypatch, comfy.tmp_path, {"submit": responses})
    status, body = run(call(comfy, "/deadline/jobs", {**JOB, "parameters": {}}))
    assert status == 202
    assert Path(body["job_bundle"]).exists() is kept
    # Deleting the bundle's link to a model leaves the model.
    assert checkpoint.read_bytes() == b"model"


def test_old_submission_bundles_are_deleted_when_comfyui_starts(comfy):
    """Bundles a submission left behind are deleted after a day, and bundles saved to keep aren't."""
    submissions = comfy.tmp_path / "user" / "deadline_submissions"
    marker = comfy.routes.SUBMISSION_MARKER
    two_days_ago = time.time() - 2 * 24 * 60 * 60
    for name in ("old", "recent", "saved"):
        (submissions / name).mkdir(parents=True)
        (submissions / name / "template.yaml").write_text("x")
        os.utime(submissions / name / "template.yaml", (two_days_ago, two_days_ago))
    for name in ("old", "recent"):
        (submissions / name / marker).write_text("")
    os.utime(submissions / "old" / marker, (two_days_ago, two_days_ago))
    comfy.routes._remove_old_submissions(submissions)
    assert sorted(path.name for path in submissions.iterdir()) == ["recent", "saved"]


@pytest.mark.parametrize(
    ("excluded", "attached"),
    [
        (["loras/shared.safetensors"], ["checkpoints"]),
        ([], ["checkpoints", "loras"]),
        # A panel older than model IDs leaves out every model of the name.
        (["shared.safetensors"], []),
    ],
)
def test_jobs_attach_and_exclude_models_by_folder_and_name(comfy, monkeypatch, excluded, attached):
    """A checkpoint and a LoRA can share a file name, and each is attached or removed on its own."""
    fake_cli(monkeypatch, comfy.tmp_path, "")
    requests = fake_bridge(monkeypatch, comfy.tmp_path, {"submit": [result({"jobId": "job-1"})]})
    for folder in ("checkpoints", "loras"):
        (comfy.tmp_path / "models" / folder).mkdir(parents=True)
        (comfy.tmp_path / "models" / folder / "shared.safetensors").write_bytes(b"model")
    workflow = {
        "4": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": {"ckpt_name": "shared.safetensors"},
        },
        "5": {"class_type": "LoraLoader", "inputs": {"lora_name": "shared.safetensors"}},
        "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": "fox"}},
    }
    body = {**JOB, "workflow": workflow, "parameters": {}, "excludedModels": excluded}
    status, response = run(call(comfy, "/deadline/jobs", body))
    assert status == 202
    bundle = Path(response["job_bundle"])
    inputs = yaml.safe_load((bundle / "asset_references.yaml").read_text())["assetReferences"][
        "inputs"
    ]
    assert sorted(Path(path).parent.name for path in inputs["filenames"]) == attached
    assert bool(response["warnings"]) is not bool(attached)
    sent = bridge_requests(requests)[0]["request"]["parameters"]
    assert ("ComfyModelRoot0" in sent) is bool(attached)


def test_a_bundle_that_cant_all_be_deleted_is_marked_again(comfy, monkeypatch, caplog):
    """Such as a file an antivirus has open on Windows. A later sweep tries again."""
    bundle = comfy.tmp_path / "bundle"
    bundle.mkdir()
    (bundle / comfy.routes.SUBMISSION_MARKER).write_text("")
    (bundle / "m.safetensors").write_bytes(b"model")

    def partly(path, ignore_errors=False):
        (Path(path) / comfy.routes.SUBMISSION_MARKER).unlink()

    monkeypatch.setattr(comfy.routes.shutil, "rmtree", partly)
    comfy.remove_bundle(bundle)
    assert (bundle / comfy.routes.SUBMISSION_MARKER).is_file()
    assert "Couldn't delete all of the job bundle" in caplog.text


def test_jobs_mark_the_bundle_before_staging_models(comfy, monkeypatch):
    """A bundle left by a crash while copying a model is still deleted later."""
    _use_legacy_model_template(comfy, monkeypatch)
    fake_tools(monkeypatch, comfy.tmp_path)
    _local_checkpoint(comfy)
    marked = []

    def fail(models, directories, dest):
        marked.append((dest.parent / comfy.routes.SUBMISSION_MARKER).is_file())
        raise OSError("disk full")

    monkeypatch.setattr(comfy.routes, "stage_local_models", fail)
    status, _ = run(post(comfy, {"workflow": WORKFLOW}))
    assert status == 202
    assert marked == [True]


def test_jobs_delete_old_bundles_too(comfy, monkeypatch):
    """A ComfyUI server can run for weeks, so old bundles are deleted on submitting too."""
    old = comfy.tmp_path / "user" / "deadline_submissions" / "old"
    old.mkdir(parents=True)
    (old / comfy.routes.SUBMISSION_MARKER).write_text("")
    two_days_ago = time.time() - 2 * 24 * 60 * 60
    os.utime(old / comfy.routes.SUBMISSION_MARKER, (two_days_ago, two_days_ago))
    fake_tools(monkeypatch, comfy.tmp_path)
    status, _ = run(post(comfy, {"workflow": WORKFLOW}))
    assert status == 202
    assert not old.exists()


def test_jobs_dont_read_a_model_id_as_another_models_name(comfy, monkeypatch):
    """A LoRA in a loras/checkpoints/ subfolder has the name checkpoints/x.safetensors."""
    fake_cli(monkeypatch, comfy.tmp_path, "")
    fake_bridge(monkeypatch, comfy.tmp_path, {"submit": [result({"jobId": "job-1"})]})
    for relative in ("checkpoints/x.safetensors", "loras/checkpoints/x.safetensors"):
        (comfy.tmp_path / "models" / relative).parent.mkdir(parents=True, exist_ok=True)
        (comfy.tmp_path / "models" / relative).write_bytes(b"model")
    workflow = {
        "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "x.safetensors"}},
        "5": {"class_type": "LoraLoader", "inputs": {"lora_name": "checkpoints/x.safetensors"}},
        "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": "fox"}},
    }
    body = {
        **JOB,
        "workflow": workflow,
        "parameters": {},
        "excludedModels": ["checkpoints/x.safetensors"],
    }
    status, response = run(call(comfy, "/deadline/jobs", body))
    assert status == 202
    bundle = Path(response["job_bundle"])
    inputs = yaml.safe_load((bundle / "asset_references.yaml").read_text())["assetReferences"][
        "inputs"
    ]
    assert inputs["filenames"] == [
        str(comfy.tmp_path / "models" / "loras" / "checkpoints" / "x.safetensors")
    ]


REQUIREMENTS = {
    "attributes": [{"name": "attr.worker.os.family", "anyOf": ["linux", "windows"]}],
    "amounts": [{"name": "amount.worker.memory", "min": 8192}],
}


# A studio template's host requirements, on each of its two steps.
STUDIO_REQUIREMENTS = {
    "attributes": [{"name": "attr.worker.os.family", "anyOf": ["linux"]}],
    "amounts": [{"name": "amount.worker.gpu", "min": 1}],
}


def _template_steps(bundle_dir: Path) -> list[dict]:
    return yaml.safe_load((bundle_dir / "template.yaml").read_text())["steps"]


def _use_studio_template(comfy, monkeypatch) -> None:
    """Submits with our job template run in two steps, each with STUDIO_REQUIREMENTS."""
    template = yaml.safe_load(submit.JOB_TEMPLATE.read_text())
    [step] = template["steps"]
    template["steps"] = [
        {**step, "hostRequirements": STUDIO_REQUIREMENTS},
        {**step, "name": "Again", "hostRequirements": STUDIO_REQUIREMENTS},
    ]
    studio = comfy.tmp_path / "studio.yaml"
    studio.write_text(yaml.safe_dump(template, sort_keys=False))
    monkeypatch.setenv(submit.TEMPLATE_ENV_VAR, str(studio))


def test_plan_starts_host_requirements_from_the_job_template(comfy, monkeypatch):
    fake_cli(monkeypatch, comfy.tmp_path, "")
    status, body = run(call(comfy, "/deadline/plan", {"workflow": WORKFLOW, "name": "fox"}))
    # Ours has none, so the form starts empty.
    assert (status, body["hostRequirements"]) == (200, {})
    _use_studio_template(comfy, monkeypatch)
    status, body = run(call(comfy, "/deadline/plan", {"workflow": WORKFLOW, "name": "fox"}))
    assert (status, body["hostRequirements"]) == (200, STUDIO_REQUIREMENTS)


def test_jobs_replaces_the_host_requirements_and_description(comfy, monkeypatch):
    fake_tools(monkeypatch, comfy.tmp_path)
    _use_studio_template(comfy, monkeypatch)
    body = {**JOB, "hostRequirements": REQUIREMENTS, "description": "Fox lookdev"}
    status, response = run(call(comfy, "/deadline/jobs", body))
    assert status == 202
    template = yaml.safe_load((Path(response["job_bundle"]) / "template.yaml").read_text())
    assert template["description"] == "Fox lookdev"
    assert [step["hostRequirements"] for step in template["steps"]] == [REQUIREMENTS] * 2


def test_jobs_runs_on_any_worker_when_the_requirements_are_cleared(comfy, monkeypatch):
    fake_tools(monkeypatch, comfy.tmp_path)
    _use_studio_template(comfy, monkeypatch)
    body = {**JOB, "hostRequirements": {"attributes": [], "amounts": []}}
    status, response = run(call(comfy, "/deadline/jobs", body))
    assert status == 202
    steps = _template_steps(Path(response["job_bundle"]))
    assert [step["name"] for step in steps if "hostRequirements" in step] == []
    assert len(steps) == 2


def test_jobs_rejects_bad_host_requirements_before_submitting(comfy, monkeypatch):
    requests = fake_tools(monkeypatch, comfy.tmp_path)
    bad = {"amounts": [{"name": "amount.worker.gpu", "min": 4, "max": 1}]}
    status, response = run(call(comfy, "/deadline/jobs", {**JOB, "hostRequirements": bad}))
    assert status == 400
    assert "more than its max" in response["error"]
    assert not requests.exists()
    assert not (comfy.tmp_path / "user" / "deadline_submissions").exists()


def test_bundle_saves_the_values_without_submitting(comfy, monkeypatch):
    requests = fake_bridge(monkeypatch, comfy.tmp_path, {})
    body = {
        "workflow": WORKFLOW,
        "name": "fox",
        "parameters": {"ComfyUIArgs": ""},
        "settings": {
            "name": "Fox",
            "priority": 80,
            "targetTaskRunStatus": "SUSPENDED",
            "maxRetriesPerTask": 2,
            "maxWorkerCount": "",
        },
        "hostRequirements": REQUIREMENTS,
    }
    status, response = run(call(comfy, "/deadline/bundle", body))
    assert status == 200
    assert not requests.exists()
    bundle = Path(response["job_bundle"])
    saved = yaml.safe_load((bundle / "parameter_values.yaml").read_text())["parameterValues"]
    values = {item["name"]: item["value"] for item in saved}
    assert values["WorkflowFile"] == str(bundle / "fox_api.json")
    assert values["ComfyUIArgs"] == ""
    # deadline bundle submit reads the job settings from deadline:<name> values. An empty setting
    # leaves the queue's default.
    assert {name: value for name, value in values.items() if name.startswith("deadline:")} == {
        "deadline:priority": 80,
        "deadline:targetTaskRunStatus": "SUSPENDED",
        "deadline:maxRetriesPerTask": 2,
    }
    assert (bundle / "parameter_values.yaml").stat().st_mode & 0o777 == 0o600 or os.name == "nt"
    assert _template_steps(bundle)[0]["hostRequirements"] == REQUIREMENTS
    # A saved bundle is submitted later, so it isn't deleted with the submissions.
    assert not (bundle / comfy.routes.SUBMISSION_MARKER).exists()


def test_bundle_rejects_bad_job_settings(comfy, monkeypatch):
    body = {"workflow": WORKFLOW, "settings": {"maxRetriesPerTask": -1}}
    status, response = run(call(comfy, "/deadline/bundle", body))
    assert (status, response) == (
        400,
        {"error": "maxRetriesPerTask must be a whole number from 0 to 2147483647."},
    )


def test_bundle_rejects_bad_host_requirements(comfy, monkeypatch):
    status, response = run(
        call(comfy, "/deadline/bundle", {"workflow": WORKFLOW, "hostRequirements": "linux"})
    )
    assert status == 400
    assert "hostRequirements" in response["error"]


def test_a_submission_whose_output_cant_be_read_is_stopped_and_reported(comfy, monkeypatch):
    """A line over asyncio's 64 KiB limit stops the bridge, and the panel sees the failure."""
    fake_cli(monkeypatch, comfy.tmp_path, "")
    long_message = {"event": "message", "message": "x" * (1 << 17)}
    fake_bridge(monkeypatch, comfy.tmp_path, {"submit": [long_message, "hang"]})
    status, _ = run(asyncio.wait_for(call(comfy, "/deadline/jobs", JOB), 30))
    assert status == 202
    event, data = comfy.server.events[-1]
    assert (event, data["status"]) == ("deadline.submitted", "FAILED")
    assert "Couldn't read the Deadline Cloud library's output" in data["error"]
    assert comfy.routes._submissions == {}


def test_submission_failures_log_the_error_indented(comfy, monkeypatch, caplog):
    fake_cli(monkeypatch, comfy.tmp_path, "")
    error = {"event": "error", "message": "Credentials are expired\nERROR forged entry"}
    fake_bridge(monkeypatch, comfy.tmp_path, {"submit": [error]})
    with caplog.at_level("ERROR", logger=comfy.routes.logger.name):
        run(call(comfy, "/deadline/jobs", JOB))
    message = caplog.records[-1].getMessage()
    assert message.splitlines() == [
        "Couldn't submit ComfyUI - fox to Deadline Cloud: Credentials are expired",
        "    ERROR forged entry",
    ]


# A made-up AWS error. 123456789012 is the example account ID from the AWS documentation, and
# ASIAABCDEFGHIJKLMNOP is a fake access key ID: "ASIA" followed by the letters A to P. Neither
# is real. They only check that logged errors leave out account IDs and access key IDs.
ACCESS_DENIED = (
    "An error occurred (AccessDeniedException): User: "
    "arn:aws:sts::123456789012:assumed-role/Artist/artist@example.com is not authorized to "
    "perform: deadline:GetJob on resource: arn:aws:deadline:us-west-2:123456789012:farm/farm-1"
    " with key ASIAABCDEFGHIJKLMNOP"
)


def test_submission_failures_log_aws_errors_without_account_details(comfy, monkeypatch, caplog):
    """ComfyUI serves its log from a route that doesn't check the Host header."""
    fake_cli(monkeypatch, comfy.tmp_path, "")
    fake_bridge(
        monkeypatch, comfy.tmp_path, {"submit": [{"event": "error", "message": ACCESS_DENIED}]}
    )
    with caplog.at_level("ERROR", logger=comfy.routes.logger.name):
        status, _ = run(call(comfy, "/deadline/jobs", JOB))
    assert status == 202
    [record] = [r for r in caplog.records if "Couldn't submit" in r.getMessage()]
    message = record.getMessage()
    for detail in ("123456789012", "artist@example.com", "Artist", "ASIAABCDEFGHIJKLMNOP"):
        assert detail not in message
    assert "arn:aws:sts::<account>:<redacted>" in message
    assert "arn:aws:deadline:us-west-2:<account>:<redacted>" in message
    # The tab that submitted still gets the whole error, to fix its permissions.
    assert comfy.server.events[-1][1]["error"] == ACCESS_DENIED


def test_bridge_failures_log_stderr_without_account_details(comfy, caplog):
    with caplog.at_level("ERROR", logger=comfy.routes.logger.name):
        message = comfy.routes._bridge_failure([], ACCESS_DENIED.encode(), 1)
    assert "123456789012" not in caplog.text
    assert "artist@example.com" not in caplog.text
    assert message == f"The Deadline Cloud library failed. {ACCESS_DENIED}"


def use_basic_template(comfy, monkeypatch) -> Path:
    """A studio template without a custom nodes directory."""
    template = comfy.tmp_path / "studio.yaml"
    template.write_text(
        yaml.safe_dump(
            {
                "specificationVersion": "jobtemplate-2023-09",
                "name": "Studio job",
                "parameterDefinitions": [
                    {"name": name, "type": "PATH"}
                    for name in ("WorkflowFile", "InputDir", "OutputDir", "ModelDirectory")
                ],
                "steps": [{"name": "Run", "script": {"actions": {"onRun": {"command": "true"}}}}],
            }
        )
    )
    monkeypatch.setenv(submit.TEMPLATE_ENV_VAR, str(template))
    return template


def fake_nodes(monkeypatch, modules: dict[str, str], loaded: dict[str, Path]) -> None:
    """Stands in for ComfyUI's nodes module: node type to module, and module to its folder."""
    monkeypatch.setitem(
        sys.modules,
        "nodes",
        types.SimpleNamespace(
            NODE_CLASS_MAPPINGS={
                class_type: types.SimpleNamespace(RELATIVE_PYTHON_MODULE=module)
                for class_type, module in modules.items()
            },
            LOADED_MODULE_DIRS={name: str(path) for name, path in loaded.items()},
        ),
    )


def write_pack(directory: Path, registry: str | None = None) -> Path:
    (directory / "nodes").mkdir(parents=True)
    (directory / "__init__.py").write_text("")
    (directory / "nodes" / "resize.py").write_text("")
    (directory / ".git").mkdir()
    (directory / ".git" / "HEAD").write_text("ref: refs/heads/main\n")
    if registry:
        (directory / ".tracking").write_text("")
        (directory / "pyproject.toml").write_text(
            f'[project]\nname = "{registry}"\nversion = "1.5.2"\n'
        )
    return directory


def _studio_pack(comfy, monkeypatch):
    """A custom node pack from a git checkout, and a workflow that runs one of its nodes."""
    custom = comfy.tmp_path / "custom_nodes"
    pack = write_pack(custom / "studio-nodes")
    fake_nodes(
        monkeypatch,
        {"StudioResize": "custom_nodes.studio-nodes"},
        {"studio-nodes": pack},
    )
    return pack, {**WORKFLOW, "5": {"class_type": "StudioResize", "inputs": {}}}


def test_jobs_attaches_every_custom_node_pack_the_workflow_uses(comfy, monkeypatch):
    """A git checkout and a registry install are both attached under CustomNodesDirectory."""
    custom = comfy.tmp_path / "custom_nodes"
    git_pack = write_pack(custom / "studio-nodes")
    write_pack(custom / "comfyui-kjnodes", registry="comfyui-kjnodes")
    fake_nodes(
        monkeypatch,
        {
            "StudioResize": "custom_nodes.studio-nodes",
            "ImageResizeKJv2": "custom_nodes.comfyui-kjnodes",
        },
        {"studio-nodes": git_pack, "comfyui-kjnodes": custom / "comfyui-kjnodes"},
    )
    workflow = {
        **WORKFLOW,
        "5": {"class_type": "StudioResize", "inputs": {}},
        "6": {"class_type": "ImageResizeKJv2", "inputs": {}},
    }
    requests = fake_tools(monkeypatch, comfy.tmp_path)
    status, body = run(post(comfy, {"workflow": workflow, "ui_workflow": {"nodes": []}}))
    assert status == 202
    bundle = Path(body["job_bundle"])
    staged = bundle / "local_nodes" / "studio-nodes"
    assert (staged / "nodes" / "resize.py").is_file()
    assert not (staged / ".git").exists()
    kj = bundle / "local_nodes" / "comfyui-kjnodes"
    assert (kj / "__init__.py").is_file()
    references = yaml.safe_load((bundle / "asset_references.yaml").read_text())
    assert references["assetReferences"]["inputs"]["directories"] == [str(kj), str(staged)]
    parameters = sent_parameters(requests)
    assert "CustomNodes" not in parameters
    assert parameters["CustomNodesDirectory"] == str(bundle / "local_nodes")
    assert not any("custom nodes" in warning for warning in body["warnings"])


def test_jobs_finds_a_pack_in_a_registered_custom_nodes_folder(comfy, monkeypatch):
    """ComfyUI may not report a folder for the module, so the custom_nodes folders are searched."""
    shared = comfy.tmp_path / "shared" / "custom_nodes"
    pack = write_pack(shared / "studio-nodes")
    comfy.routes.folder_paths.folder_names_and_paths["custom_nodes"] = ([str(shared)], set())
    fake_nodes(monkeypatch, {"StudioResize": "custom_nodes.studio-nodes"}, {})
    workflow = {**WORKFLOW, "5": {"class_type": "StudioResize", "inputs": {}}}
    requests = fake_tools(monkeypatch, comfy.tmp_path)
    status, body = run(post(comfy, {"workflow": workflow}))
    assert status == 202
    bundle = Path(body["job_bundle"])
    staged = bundle / "local_nodes" / "studio-nodes"
    assert (staged / "__init__.py").stat().st_ino == (pack / "__init__.py").stat().st_ino
    parameters = sent_parameters(requests)
    assert parameters["CustomNodesDirectory"] == str(bundle / "local_nodes")
    assert "CustomNodes" not in parameters


def test_jobs_finds_a_v3_pack_from_the_class_module_path(comfy, monkeypatch):
    """A V3 extension class without RELATIVE_PYTHON_MODULE resolves from its __module__ path."""
    pack = write_pack(comfy.tmp_path / "custom_nodes" / "my_local_node_pack")
    monkeypatch.setitem(
        sys.modules,
        "nodes",
        types.SimpleNamespace(
            NODE_CLASS_MAPPINGS={
                "CustomTextToList": types.SimpleNamespace(__module__=f"{pack}.nodes")
            },
            LOADED_MODULE_DIRS={"my_local_node_pack": str(pack)},
        ),
    )
    workflow = {**WORKFLOW, "5": {"class_type": "CustomTextToList", "inputs": {}}}
    requests = fake_tools(monkeypatch, comfy.tmp_path)
    status, body = run(post(comfy, {"workflow": workflow}))
    assert status == 202
    bundle = Path(body["job_bundle"])
    staged = bundle / "local_nodes" / "my_local_node_pack"
    assert (staged / "nodes" / "resize.py").is_file()
    references = yaml.safe_load((bundle / "asset_references.yaml").read_text())
    assert references["assetReferences"]["inputs"]["directories"] == [str(staged)]
    parameters = sent_parameters(requests)
    assert parameters["CustomNodesDirectory"] == str(bundle / "local_nodes")
    assert not any("custom nodes" in warning for warning in body["warnings"])


def test_custom_node_pack_name(comfy):
    cases = [
        # V1 and V3 classes that ComfyUI tags with the module it loaded them from.
        (types.SimpleNamespace(RELATIVE_PYTHON_MODULE="custom_nodes.pack"), "pack"),
        # A pack folder's name can contain dots.
        (
            types.SimpleNamespace(RELATIVE_PYTHON_MODULE="custom_nodes.ComfyUI-Foo.v2"),
            "ComfyUI-Foo.v2",
        ),
        # V3 classes on a ComfyUI that doesn't tag them: __module__ is the file path.
        (types.SimpleNamespace(__module__="/ComfyUI/custom_nodes/my_pack.nodes"), "my_pack"),
        (types.SimpleNamespace(__module__="C:\\ComfyUI\\custom_nodes\\my_pack.nodes"), "my_pack"),
        # ComfyUI writes a pack folder's dots as _x_ in the module name.
        (
            types.SimpleNamespace(__module__="/ComfyUI/custom_nodes/ComfyUI-Foo_x_v2.nodes"),
            "ComfyUI-Foo.v2",
        ),
        # A tag that isn't a custom node falls back to the module path.
        (
            types.SimpleNamespace(
                RELATIVE_PYTHON_MODULE="comfy_extras.nodes_x",
                __module__="/ComfyUI/custom_nodes/my_pack",
            ),
            "my_pack",
        ),
        # Built-in nodes and single-file custom nodes have no pack folder.
        (types.SimpleNamespace(RELATIVE_PYTHON_MODULE="", __module__="nodes"), None),
        (types.SimpleNamespace(__module__="/ComfyUI/comfy_extras/nodes_x"), None),
        (None, None),
    ]
    for cls, expected in cases:
        assert comfy.routes._custom_node_pack_name(cls) == expected


def test_jobs_attaches_a_single_file_custom_node(comfy, monkeypatch):
    """A single-file custom node is attached as one file, listed under filenames."""
    custom = comfy.tmp_path / "custom_nodes"
    custom.mkdir()
    source = custom / "single.py"
    source.write_text("NODE_CLASS_MAPPINGS = {}")
    fake_nodes(monkeypatch, {"SingleNode": "custom_nodes.single"}, {"single": custom})
    workflow = {**WORKFLOW, "5": {"class_type": "SingleNode", "inputs": {}}}
    requests = fake_tools(monkeypatch, comfy.tmp_path)
    status, body = run(post(comfy, {"workflow": workflow}))
    assert status == 202
    bundle = Path(body["job_bundle"])
    staged = bundle / "local_nodes" / "single.py"
    assert staged.is_file() and staged.stat().st_ino == source.stat().st_ino
    references = yaml.safe_load((bundle / "asset_references.yaml").read_text())["assetReferences"]
    assert str(staged) in references["inputs"]["filenames"]
    assert references["inputs"]["directories"] == []
    parameters = sent_parameters(requests)
    assert parameters["CustomNodesDirectory"] == str(bundle / "local_nodes")
    assert not any("custom nodes" in warning for warning in body["warnings"])


def test_jobs_finds_a_single_file_node_in_a_registered_custom_nodes_folder(comfy, monkeypatch):
    """Without a LOADED_MODULE_DIRS entry, the custom_nodes folders are searched for <name>.py."""
    shared = comfy.tmp_path / "shared" / "custom_nodes"
    shared.mkdir(parents=True)
    (shared / "single.py").write_text("")
    comfy.routes.folder_paths.folder_names_and_paths["custom_nodes"] = ([str(shared)], set())
    fake_nodes(monkeypatch, {"SingleNode": "custom_nodes.single"}, {})
    workflow = {**WORKFLOW, "5": {"class_type": "SingleNode", "inputs": {}}}
    requests = fake_tools(monkeypatch, comfy.tmp_path)
    status, body = run(post(comfy, {"workflow": workflow}))
    assert status == 202
    bundle = Path(body["job_bundle"])
    assert (bundle / "local_nodes" / "single.py").is_file()
    assert sent_parameters(requests)["CustomNodesDirectory"] == str(bundle / "local_nodes")


def test_jobs_warns_about_custom_nodes_it_cannot_attach(comfy, monkeypatch):
    """A custom node whose pack folder and .py file are both missing can't be attached."""
    custom = comfy.tmp_path / "custom_nodes"
    custom.mkdir()
    fake_nodes(monkeypatch, {"GhostNode": "custom_nodes.ghost"}, {"ghost": custom})
    workflow = {**WORKFLOW, "5": {"class_type": "GhostNode", "inputs": {}}}
    requests = fake_tools(monkeypatch, comfy.tmp_path)
    status, body = run(post(comfy, {"workflow": workflow}))
    assert status == 202
    assert not (Path(body["job_bundle"]) / "local_nodes").exists()
    assert "CustomNodesDirectory" not in sent_parameters(requests)
    assert body["warnings"][-1] == (
        "The files of the custom nodes GhostNode couldn't be attached. The job fails unless "
        "the workers already have them, for example in a custom nodes conda package."
    )


def test_jobs_leaves_out_local_node_packs_for_jobs_without_the_parameter(comfy, monkeypatch):
    pack = write_pack(comfy.tmp_path / "custom_nodes" / "studio-nodes")
    fake_nodes(monkeypatch, {"StudioResize": "custom_nodes.studio-nodes"}, {"studio-nodes": pack})
    workflow = {**WORKFLOW, "5": {"class_type": "StudioResize", "inputs": {}}}
    requests = fake_tools(monkeypatch, comfy.tmp_path)
    use_basic_template(comfy, monkeypatch)
    status, body = run(post(comfy, {"workflow": workflow}))
    assert status == 202
    assert not (Path(body["job_bundle"]) / "local_nodes").exists()
    parameters = sent_parameters(requests)
    assert "CustomNodesDirectory" not in parameters


def test_custom_nodes_directory_does_not_upload_its_contents():
    template = yaml.safe_load(submit.JOB_TEMPLATE.read_text())
    parameter = next(
        item for item in template["parameterDefinitions"] if item["name"] == "CustomNodesDirectory"
    )
    assert parameter["dataFlow"] == "NONE"
    assert parameter["objectType"] == "DIRECTORY"


def test_jobs_accepts_a_non_string_attach_custom_nodes_value(comfy, monkeypatch):
    fake_cli(monkeypatch, comfy.tmp_path, "")
    _, workflow = _studio_pack(comfy, monkeypatch)
    fake_bridge(monkeypatch, comfy.tmp_path, {"submit": [result({"jobId": "job-1"})]})
    body = {**JOB, "workflow": workflow, "parameters": {"AttachCustomNodes": False}}
    status, response = run(call(comfy, "/deadline/jobs", body))
    assert status == 202
    assert not (Path(response["job_bundle"]) / "local_nodes").exists()


def test_plan_lists_local_custom_nodes_and_doesnt_warn_about_them(comfy, monkeypatch):
    fake_cli(monkeypatch, comfy.tmp_path, "")
    pack, workflow = _studio_pack(comfy, monkeypatch)
    status, body = run(call(comfy, "/deadline/plan", {"workflow": workflow, "name": "fox"}))
    assert status == 200
    # The pack's two empty .py files. .git isn't attached, so it isn't counted.
    assert body["localNodes"] == [
        {"name": "studio-nodes", "path": str(pack), "size": 0, "files": 2, "counted": True}
    ]
    assert body["nodeWarnings"] == []
    assert not any("custom nodes" in warning for warning in body["warnings"])
    # Planning doesn't stage anything.
    assert not (comfy.tmp_path / "user" / "deadline_submissions").exists()


def test_plan_shows_only_the_output_directory_and_the_timeouts(comfy, monkeypatch):
    """
    Job Properties shows Output Directory and Advanced settings the timeouts, so our template
    leaves nothing for a Job parameters drawer. The workers still read the hidden ones, such as
    Attach Custom Nodes, at their defaults, and the submitter fills in the folders.
    """
    fake_cli(monkeypatch, comfy.tmp_path, "")
    status, body = run(call(comfy, "/deadline/plan", {"workflow": WORKFLOW, "name": "fox"}))
    assert status == 200
    parameters = {parameter["name"]: parameter for parameter in body["parameters"]}
    shown = [
        name
        for name, parameter in parameters.items()
        if parameter["userInterface"]["control"] != "HIDDEN" and name != "WorkflowFile"
    ]
    assert shown == ["OutputDir", "ServerStartTimeout", "WorkflowTimeout"]
    assert parameters["AttachCustomNodes"]["default"] == "true"
    # Six hours.
    assert parameters["WorkflowTimeout"]["default"] == 21600


def test_plan_warns_about_custom_nodes_it_cant_find(comfy, monkeypatch):
    fake_cli(monkeypatch, comfy.tmp_path, "")
    fake_nodes(monkeypatch, {"StudioResize": "custom_nodes.gone"}, {})
    workflow = {**WORKFLOW, "5": {"class_type": "StudioResize", "inputs": {}}}
    status, body = run(call(comfy, "/deadline/plan", {"workflow": workflow, "name": "fox"}))
    assert status == 200
    assert body["localNodes"] == []
    assert len(body["nodeWarnings"]) == 1
    assert "StudioResize" in body["nodeWarnings"][0]
    assert body["nodeWarnings"][0] in body["warnings"]


def test_jobs_attaches_local_custom_nodes_through_their_directory(comfy, monkeypatch):
    fake_cli(monkeypatch, comfy.tmp_path, "")
    _, workflow = _studio_pack(comfy, monkeypatch)
    requests = fake_bridge(monkeypatch, comfy.tmp_path, {"submit": [result({"jobId": "job-1"})]})
    # The panel sends the hidden directory's empty default, and a folder of the artist's own.
    body = {
        **JOB,
        "workflow": workflow,
        "parameters": {"CustomNodesDirectory": "", "AttachCustomNodes": "true"},
        "attachments": {"filenames": [], "directories": ["/a/folder"]},
    }
    status, response = run(call(comfy, "/deadline/jobs", body))
    assert status == 202
    bundle = Path(response["job_bundle"])
    staged = bundle / "local_nodes" / "studio-nodes"
    assert (staged / "nodes" / "resize.py").is_file()
    assert not (staged / ".git").exists()
    references = yaml.safe_load((bundle / "asset_references.yaml").read_text())
    assert references["assetReferences"]["inputs"]["directories"] == sorted(
        ["/a/folder", str(staged)]
    )
    sent = bridge_requests(requests)[0]["request"]["parameters"]
    assert sent["CustomNodesDirectory"] == str(bundle / "local_nodes")
    assert sent["AttachCustomNodes"] == "true"


def test_jobs_attaches_a_single_file_custom_node_as_a_file(comfy, monkeypatch):
    fake_cli(monkeypatch, comfy.tmp_path, "")
    custom = comfy.tmp_path / "custom_nodes"
    custom.mkdir()
    (custom / "single.py").write_text("")
    fake_nodes(monkeypatch, {"Single": "custom_nodes.single"}, {"single": custom})
    workflow = {**WORKFLOW, "5": {"class_type": "Single", "inputs": {}}}
    fake_bridge(monkeypatch, comfy.tmp_path, {"submit": [result({"jobId": "job-1"})]})
    body = {**JOB, "workflow": workflow, "parameters": {}}
    status, response = run(call(comfy, "/deadline/jobs", body))
    assert status == 202
    bundle = Path(response["job_bundle"])
    staged = bundle / "local_nodes" / "single.py"
    assert staged.is_file()
    references = yaml.safe_load((bundle / "asset_references.yaml").read_text())
    assert str(staged) in references["assetReferences"]["inputs"]["filenames"]


def test_jobs_doesnt_upload_custom_nodes_with_attach_custom_nodes_off(comfy, monkeypatch):
    fake_cli(monkeypatch, comfy.tmp_path, "")
    pack, workflow = _studio_pack(comfy, monkeypatch)
    fake_nodes(
        monkeypatch,
        {"StudioResize": "custom_nodes.studio-nodes", "Gone": "custom_nodes.gone"},
        {"studio-nodes": pack},
    )
    workflow = {**workflow, "6": {"class_type": "Gone", "inputs": {}}}
    requests = fake_bridge(monkeypatch, comfy.tmp_path, {"submit": [result({"jobId": "job-1"})]})
    body = {**JOB, "workflow": workflow, "parameters": {"AttachCustomNodes": "false"}}
    status, response = run(call(comfy, "/deadline/jobs", body))
    assert status == 202
    assert not any("custom nodes" in warning for warning in response["warnings"])
    bundle = Path(response["job_bundle"])
    assert not (bundle / "local_nodes").exists()
    references = yaml.safe_load((bundle / "asset_references.yaml").read_text())
    assert not references["assetReferences"]["inputs"]["directories"]
    sent = bridge_requests(requests)[0]["request"]["parameters"]
    assert sent["AttachCustomNodes"] == "false"
    assert "CustomNodesDirectory" not in sent


def test_jobs_warns_when_a_planned_custom_node_pack_cant_be_staged(comfy, monkeypatch):
    fake_cli(monkeypatch, comfy.tmp_path, "")
    _, workflow = _studio_pack(comfy, monkeypatch)
    requests = fake_bridge(monkeypatch, comfy.tmp_path, {"submit": [result({"jobId": "job-1"})]})

    def fail(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(comfy.routes, "stage_local_node_packs", fail)
    body = {**JOB, "workflow": workflow, "parameters": {}}
    status, response = run(call(comfy, "/deadline/jobs", body))
    assert status == 202
    assert any("StudioResize" in warning for warning in response["warnings"])
    assert "CustomNodesDirectory" not in bridge_requests(requests)[0]["request"]["parameters"]


# Names that can hold credentials. Anyone who can use the queue can read job attachments.
PACK_CREDENTIALS = (
    ".env",
    "prod.env",
    ".envrc",
    ".git-credentials",
    ".npmrc",
    ".pypirc",
    ".netrc",
    ".htpasswd",
    ".boto",
    ".s3cfg",
    "kubeconfig",
    "token",
    "hf_token",
    "api_key.txt",
    "id_rsa",
    "id_dsa",
    "putty.ppk",
    "release.jks",
    "client.pem",
    "service_account.json",
    "client_secret_1234.json",
    "credentials.json",
    "secrets.yaml",
)


def test_a_saved_bundle_holds_none_of_a_packs_credential_files(comfy, monkeypatch):
    pack, workflow = _studio_pack(comfy, monkeypatch)
    for name in PACK_CREDENTIALS:
        (pack / name).write_text("secret")
        (pack / "nodes" / name).write_text("secret")
    (pack / "config.json").write_text("{}")
    (pack / "tokenizer.json").write_text("{}")
    fake_bridge(monkeypatch, comfy.tmp_path, {})
    status, response = run(
        call(comfy, "/deadline/bundle", {**JOB, "workflow": workflow, "parameters": {}})
    )
    assert status == 200
    staged = Path(response["job_bundle"]) / "local_nodes" / "studio-nodes"
    files = sorted(path.relative_to(staged).as_posix() for path in staged.rglob("*"))
    assert files == ["__init__.py", "config.json", "nodes", "nodes/resize.py", "tokenizer.json"]


@pytest.mark.parametrize("route", ["/deadline/jobs", "/deadline/bundle"])
def test_a_removed_custom_node_pack_isnt_attached(comfy, monkeypatch, route):
    """The artist can leave a pack out, such as one with keys in its settings."""
    fake_cli(monkeypatch, comfy.tmp_path, "")
    _, workflow = _studio_pack(comfy, monkeypatch)
    requests = fake_bridge(monkeypatch, comfy.tmp_path, {"submit": [result({"jobId": "job-1"})]})
    body = {**JOB, "workflow": workflow, "parameters": {}, "excludedNodes": ["studio-nodes"]}
    status, response = run(call(comfy, route, body))
    assert status in (200, 202)
    bundle = Path(response["job_bundle"])
    assert not (bundle / "local_nodes").exists()
    [warning] = [w for w in response["warnings"] if "StudioResize" in w]
    assert "aren't attached, since you removed their pack" in warning
    if route == "/deadline/jobs":
        sent = bridge_requests(requests)[0]["request"]["parameters"]
    else:
        saved = yaml.safe_load((bundle / "parameter_values.yaml").read_text())["parameterValues"]
        sent = {item["name"]: item["value"] for item in saved}
    assert "CustomNodesDirectory" not in sent


def test_excluded_nodes_must_be_a_list_of_names(comfy, monkeypatch):
    _, workflow = _studio_pack(comfy, monkeypatch)
    fake_bridge(monkeypatch, comfy.tmp_path, {})
    body = {**JOB, "workflow": workflow, "excludedNodes": "studio-nodes"}
    status, response = run(call(comfy, "/deadline/bundle", body))
    assert status == 400
    assert response["error"] == "excludedNodes must be a list of custom node pack names."


def _staged_node_packs(response: dict) -> list[str]:
    bundle = Path(response["job_bundle"])
    references = yaml.safe_load((bundle / "asset_references.yaml").read_text())
    directories = references["assetReferences"]["inputs"]["directories"]
    assert (bundle / "local_nodes").exists() is bool(directories)
    return directories


@pytest.mark.parametrize("value", ["no", "OFF", "0", 0, "False"])
def test_jobs_read_attach_custom_nodes_as_openjd_does(comfy, monkeypatch, value):
    """OpenJD reads each of these as false, so the job wouldn't load the packs."""
    fake_cli(monkeypatch, comfy.tmp_path, "")
    _, workflow = _studio_pack(comfy, monkeypatch)
    fake_bridge(monkeypatch, comfy.tmp_path, {"submit": [result({"jobId": "job-1"})]})
    body = {**JOB, "workflow": workflow, "parameters": {"AttachCustomNodes": value}}
    status, response = run(call(comfy, "/deadline/jobs", body))
    assert status == 202, response
    assert _staged_node_packs(response) == []


def test_jobs_use_the_templates_attach_custom_nodes_default(comfy, monkeypatch):
    """A studio template can turn the switch off by default, and a request can leave it out."""
    template = yaml.safe_load(submit.JOB_TEMPLATE.read_text())
    for parameter in template["parameterDefinitions"]:
        if parameter["name"] == "AttachCustomNodes":
            parameter["default"] = "no"
    studio = comfy.tmp_path / "studio.yaml"
    studio.write_text(yaml.safe_dump(template, sort_keys=False))
    monkeypatch.setenv(submit.TEMPLATE_ENV_VAR, str(studio))
    fake_cli(monkeypatch, comfy.tmp_path, "")
    _, workflow = _studio_pack(comfy, monkeypatch)
    fake_bridge(monkeypatch, comfy.tmp_path, {"submit": [result({"jobId": "job-1"})]})
    status, response = run(call(comfy, "/deadline/jobs", {**JOB, "workflow": workflow}))
    assert status == 202, response
    assert _staged_node_packs(response) == []


@pytest.mark.parametrize(
    ("parameters", "error"),
    [
        ({"AttachCustomNodes": "garbage"}, "Attach Custom Nodes must be true or false"),
        ({"AttachCustomNodes": ""}, "Attach Custom Nodes must be true or false"),
        ({"AttachCustomNodes": 2}, "Attach Custom Nodes must be true or false"),
        ({"WorkflowTimeout": "soon"}, "must be a whole number, not 'soon'"),
        ({"WorkflowTimeout": "30"}, "must be at least 60, not '30'"),
        ({"ServerStartTimeout": "7201"}, "must be at most 7200, not '7201'"),
    ],
)
@pytest.mark.parametrize("route", ["/deadline/jobs", "/deadline/bundle"])
def test_bad_parameter_values_are_refused_before_anything_is_staged(
    comfy, monkeypatch, parameters, error, route
):
    """Deadline Cloud would refuse them too, after the models and packs were copied."""
    fake_cli(monkeypatch, comfy.tmp_path, "")
    _, workflow = _studio_pack(comfy, monkeypatch)
    requests = fake_bridge(monkeypatch, comfy.tmp_path, {})
    staged = []
    monkeypatch.setattr(comfy.routes, "_stage_prepared", lambda *args: staged.append(args))
    status, response = run(
        call(comfy, route, {**JOB, "workflow": workflow, "parameters": parameters})
    )
    assert status == 400
    assert error in response["error"]
    assert staged == []
    assert not requests.exists()
    assert not (comfy.tmp_path / "user" / "deadline_submissions").exists()


@pytest.mark.parametrize("client_id", [None, "", "not valid", 7])
def test_events_are_never_broadcast_to_every_tab(comfy, client_id):
    with pytest.raises(ValueError, match="client ID"):
        comfy.routes._send("deadline.submitted", {"status": "FAILED"}, client_id)
    assert comfy.server.events == []


def _task_space(bundle_dir: Path) -> dict | None:
    template = yaml.safe_load((bundle_dir / "template.yaml").read_text())
    return template["steps"][0].get("parameterSpace")


def _create_list(count: int = 4, **extra: Any) -> dict:
    """A core Create List of count items."""
    return {
        "class_type": "CreateList",
        "inputs": {f"inputs.input{number}": number for number in range(count)},
        **extra,
    }


def _list_workflow(**nodes: dict) -> dict:
    """WORKFLOW with a Create List into KSampler's seed, whose images Save Image saves."""
    workflow: dict[str, Any] = copy.deepcopy(WORKFLOW)
    workflow["3"]["inputs"]["seed"] = ["5", 0]
    workflow["9"]["inputs"]["images"] = ["3", 0]
    return {**workflow, "5": _create_list(), **nodes}


def test_jobs_run_each_item_as_a_task(comfy, monkeypatch):
    fake_cli(monkeypatch, comfy.tmp_path, "")
    submitted = {"jobId": "job-1", "farmId": "farm-1", "queueId": "queue-1"}
    requests = fake_bridge(monkeypatch, comfy.tmp_path, {"submit": [result(submitted)]})
    status, body = run(post(comfy, {"workflow": _list_workflow(), "name": "seeds"}))
    assert status == 202, body
    bundle_dir = Path(body["job_bundle"])
    assert _task_space(bundle_dir) == {
        "taskParameterDefinitions": [{"name": "seed", "type": "INT", "range": [1, 2, 3, 4]}]
    }
    template = yaml.safe_load((bundle_dir / "template.yaml").read_text())
    assert template["steps"][0]["script"]["actions"]["onRun"]["args"][-1] == (
        "seed={{Task.Param.seed}}"
    )
    # The job's parameters are the template's: the items are task parameters.
    assert not any(name.endswith("Items") or name == "seed" for name in sent_parameters(requests))
    # Marked for the task script, which keeps each task's item.
    sent = json.loads(Path(body["workflow_file"]).read_text())
    assert sent["5"]["_meta"]["deadline_task"] == "seed"


def test_jobs_give_tasks_only_to_the_folder_images_the_panel_attaches(comfy, monkeypatch):
    """
    The panel sends the input files it listed when it read the workflow, without those the
    artist removed. An image added to the folder since isn't uploaded, so it gets no task, which
    would fail on the worker, and the artist is told.
    """
    cats = comfy.tmp_path / "input" / "cats"
    cats.mkdir(parents=True)
    for name in ("a.png", "b.png", "c.png"):
        (cats / name).write_bytes(b"png")
    workflow: dict[str, Any] = copy.deepcopy(WORKFLOW)
    workflow["2"] = {"class_type": "LoadImageDataSetFromFolder", "inputs": {"folder": "cats"}}
    workflow["9"]["inputs"]["images"] = ["2", 0]
    fake_tools(monkeypatch, comfy.tmp_path)

    def images_in_tasks(body: dict) -> list[str]:
        space = _task_space(Path(body["job_bundle"]))
        assert space is not None
        [parameter] = space["taskParameterDefinitions"]
        return sorted(parameter["range"])

    attachments = {"filenames": [str(cats / "a.png"), str(cats / "c.png")], "directories": []}
    status, body = run(post(comfy, {"workflow": workflow, "attachments": attachments}))
    assert status == 202, body
    assert images_in_tasks(body) == ["a", "c"]
    [warning] = [warning for warning in body["warnings"] if "aren't attached" in warning]
    assert warning.startswith("Images in the folder 'cats' aren't attached")
    assert ": b.png." in warning
    # Without the panel's list, the job attaches the folder's images as they are now.
    status, body = run(post(comfy, {"workflow": workflow}))
    assert status == 202, body
    assert images_in_tasks(body) == ["a", "b", "c"]


def _int_values(start: int = 1, end: int = 4, **extra: Any) -> dict:
    return {
        "class_type": "DeadlineIntValues",
        "inputs": {"mode": "Range", "start": start, "end": end, "step": 1, "values": ""},
        **extra,
    }


def _values_workflow(**nodes: dict) -> dict:
    """WORKFLOW with Int Values into KSampler's seed, whose images Save Image saves."""
    workflow: dict[str, Any] = copy.deepcopy(WORKFLOW)
    workflow["3"]["inputs"]["seed"] = ["5", 0]
    workflow["9"]["inputs"]["images"] = ["3", 0]
    return {**workflow, "5": _int_values(), **nodes}


def test_jobs_run_each_value_as_a_task(comfy, monkeypatch):
    fake_cli(monkeypatch, comfy.tmp_path, "")
    submitted = {"jobId": "job-1", "farmId": "farm-1", "queueId": "queue-1"}
    requests = fake_bridge(monkeypatch, comfy.tmp_path, {"submit": [result(submitted)]})
    workflow = _values_workflow(**{"5": _int_values(7, 9)})
    status, body = run(post(comfy, {"workflow": workflow, "name": "seeds"}))
    assert status == 202, body
    bundle_dir = Path(body["job_bundle"])
    # The node's values, rather than numbered items.
    assert _task_space(bundle_dir) == {
        "taskParameterDefinitions": [{"name": "seed", "type": "INT", "range": [7, 8, 9]}]
    }
    template = yaml.safe_load((bundle_dir / "template.yaml").read_text())
    assert template["steps"][0]["script"]["actions"]["onRun"]["args"][-1] == (
        "seed={{Task.Param.seed}}"
    )
    # The job's parameters are the template's: the values are task parameters.
    assert not any(name.endswith("Items") or name == "seed" for name in sent_parameters(requests))
    # Marked for the task script, which replaces it with each task's value.
    sent = json.loads(Path(body["workflow_file"]).read_text())
    assert sent["5"]["_meta"]["deadline_task"] == "seed"
    assert sent["5"]["_meta"]["deadline_items"] == [7, 8, 9]


def test_jobs_run_each_combination_as_a_task(comfy, monkeypatch):
    """Combine Values' lists are multiplied, and the task script resolves the node it marks."""
    workflow = _values_workflow(
        **{
            "6": _int_values(1, 3),
            "7": {"class_type": "DeadlineCombineValues", "inputs": {"a": ["5", 0], "b": ["6", 0]}},
        }
    )
    workflow["3"]["inputs"].update({"seed": ["7", 0], "steps": ["7", 1]})
    fake_tools(monkeypatch, comfy.tmp_path)
    status, plan = run(call(comfy, "/deadline/plan", {"workflow": workflow}))
    assert status == 200, plan
    assert plan["pairingWarning"] is None
    status, body = run(post(comfy, {"workflow": workflow}))
    assert status == 202, body
    assert _task_space(Path(body["job_bundle"])) == {
        "taskParameterDefinitions": [
            {"name": "seed", "type": "INT", "range": [1, 2, 3, 4]},
            {"name": "steps", "type": "INT", "range": [1, 2, 3]},
        ],
        "combination": "seed * steps",
    }
    sent = json.loads(Path(body["workflow_file"]).read_text())
    assert sent["7"]["_meta"]["deadline_combine"] is True


def test_the_plan_names_the_warning_that_lists_are_matched_one_to_one(comfy, monkeypatch):
    """The popover shows it in full, apart from the other warnings, which it counts."""
    workflow = _values_workflow(**{"6": _int_values(1, 3)})
    workflow["3"]["inputs"]["steps"] = ["6", 0]
    fake_tools(monkeypatch, comfy.tmp_path)
    status, plan = run(call(comfy, "/deadline/plan", {"workflow": workflow}))
    assert status == 200, plan
    assert plan["pairingWarning"] == (
        "Your lists are matched one to one (first with first, second with second), not in every "
        "combination. To run every combination, connect them through a Combine Values custom "
        "node."
    )
    assert plan["pairingWarning"] in plan["warnings"]


def _many_lists(count: int) -> dict:
    workflow = _list_workflow(**{str(100 + i): _create_list(2) for i in range(count)})
    workflow["3"]["inputs"].update({f"field{i}": [str(100 + i), 0] for i in range(count)})
    del workflow["5"]
    workflow["3"]["inputs"]["seed"] = 5
    return workflow


@pytest.mark.parametrize(
    "workflow",
    [_list_workflow(**{"5": _create_list(10_001)}), _many_lists(17)],
    ids=["10,001 tasks", "17 lists"],
)
@pytest.mark.parametrize("path", ["/deadline/plan", "/deadline/jobs"])
def test_jobs_over_deadline_clouds_limits_are_refused(comfy, monkeypatch, path, workflow):
    requests = fake_tools(monkeypatch, comfy.tmp_path)
    status, response = run(call(comfy, path, {**JOB, "workflow": workflow}))
    assert status == 400
    assert response["error"] == (
        "This job is over Deadline Cloud's limits: at most 10,000 tasks and 16 lists, and 1,024 "
        "values in a list. Use fewer values or lists."
    )
    assert not requests.exists()


ONE_TASK = (
    "This job runs as one task, because its lists can't be split into tasks that match a local "
    "Run. To get a task for each value, connect the lists so they meet at one node, or through "
    "Combine Values."
)


def test_lists_that_never_meet_run_as_one_task_with_a_warning(comfy, monkeypatch):
    workflow = _list_workflow(
        **{
            "6": {"class_type": "KSampler", "inputs": {"seed": ["7", 0], "model": ["4", 0]}},
            "7": _create_list(3),
            "10": {
                "class_type": "SaveImage",
                "inputs": {"filename_prefix": "b", "images": ["6", 0]},
            },
        }
    )
    fake_tools(monkeypatch, comfy.tmp_path)
    status, plan = run(call(comfy, "/deadline/plan", {"workflow": workflow}))
    assert status == 200, plan
    assert ONE_TASK in plan["warnings"]
    status, body = run(post(comfy, {"workflow": workflow}))
    assert status == 202, body
    assert _task_space(Path(body["job_bundle"])) is None
    assert ONE_TASK in body["warnings"]
    bundle_dir = Path(body["job_bundle"])
    assert (bundle_dir / "template.yaml").read_text() == submit.JOB_TEMPLATE.read_text()
    sent = json.loads(Path(body["workflow_file"]).read_text())
    # The lists run whole, as in a local run.
    assert sent["7"] == workflow["7"]


def test_value_nodes_in_lists_that_never_meet_are_create_lists_in_the_one_task(comfy, monkeypatch):
    workflow = _values_workflow(
        **{
            "6": {"class_type": "KSampler", "inputs": {"seed": ["7", 0], "model": ["4", 0]}},
            "7": _int_values(1, 3),
            "10": {
                "class_type": "SaveImage",
                "inputs": {"filename_prefix": "b", "images": ["6", 0]},
            },
        }
    )
    fake_tools(monkeypatch, comfy.tmp_path)
    status, body = run(post(comfy, {"workflow": workflow}))
    assert status == 202, body
    assert _task_space(Path(body["job_bundle"])) is None
    assert ONE_TASK in body["warnings"]
    sent = json.loads(Path(body["workflow_file"]).read_text())
    # Workers don't need the value nodes.
    assert {node["class_type"] for node in sent.values()} & {"DeadlineIntValues"} == set()
    assert sent["7"]["inputs"] == {f"inputs.input{index}": index + 1 for index in range(3)}


def _studio_step_with_task_parameters(comfy, monkeypatch) -> Path:
    template = yaml.safe_load(submit.JOB_TEMPLATE.read_text())
    template["steps"][0]["parameterSpace"] = {
        "taskParameterDefinitions": [{"name": "Frame", "type": "INT", "range": "1-3"}],
        "combination": "Frame",
    }
    studio = comfy.tmp_path / "studio.yaml"
    studio.write_text(yaml.safe_dump(template, sort_keys=False))
    monkeypatch.setenv(submit.TEMPLATE_ENV_VAR, str(studio))
    return studio


@pytest.mark.parametrize("own_parameters", [False, True])
def test_templates_that_cant_split_run_lists_in_one_task(comfy, monkeypatch, own_parameters):
    """A template whose task script doesn't read each task's values, or whose step has task
    parameters of its own, which the submitter doesn't add lists to."""
    if own_parameters:
        studio = _studio_step_with_task_parameters(comfy, monkeypatch)
    else:
        studio = use_basic_template(comfy, monkeypatch)
    fake_tools(monkeypatch, comfy.tmp_path)
    status, plan = run(call(comfy, "/deadline/plan", {"workflow": _list_workflow()}))
    assert status == 200, plan
    assert (
        "This job template can't split lists into tasks, so the job runs as one task. Use the "
        "extension's job template to get a task for each value."
    ) in plan["warnings"]
    status, body = run(post(comfy, {"workflow": _list_workflow()}))
    assert status == 202, body
    template = (Path(body["job_bundle"]) / "template.yaml").read_text()
    assert yaml.safe_load(template) == yaml.safe_load(studio.read_text())
    sent = json.loads(Path(body["workflow_file"]).read_text())
    assert sent["5"] == _create_list()
    # Combine Values' combinations can't be made with core nodes, so the job can't run as one task.
    combined = _values_workflow(
        **{"6": {"class_type": "DeadlineCombineValues", "inputs": {"a": ["5", 0]}}}
    )
    combined["3"]["inputs"]["seed"] = ["6", 0]
    status, response = run(call(comfy, "/deadline/plan", {"workflow": combined}))
    assert status == 400
    assert response["error"] == (
        "This job template can't split lists into tasks. Use the extension's job template to get "
        "a task for each value."
    )


def test_templates_that_cant_split_run_value_nodes_as_create_lists(comfy, monkeypatch):
    """Workers don't need the value nodes: the one task's workflow holds their values."""
    use_basic_template(comfy, monkeypatch)
    fake_tools(monkeypatch, comfy.tmp_path)
    status, body = run(post(comfy, {"workflow": _values_workflow()}))
    assert status == 202, body
    sent = json.loads(Path(body["workflow_file"]).read_text())
    assert sent["5"]["class_type"] == "CreateList"
    assert list(sent["5"]["inputs"].values()) == [1, 2, 3, 4]


def test_the_value_nodes_arent_attached_as_a_custom_node_pack(comfy, monkeypatch):
    """They're this extension's own nodes, which the task script replaces on the workers."""
    extension = write_pack(comfy.tmp_path / "custom_nodes" / "deadline-cloud-for-comfyui")
    fake_nodes(
        monkeypatch,
        {
            class_type: "custom_nodes.deadline-cloud-for-comfyui"
            for class_type in (
                "DeadlineIntValues",
                "DeadlineFloatValues",
                "DeadlineTextValues",
                "DeadlineCombineValues",
            )
        },
        {"deadline-cloud-for-comfyui": extension},
    )
    workflow = _values_workflow(
        **{
            "6": {"class_type": "CLIPTextEncode", "inputs": {"text": ["7", 0]}},
            "7": {"class_type": "DeadlineTextValues", "inputs": {"values": "a\nb"}},
            "8": {"class_type": "DeadlineCombineValues", "inputs": {"a": ["5", 0]}},
        }
    )
    workflow["3"]["inputs"]["positive"] = ["6", 0]
    workflow["3"]["inputs"]["seed"] = ["8", 0]
    fake_tools(monkeypatch, comfy.tmp_path)
    status, plan = run(call(comfy, "/deadline/plan", {"workflow": workflow}))
    assert status == 200, plan
    assert plan["localNodes"] == []
    status, body = run(post(comfy, {"workflow": workflow}))
    assert status == 202, body
    assert not (Path(body["job_bundle"]) / "local_nodes").exists()


def _create_list_loaded(monkeypatch) -> None:
    """ComfyUI's nodes module, with core Create List, which makes a local run's names."""
    monkeypatch.setitem(
        sys.modules,
        "nodes",
        types.SimpleNamespace(NODE_CLASS_MAPPINGS={"CreateList": object}, LOADED_MODULE_DIRS={}),
    )


def test_a_local_run_names_its_outputs_like_the_jobs_tasks(comfy, monkeypatch):
    """ComfyUI calls the handler with each queued prompt's request."""
    _create_list_loaded(monkeypatch)
    assert comfy.server.prompt_handlers == [comfy.routes._name_local_run]
    request = {"prompt": _list_workflow(), "client_id": "tab-1"}
    named = comfy.routes._name_local_run(copy.deepcopy(request))
    prefix = named["prompt"]["9"]["inputs"]["filename_prefix"]
    names = named["prompt"][prefix[0]]
    assert names["class_type"] == "CreateList"
    assert list(names["inputs"].values()) == [f"comfyui_seed-{item}" for item in (1, 2, 3, 4)]
    assert named["client_id"] == "tab-1"


def test_a_local_run_names_value_nodes_outputs_with_their_values(comfy, monkeypatch):
    """In core Create Lists, as for any list. The value node stays: this ComfyUI has it."""
    _create_list_loaded(monkeypatch)
    prompt = _values_workflow(**{"5": _int_values(7, 9)})
    named = comfy.routes._name_local_run({"prompt": copy.deepcopy(prompt)})["prompt"]
    names = named[named["9"]["inputs"]["filename_prefix"][0]]
    assert names["class_type"] == "CreateList"
    assert list(names["inputs"].values()) == [f"comfyui_seed-{seed}" for seed in (7, 8, 9)]
    assert named["5"] == prompt["5"]


def test_a_local_run_leaves_out_what_comfyui_doesnt_run_as_a_job_does(comfy, monkeypatch):
    """
    The seeds also go through a Combine Values into a node whose OUTPUT_NODE isn't True, and that
    no output node uses. The job's parameter is seed, so a local run's names say seed too.
    """
    monkeypatch.setitem(
        sys.modules,
        "nodes",
        types.SimpleNamespace(
            NODE_CLASS_MAPPINGS={
                "CreateList": object,
                "SaveImage": type("Save", (), {"OUTPUT_NODE": True}),
                "Thing": type("Thing", (), {}),
            },
            LOADED_MODULE_DIRS={},
        ),
    )
    prompt = {
        "7": {"class_type": "DeadlineCombineValues", "inputs": {"a": ["5", 0]}},
        "8": {"class_type": "Thing", "inputs": {"x": ["7", 0]}},
        **_values_workflow(**{"5": _int_values(1, 2)}),
    }
    named = comfy.routes._name_local_run({"prompt": copy.deepcopy(prompt)})["prompt"]
    names = named[named["9"]["inputs"]["filename_prefix"][0]]
    assert list(names["inputs"].values()) == ["comfyui_seed-1", "comfyui_seed-2"]


@pytest.mark.parametrize(
    "prompt",
    [
        WORKFLOW,
        # A rerun from history, or a job's task on a worker that has this extension.
        {**WORKFLOW, "5": _create_list(_meta={"deadline_added": True})},
        # Lists in branches that never meet: the job runs them in one task.
        _list_workflow(
            **{
                "6": {"class_type": "KSampler", "inputs": {"seed": ["7", 0], "model": ["4", 0]}},
                "7": _create_list(3),
                "10": {
                    "class_type": "SaveImage",
                    "inputs": {"filename_prefix": "b", "images": ["6", 0]},
                },
            }
        ),
        # Invalid values: the node reports them when the prompt runs.
        _values_workflow(**{"5": _int_values(4, 1, inputs={"mode": "Nope"})}),
    ],
    ids=["no lists", "already named", "one task", "invalid values"],
)
@pytest.mark.parametrize("loaded", [True, False], ids=["", "Create List didn't load"])
def test_a_local_run_keeps_comfyuis_names_otherwise(comfy, monkeypatch, prompt, loaded):
    if loaded:
        _create_list_loaded(monkeypatch)
    request = {"prompt": copy.deepcopy(prompt)}
    assert comfy.routes._name_local_run(request) == {"prompt": prompt}


def test_a_local_run_survives_an_error_while_naming(comfy, monkeypatch):
    _create_list_loaded(monkeypatch)

    def broken(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(comfy.routes, "name_local_outputs", broken)
    request = {"prompt": _list_workflow()}
    assert comfy.routes._name_local_run(copy.deepcopy(request)) == request


def test_templates_with_their_own_task_parameters_drop_the_workflows_submitter_keys(
    comfy, monkeypatch
):
    """A studio task script can follow the keys, so a shared workflow's own are removed."""
    _studio_step_with_task_parameters(comfy, monkeypatch)
    fake_tools(monkeypatch, comfy.tmp_path)
    workflow = {
        **WORKFLOW,
        "10": {
            "class_type": "LoadImageDataSetFromFolder",
            "inputs": {"folder": "cats"},
            "_meta": {"title": "Cats", "deadline_files": ["/etc/passwd"], "deadline_item": "X"},
        },
    }
    status, body = run(post(comfy, {"workflow": workflow}))
    assert status == 202, body
    sent = json.loads(Path(body["workflow_file"]).read_text())
    assert sent["10"]["_meta"] == {"title": "Cats"}


def test_templates_with_their_own_task_parameters_dont_warn_without_lists(comfy, monkeypatch):
    _studio_step_with_task_parameters(comfy, monkeypatch)
    fake_cli(monkeypatch, comfy.tmp_path, "")
    status, plan = run(call(comfy, "/deadline/plan", {"workflow": WORKFLOW, "name": "fox"}))
    assert status == 200
    assert not any("task parameters" in warning for warning in plan["warnings"])


@pytest.mark.parametrize(
    "module, version",
    [
        (types.SimpleNamespace(__version__="0.46.4"), "0.46.4"),
        (types.SimpleNamespace(__version__=46), None),
        (None, None),
    ],
)
def test_the_version_comes_from_comfyuis_module(comfy, monkeypatch, module, version):
    monkeypatch.setitem(sys.modules, "comfyui_version", module)
    assert comfy.routes._comfyui_version() == version


def test_jobs_install_a_comfy_package_no_newer_than_this_comfyui(comfy, monkeypatch):
    monkeypatch.setattr(comfy.routes, "COMFY_SPEC", "comfy<0.47")
    status, body = run(call(comfy, "/deadline/plan", {"workflow": WORKFLOW}))
    assert status == 200
    assert body["values"]["CondaPackages"] == "comfy<0.47"
    requests = fake_tools(monkeypatch, comfy.tmp_path)
    status, _ = run(post(comfy, {"workflow": WORKFLOW}))
    assert status == 202
    assert sent_parameters(requests)["CondaPackages"] == "comfy<0.47"


def test_the_artists_conda_packages_win(comfy, monkeypatch):
    monkeypatch.setattr(comfy.routes, "COMFY_SPEC", "comfy<0.47")
    requests = fake_tools(monkeypatch, comfy.tmp_path)
    body = {"workflow": WORKFLOW, "parameters": {"CondaPackages": "comfy=0.45"}}
    status, _ = run(post(comfy, body))
    assert status == 202
    assert sent_parameters(requests)["CondaPackages"] == "comfy=0.45"


def test_without_a_comfyui_version_jobs_keep_the_templates_conda_packages(comfy):
    status, body = run(call(comfy, "/deadline/plan", {"workflow": WORKFLOW}))
    assert status == 200
    assert "CondaPackages" not in body["values"]
    assert not any("Deadline Cloud conda channels" in w for w in body["warnings"])


def test_an_old_comfyui_installs_the_newest_comfy_with_a_warning(comfy, monkeypatch):
    monkeypatch.setattr(comfy.routes, "COMFYUI_VERSION", "0.44.2")
    monkeypatch.setattr(comfy.routes, "COMFY_SPEC", None)
    status, body = run(call(comfy, "/deadline/plan", {"workflow": WORKFLOW}))
    assert status == 200
    # No comfy package matches comfy<0.45, so the job keeps the template's comfy.
    assert "CondaPackages" not in body["values"]
    [warning] = [w for w in body["warnings"] if "Deadline Cloud conda channels" in w]
    assert "ComfyUI 0.44.2" in warning
    assert "comfy 0.45 and later" in warning


def test_plans_read_which_nodes_take_whole_lists_from_comfyui(comfy, monkeypatch):
    """A node with INPUT_IS_LIST, such as Image List to Batch, runs once for a whole list, so a
    split would run it once per task instead."""
    monkeypatch.setitem(
        sys.modules,
        "nodes",
        types.SimpleNamespace(
            NODE_CLASS_MAPPINGS={"ImageListToBatch": type("Batch", (), {"INPUT_IS_LIST": True})},
            LOADED_MODULE_DIRS={},
        ),
    )
    workflow = _list_workflow(
        **{
            "6": {"class_type": "ImageListToBatch", "inputs": {"images": ["3", 0]}},
            "9": {
                "class_type": "SaveImage",
                "inputs": {"filename_prefix": "x", "images": ["6", 0]},
            },
        }
    )
    fake_cli(monkeypatch, comfy.tmp_path, "")
    status, plan = run(call(comfy, "/deadline/plan", {"workflow": workflow}))
    assert status == 200, plan
    assert ONE_TASK in plan["warnings"]


@pytest.mark.parametrize("ends_in", ["nothing", "an unknown node"])
def test_plans_leave_out_value_nodes_that_comfyui_doesnt_run(comfy, monkeypatch, ends_in):
    """
    ComfyUI runs only the nodes whose OUTPUT_NODE is True, and the nodes before them. A value node
    whose field is connected, in a branch that reaches none, doesn't stop a submission, and the
    job leaves it out, with the nodes after it. A node type this ComfyUI doesn't have may be an
    output on the workers.
    """
    monkeypatch.setitem(
        sys.modules,
        "nodes",
        types.SimpleNamespace(
            NODE_CLASS_MAPPINGS={
                "SaveImage": type("Save", (), {"OUTPUT_NODE": True}),
                "KSampler": type("Sampler", (), {"OUTPUT_NODE": False}),
                "PrimitiveInt": type("Primitive", (), {}),
            },
            LOADED_MODULE_DIRS={},
        ),
    )
    wired = _int_values()
    wired["inputs"]["end"] = ["20", 0]
    workflow = _values_workflow(
        **{
            "20": {"class_type": "PrimitiveInt", "inputs": {"value": 4}},
            "21": wired,
            "22": {"class_type": "KSampler", "inputs": {"seed": ["21", 0]}},
        }
    )
    if ends_in == "an unknown node":
        workflow["23"] = {"class_type": "UploadSomewhere", "inputs": {"latent": ["22", 0]}}
    fake_tools(monkeypatch, comfy.tmp_path)
    status, body = run(post(comfy, {"workflow": workflow}))
    if ends_in == "an unknown node":
        assert status == 400, body
        assert body["error"].startswith("Int Values #21: a field is connected to another node")
        return
    assert status == 202, body
    assert _task_space(Path(body["job_bundle"])) == {
        "taskParameterDefinitions": [{"name": "seed", "type": "INT", "range": [1, 2, 3, 4]}]
    }
    sent = json.loads(Path(body["workflow_file"]).read_text())
    assert not {"21", "22"} & sent.keys()
    assert {"3", "9", "20"} <= sent.keys()


def test_jobs_refuse_combinations_for_a_saver_without_a_file_name_prefix(comfy, monkeypatch):
    """
    A Combine Values that no Save node uses reaches a custom node whose OUTPUT_NODE is True, and
    which has no file name prefix to add each combination to. The job would match its lists one
    to one there.
    """
    monkeypatch.setitem(
        sys.modules,
        "nodes",
        types.SimpleNamespace(
            NODE_CLASS_MAPPINGS={
                "SaveImage": type("Save", (), {"OUTPUT_NODE": True}),
                "MyImageSaver": type("Saver", (), {"OUTPUT_NODE": True}),
                "KSampler": type("Sampler", (), {}),
            },
            LOADED_MODULE_DIRS={},
        ),
    )
    workflow = _values_workflow(
        **{
            "6": _int_values(1, 3),
            "8": _int_values(5, 6),
            "7": {"class_type": "DeadlineCombineValues", "inputs": {"a": ["6", 0], "b": ["8", 0]}},
            "20": {"class_type": "KSampler", "inputs": {"seed": ["7", 0], "steps": ["7", 1]}},
            "21": {
                "class_type": "MyImageSaver",
                "inputs": {"images": ["20", 0]},
                "_meta": {"title": "My Image Saver"},
            },
        }
    )
    fake_tools(monkeypatch, comfy.tmp_path)
    status, body = run(post(comfy, {"workflow": workflow}))
    assert status == 400, body
    assert body["error"].startswith(
        "Combine Values #7 makes combinations for My Image Saver #21, which saves files without a "
        "file name prefix."
    )


def _output_nodes(monkeypatch) -> None:
    """
    ComfyUI's nodes module, with Save Image, Preview Image, VideoHelperSuite's Video Combine,
    Easy-Use's Image Remove Bg, Custom-Scripts' Show Text and a custom node pack's saver as
    outputs, as their OUTPUT_NODE says.
    """
    outputs = (
        "SaveImage",
        "PreviewImage",
        "VHS_VideoCombine",
        "easy imageRemBg",
        "ShowText|pysssss",
        "MyImageSaver",
    )
    monkeypatch.setitem(
        sys.modules,
        "nodes",
        types.SimpleNamespace(
            NODE_CLASS_MAPPINGS={
                **{name: type("Output", (), {"OUTPUT_NODE": True}) for name in outputs},
                "KSampler": type("Sampler", (), {}),
                "CheckpointLoaderSimple": type("Loader", (), {}),
            },
            LOADED_MODULE_DIRS={},
        ),
    )


NOTHING_SAVED = (
    "None of this workflow's outputs save files to ComfyUI's output folder, so the job fails after "
    "it renders. Its only output is {}. Add a Save node, such as Save Image{}."
)
_TURN_ON = ", or turn on the save option of {}"
_PREVIEW = {
    "class_type": "PreviewImage",
    "inputs": {"images": ["3", 0]},
    "_meta": {"title": "Preview Image"},
}
_SAVE = {
    "class_type": "SaveImage",
    "inputs": {"images": ["3", 0], "filename_prefix": "fox"},
    "_meta": {"title": "Save Image"},
}
_CUSTOM_SAVER = {
    "class_type": "MyImageSaver",
    "inputs": {"images": ["3", 0], "path": "renders"},
    "_meta": {"title": "My Image Saver"},
}


def _video_combine(save_output: bool) -> dict:
    return {
        "class_type": "VHS_VideoCombine",
        "inputs": {
            "images": ["3", 0],
            "filename_prefix": "AnimateDiff",
            "save_output": save_output,
        },
        "_meta": {"title": "Video Combine"},
    }


def _remove_background(image_output: str) -> dict:
    return {
        "class_type": "easy imageRemBg",
        "inputs": {"images": ["3", 0], "image_output": image_output, "save_prefix": "ComfyUI"},
        "_meta": {"title": "Image Remove Bg"},
    }


def _rendered(**outputs: dict) -> dict:
    """WORKFLOW's checkpoint and sampler, with outputs by node ID, without the "n"."""
    return {
        "4": WORKFLOW["4"],
        "3": WORKFLOW["3"],
        **{key.lstrip("n"): node for key, node in outputs.items()},
    }


@pytest.mark.parametrize(
    "outputs, warning",
    [
        ({"n9": _PREVIEW}, NOTHING_SAVED.format("Preview Image #9", "")),
        (
            {"n9": _video_combine(False)},
            NOTHING_SAVED.format(
                "Video Combine #9 (save_output is off)", _TURN_ON.format("Video Combine #9")
            ),
        ),
        (
            {"n9": _remove_background("Preview")},
            NOTHING_SAVED.format(
                "Image Remove Bg #9 (image_output is Preview)",
                _TURN_ON.format("Image Remove Bg #9"),
            ),
        ),
        (
            {"n9": {"class_type": "ShowText|pysssss", "inputs": {"text": ["3", 0]}}},
            NOTHING_SAVED.format("Show Text 🐍 #9", ""),
        ),
        ({"n9": _video_combine(True)}, None),
        ({"n9": _remove_background("Save")}, None),
        ({"n9": _SAVE}, None),
        ({"n9": _SAVE, "n10": _PREVIEW}, None),
        # A custom node pack's output node, whose files the submitter can't know.
        ({"n9": _CUSTOM_SAVER, "n10": _PREVIEW}, None),
    ],
    ids=[
        "preview",
        "video combine, save_output off",
        "easy-use preview",
        "show text",
        "video combine",
        "easy-use save",
        "save image",
        "save image and preview",
        "custom output node",
    ],
)
def test_the_plan_warns_when_nothing_saves_into_the_output_folder(
    comfy, monkeypatch, outputs, warning
):
    """
    The job template fails a task that saves no files into ComfyUI's output folder, after it has
    rendered. A preview, or Video Combine with save_output off, saves into the temp folder.
    """
    _output_nodes(monkeypatch)
    status, plan = run(
        call(comfy, "/deadline/plan", {"workflow": _rendered(**outputs), "name": "fox"})
    )
    assert status == 200, plan
    # The only other warning is the missing checkpoint's.
    others = [w for w in plan["warnings"] if "m.safetensors" not in w]
    assert others == ([] if warning is None else [warning])


def test_the_plan_warns_when_the_only_save_node_is_bypassed(comfy, monkeypatch):
    """
    ComfyUI leaves a bypassed or muted node out of the API workflow, as it doesn't run, so the
    plan reads the API workflow, not the UI one.
    """
    _output_nodes(monkeypatch)
    ui_workflow = {
        "nodes": [
            {"id": 9, "type": "PreviewImage", "mode": 0, "widgets_values": []},
            {"id": 10, "type": "SaveImage", "mode": 4, "widgets_values": ["fox"]},
        ],
        "links": [],
    }
    body = {"workflow": _rendered(n9=_PREVIEW), "ui_workflow": ui_workflow, "name": "fox"}
    status, plan = run(call(comfy, "/deadline/plan", body))
    assert status == 200, plan
    others = [w for w in plan["warnings"] if "m.safetensors" not in w]
    assert others == [NOTHING_SAVED.format("Preview Image #9", "")]


@pytest.mark.parametrize("path, status", [("/deadline/bundle", 200), ("/deadline/jobs", 202)])
def test_submissions_warn_when_nothing_saves_into_the_output_folder(
    comfy, monkeypatch, path, status
):
    """
    Writing a bundle and submitting, as the panel does through /deadline/jobs, return the warning
    too, once, and still go ahead.
    """
    _output_nodes(monkeypatch)
    fake_tools(monkeypatch, comfy.tmp_path)
    body = {**JOB, "workflow": _rendered(n9=_video_combine(False))}
    returned, response = run(call(comfy, path, body))
    assert returned == status, response
    others = [w for w in response["warnings"] if "m.safetensors" not in w]
    assert others == [
        NOTHING_SAVED.format(
            "Video Combine #9 (save_output is off)", _TURN_ON.format("Video Combine #9")
        )
    ]
