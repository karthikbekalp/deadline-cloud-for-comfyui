# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
"""
The job template's deadline_prompt_worker_watch.py, a custom node that stops the job's ComfyUI when
its prompt worker, the thread that runs workflows, stops. It runs in ComfyUI on the worker, so it's
loaded here from the template into a stand-in for ComfyUI's main.py, which starts its prompt worker
as ComfyUI does.
"""

from __future__ import annotations

import socket
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest
import yaml

from deadline.comfyui_submitter import submit

# The name that the server environment's Enter script gives the watch in ComfyUI's custom_nodes.
WATCH = "deadline_prompt_worker_watch.py"
# What the watch prints when the prompt worker stops, before the exception.
STOPPED = "[Deadline Cloud] ComfyUI's prompt worker stopped, so ComfyUI stops too: "
# What the stand-in's node prints before it calls sys.exit(1), as rembg does without onnxruntime.
NO_ONNXRUNTIME = "Deadline test: No onnxruntime backend found."
# What the stand-in's node logs on stderr before it calls sys.exit(1), as ComfyUI logs an error.
ON_STDERR = "Deadline test: an error that ComfyUI logged"
# A prompt's API key, which ComfyUI passes to nodes in the prompt's extra data.
SECRET = "deadline-test-secret-key"
# What the stand-in's node exits with in its "long" mode: a message of more than one line, whose
# first line is longer than the watch shows on its line.
LONG_EXIT = "Deadline test: " + "x" * 1200 + "\nthe second line"
# What the watch prints as it loads when ComfyUI's main module has no prompt_worker.
NO_PROMPT_WORKER = (
    "[Deadline Cloud] ComfyUI's main module has no prompt_worker function, so a task whose "
    "workflow stops ComfyUI's prompt worker waits until the Workflow Timeout."
)
# The file that the stand-in's "models" node writes where AdvancedLivePortrait downloads a model.
DOWNLOADED = "deadline_test_model.safetensors"


def watch_source() -> str | None:
    """The template's PromptWorkerWatch file, if it has one."""
    template = yaml.safe_load(submit.JOB_TEMPLATE.read_text())
    [environment] = template["jobEnvironments"]
    files = [f for f in environment["script"]["embeddedFiles"] if f["name"] == "PromptWorkerWatch"]
    return files[0]["data"] if files else None


# A stand-in for ComfyUI v0.49.0's main.py, which comfy launch runs as `python main.py`. Its
# arguments are where to write its port once it's ready, the port to serve on, what its node does,
# and the custom node folders to load, in order.
COMFYUI_MAIN = textwrap.dedent(f'''\
    """
    Loads the custom nodes in each folder, in order, as nodes.load_custom_node does (main.py:653),
    then starts the prompt worker as main.py:672 does, and serves on a loopback port. A connection
    that sends "prompt" queues a prompt, and gets "executed" or "error" when it has run. One that
    sends "stop" stops the server, as Ctrl+C does. Any other gets an empty HTTP answer, such as the
    task's request to interrupt the workflow.

    What the node does can be followed by variants, as in "exit+bound":
    - bound: it takes the prompt worker for its thread before it loads the custom nodes;
    - renamed: its prompt worker has another name.
    """
    import asyncio
    import importlib.util
    import io
    import os
    import queue
    import socket
    import sys
    import threading

    # ComfyUI's LogInterceptor holds what's printed until it's flushed (app/logger.py).
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8")

    READY, PORT, MODE, *FOLDERS = sys.argv[1:]
    NODE, *VARIANTS = MODE.split("+")
    # The name of the function that the prompt worker's thread runs.
    WORKER = "run_prompts" if "renamed" in VARIANTS else "prompt_worker"


    def load_custom_nodes():
        print("Import times for custom nodes:")
        for folder in FOLDERS:
            for name in sorted(os.listdir(folder)):
                path = os.path.join(folder, name)
                if not name.endswith(".py"):
                    continue
                spec = importlib.util.spec_from_file_location(os.path.splitext(path)[0], path)
                module = importlib.util.module_from_spec(spec)
                sys.modules[spec.name] = module
                spec.loader.exec_module(module)
                # ComfyUI needs node mappings, even none.
                failed = getattr(module, "NODE_CLASS_MAPPINGS", None) is None
                print("   0.0 seconds" + (" (IMPORT FAILED)" if failed else "") + ": " + path)
        sys.stdout.flush()


    async def node():
        """A node's execute, with the prompt's extra data."""
        extra_data = {{"api_key_comfy_org": {SECRET!r}}}
        if NODE == "exit":
            print({ON_STDERR!r}, file=sys.stderr)
            print({NO_ONNXRUNTIME!r})
            sys.exit(1)
        if NODE == "long":
            sys.exit({LONG_EXIT!r})
        if NODE == "error":
            raise ValueError("Deadline test: a node's error")
        if NODE == "models":
            # As AdvancedLivePortrait does before it downloads its models (nodes.py:58-62,
            # :194-196): a folder in ComfyUI's models folder, made with os.mkdir, without its
            # parents. That's the base directory's models (folder_paths.py:23), and the first
            # custom node folder is the base directory's custom_nodes (:45).
            folder = os.path.join(os.path.dirname(FOLDERS[0]), "models", "liveportrait")
            if not os.path.exists(folder):
                os.mkdir(folder)
            with open(os.path.join(folder, {DOWNLOADED!r}), "w") as f:
                f.write("Deadline test: not a model")
        return extra_data


    async def prompt_worker_loop(q):
        while True:
            try:
                connection = q.get(timeout=0)
            except queue.Empty:
                await asyncio.sleep(0.01)
                continue
            print("got prompt")
            # ComfyUI catches only an Exception from a node (execution.py:652).
            try:
                await node()
                print("Prompt executed in 0.01 seconds")
                result = b"executed\\n"
            except Exception as e:
                print("!!! Exception during processing !!! " + str(e))
                result = b"error\\n"
            sys.stdout.flush()
            if NODE == "loop-error":
                # ComfyUI's own code can fail outside a node, too, such as in q.task_done.
                raise RuntimeError("Deadline test: the prompt worker failed")
            connection.sendall(result)
            connection.close()
            if NODE == "return":
                return


    def prompt_worker(q):
        # As ComfyUI does: one event loop, and the exception of a prompt that fails comes out of it.
        asyncio.run(prompt_worker_loop(q))


    if WORKER != "prompt_worker":
        globals()[WORKER] = globals().pop("prompt_worker")


    def start_comfyui(prompts):
        before = globals()[WORKER]
        load_custom_nodes()
        # main.py:672 reads its global prompt_worker after the custom nodes have loaded.
        worker = before if "bound" in VARIANTS else globals()[WORKER]
        threading.Thread(target=worker, daemon=True, args=(prompts,)).start()


    prompts = queue.Queue()
    start_comfyui(prompts)
    server = socket.create_server(("127.0.0.1", int(PORT)))
    with open(READY + ".tmp", "w") as f:
        f.write(str(server.getsockname()[1]))
    os.replace(READY + ".tmp", READY)
    print("To see the GUI go to: http://127.0.0.1:" + str(server.getsockname()[1]))
    sys.stdout.flush()
    try:
        while True:
            connection, _ = server.accept()
            request = connection.recv(65536).strip()
            if request == b"prompt":
                prompts.put(connection)
            elif request == b"stop":
                connection.close()
                raise KeyboardInterrupt
            else:
                connection.sendall(b"HTTP/1.0 200 OK\\r\\nContent-Length: 0\\r\\n\\r\\n")
                connection.close()
    except KeyboardInterrupt:
        # As main.py does, which then returns, and Python ends the prompt worker's daemon thread.
        print("Stopped server")
        sys.stdout.flush()
    ''')

# A pack whose module starts a thread when ComfyUI loads it, and waits for it to end. The thread
# prints its name, then does what the pack's mode says.
PACK = textwrap.dedent("""\
    import sys
    import threading

    NODE_CLASS_MAPPINGS = {{}}


    def {name}():
        print("Deadline test: the pack's thread " + threading.current_thread().name + " ends")
        sys.stdout.flush()
        {ends}


    thread = threading.Thread(target={name}, daemon=True)
    thread.start()
    thread.join()
    """)
PACKS = {
    "exit": PACK.format(name="watch_the_pack", ends="sys.exit(1)"),
    "error": PACK.format(
        name="watch_the_pack", ends="raise RuntimeError('Deadline test: an error')"
    ),
    # A thread whose target has the name of ComfyUI's, so its name is "Thread-N (prompt_worker)".
    "named-prompt-worker": PACK.format(name="prompt_worker", ends="sys.exit(1)"),
    # A pack that sets its own threading.excepthook as ComfyUI loads it, and doesn't call the hook
    # that was set before.
    "hook": textwrap.dedent("""\
        import threading

        NODE_CLASS_MAPPINGS = {}


        def hook(args):
            print("Deadline test: the pack's hook got " + args.exc_type.__name__)


        threading.excepthook = hook
        """),
}


class ComfyUI:
    """The stand-in ComfyUI, running, with its log: its stdout and stderr, as comfy launch keeps it."""

    def __init__(self, process: subprocess.Popen, port: int, log: Path) -> None:
        self.process = process
        self.port = port
        self.log = log

    def stop(self) -> None:
        self.process.kill()
        self.process.wait(30)

    def log_text(self) -> str:
        return self.log.read_text(encoding="utf-8", errors="replace")


def write_custom_nodes(base: Path, watch: bool = True) -> Path:
    """The base directory's custom_nodes, with the watch, when the template has it, as the Enter
    script puts it there."""
    folder = base / "custom_nodes"
    folder.mkdir(parents=True, exist_ok=True)
    source = watch_source()
    if watch and source is not None:
        (folder / WATCH).write_text(source, encoding="utf-8")
    return folder


def start_comfyui(
    tmp_path: Path, node: str = "ok", pack: str | None = None, watch: bool = True
) -> ComfyUI:
    """Starts the stand-in ComfyUI with the watch, as the job does, and with a pack, in a folder
    that it loads after the base directory's."""
    # It runs in its own folder, as comfy launch runs ComfyUI.
    tmp_path = tmp_path.absolute()
    main = tmp_path / "ComfyUI" / "main.py"
    main.parent.mkdir(parents=True, exist_ok=True)
    main.write_text(COMFYUI_MAIN, encoding="utf-8")
    folders = [write_custom_nodes(tmp_path / "comfyui", watch)]
    if pack is not None:
        packs = tmp_path / "packs"
        packs.mkdir()
        (packs / "a_pack.py").write_text(PACKS[pack], encoding="utf-8")
        folders.append(packs)
    ready = tmp_path / "comfyui.port"
    log = tmp_path / "comfyui.log"
    with log.open("wb") as output:
        process = subprocess.Popen(
            [sys.executable, "-I", str(main), str(ready), "0", node, *map(str, folders)],
            cwd=main.parent,
            stdin=subprocess.DEVNULL,
            stdout=output,
            stderr=subprocess.STDOUT,
        )
    deadline = time.monotonic() + 30
    port = None
    while port is None and process.poll() is None and time.monotonic() < deadline:
        try:
            port = int(ready.read_text())
        except (FileNotFoundError, PermissionError):
            # On Windows, a file just renamed into place can be held for a moment, such as by a
            # virus scanner.
            time.sleep(0.05)
    if port is None:
        process.kill()
        raise AssertionError("The stand-in ComfyUI didn't start:\n" + log.read_text())
    return ComfyUI(process, port, log)


def send_prompt(port: int, timeout: float = 10, request: bytes = b"prompt\n") -> bytes:
    """Sends a prompt, and returns what came back before ComfyUI closed the connection."""
    answer = b""
    with socket.create_connection(("127.0.0.1", port), timeout=timeout) as connection:
        connection.sendall(request)
        try:
            while chunk := connection.recv(1024):
                answer += chunk
        except ConnectionResetError:
            pass
    return answer


def test_the_server_environment_passes_the_watch_to_its_enter_script():
    """The Enter script reads the watch as its third argument, after the CheckRequirements and
    ServerLog files, as a template's onEnter passes them."""
    template = yaml.safe_load(submit.JOB_TEMPLATE.read_text())
    [environment] = template["jobEnvironments"]
    assert environment["script"]["actions"]["onEnter"]["args"] == [
        "{{Env.File.Enter}}",
        "{{Env.File.CheckRequirements}}",
        "{{Env.File.ServerLog}}",
        "{{Env.File.PromptWorkerWatch}}",
    ]


@pytest.mark.parametrize(
    ("variant", "pack"),
    [
        ("", None),
        # A pack's own threading.excepthook, which doesn't call the one before it, doesn't matter:
        # the prompt worker's thread runs the watch's function.
        ("", "hook"),
        # A ComfyUI that takes its prompt_worker before the watch loads: the watch's
        # threading.excepthook stops it.
        ("+bound", None),
    ],
    ids=["", "a-packs-hook", "through-the-hook"],
)
@pytest.mark.parametrize(
    ("node", "exception"),
    [
        # rembg's, when it can't import onnxruntime: past ComfyUI's except Exception.
        ("exit", "SystemExit: 1"),
        ("loop-error", "RuntimeError: Deadline test: the prompt worker failed"),
    ],
    ids=["exit", "loop-error"],
)
def test_comfyui_stops_when_its_prompt_worker_stops(tmp_path, node, exception, variant, pack):
    comfyui = start_comfyui(tmp_path, node + variant, pack=pack)
    started = time.monotonic()
    try:
        answer = send_prompt(comfyui.port)
        code = comfyui.process.wait(20)
    finally:
        comfyui.stop()
    took = time.monotonic() - started
    log = comfyui.log_text()
    assert answer == b"", log
    assert code == 1, log
    assert took < 10, log
    lines = log.splitlines()
    assert STOPPED + exception in lines, log
    # Then the traceback, from the prompt worker to where it stopped.
    shown = log[log.index(STOPPED) :]
    assert "Traceback (most recent call last):" in shown
    assert "in prompt_worker\n" in shown
    assert lines[-1] == exception, log
    if node == "exit":
        assert "in node" in shown and "sys.exit(1)" in shown
        # What the node printed before it stopped, which ComfyUI held, isn't lost, and comes
        # first, from stdout and from stderr, where ComfyUI logs its errors.
        assert log.index(NO_ONNXRUNTIME) < log.index(STOPPED)
        assert log.index(ON_STDERR) < log.index(STOPPED)
    assert "the pack's hook got" not in log
    # The traceback has no values of variables, such as the prompt's API key.
    assert SECRET not in log


def test_the_watchs_line_shows_the_start_of_a_long_message(tmp_path):
    """The line that says the prompt worker stopped shows the message's first line, up to 1000
    characters, and " ..." when it leaves some out. The traceback ends with all of it."""
    comfyui = start_comfyui(tmp_path, "long")
    try:
        send_prompt(comfyui.port)
        code = comfyui.process.wait(20)
    finally:
        comfyui.stop()
    log = comfyui.log_text()
    assert code == 1, log
    first = LONG_EXIT.splitlines()[0]
    assert len(first) > 1000
    assert STOPPED + "SystemExit: " + first[:1000] + " ..." in log.splitlines()
    assert log.rstrip("\n").endswith("SystemExit: " + LONG_EXIT)


def test_comfyui_runs_on_when_its_prompt_worker_returns(tmp_path):
    """A prompt worker that ends without an exception, as ComfyUI's doesn't, isn't stopped by the
    watch, which leaves ComfyUI as it is."""
    comfyui = start_comfyui(tmp_path, "return")
    try:
        answer = send_prompt(comfyui.port)
        with pytest.raises(subprocess.TimeoutExpired):
            comfyui.process.wait(2)
        assert send_prompt(comfyui.port, request=b"GET /system_stats HTTP/1.0\r\n\r\n").startswith(
            b"HTTP/1.0 200 OK"
        )
    finally:
        comfyui.stop()
    log = comfyui.log_text()
    assert answer == b"executed\n", log
    assert STOPPED not in log


def test_comfyui_stops_as_before_on_ctrl_c(tmp_path):
    """Ctrl+C stops ComfyUI's server in its main thread, and Python then ends the prompt worker's
    daemon thread with no exception, so the watch says nothing."""
    comfyui = start_comfyui(tmp_path)
    try:
        assert send_prompt(comfyui.port) == b"executed\n"
        send_prompt(comfyui.port, request=b"stop\n")
        code = comfyui.process.wait(20)
    finally:
        comfyui.stop()
    log = comfyui.log_text()
    assert code == 0, log
    assert "Stopped server" in log.splitlines()
    assert STOPPED not in log


def test_the_watch_says_when_comfyui_has_no_prompt_worker(tmp_path):
    """So that a ComfyUI that renames it shows in the session's log. ComfyUI runs as it did."""
    comfyui = start_comfyui(tmp_path, "ok+renamed")
    try:
        answer = send_prompt(comfyui.port)
    finally:
        comfyui.stop()
    log = comfyui.log_text()
    assert answer == b"executed\n", log
    assert NO_PROMPT_WORKER in log.splitlines(), log
    assert "IMPORT FAILED" not in log


def test_without_the_watch_comfyui_answers_but_runs_nothing(tmp_path):
    """The failure the watch is for, which the stand-in has: the prompt worker ends in silence,
    and ComfyUI goes on serving, so the prompt never comes back."""
    comfyui = start_comfyui(tmp_path, "exit", watch=False)
    try:
        with pytest.raises(TimeoutError):
            send_prompt(comfyui.port, timeout=2)
        assert comfyui.process.poll() is None
        assert send_prompt(comfyui.port, request=b"GET /system_stats HTTP/1.0\r\n\r\n").startswith(
            b"HTTP/1.0 200 OK"
        )
    finally:
        comfyui.stop()
    log = comfyui.log_text()
    assert NO_ONNXRUNTIME not in log
    assert ON_STDERR not in log
    assert "Traceback" not in log


@pytest.mark.parametrize("node", ["ok", "error"])
def test_comfyui_runs_on_after_a_prompt_that_succeeds_or_fails(tmp_path, node):
    """ComfyUI reports a node's Exception as the prompt's error, and its prompt worker runs on."""
    comfyui = start_comfyui(tmp_path, node)
    try:
        answers = [send_prompt(comfyui.port) for _ in range(2)]
        assert comfyui.process.poll() is None
    finally:
        comfyui.stop()
    log = comfyui.log_text()
    assert answers == [b"executed\n" if node == "ok" else b"error\n"] * 2, log
    assert STOPPED not in log
    # ComfyUI loads the watch as a custom node, which adds no nodes.
    assert f"   0.0 seconds: {tmp_path / 'comfyui' / 'custom_nodes' / WATCH}" in log.splitlines()
    assert "IMPORT FAILED" not in log


@pytest.mark.parametrize("pack", ["exit", "error", "named-prompt-worker"])
def test_comfyui_runs_on_when_another_thread_stops(tmp_path, pack):
    """A pack's thread that ends, even with sys.exit(1), isn't ComfyUI's prompt worker. The hook
    that Python had before the watch's gets it, and shows an error as it would without the watch.
    The name of a thread whose target is called prompt_worker is like the prompt worker's."""
    comfyui = start_comfyui(tmp_path, pack=pack)
    try:
        answer = send_prompt(comfyui.port)
        assert comfyui.process.poll() is None
    finally:
        comfyui.stop()
    log = comfyui.log_text()
    assert answer == b"executed\n", log
    assert STOPPED not in log
    [ended] = [line for line in log.splitlines() if line.startswith("Deadline test: the pack's")]
    assert ended.endswith(" (prompt_worker) ends" if pack == "named-prompt-worker" else " ends")
    if pack == "error":
        assert "Exception in thread" in log
        assert "RuntimeError: Deadline test: an error" in log
    else:
        assert "Traceback" not in log
