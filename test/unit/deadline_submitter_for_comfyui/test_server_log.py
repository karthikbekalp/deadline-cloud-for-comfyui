# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
"""
The job template's comfyui_server_log.py, which shows the ComfyUI server's own log in the session's
log: what the server environment's Enter script, each task and the Exit script show of it. It runs
on the worker, so it's loaded here from the template, as the task script loads the session's copy.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import pytest
import yaml

from deadline.comfyui_submitter import submit


def _source() -> str:
    template = yaml.safe_load(submit.JOB_TEMPLATE.read_text())
    [environment] = template["jobEnvironments"]
    [file] = [f for f in environment["script"]["embeddedFiles"] if f["name"] == "ServerLog"]
    return file["data"]


@pytest.fixture(scope="module")
def reader(tmp_path_factory) -> Any:
    path = tmp_path_factory.mktemp("session") / "comfyui_server_log.py"
    path.write_text(_source(), encoding="utf-8")
    spec = importlib.util.spec_from_file_location("comfyui_server_log", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Shown:
    """What the reader shows, a line at a time, with the prefix it shows each line with."""

    def __init__(self) -> None:
        self.lines: list[str] = []
        self.lock = threading.Lock()

    def __call__(self, text: str, prefix: str = "comfy: ") -> None:
        with self.lock:
            self.lines.append(prefix + text)

    def comfyui(self) -> list[str]:
        with self.lock:
            return [line[len("comfyui: ") :] for line in self.lines if line.startswith("comfyui: ")]

    def others(self) -> list[str]:
        with self.lock:
            return [line for line in self.lines if not line.startswith("comfyui: ")]


def session(tmp_path: Path, data: bytes = b"", offset: int = 0) -> Path:
    """A session whose ComfyUI log holds data, of which the last action showed up to offset."""
    log = tmp_path / "comfyui_8188.log"
    log.write_bytes(data)
    state = {"path": str(log), "offset": offset}
    (tmp_path / "comfyui-server-log.json").write_text(json.dumps(state), encoding="utf-8")
    return log


def append(log: Path, data: bytes) -> None:
    with log.open("ab") as f:
        f.write(data)


def saved(tmp_path: Path) -> dict:
    return json.loads((tmp_path / "comfyui-server-log.json").read_text(encoding="utf-8"))


def test_each_action_shows_what_the_log_got_since_the_last_one(reader, tmp_path):
    log = session(tmp_path, b"shown before\nnew\n", offset=len(b"shown before\n"))
    shown = Shown()
    assert reader.ServerLog(tmp_path, show=shown).show_rest()
    assert shown.lines == ["comfyui: new"]
    assert saved(tmp_path) == {"path": str(log), "offset": log.stat().st_size}
    assert not (tmp_path / "comfyui-server-log.json.tmp").exists()
    shown = Shown()
    reader.ServerLog(tmp_path, show=shown).show_rest()
    assert shown.lines == []
    append(log, b"after\n")
    reader.ServerLog(tmp_path, show=shown).show_rest()
    assert shown.lines == ["comfyui: after"]


def test_a_line_shows_once_it_ends_or_the_action_does(reader, tmp_path):
    log = session(tmp_path, b"par")
    shown = Shown()
    server_log = reader.ServerLog(tmp_path, show=shown)
    assert server_log.read()
    assert shown.lines == []
    append(log, b"tial\nend")
    server_log.read()
    assert shown.comfyui() == ["partial"]
    server_log.close()
    assert shown.comfyui() == ["partial", "end"]
    assert saved(tmp_path)["offset"] == log.stat().st_size


def test_line_ends_and_progress_bars_show_as_they_look(reader, tmp_path):
    """A CRLF split across reads ends one line, and a progress bar that redraws itself after a
    carriage return shows as it last looked, however many times it redrew."""
    log = session(tmp_path, b"windows\r")
    shown = Shown()
    server_log = reader.ServerLog(tmp_path, show=shown)
    server_log.read()
    append(log, b"\nnext\r\n")
    server_log.read()
    for first in range(0, 10000, 1000):
        append(log, b"".join(b"%5d/10000 [=====]\r" % step for step in range(first, first + 1000)))
        server_log.read()
    # Only the bar as it looks now is kept, not each redraw.
    assert len(server_log.pending) < 100
    append(log, b"10000/10000 [done]\n")
    server_log.close()
    assert shown.comfyui() == ["windows", "next", "10000/10000 [done]"]


# What ComfyUI's log got as Impact Pack's FaceDetailer workflow ran on a worker, with ComfyUI 0.49
# and comfy-cli 1.32, which writes each redraw of a progress bar on a line of its own: the
# KSampler's bar, whose last redraw reached the log only as the FaceDetailer's bar started, then
# that one's. Without one warning, which names a folder on the machine that submitted the job.
FACE_DETAILER = [
    "[INFO] Requested to load BaseModel",
    (
        "[INFO] Model BaseModel prepared for dynamic VRAM loading. 1639MB Staged. 0 patches"
        " attached. Force pre-loaded 218 weights: 399 KB."
    ),
    "",
    "  0%|          | 0/20 [00:00<?, ?it/s]",
    "  0%|          | 0/20 [00:00<?, ?it/s,   Model Initializing ...  ]",
    "  0%|          | 0/20 [00:01<?, ?it/s,  Model Initialization complete!  ]",
    "  5%|▌         | 1/20 [00:01<00:21,  1.13s/it,  Model Initialization complete!  ]",
    "  5%|▌         | 1/20 [00:00<00:21,  1.13s/it]                                   ",
    " 15%|█▌        | 3/20 [00:00<00:01, 15.40it/s]",
    " 25%|██▌       | 5/20 [00:00<00:01, 13.14it/s]",
    " 35%|███▌      | 7/20 [00:00<00:01, 10.82it/s]",
    " 45%|████▌     | 9/20 [00:00<00:01, 10.91it/s]",
    " 55%|█████▌    | 11/20 [00:00<00:00, 10.72it/s]",
    " 65%|██████▌   | 13/20 [00:01<00:00, 10.90it/s]",
    " 75%|███████▌  | 15/20 [00:01<00:00, 10.93it/s]",
    " 85%|████████▌ | 17/20 [00:01<00:00, 10.73it/s]",
    " 95%|█████████▌| 19/20 [00:01<00:00, 10.91it/s]",
    "[INFO] Requested to load AutoencoderKL",
    (
        "[INFO] Model AutoencoderKL prepared for dynamic VRAM loading. 318MB Staged. 0 patches"
        " attached. Force pre-loaded 112 weights: 91 KB."
    ),
    "",
    "0: 640x384 1 face, 11.0ms",
    (
        "Speed: 1.5ms preprocess, 11.0ms inference, 9.3ms postprocess per image at shape (1, 3,"
        " 640, 384)"
    ),
    (
        "[INFO] Detailer: segment upscale for ((np.float32(67.86098), np.float32(88.23859))) |"
        " crop region (203, 264) x 2.910151243209839 -> (584, 768)"
    ),
    (
        "[INFO] Model AutoencoderKL prepared for dynamic VRAM loading. 318MB Staged. 0 patches"
        " attached. Force pre-loaded 112 weights: 91 KB."
    ),
    "[INFO] [Impact Pack] vae encoded in 0.5s",
    "[INFO] Requested to load BaseModel",
    (
        "[INFO] Model BaseModel prepared for dynamic VRAM loading. 1639MB Staged. 0 patches"
        " attached. Force pre-loaded 218 weights: 399 KB."
    ),
    "100%|██████████| 20/20 [00:01<00:00, 11.15it/s]",
    "",
    "  0%|          | 0/20 [00:00<?, ?it/s]",
    "  0%|          | 0/20 [00:00<?, ?it/s,   Model Initializing ...  ]",
    "  0%|          | 0/20 [00:00<?, ?it/s,  Model Initialization complete!  ]",
    "  5%|▌         | 1/20 [00:00<00:04,  3.83it/s,  Model Initialization complete!  ]",
    "  5%|▌         | 1/20 [00:00<00:04,  3.83it/s]                                   ",
    " 15%|█▌        | 3/20 [00:00<00:02,  6.32it/s]",
    " 20%|██        | 4/20 [00:00<00:03,  4.00it/s]",
    " 25%|██▌       | 5/20 [00:01<00:03,  3.98it/s]",
    " 30%|███       | 6/20 [00:01<00:03,  4.01it/s]",
    " 35%|███▌      | 7/20 [00:01<00:03,  4.02it/s]",
    " 40%|████      | 8/20 [00:01<00:03,  4.00it/s]",
    " 45%|████▌     | 9/20 [00:02<00:02,  4.01it/s]",
    " 50%|█████     | 10/20 [00:02<00:02,  4.01it/s]",
    " 55%|█████▌    | 11/20 [00:02<00:02,  4.01it/s]",
    " 60%|██████    | 12/20 [00:02<00:02,  3.99it/s]",
    " 65%|██████▌   | 13/20 [00:03<00:01,  3.99it/s]",
    " 70%|███████   | 14/20 [00:03<00:01,  3.97it/s]",
    " 75%|███████▌  | 15/20 [00:03<00:01,  4.01it/s]",
    " 80%|████████  | 16/20 [00:03<00:01,  3.99it/s]",
    " 85%|████████▌ | 17/20 [00:04<00:00,  4.01it/s]",
    " 90%|█████████ | 18/20 [00:04<00:00,  3.97it/s]",
    " 95%|█████████▌| 19/20 [00:04<00:00,  3.97it/s]",
    "100%|██████████| 20/20 [00:04<00:00,  4.01it/s]",
    (
        "[INFO] Model AutoencoderKL prepared for dynamic VRAM loading. 318MB Staged. 0 patches"
        " attached. Force pre-loaded 112 weights: 91 KB."
    ),
]


def _lines(lines: list[str]) -> bytes:
    return "".join(line + "\n" for line in lines).encode()


def test_a_progress_bar_shows_once_as_it_last_looked(reader, tmp_path):
    """Each run of a bar's redraws shows as its last redraw, once the next line of the log comes:
    38 lines of the log show as 3. The KSampler's last redraw came later, after other lines, so it
    shows again then."""
    log = session(tmp_path)
    shown = Shown()
    server_log = reader.ServerLog(tmp_path, show=shown)
    # A line at a time, as ComfyUI writes them, so a bar shows once its redraws end.
    for number, line in enumerate(FACE_DETAILER):
        append(log, _lines([line]))
        server_log.read()
        if number == 17:
            assert shown.comfyui()[-2:] == [FACE_DETAILER[16], line]
    server_log.close()
    assert FACE_DETAILER[16] == " 95%|█████████▌| 19/20 [00:01<00:00, 10.91it/s]"
    assert shown.comfyui() == [
        *FACE_DETAILER[:2],
        FACE_DETAILER[16],
        *FACE_DETAILER[17:27],
        "100%|██████████| 20/20 [00:01<00:00, 11.15it/s]",
        "100%|██████████| 20/20 [00:04<00:00,  4.01it/s]",
        FACE_DETAILER[52],
    ]


# What ComfyUI's log got as Crystools' workflow ran on a worker: the KSampler's bar's last redraw
# never reached the log, and the bar ends the task's part of the log.
CRYSTOOLS = [
    "",
    "  0%|          | 0/20 [00:00<?, ?it/s]",
    "  0%|          | 0/20 [00:00<?, ?it/s,   Model Initializing ...  ]",
    "  0%|          | 0/20 [00:05<?, ?it/s,  Model Initialization complete!  ]",
    "  5%|▌         | 1/20 [00:05<01:43,  5.44s/it,  Model Initialization complete!  ]",
    "  5%|▌         | 1/20 [00:00<01:43,  5.44s/it]                                   ",
    " 15%|█▌        | 3/20 [00:00<00:00, 19.19it/s]",
    " 25%|██▌       | 5/20 [00:00<00:00, 19.37it/s]",
    " 35%|███▌      | 7/20 [00:00<00:00, 20.00it/s]",
    " 45%|████▌     | 9/20 [00:00<00:00, 19.20it/s]",
    " 55%|█████▌    | 11/20 [00:00<00:00, 17.12it/s]",
    " 65%|██████▌   | 13/20 [00:00<00:00, 17.21it/s]",
    " 75%|███████▌  | 15/20 [00:00<00:00, 17.08it/s]",
    " 85%|████████▌ | 17/20 [00:00<00:00, 17.15it/s]",
    " 95%|█████████▌| 19/20 [00:01<00:00, 16.59it/s]",
    "[INFO] Requested to load AutoencoderKL",
    (
        "[INFO] Model AutoencoderKL prepared for dynamic VRAM loading. 159MB Staged. 0 patches"
        " attached. Force pre-loaded 112 weights: 91 KB."
    ),
    "[INFO] Prompt executed in 8.21 seconds",
]


def test_a_progress_bar_whose_last_redraw_never_comes_shows_as_it_last_looked(reader, tmp_path):
    session(tmp_path, _lines(CRYSTOOLS))
    shown = Shown()
    reader.ServerLog(tmp_path, show=shown).show_rest()
    assert shown.comfyui() == [" 95%|█████████▌| 19/20 [00:01<00:00, 16.59it/s]", *CRYSTOOLS[-3:]]
    # Without the lines after it, the bar shows as the action ends.
    session(tmp_path, _lines(CRYSTOOLS[:-3]))
    shown = Shown()
    reader.ServerLog(tmp_path, show=shown).show_rest()
    assert shown.comfyui() == [" 95%|█████████▌| 19/20 [00:01<00:00, 16.59it/s]"]


# tqdm 4.67.1's output for a bar, then an outer bar with an inner one open inside it, as comfy-cli
# 1.32 writes it to ComfyUI's log: each redraw of the inner bar adds a blank line, and ends with a
# move back up to the outer bar's line. The last bar's last redraw can come twice, and around a
# line that ComfyUI prints.
NESTED_BARS = [
    "",
    "  0%|          | 0/3 [00:00<?, ?it/s]",
    " 33%|███▎      | 1/3 [00:00<00:00, 94.43it/s]",
    " 67%|██████▋   | 2/3 [00:00<00:00, 94.92it/s]",
    "100%|██████████| 3/3 [00:00<00:00, 94.25it/s]",
    "between",
    "100%|██████████| 3/3 [00:00<00:00, 94.38it/s]",
    "",
    "Batch:   0%|          | 0/2 [00:00<?, ?it/s]",
    "",
    "Steps:   0%|          | 0/4 [00:00<?, ?it/s]\x1b[A",
    "",
    "Steps:  25%|██▌       | 1/4 [00:00<00:00, 95.70it/s]\x1b[A",
    "",
    "Steps:  50%|█████     | 2/4 [00:00<00:00, 94.99it/s]\x1b[A",
    "",
    "Steps:  75%|███████▌  | 3/4 [00:00<00:00, 95.52it/s]\x1b[A",
    "",
    "Steps: 100%|██████████| 4/4 [00:00<00:00, 95.65it/s]\x1b[A",
    "Steps: 100%|██████████| 4/4 [00:00<00:00, 95.55it/s]",
    "",
    "Batch:  50%|█████     | 1/2 [00:00<00:00, 23.89it/s]",
    "",
    "Steps:   0%|          | 0/4 [00:00<?, ?it/s]\x1b[A",
    "",
    "Steps:  25%|██▌       | 1/4 [00:00<00:00, 93.50it/s]\x1b[A",
    "",
    "Steps:  50%|█████     | 2/4 [00:00<00:00, 95.13it/s]\x1b[A",
    "",
    "Steps:  75%|███████▌  | 3/4 [00:00<00:00, 94.36it/s]\x1b[A",
    "",
    "Steps: 100%|██████████| 4/4 [00:00<00:00, 94.21it/s]\x1b[A",
    "Steps: 100%|██████████| 4/4 [00:00<00:00, 94.30it/s]",
    "",
    "Batch: 100%|██████████| 2/2 [00:00<00:00, 23.53it/s]",
    "Batch: 100%|██████████| 2/2 [00:00<00:00, 23.59it/s]",
    "after",
]


def test_bars_drawn_at_the_same_time_each_show_once_as_they_ended(reader, tmp_path):
    session(tmp_path, _lines(NESTED_BARS))
    shown = Shown()
    reader.ServerLog(tmp_path, show=shown).show_rest()
    assert shown.comfyui() == [
        "100%|██████████| 3/3 [00:00<00:00, 94.25it/s]",
        "between",
        "Steps: 100%|██████████| 4/4 [00:00<00:00, 95.55it/s]",
        "Batch: 100%|██████████| 2/2 [00:00<00:00, 23.59it/s]",
        "Steps: 100%|██████████| 4/4 [00:00<00:00, 94.30it/s]",
        "after",
    ]


def bar(desc: str, n: int, total: int) -> str:
    """A redraw of a tqdm bar, as tqdm 4.67.1 draws it."""
    filled = 10 * n // total
    label = f"{desc}: " if desc else ""
    return (
        f"{label}{100 * n // total:3d}%|{'█' * filled}{' ' * (10 - filled)}| {n}/{total}"
        " [00:00<00:00, 10.00it/s]"
    )


def test_four_bars_drawn_at_the_same_time_each_show_once(reader, tmp_path):
    """Their redraws take turns, and each shows once as it ended, in the order they started."""
    redraws = [bar(desc, n, 2) for n in range(3) for desc in "ABCD"]
    session(tmp_path, _lines([*redraws, "done"]))
    shown = Shown()
    reader.ServerLog(tmp_path, show=shown).show_rest()
    assert shown.comfyui() == [bar(desc, 2, 2) for desc in "ABCD"] + ["done"]


def test_a_fifth_bar_drawn_at_the_same_time_shows_the_oldest(reader, tmp_path):
    """At most four bars are kept: the oldest one shows as it looks then, to make room."""
    session(tmp_path, _lines([*(bar(desc, 1, 2) for desc in "ABCDE"), "done"]))
    shown = Shown()
    reader.ServerLog(tmp_path, show=shown).show_rest()
    assert shown.comfyui() == [bar(desc, 1, 2) for desc in "ABCDE"] + ["done"]
    session(tmp_path, _lines([*(bar(desc, 1, 2) for desc in "ABCDE"), bar("A", 2, 2), "done"]))
    shown = Shown()
    reader.ServerLog(tmp_path, show=shown).show_rest()
    assert shown.comfyui() == [
        bar("A", 1, 2),
        *(bar(desc, 1, 2) for desc in "BCDE"),
        bar("A", 2, 2),
        "done",
    ]


def test_bars_with_the_same_description_and_other_totals_are_apart(reader, tmp_path):
    """Two bars without a description, such as a batch's and its steps', drawn at the same time:
    the steps' bar is further along, but its count is of another total."""
    redraws = [line for n in range(3) for line in (bar("", n, 2), bar("", 5 * n, 20))]
    session(tmp_path, _lines([*redraws, "done"]))
    shown = Shown()
    reader.ServerLog(tmp_path, show=shown).show_rest()
    assert shown.comfyui() == [bar("", 2, 2), bar("", 10, 20), "done"]


def test_lines_that_only_look_like_bars_show(reader, tmp_path):
    """A line that's too long for a bar, and the blank lines that aren't around one."""
    long_bar = "x" * 1000 + ": 50%|#####     | 1/2 [00:00<00:00, 1.00it/s]"
    session(tmp_path, _lines(["Loss: 50% | 1/2", "", "", "done", long_bar, long_bar]))
    shown = Shown()
    reader.ServerLog(tmp_path, show=shown).show_rest()
    assert shown.comfyui() == ["Loss: 50% | 1/2", "", "", "done", long_bar, long_bar]


def test_terminal_colors_and_titles_are_taken_out(reader, tmp_path):
    session(
        tmp_path,
        b"\x1b[32m[INFO]\x1b[0m loaded\n\x1b]0;ComfyUI\x07\x1b[1;33mbold\x1b[22m text\x1b(B\n",
    )
    shown = Shown()
    reader.ServerLog(tmp_path, show=shown).show_rest()
    assert shown.comfyui() == ["[INFO] loaded", "bold text"]


def test_bytes_that_arent_utf8_are_replaced(reader, tmp_path):
    session(tmp_path, "bad \xff\xfe bytes, café\n".encode("latin-1") + "café 🦊\n".encode())
    shown = Shown()
    reader.ServerLog(tmp_path, show=shown).show_rest()
    assert shown.comfyui() == ["bad �� bytes, caf�", "café 🦊"]


def test_the_log_cant_print_control_lines_or_long_records(reader, tmp_path, capsys):
    """Each line, which a pack prints, has the prefix, and it's cut into short records, so OpenJD
    never reads a line of the log as one of its commands."""
    long_line = b"x" * (100 * 1000) + b"openjd_env: LONG=1\n"
    session(tmp_path, b"openjd_fail: from a pack\r\nopenjd_env: A=1\ropenjd_fail: b\n" + long_line)
    reader.ServerLog(tmp_path).show_rest()
    output = capsys.readouterr().out
    records = output.splitlines()
    assert not [record for record in records if not record.startswith(("comfyui: ", "comfy: "))]
    assert all(len(record) <= 4096 for record in records)
    assert records[:2] == ["comfyui: openjd_fail: from a pack", "comfyui: openjd_fail: b"]
    # A line is cut at LINE_BYTES, and says how much of it isn't shown.
    cut = len(long_line) - 1 - reader.LINE_BYTES
    assert output.endswith(f" [{cut} more bytes]\n")
    assert "LONG=1" not in output


def test_a_long_line_doesnt_stay_in_memory_until_it_ends(reader, tmp_path):
    """A pack that prints without a line break: what it printed shows, cut as a long line is."""
    log = session(tmp_path, b"y" * (reader.LINE_BYTES * 3))
    shown = Shown()
    server_log = reader.ServerLog(tmp_path, show=shown)
    server_log.read()
    assert len(server_log.pending) <= reader.LINE_BYTES
    append(log, b"y" * 10 + b"\n")
    server_log.close()
    assert shown.comfyui() == [
        "y" * reader.LINE_BYTES + f" [{reader.LINE_BYTES * 2} more bytes]",
        "y" * 10,
    ]


def test_a_new_log_is_read_from_its_start(reader, tmp_path):
    """comfy launch truncates the log when it starts ComfyUI again."""
    session(tmp_path, b"restarted\n", offset=1000)
    shown = Shown()
    reader.ServerLog(tmp_path, show=shown).show_rest()
    assert shown.comfyui() == ["restarted"]


def _numbered(first: int, count: int) -> bytes:
    """Lines of about 100 bytes, numbered from first."""
    return b"".join(b"line %07d %s\n" % (n, b"x" * 87) for n in range(first, first + count))


def _check_head_and_tail(reader, shown: Shown, server_log: Any, size: int, last: int) -> None:
    """The log's start and its end show, each whole line, with how much of it was left out."""
    lines = shown.comfyui()
    assert all(re.fullmatch(r"line \d{7} x{87}", line) for line in lines), "a line is broken"
    numbers = [int(line.split()[1]) for line in lines]
    assert numbers == sorted(numbers) and numbers[-1] == last
    assert numbers[0] == 0
    shown_bytes = sum(len(line) + 1 for line in lines)
    assert shown_bytes <= reader.SHOWN_BYTES + reader.TAIL_BYTES + 200
    assert shown_bytes + server_log.left_out == size
    [grown, left_out] = shown.others()
    assert grown == (
        "comfy: ComfyUI's log has grown by 1.0 MiB here. Its last 256 KiB are shown at the end."
    )
    assert left_out == f"comfy: [{reader.size_text(server_log.left_out)} of ComfyUI's log left out]"
    # The start, then the end, which follows the note of what's left out between them.
    [gap] = [index for index in range(1, len(numbers)) if numbers[index] != numbers[index - 1] + 1]
    assert shown.lines.index(left_out) + 1 == shown.lines.index("comfyui: " + lines[gap])
    assert shown.lines.index(grown) < shown.lines.index(left_out)


def test_a_huge_log_shows_its_start_and_its_end(reader, tmp_path):
    """A pack that prints a lot can't fill the session's log or the task's memory, and what's
    left out isn't read."""
    count = 200 * 1000
    log = session(tmp_path, _numbered(0, count))
    shown = Shown()
    server_log = reader.ServerLog(tmp_path, show=shown)
    started = time.monotonic()
    # Not all of it.
    assert not server_log.show_rest()
    assert time.monotonic() - started < 10
    _check_head_and_tail(reader, shown, server_log, log.stat().st_size, count - 1)
    assert saved(tmp_path)["offset"] == log.stat().st_size


def test_lines_written_while_it_follows_the_log_show(reader, tmp_path):
    """As a task shows the log: a thread follows it as ComfyUI writes it, and stop() shows the
    rest. A writer that outpaces it leaves out the middle, as for a huge log."""
    log = session(tmp_path)
    shown = Shown()
    server_log = reader.ServerLog(tmp_path, show=shown)
    server_log.follow()
    append(log, _numbered(0, 1))
    deadline = time.monotonic() + 10
    while not shown.comfyui() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert len(shown.comfyui()) == 1, "the first line didn't show while the log was followed"
    count = 1
    for _ in range(40):
        append(log, _numbered(count, 1000))
        count += 1000
        time.sleep(0.02)
        assert server_log.tail_bytes <= reader.TAIL_BYTES + 200
    server_log.stop()
    assert server_log.thread is not None and not server_log.thread.is_alive()
    _check_head_and_tail(reader, shown, server_log, log.stat().st_size, count - 1)
    assert saved(tmp_path)["offset"] == log.stat().st_size
    # Stopping again shows nothing more.
    lines = len(shown.lines)
    server_log.stop()
    assert len(shown.lines) == lines


def test_stop_shows_what_comfyui_logs_right_after_the_workflow(reader, tmp_path, monkeypatch):
    """ComfyUI logs "Prompt executed in ..." just after comfy run hears that the workflow ended.
    The quiet time it waits for is longer here, so a busy test machine doesn't miss the line."""
    monkeypatch.setattr(reader, "QUIET_SECONDS", 2)
    monkeypatch.setattr(reader, "SETTLE_SECONDS", 10)
    log = session(tmp_path)
    shown = Shown()
    server_log = reader.ServerLog(tmp_path, show=shown)
    server_log.follow()
    writer = threading.Timer(0.15, append, (log, b"Prompt executed in 2.51 seconds\n"))
    writer.start()
    server_log.stop()
    writer.join()
    assert shown.comfyui() == ["Prompt executed in 2.51 seconds"]


def test_a_log_that_cant_be_read_is_reported_once(reader, tmp_path):
    session(tmp_path)
    (tmp_path / "comfyui_8188.log").unlink()
    before = saved(tmp_path)
    shown = Shown()
    server_log = reader.ServerLog(tmp_path, show=shown)
    server_log.follow()
    time.sleep(1.2)
    server_log.stop()
    [error] = shown.lines
    assert error.startswith("comfy: Couldn't show the rest of ComfyUI's log: ")
    assert saved(tmp_path) == before


def test_without_a_saved_place_nothing_is_shown(reader, tmp_path):
    shown = Shown()
    server_log = reader.ServerLog(tmp_path, show=shown)
    server_log.follow()
    server_log.stop()
    server_log.show_rest()
    assert shown.lines == []
    assert not (tmp_path / "comfyui-server-log.json").exists()


@pytest.mark.skipif(os.name == "nt", reason="Making a symbolic link needs a privilege on Windows")
def test_a_link_in_place_of_the_log_isnt_followed(reader, tmp_path):
    secret = tmp_path / "secret"
    secret.write_text("not ComfyUI's\n")
    log = session(tmp_path)
    log.unlink()
    log.symlink_to(secret)
    shown = Shown()
    reader.ServerLog(tmp_path, show=shown).show_rest()
    [error] = shown.lines
    assert error.startswith("comfy: Couldn't show the rest of ComfyUI's log: ")


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="Windows has no FIFOs")
def test_a_fifo_in_place_of_the_log_isnt_read(reader, tmp_path):
    """Opening a FIFO that nothing writes to waits for a writer: the Exit script would wait until
    its timeout, and ComfyUI wouldn't be stopped."""
    log = session(tmp_path)
    log.unlink()
    os.mkfifo(log)  # type: ignore[attr-defined]
    shown = Shown()
    action = threading.Thread(target=reader.ServerLog(tmp_path, show=shown).show_rest, daemon=True)
    action.start()
    action.join(10)
    if action.is_alive():
        # Lets the reader go on, so the test ends.
        os.close(os.open(log, os.O_WRONLY | os.O_NONBLOCK))  # type: ignore[attr-defined]
    assert not action.is_alive(), "reading the FIFO waited for a writer"
    [error] = shown.lines
    assert error.startswith("comfy: Couldn't show the rest of ComfyUI's log: ")
    assert "isn't a file" in error


def _logs_envelope(**data: Any) -> str:
    """What comfy --json logs prints: one JSON line."""
    return json.dumps({"type": "envelope", "ok": True, "data": {"lines": [], **data}}) + "\n"


@pytest.mark.parametrize(
    "found, output",
    [
        (True, "{path}"),
        (False, "fallback_unsuffixed"),
        (False, "fallback_newest"),
        (False, "no path"),
        (False, "not JSON\n"),
    ],
)
def test_start_shows_only_the_log_of_comfyui_on_its_port(
    reader, tmp_path, monkeypatch, capsys, found, output
):
    """comfy logs --port falls back to another log, such as ComfyUI-Manager's comfyui.log, when
    it finds none for the port: that one isn't shown."""
    log = tmp_path / "ComfyUI" / "user" / "comfyui_8188.log"
    log.parent.mkdir(parents=True)
    log.write_bytes(b"\x1b[32m[INFO]\x1b[0m [Impact Subpack] ultralytics_bbox: /x/bbox\n")
    if output == "{path}":
        stdout = _logs_envelope(path=str(log), source="explicit_port")
    elif output.startswith("fallback"):
        stdout = _logs_envelope(path=str(log), source=output)
    elif output == "no path":
        stdout = _logs_envelope(source="explicit_port")
    else:
        stdout = output
    calls = []

    def run(args, **kwargs):
        calls.append(args)
        return subprocess.CompletedProcess(args, 0, stdout, "")

    monkeypatch.setattr(reader.subprocess, "run", run)
    monkeypatch.setenv("COMFYUI_LOCATION", str(tmp_path / "ComfyUI"))
    assert reader.start(str(tmp_path), "8188") == found
    assert calls == [
        [
            "comfy",
            "--skip-prompt",
            "--json",
            "--workspace",
            str(tmp_path / "ComfyUI"),
            "logs",
            "--port",
            "8188",
            "--tail",
            "1",
        ]
    ]
    printed = capsys.readouterr().out.splitlines()
    if found:
        assert printed == [
            f"comfy: ComfyUI's log, from {str(log)!r}:",
            "comfyui: [INFO] [Impact Subpack] ultralytics_bbox: /x/bbox",
        ]
        assert saved(tmp_path) == {"path": str(log), "offset": log.stat().st_size}
    else:
        assert printed == [
            (
                "comfy: comfy logs didn't say where the log of ComfyUI on port 8188 is, so the "
                "job's log doesn't show what ComfyUI prints."
            )
        ]
        assert not (tmp_path / "comfyui-server-log.json").exists()


def test_the_command_never_fails_the_action(reader, tmp_path, monkeypatch, capsys):
    """The Exit script runs rest and remove before and after it stops ComfyUI: a log it can't
    show or remove doesn't fail it. start says when it couldn't show all of the log, which the
    Enter script runs it for, so it shows the import error another way."""
    monkeypatch.delenv("COMFYUI_SESSION_DIR", raising=False)
    assert reader.main(["comfyui_server_log.py", "rest"]) == 0
    assert capsys.readouterr().out.startswith("comfy: Couldn't show ComfyUI's log: ")
    assert reader.main(["comfyui_server_log.py", "remove", "8188"]) == 0
    assert capsys.readouterr().out.startswith("comfy: Couldn't remove ComfyUI's log: ")

    def unavailable(*args, **kwargs):
        raise subprocess.TimeoutExpired(args, 120)

    monkeypatch.setattr(reader.subprocess, "run", unavailable)
    monkeypatch.setenv("COMFYUI_SESSION_DIR", str(tmp_path))
    monkeypatch.setenv("COMFYUI_LOCATION", str(tmp_path))
    assert reader.main(["comfyui_server_log.py", "start", "8188"]) == 1
    assert capsys.readouterr().out.startswith("comfy: Couldn't show ComfyUI's log: ")

    def no_path(args, **kwargs):
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(reader.subprocess, "run", no_path)
    assert reader.main(["comfyui_server_log.py", "start", "8188"]) == 1
    assert "comfy logs didn't say where the log" in capsys.readouterr().out
    for usage in (["start"], ["tail"], ["remove"], ["rest", "8188"]):
        assert reader.main(["comfyui_server_log.py", *usage]) == 2


@pytest.mark.parametrize(
    "name, kind, removed",
    [
        ("comfyui_8188.log", "file", True),
        ("comfyui_8188.log", "missing", False),
        ("comfyui_8189.log", "file", False),
        ("comfyui.log", "file", False),
        ("comfyui_8188.log", "folder", False),
        # The port's name, but not in the user folder of the ComfyUI that comfy launch ran.
        ("comfyui_8188.log", "elsewhere", False),
        pytest.param(
            "comfyui_8188.log",
            "link",
            False,
            marks=pytest.mark.skipif(
                os.name == "nt", reason="Linking needs a privilege on Windows"
            ),
        ),
    ],
)
def test_remove_removes_only_the_log_comfy_launch_wrote_for_the_port(
    reader, tmp_path, name, kind, removed
):
    """The Exit script removes the log once ComfyUI is stopped: only the file the session's state
    names, for the session's port, in the user folder of the session's ComfyUI, never what a link
    points at."""
    folder = tmp_path / "ComfyUI" / "user"
    folder.mkdir(parents=True)
    log = folder / name
    if kind == "elsewhere":
        log = tmp_path / "elsewhere" / name
        log.parent.mkdir()
    other = tmp_path / "other.log"
    other.write_text("not ComfyUI's\n")
    if kind in ("file", "elsewhere"):
        log.write_text("[INFO] Starting server\n")
    elif kind == "folder":
        log.mkdir()
    elif kind == "link":
        log.symlink_to(other)
    state = {"path": str(log), "offset": 0}
    (tmp_path / "comfyui-server-log.json").write_text(json.dumps(state), encoding="utf-8")
    reader.remove(str(tmp_path), "8188", str(tmp_path / "ComfyUI"))
    assert os.path.lexists(log) == (kind != "missing" and not removed)
    assert other.read_text() == "not ComfyUI's\n"


def test_remove_does_nothing_without_a_saved_place(reader, tmp_path):
    log = tmp_path / "ComfyUI" / "user" / "comfyui_8188.log"
    log.parent.mkdir(parents=True)
    log.write_text("x\n")
    reader.remove(str(tmp_path), "8188", str(tmp_path / "ComfyUI"))
    assert log.exists()
