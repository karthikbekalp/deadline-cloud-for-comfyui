# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
"""
Planning a workflow's lists as Deadline Cloud tasks: which lists split, the task parameters, their
names and combination, the limits and the fallback to one task, and the local run's file names.
The workflows are API-format, as the panel sends them. The job's tasks are made with openjd-model,
as Deadline Cloud makes them, to check their order and values.
"""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import pytest
from openjd.model import StepParameterSpaceIterator, create_job, decode_job_template

from deadline.comfyui_submitter import submit, tasks
from deadline.comfyui_submitter.submit import SubmitError

# The smallest job template the submitter adds task parameters to: its task script has the line
# that reads each task's values.
TEMPLATE: dict[str, Any] = {
    "specificationVersion": "jobtemplate-2023-09",
    "name": "Values",
    "steps": [
        {
            "name": "RunWorkflow",
            "script": {
                "actions": {"onRun": {"command": "python", "args": ["{{Task.File.Run}}"]}},
                "embeddedFiles": [
                    {"name": "Run", "type": "TEXT", "data": f"{tasks.TASK_VALUES_PLACEHOLDER}\n"}
                ],
            },
        }
    ],
}


def create_list(*items: Any) -> dict:
    """A core Create List of items: values, or links to the nodes that make them."""
    return {
        "class_type": "CreateList",
        "inputs": {f"inputs.input{number}": item for number, item in enumerate(items)},
    }


def items(count: int) -> dict:
    """A Create List of count whole numbers."""
    return create_list(*range(100, 100 + count))


def int_values(start=1, end=4, step=1, *, values="", mode="Range") -> dict:
    return {
        "class_type": "DeadlineIntValues",
        "inputs": {"mode": mode, "start": start, "end": end, "step": step, "values": values},
    }


def int_list(values: str) -> dict:
    return int_values(0, 0, 1, values=values, mode="List")


def float_list(values: str) -> dict:
    return {
        "class_type": "DeadlineFloatValues",
        "inputs": {"mode": "List", "start": 0.0, "end": 0.0, "step": 1.0, "values": values},
    }


def float_range(start: float, end: float, step: float) -> dict:
    return {
        "class_type": "DeadlineFloatValues",
        "inputs": {"mode": "Range", "start": start, "end": end, "step": step, "values": ""},
    }


def text_values(*lines: str) -> dict:
    return {"class_type": "DeadlineTextValues", "inputs": {"values": "\n".join(lines)}}


def combine(**lists: list) -> dict:
    return {"class_type": "DeadlineCombineValues", "inputs": dict(lists)}


def sampler(**inputs: Any) -> dict:
    return {
        "class_type": "KSampler",
        "inputs": {"seed": 0, "cfg": 8.0, "model": ["1", 0], **inputs},
    }


def save(images: list, prefix: Any = "ComfyUI") -> dict:
    return {"class_type": "SaveImage", "inputs": {"filename_prefix": prefix, "images": images}}


LOADER = {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "m.safetensors"}}


def workflow(**nodes: dict) -> dict[str, dict]:
    """A workflow with a checkpoint loader as node 1, and the nodes by ID, without the "n"."""
    return {"1": copy.deepcopy(LOADER), **{key.lstrip("n"): node for key, node in nodes.items()}}


def definitions(plan: tasks.TaskPlan) -> list[dict[str, Any]]:
    return [parameter.definition() for parameter in plan.parameters]


def job_tasks(plan: tasks.TaskPlan) -> list[dict[str, str]]:
    """The job's tasks, in the order OpenJD makes them, with their values as monitor shows them."""
    template = tasks.add_task_parameters(TEMPLATE, plan)
    job = create_job(job_template=decode_job_template(template=template), job_parameter_values={})
    space = job.steps[0].parameterSpace
    if space is None:
        return [{}]
    return [
        {name: str(value.value) for name, value in task.items()}
        for task in StepParameterSpaceIterator(space=space)
    ]


def class_types(plan: tasks.TaskPlan) -> set[str]:
    return {node["class_type"] for node in plan.workflow.values()}


def create_list_values(workflow: dict, node_id: str) -> list:
    """The values a Create List, or a Create List of Create Lists, outputs."""
    node = workflow[node_id]
    assert node["class_type"] == "CreateList"
    values: list = []
    for value in node["inputs"].values():
        if isinstance(value, list) and len(value) == 2 and value[0] in workflow:
            values.extend(create_list_values(workflow, value[0]))
        else:
            values.append(value)
    return values


def prefixes(prompt: dict, save_id: str) -> list[str]:
    """The prefixes a local run gives a Save node's files, one per run: the items of the core
    Create Lists it's wired to, after a wired prefix."""
    prefix = prompt[save_id]["inputs"]["filename_prefix"]
    node = prompt[prefix[0]]
    wired = ""
    if node["class_type"] == "StringConcatenate":
        wired, prefix = "<wired>", node["inputs"]["string_b"]
    return [wired + value for value in create_list_values(prompt, prefix[0])]


SEEDS_INTO_SAMPLER = workflow(n5=items(4), n3=sampler(seed=["5", 0]), n9=save(["3", 0], "Seeds"))


def test_a_create_list_into_a_seed_runs_a_task_per_item():
    """Its items are numbered from 1, in file names and in Deadline Cloud monitor."""
    plan = tasks.plan_tasks(SEEDS_INTO_SAMPLER)
    assert definitions(plan) == [{"name": "seed", "type": "INT", "range": [1, 2, 3, 4]}]
    assert plan.combination is None
    assert plan.warnings == []
    assert job_tasks(plan) == [{"seed": str(number)} for number in (1, 2, 3, 4)]


def test_create_list_items_are_tasks():
    plan = tasks.plan_tasks(
        workflow(
            n5={"class_type": "PrimitiveString", "inputs": {"value": "a, b"}},
            n6={"class_type": "PrimitiveString", "inputs": {"value": "c"}},
            n7=create_list(["5", 0], ["6", 0]),
            n8={"class_type": "CLIPTextEncode", "inputs": {"text": ["7", 0], "clip": ["1", 1]}},
            n3=sampler(positive=["8", 0]),
            n9=save(["3", 0]),
        )
    )
    assert definitions(plan) == [{"name": "text", "type": "INT", "range": [1, 2]}]


def test_two_lists_pair_in_order_repeating_the_shorter_ones_last():
    """As ComfyUI runs them locally: 4 seeds with 3 cfgs make 4 tasks, with a warning that they're
    matched one to one, not in every combination."""
    plan = tasks.plan_tasks(
        workflow(
            n5=items(4),
            n6=create_list(5.0, 6.5, 8.0),
            n3=sampler(seed=["5", 0], cfg=["6", 0]),
            n9=save(["3", 0]),
        )
    )
    assert plan.combination == "(seed, cfg)"
    assert plan.warnings == [tasks.PAIRING_WARNING]
    assert job_tasks(plan) == [
        {"seed": "1", "cfg": "1"},
        {"seed": "2", "cfg": "2"},
        {"seed": "3", "cfg": "3"},
        {"seed": "4", "cfg": "3"},
    ]


def test_combine_values_makes_every_combination_first_input_slowest():
    plan = tasks.plan_tasks(
        workflow(
            n5=int_values(1, 4),
            n6=float_list("5, 6.5, 8"),
            n7=combine(a=["5", 0], b=["6", 0]),
            n3=sampler(seed=["7", 0], cfg=["7", 1]),
            n9=save(["3", 0]),
        )
    )
    assert [parameter.name for parameter in plan.parameters] == ["seed", "cfg"]
    assert plan.combination == "seed * cfg"
    assert job_tasks(plan) == [
        {"seed": str(seed), "cfg": cfg} for seed in (1, 2, 3, 4) for cfg in ("5.0", "6.5", "8.0")
    ]


def test_combine_values_orders_by_its_inputs_whatever_they_connect_to():
    """b's list changes fastest, even though it's wired into an earlier field."""
    plan = tasks.plan_tasks(
        workflow(
            n5=float_list("5, 6.5"),
            n6=int_values(1, 2),
            n7=combine(a=["6", 0], b=["5", 0]),
            n3=sampler(cfg=["7", 1], seed=["7", 0]),
            n9=save(["3", 0]),
        )
    )
    assert job_tasks(plan) == [
        {"seed": "1", "cfg": "5.0"},
        {"seed": "1", "cfg": "6.5"},
        {"seed": "2", "cfg": "5.0"},
        {"seed": "2", "cfg": "6.5"},
    ]


def _encoded_prompts(text_input: list) -> dict:
    return {"class_type": "CLIPTextEncode", "inputs": {"text": text_input, "clip": ["1", 1]}}


def test_lists_that_meet_through_another_node_pair_where_they_meet():
    """Prompts reach KSampler through CLIP Text Encode, and meet the seeds there. ComfyUI pairs
    the 3 conditionings with the 4 seeds, repeating the last prompt."""
    prompt = workflow(
        n5=create_list("p1", "p2", "p3"),
        n6=_encoded_prompts(["5", 0]),
        n7=items(4),
        n3=sampler(seed=["7", 0], positive=["6", 0]),
        n9=save(["3", 0], "x"),
    )
    plan = tasks.plan_tasks(prompt)
    assert job_tasks(plan) == [
        {"seed": "1", "text": "1"},
        {"seed": "2", "text": "2"},
        {"seed": "3", "text": "3"},
        {"seed": "4", "text": "3"},
    ]
    named = tasks.name_local_outputs(prompt)
    assert named is not None
    assert prefixes(named, "9") == [
        "x_seed-1_text-1",
        "x_seed-2_text-2",
        "x_seed-3_text-3",
        "x_seed-4_text-3",
    ]


def test_lists_planned_again_with_other_items_count_them_again():
    """The panel plans a workflow again each time the customer edits it."""
    for count in (4, 2, 12):
        planned = workflow(
            n5=items(count),
            n6=create_list(5.0, 6.5, 8.0),
            n3=sampler(seed=["5", 0], cfg=["6", 0]),
            n9=save(["3", 0]),
        )
        assert len(job_tasks(tasks.plan_tasks(planned))) == max(count, 3)
        named = tasks.name_local_outputs(planned)
        assert named is not None
        assert len(prefixes(named, "9")) == max(count, 3)


def test_lists_combined_before_another_node_make_every_combination():
    prompt = workflow(
        n5=text_values("p1", "p2", "p3"),
        n7=int_values(1, 4),
        n8=combine(a=["5", 0], b=["7", 0]),
        n6=_encoded_prompts(["8", 0]),
        n3=sampler(seed=["8", 1], positive=["6", 0]),
        n9=save(["3", 0], "x"),
    )
    plan = tasks.plan_tasks(prompt)
    assert job_tasks(plan) == [
        {"text": str(line), "seed": str(seed)} for line in (1, 2, 3) for seed in (1, 2, 3, 4)
    ]
    named = tasks.name_local_outputs(prompt)
    assert named is not None
    assert prefixes(named, "9") == [
        f"x_text-{line}_seed-{seed}" for line in (1, 2, 3) for seed in (1, 2, 3, 4)
    ]


def test_lists_meeting_outside_combine_values_warn_once_even_when_equal():
    """The warning shows whenever lists are matched one to one, and never for one list or lists
    that meet only through Combine Values."""
    paired = workflow(
        n5=int_values(1, 3),
        n6=float_list("5, 6.5, 8"),
        n3=sampler(seed=["5", 0], cfg=["6", 0]),
        n9=save(["3", 0]),
    )
    plan = tasks.plan_tasks(paired)
    assert plan.pairing_warning == tasks.PAIRING_WARNING
    assert plan.warnings == [tasks.PAIRING_WARNING]
    assert tasks.PAIRING_WARNING == (
        "Your lists are matched one to one (first with first, second with second), not in every "
        "combination. To run every combination, connect them through a Combine Values custom "
        "node."
    )
    combined = workflow(
        n5=int_values(1, 3),
        n6=float_list("5, 6.5"),
        n7=combine(a=["5", 0], b=["6", 0]),
        n3=sampler(seed=["7", 0], cfg=["7", 1]),
        n9=save(["3", 0]),
    )
    for unpaired in (SEEDS_INTO_SAMPLER, combined):
        plan = tasks.plan_tasks(unpaired)
        assert plan.pairing_warning is None and plan.warnings == []


def test_combine_values_of_things_that_arent_lists_runs_once():
    """As one item does: a list it meets isn't matched one to one with it, and a Save node that
    only it reaches saves once, as one that no list reaches does. The task script resolves it."""
    meets = workflow(
        n5=int_values(1, 3),
        n6={"class_type": "PrimitiveFloat", "inputs": {"value": 7.0}},
        n8={"class_type": "PrimitiveInt", "inputs": {"value": 20}},
        n7=combine(a=["6", 0], b=["8", 0]),
        n3=sampler(seed=["5", 0], cfg=["7", 0], steps=["7", 1]),
        n9=save(["3", 0], "Varied"),
    )
    apart = copy.deepcopy(meets)
    apart["3"] = sampler(seed=["5", 0])
    apart["4"] = sampler(cfg=["7", 0], steps=["7", 1])
    apart["10"] = save(["4", 0], "Still")
    for prompt in (meets, apart):
        plan = tasks.plan_tasks(prompt)
        assert job_tasks(plan) == [{"seed": "1"}, {"seed": "2"}, {"seed": "3"}]
        assert plan.pairing_warning is None and plan.warnings == []
        assert plan.workflow["7"]["_meta"][tasks.COMBINE_META] is True
        named = tasks.name_local_outputs(prompt)
        assert named is not None
        assert prefixes(named, "9") == ["Varied_seed-1", "Varied_seed-2", "Varied_seed-3"]
        if prompt is apart:
            assert plan.workflow["10"]["_meta"][tasks.ONCE_META] is True
            assert named["10"]["inputs"]["filename_prefix"] == "Still"
        # A job template that can't split runs it with its inputs in its place.
        plan = tasks.plan_tasks(prompt, split=False)
        assert "7" not in plan.workflow
        uses = plan.workflow["3" if prompt is meets else "4"]["inputs"]
        assert (uses["cfg"], uses["steps"]) == (["6", 0], ["8", 0])


@pytest.mark.parametrize("split", [True, False])
@pytest.mark.parametrize("saved", [True, False], ids=["saved", "only-previewed"])
def test_a_combine_values_output_used_without_its_input_is_refused(split, saved):
    """It has no values, so what uses it would get nothing, and every task would fail."""
    prompt = workflow(
        n5=int_values(1, 3),
        n6=float_list("5, 6.5"),
        n7=combine(a=["5", 0], b=["6", 0]),
        n3=sampler(seed=["7", 0], cfg=["7", 1], steps=["7", 2]),
        n9=(
            save(["3", 0])
            if saved
            else {"class_type": "PreviewImage", "inputs": {"images": ["3", 0]}}
        ),
    )
    with pytest.raises(SubmitError) as raised:
        tasks.plan_tasks(prompt, split=split)
    assert str(raised.value) == (
        "Combine Values #7: output c is used, but input c isn't connected. Connect a list to c, "
        "or disconnect output c."
    )


def test_lists_into_fields_with_the_same_name_get_unique_names():
    """A list is named by the field it connects to, whatever its node's title."""
    renamed = items(2)
    renamed["_meta"] = {"title": "My seeds"}
    plan = tasks.plan_tasks(
        workflow(
            n5=items(2),
            n6=renamed,
            n3=sampler(seed=["5", 0]),
            n4=sampler(seed=["6", 0]),
            n7={"class_type": "ImageBatch", "inputs": {"image1": ["3", 0], "image2": ["4", 0]}},
            n9=save(["7", 0]),
        )
    )
    assert [parameter.name for parameter in plan.parameters] == ["seed", "seed_2"]
    assert job_tasks(plan) == [{"seed": "1", "seed_2": "1"}, {"seed": "2", "seed_2": "2"}]


def test_an_int_list_into_a_seed_runs_a_task_per_seed():
    plan = tasks.plan_tasks(_seeds(int_values(1, 4)))
    assert definitions(plan) == [{"name": "seed", "type": "INT", "range": [1, 2, 3, 4]}]
    assert plan.combination is None
    assert plan.warnings == []
    assert job_tasks(plan) == [{"seed": str(seed)} for seed in (1, 2, 3, 4)]
    # The node stays, with its values, which the task script puts in the workflow.
    assert plan.workflow["5"]["_meta"][tasks.ITEMS_META] == [1, 2, 3, 4]


@pytest.mark.parametrize(
    "seeds, kind",
    [
        ("42, 9007199254740992", "INT"),
        ("42, -9007199254740992", "INT"),
        ("42, 9007199254740993", "STRING"),
        ("42, -9007199254740993", "STRING"),
        ("42, 9223372036854775808", "STRING"),
        ("42, 18446744073709551615", "STRING"),
    ],
)
def test_seeds_keep_all_64_bits(seeds, kind):
    """
    A whole number past 2**53 either way is a STRING task parameter, so it stays exact where a
    number is held as a 64-bit float, and on the worker, which holds an INT as a signed 64-bit
    integer, below the 2**64 - 1 that KSampler's seed takes.
    """
    plan = tasks.plan_tasks(
        workflow(n5=int_list(seeds), n3=sampler(seed=["5", 0]), n9=save(["3", 0]))
    )
    assert [parameter.type for parameter in plan.parameters] == [kind]
    assert [task["seed"] for task in job_tasks(plan)] == [s.strip() for s in seeds.split(",")]


def test_floats_show_a_decimal_in_monitor():
    plan = tasks.plan_tasks(
        workflow(n5=float_list("5, 6.5, 8"), n3=sampler(cfg=["5", 0]), n9=save(["3", 0]))
    )
    assert job_tasks(plan) == [{"cfg": "5.0"}, {"cfg": "6.5"}, {"cfg": "8.0"}]
    # As text, so Deadline Cloud keeps the decimal as it's written.
    assert definitions(plan) == [{"name": "cfg", "type": "STRING", "range": ["5.0", "6.5", "8.0"]}]


def test_text_values_are_numbered_by_line():
    """Prompts would make long names, so tasks show the line number."""
    plan = tasks.plan_tasks(
        workflow(
            n5=text_values("a car, studio", "a car, rain", "a car, desert"),
            n6={"class_type": "CLIPTextEncode", "inputs": {"text": ["5", 0], "clip": ["1", 1]}},
            n3=sampler(positive=["6", 0]),
            n9=save(["3", 0]),
        )
    )
    assert definitions(plan) == [{"name": "text", "type": "INT", "range": [1, 2, 3]}]


def _loader(ckpt_name: list) -> dict:
    return {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ckpt_name}}


def _task_items(node: dict) -> list:
    """The items the task script picks each task's value from."""
    if node["class_type"] == "CreateList":
        return list(node["inputs"].values())
    return node["_meta"][tasks.ITEMS_META]


# Model names as ComfyUI on Windows lists them.
WINDOWS_MODELS = ("SD1.5\\a.safetensors", "SD1.5\\b.safetensors")


@pytest.mark.parametrize(
    "lists",
    [
        {"n5": text_values(*WINDOWS_MODELS), "n1": _loader(["5", 0])},
        {"n5": text_values(*WINDOWS_MODELS), "n7": combine(a=["5", 0]), "n1": _loader(["7", 0])},
        {"n5": create_list(*WINDOWS_MODELS), "n1": _loader(["5", 0])},
    ],
    ids=["Text Values", "through Combine Values", "Create List"],
)
def test_windows_model_names_that_run_as_tasks_are_written_with_forward_slashes(lists):
    """
    The task script makes each task's Create List from the list's items, so on Windows they're
    written as the workers list the models too. The values it matches to the task stay the same.
    """
    plan = tasks.plan_tasks(workflow(**lists, n3=sampler(), n9=save(["3", 0])))
    assert job_tasks(plan) == [{"ckpt_name": "1"}, {"ckpt_name": "2"}]
    planned = copy.deepcopy(plan.workflow)
    written = submit.with_forward_slash_model_names(plan.workflow, "win32")
    assert _task_items(written["5"]) == ["SD1.5/a.safetensors", "SD1.5/b.safetensors"]
    meta, planned_meta = written["5"]["_meta"], planned["5"]["_meta"]
    assert {key: meta[key] for key in meta if key != tasks.ITEMS_META} == {
        key: planned_meta[key] for key in planned_meta if key != tasks.ITEMS_META
    }
    # The plan itself is left as it was, and Linux and macOS keep the names.
    assert plan.workflow == planned
    assert _task_items(planned["5"]) == list(WINDOWS_MODELS)
    assert submit.with_forward_slash_model_names(plan.workflow, "linux") == planned


def _images(folder: Path, *names: str) -> None:
    folder.mkdir(parents=True)
    for name in names:
        (folder / name).write_bytes(b"png")


def _symlink(link: Path, target: Path) -> None:
    try:
        link.symlink_to(target, target_is_directory=target.is_dir())
    except (OSError, NotImplementedError):
        pytest.skip("Symbolic links aren't available")


def _folder_workflow(folder: str = "products") -> dict:
    return workflow(
        n5={"class_type": "LoadImageDataSetFromFolder", "inputs": {"folder": folder}},
        n6={"class_type": "ImageScaleBy", "inputs": {"image": ["5", 0], "scale_by": 2.0}},
        n9=save(["6", 0]),
    )


def _images_in_tasks(plan: tasks.TaskPlan) -> list[str]:
    return [task["image"] for task in job_tasks(plan)]


def test_folder_images_are_tasks_in_the_order_comfyui_loads_them(tmp_path, monkeypatch):
    """ComfyUI loads a folder in the order the file system lists it, which needn't be by name."""
    _images(tmp_path / "products", "bag.png", "hat.jpg", "lamp.webp", "notes.txt")
    listed = ["lamp.webp", "notes.txt", "bag.png", "hat.jpg"]
    real_listdir = os.listdir
    monkeypatch.setattr(
        tasks.os,
        "listdir",
        lambda path: listed if Path(path).name == "products" else real_listdir(path),
    )
    plan = tasks.plan_tasks(_folder_workflow(), tmp_path)
    assert definitions(plan) == [
        {"name": "image", "type": "STRING", "range": ["lamp", "bag", "hat"]}
    ]


def test_folder_images_with_the_same_name_keep_their_extensions(tmp_path):
    _images(tmp_path / "products", "shoe.png", "shoe.jpg", "hat.png")
    plan = tasks.plan_tasks(_folder_workflow(), tmp_path)
    assert sorted(_images_in_tasks(plan)) == ["hat", "shoe.jpg", "shoe.png"]


def test_folder_names_openjd_would_read_as_expressions_are_made_safe(tmp_path):
    _images(tmp_path / "products", "{{Param.X}}.png")
    plan = tasks.plan_tasks(_folder_workflow(), tmp_path)
    assert all("{{" not in value and "}}" not in value for value in _images_in_tasks(plan))


def test_folder_images_that_link_outside_the_input_directory_arent_tasks(tmp_path):
    """The task script loads each image, so one that links out can't be a task: it isn't
    attached."""
    input_dir = tmp_path / "input"
    _images(input_dir / "products", "a.png", "b.jpg")
    _images(tmp_path / "Documents", "passport.jpg")
    _symlink(input_dir / "products" / "passport.jpg", tmp_path / "Documents" / "passport.jpg")
    plan = tasks.plan_tasks(_folder_workflow(), input_dir)
    assert sorted(_images_in_tasks(plan)) == ["a", "b"]


def test_a_folder_with_an_image_that_links_outside_is_named_as_a_local_run_loads_it(
    tmp_path, monkeypatch
):
    """
    A local run loads every image, including one that links outside the input folder, which the
    job doesn't attach, so its tasks leave it out. Each local file is named after its own image,
    and the job's files after theirs. Lists matched one to one would pair differently without
    it, so then the job runs as one task, and a local run keeps ComfyUI's names.
    """
    input_dir = tmp_path / "input"
    _images(input_dir / "products", "a.png", "c.png")
    _images(tmp_path / "Documents", "out.png")
    _symlink(input_dir / "products" / "out.png", tmp_path / "Documents" / "out.png")
    real_listdir = os.listdir
    monkeypatch.setattr(
        tasks.os,
        "listdir",
        lambda path: (
            ["a.png", "out.png", "c.png"] if Path(path).name == "products" else real_listdir(path)
        ),
    )
    alone = _folder_workflow()
    split = tasks.plan_tasks(alone, input_dir)
    assert job_tasks(split) == [{"image": "a"}, {"image": "c"}]
    # The task script numbers each item as a local run does, for file names over the limit.
    assert split.workflow["5"]["_meta"][tasks.NUMBERS_META] == [1, 3]
    named = tasks.name_local_outputs(alone, input_dir)
    assert named is not None
    assert prefixes(named, "9") == ["ComfyUI_image-a", "ComfyUI_image-out", "ComfyUI_image-c"]

    combined = workflow(
        n5={"class_type": "LoadImageDataSetFromFolder", "inputs": {"folder": "products"}},
        n7=int_list("1, 2"),
        n8=combine(a=["5", 0], b=["7", 0]),
        n3=sampler(seed=["8", 1]),
        n6={"class_type": "ImageBlend", "inputs": {"image": ["8", 0], "image2": ["3", 0]}},
        n9=save(["6", 0]),
    )
    assert job_tasks(tasks.plan_tasks(combined, input_dir)) == [
        {"image": image, "seed": seed} for image in ("a", "c") for seed in ("1", "2")
    ]
    named = tasks.name_local_outputs(combined, input_dir)
    assert named is not None
    assert prefixes(named, "9") == [
        f"ComfyUI_image-{image}_seed-{seed}" for image in ("a", "out", "c") for seed in (1, 2)
    ]

    paired = workflow(
        n5={"class_type": "LoadImageDataSetFromFolder", "inputs": {"folder": "products"}},
        n7=create_list(1, 2),
        n3=sampler(seed=["7", 0]),
        n6={"class_type": "ImageBlend", "inputs": {"image": ["5", 0], "image2": ["3", 0]}},
        n9=save(["6", 0]),
    )
    plan = tasks.plan_tasks(paired, input_dir)
    assert job_tasks(plan) == [{}]
    assert tasks.ONE_TASK_WARNING in plan.warnings
    assert tasks.name_local_outputs(paired, input_dir) is None


def test_a_folder_in_a_job_that_runs_as_one_task_keeps_comfyuis_names(tmp_path):
    """The worker's Load Image (from Folder) loads the whole folder, in the order its own file
    system lists it, which needn't be this machine's, so its runs can't be named in advance. A
    Create List's can, since its items are in the workflow."""
    _images(tmp_path / "products", "bag.png", "hat.png")
    one_task = tasks.plan_tasks(_folder_workflow(), tmp_path, split=False)
    assert tasks.TEMPLATE_WARNING in one_task.warnings
    assert one_task.workflow["9"]["inputs"]["filename_prefix"] == "ComfyUI"
    paired = workflow(
        n5={"class_type": "LoadImageDataSetFromFolder", "inputs": {"folder": "products"}},
        n7=create_list(1, 2),
        n3=sampler(seed=["7", 0]),
        n6={"class_type": "ImageBlend", "inputs": {"image": ["5", 0], "image2": ["3", 0]}},
        n9=save(["6", 0]),
    )
    one_task = tasks.plan_tasks(paired, tmp_path, split=False)
    assert one_task.workflow["9"]["inputs"]["filename_prefix"] == "ComfyUI"


def test_a_local_run_lists_a_folder_once_without_walking_it(tmp_path, monkeypatch):
    """ComfyUI names a local run's outputs while it queues the run, so the walk of the folder and
    its subfolders that finds what a job attaches, which can take a while on a big or network
    folder, is only for submitting."""
    _images(tmp_path / "products", "bag.png", "hat.png")
    (tmp_path / "products" / "more").mkdir()

    def walked(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("A local run walked the folder")

    monkeypatch.setattr(tasks, "list_input_folders", walked)
    named = tasks.name_local_outputs(_folder_workflow(), tmp_path)
    assert named is not None
    assert sorted(prefixes(named, "9")) == ["ComfyUI_image-bag", "ComfyUI_image-hat"]


def _listed_as(monkeypatch, folder: str, listed: list[str]) -> None:
    """os.listdir lists the folder in that order, as a file system can."""
    real_listdir = os.listdir
    monkeypatch.setattr(
        tasks.os,
        "listdir",
        lambda path: listed if Path(path).name == folder else real_listdir(path),
    )


def test_images_the_submission_doesnt_attach_dont_get_tasks(tmp_path, monkeypatch):
    """
    Such as one added to the folder after the panel read the workflow, which isn't in the
    panel's list, or one the artist removed under Attachments. The worker wouldn't have it, so
    its task would fail. The other images keep their numbers, as with images that link outside.
    """
    folder = tmp_path / "products"
    _images(folder, "bag.png", "hat.png", "shoe.png", "notes.txt")
    _listed_as(monkeypatch, "products", ["bag.png", "hat.png", "shoe.png", "notes.txt"])
    attached = tasks.Attached.of([folder / "bag.png", folder / "shoe.png", folder / "notes.txt"])
    plan = tasks.plan_tasks(_folder_workflow(), tmp_path, attached=attached)
    assert _images_in_tasks(plan) == ["bag", "shoe"]
    assert plan.workflow["5"]["_meta"][tasks.NUMBERS_META] == [1, 3]
    assert plan.warnings == [tasks.unattached_warning("products", ["hat.png"])]
    assert plan.warnings[0].startswith(
        "Images in the folder 'products' aren't attached, so the job doesn't render them: hat.png."
    )
    # Every image of the panel's list, or of a folder attached whole, gets a task.
    for every in (tasks.Attached.of(folder.iterdir()), tasks.Attached.of([], [folder])):
        plan = tasks.plan_tasks(_folder_workflow(), tmp_path, attached=every)
        assert _images_in_tasks(plan) == ["bag", "hat", "shoe"]
        assert plan.warnings == []
    # With none of them attached, such as a folder removed under Attachments, it runs as one
    # task.
    plan = tasks.plan_tasks(_folder_workflow(), tmp_path, attached=tasks.Attached.of([]))
    assert plan.parameters == []
    assert plan.warnings == [
        tasks.unattached_warning("products", ["bag.png", "hat.png", "shoe.png"]),
        tasks.ONE_TASK_WARNING,
    ]


def test_a_folder_with_images_it_doesnt_attach_matched_with_a_list_runs_as_one_task(tmp_path):
    """Without the image, the tasks would pair the other images with other items than a local
    run does."""
    folder = tmp_path / "products"
    _images(folder, "bag.png", "hat.png")
    paired = workflow(
        n5={"class_type": "LoadImageDataSetFromFolder", "inputs": {"folder": "products"}},
        n7=create_list(1, 2),
        n3=sampler(seed=["7", 0]),
        n6={"class_type": "ImageBlend", "inputs": {"image": ["5", 0], "image2": ["3", 0]}},
        n9=save(["6", 0]),
    )
    attached = tasks.Attached.of([folder / "bag.png"])
    plan = tasks.plan_tasks(paired, tmp_path, attached=attached)
    assert plan.parameters == []
    assert plan.warnings == [
        tasks.unattached_warning("products", ["hat.png"]),
        tasks.ONE_TASK_WARNING,
    ]


def _combined_folder() -> dict:
    """A folder's images through Combine Values with two seeds."""
    return workflow(
        n5={"class_type": "LoadImageDataSetFromFolder", "inputs": {"folder": "products"}},
        n7=int_list("1, 2"),
        n8=combine(a=["5", 0], b=["7", 0]),
        n3=sampler(seed=["8", 1]),
        n6={"class_type": "ImageBlend", "inputs": {"image": ["8", 0], "image2": ["3", 0]}},
        n9=save(["6", 0]),
    )


def test_images_the_submission_doesnt_attach_arent_in_combinations(tmp_path, monkeypatch):
    """Every other combination is as a local run makes it, so the job runs every combination of
    the images it attaches, which keep their numbers."""
    folder = tmp_path / "products"
    _images(folder, "bag.png", "hat.png", "shoe.png")
    _listed_as(monkeypatch, "products", ["bag.png", "hat.png", "shoe.png"])
    attached = tasks.Attached.of([folder / "bag.png", folder / "shoe.png"])
    plan = tasks.plan_tasks(_combined_folder(), tmp_path, attached=attached)
    assert plan.combination == "image * seed"
    assert job_tasks(plan) == [
        {"image": image, "seed": seed} for image in ("bag", "shoe") for seed in ("1", "2")
    ]
    assert plan.workflow["5"]["_meta"][tasks.NUMBERS_META] == [1, 3]
    assert plan.workflow["8"]["_meta"][tasks.COMBINE_META] is True
    assert plan.warnings == [tasks.unattached_warning("products", ["hat.png"])]


def test_value_nodes_matched_with_a_folder_in_one_task_are_create_lists_without_names(tmp_path):
    """As a Create List matched with a folder is: the worker loads the folder in its own order,
    so the runs can't be named in advance. Workers don't need the value nodes, whether the
    template can't split or the job doesn't attach every image."""
    folder = tmp_path / "products"
    _images(folder, "bag.png", "hat.png")
    paired = workflow(
        n5={"class_type": "LoadImageDataSetFromFolder", "inputs": {"folder": "products"}},
        n7=int_values(1, 2),
        n3=sampler(seed=["7", 0]),
        n6={"class_type": "ImageBlend", "inputs": {"image": ["5", 0], "image2": ["3", 0]}},
        n9=save(["6", 0]),
    )
    for plan, warnings in (
        (
            tasks.plan_tasks(paired, tmp_path, split=False),
            [tasks.PAIRING_WARNING, tasks.TEMPLATE_WARNING],
        ),
        (
            tasks.plan_tasks(paired, tmp_path, attached=tasks.Attached.of([folder / "bag.png"])),
            [tasks.unattached_warning("products", ["hat.png"]), tasks.ONE_TASK_WARNING],
        ),
    ):
        assert plan.parameters == []
        assert plan.warnings == warnings
        assert plan.workflow["9"]["inputs"]["filename_prefix"] == "ComfyUI"
        assert not class_types(plan) & set(tasks.DEADLINE_NODES)
        assert create_list_values(plan.workflow, "7") == [1, 2]
        assert plan.workflow["3"]["inputs"]["seed"] == ["7", 0]


def test_the_warning_for_images_it_doesnt_attach_names_at_most_5():
    names = [f"{number}.png" for number in range(1, 8)]
    warning = tasks.unattached_warning("a\nfolder", names)
    assert "'a folder'" in warning
    assert ": 1.png, 2.png, 3.png, 4.png, 5.png, and 2 more. " in warning


def test_file_name_suffixes_over_100_bytes_are_the_items_numbers():
    """File names can be at most 255 bytes. The limit is in UTF-8 bytes, not characters."""
    fits = "a" * 93
    assert tasks.name_suffix([("image", fits, 4)]) == f"_image-{fits}"
    assert tasks.name_suffix([("image", fits + "b", 4)]) == "_items-4"
    assert tasks.name_suffix([("image", "é" * 46, 4)]) == "_image-" + "é" * 46
    # 47 characters, which are 94 bytes.
    assert tasks.name_suffix([("image", "é" * 47, 4)]) == "_items-4"
    assert tasks.name_suffix([("image", "a" * 60, 2), ("text", "b" * 40, 12)]) == "_items-2-12"


def test_long_image_names_add_their_numbers_to_file_names(tmp_path, monkeypatch):
    """A long image name would make a file name too long, so its file names have its number.
    The other images keep their names."""
    long_name = "x" * 120 + ".png"
    _images(tmp_path / "products", "bag.png", long_name, "hat.png")
    listed = ["bag.png", long_name, "hat.png"]
    real_listdir = os.listdir
    monkeypatch.setattr(
        tasks.os,
        "listdir",
        lambda path: listed if Path(path).name == "products" else real_listdir(path),
    )
    expected = ["ComfyUI_image-bag", "ComfyUI_items-2", "ComfyUI_image-hat"]
    named = tasks.name_local_outputs(_folder_workflow(), tmp_path)
    assert named is not None
    assert prefixes(named, "9") == expected
    # The task script numbers the items as they're listed.
    plan = tasks.plan_tasks(_folder_workflow(), tmp_path)
    assert tasks.NUMBERS_META not in plan.workflow["5"]["_meta"]


# Fields whose names have 32 characters, the most a task parameter's name has.
LONG_FIELDS = ("seed_from_a_field_with_long_name", "noise_seed_from_a_long_named_one")
LONG_LINE = ", ".join(["a red sports car on a rainy street at night"] * 4)


def long_values() -> dict[str, dict]:
    """Two lists of seeds into fields with long names, whose first seeds, of 20 digits, add 108
    bytes to file names, matched one to one with a Text Values whose first line is long."""
    return workflow(
        n5=int_list("18446744073709551615, 1"),
        n6=int_list("18446744073709551614, 2"),
        n7=text_values(LONG_LINE, "a red sports car"),
        n8={"class_type": "CLIPTextEncode", "inputs": {"text": ["7", 0], "clip": ["1", 1]}},
        n3=sampler(**{LONG_FIELDS[0]: ["5", 0], LONG_FIELDS[1]: ["6", 0]}, positive=["8", 0]),
        n9=save(["3", 0]),
    )


def test_long_values_add_their_numbers_to_file_names_as_items_do():
    """A run whose values would add more than 100 bytes adds their numbers, locally and in a job
    that runs as one task. A Text Values line, however long, adds its number."""
    first, second = LONG_FIELDS
    expected = ["ComfyUI_items-1-1-1", f"ComfyUI_{first}-1_{second}-2_text-2"]
    named = tasks.name_local_outputs(long_values())
    assert named is not None
    assert prefixes(named, "9") == expected
    one_task = tasks.plan_tasks(long_values(), split=False)
    assert prefixes(one_task.workflow, "9") == expected
    # The task script numbers each value by its place in the list, as a local run does.
    plan = tasks.plan_tasks(long_values())
    assert job_tasks(plan) == [
        {first: "18446744073709551615", second: "18446744073709551614", "text": "1"},
        {first: "1", second: "2", "text": "2"},
    ]
    assert not any(tasks.NUMBERS_META in plan.workflow[node_id]["_meta"] for node_id in "567")
    assert plan.workflow["7"]["_meta"][tasks.NAMES_META] == ["1", "2"]
    assert plan.workflow["7"]["_meta"][tasks.ITEMS_META] == [LONG_LINE, "a red sports car"]


def long_combinations() -> dict[str, dict]:
    """Every combination of two lists of seeds into fields with long names: the combination of
    their first seeds, of 20 digits, adds 108 bytes to file names."""
    return workflow(
        n5=int_list("18446744073709551615, 1"),
        n6=int_list("18446744073709551614, 2"),
        n7=combine(a=["5", 0], b=["6", 0]),
        n3=sampler(**{LONG_FIELDS[0]: ["7", 0], LONG_FIELDS[1]: ["7", 1]}),
        n9=save(["3", 0]),
    )


def test_long_combinations_add_each_values_number_to_file_names():
    """A combination whose values would add more than 100 bytes adds the number of each value in
    its own list, not the combination's."""
    first, second = LONG_FIELDS
    named = tasks.name_local_outputs(long_combinations())
    assert named is not None
    assert prefixes(named, "9") == [
        "ComfyUI_items-1-1",
        f"ComfyUI_{first}-18446744073709551615_{second}-2",
        f"ComfyUI_{first}-1_{second}-18446744073709551614",
        f"ComfyUI_{first}-1_{second}-2",
    ]
    plan = tasks.plan_tasks(long_combinations())
    assert plan.combination == f"{first} * {second}"
    assert not any(tasks.NUMBERS_META in plan.workflow[node_id]["_meta"] for node_id in "56")


@pytest.mark.parametrize(
    "folder", ["absolute", "elsewhere/../products", "products/", "./products", "linked input"]
)
def test_folder_images_are_paths_in_the_input_directory(tmp_path, folder):
    """Whatever the workflow's folder says, the job maps the input directory, which can itself
    be a link."""
    input_dir = tmp_path / "input"
    if folder == "linked input":
        _images(tmp_path / "disk" / "products", "a.png", "b.jpg")
        _symlink(input_dir, tmp_path / "disk")
        folder = "products"
    else:
        _images(input_dir / "products", "a.png", "b.jpg")
    name = str(input_dir / "products") if folder == "absolute" else folder
    plan = tasks.plan_tasks(_folder_workflow(name), input_dir)
    assert sorted(plan.workflow["5"]["_meta"][tasks.FILES_META]) == [
        "products/a.png",
        "products/b.jpg",
    ]


@pytest.mark.parametrize("case", ["links outside", "too big", "no input directory"])
def test_folders_that_cant_be_attached_run_as_one_task(tmp_path, monkeypatch, case):
    """Their images aren't attached, so a task couldn't load them."""
    from deadline.comfyui_submitter import submit

    input_dir: Path | None = tmp_path / "input"
    assert input_dir is not None
    if case == "links outside":
        input_dir.mkdir()
        _images(tmp_path / "Documents", "passport.jpg", "visa.png")
        _symlink(input_dir / "products", tmp_path / "Documents")
    else:
        _images(input_dir / "products", "a.png", "b.png", "c.png", "d.png")
        monkeypatch.setattr(submit, "MAX_FOLDER_FILES", 3)
        if case == "no input directory":
            input_dir = None
    plan = tasks.plan_tasks(_folder_workflow(), input_dir)
    assert job_tasks(plan) == [{}]
    assert plan.warnings == [tasks.ONE_TASK_WARNING]
    assert tasks.FILES_META not in plan.workflow["5"].get("_meta", {})


def test_lists_in_branches_that_never_meet_run_as_one_task_unchanged():
    """A local run saves branch A 12 times and branch B 3 times, which no split matches."""
    prompt = workflow(
        n5=items(12),
        n3=sampler(seed=["5", 0]),
        n9=save(["3", 0], "BranchA"),
        n6=create_list("x, y", "z", "w"),
        n7={"class_type": "CLIPTextEncode", "inputs": {"text": ["6", 0], "clip": ["1", 1]}},
        n4=sampler(positive=["7", 0]),
        n10=save(["4", 0], "BranchB"),
    )
    plan = tasks.plan_tasks(prompt)
    assert job_tasks(plan) == [{}]
    assert plan.warnings == [tasks.ONE_TASK_WARNING]
    assert tasks.ONE_TASK_WARNING == (
        "This job runs as one task, because its lists can't be split into tasks that match a "
        "local Run. To get a task for each value, connect the lists so they meet at one node, or "
        "through Combine Values."
    )
    # Nothing is named, locally or on the farm.
    assert plan.workflow == prompt
    assert tasks.name_local_outputs(prompt) is None


def test_lists_in_branches_that_never_meet_run_as_one_task_without_the_nodes():
    """A local run saves branch A 12 times and branch B 3 times, which no split matches. Workers
    don't have the value nodes, so core Create Lists hold their values, nested past 10."""
    plan = tasks.plan_tasks(
        workflow(
            n5=int_values(1, 12),
            n3=sampler(seed=["5", 0]),
            n9=save(["3", 0], "BranchA"),
            n6=text_values("x, y", "z", "w"),
            n7={"class_type": "CLIPTextEncode", "inputs": {"text": ["6", 0], "clip": ["1", 1]}},
            n4=sampler(positive=["7", 0]),
            n10=save(["4", 0], "BranchB"),
        )
    )
    assert job_tasks(plan) == [{}]
    assert plan.warnings == [tasks.ONE_TASK_WARNING]
    assert not class_types(plan) & set(tasks.DEADLINE_NODES)
    assert plan.workflow["3"]["inputs"]["seed"] == ["5", 0]
    assert create_list_values(plan.workflow, "5") == list(range(1, 13))
    assert create_list_values(plan.workflow, "6") == ["x, y", "z", "w"]
    # Nothing is named, locally or on the farm.
    assert plan.workflow["9"]["inputs"]["filename_prefix"] == "BranchA"


@pytest.mark.parametrize(
    "nodes",
    [
        # Lists in branches that never meet.
        {
            "n7": combine(a=["5", 0], b=["6", 0]),
            "n3": sampler(seed=["7", 0], cfg=["7", 1]),
            "n9": save(["3", 0]),
            "n20": int_list("7, 8, 9"),
            "n4": sampler(seed=["20", 0]),
            "n10": save(["4", 0], "Other"),
        },
        # A list used twice: directly and through Combine Values.
        {
            "n7": combine(a=["5", 0], b=["6", 0]),
            "n3": sampler(seed=["5", 0], cfg=["7", 1]),
            "n9": save(["3", 0]),
        },
    ],
    ids=["branches", "used twice"],
)
def test_combine_values_in_a_workflow_that_cant_split_is_refused(nodes):
    """Core nodes can't make its combinations, so a worker without it couldn't run them."""
    with pytest.raises(SubmitError) as raised:
        tasks.plan_tasks(workflow(n5=int_list("1, 2"), n6=float_list("5, 6.5"), **nodes))
    assert str(raised.value) == (
        "Deadline Cloud can't split this workflow's lists into tasks. Connect the lists so they "
        "meet at one node, or through Combine Values."
    )


PREVIEW = {"class_type": "PreviewImage", "inputs": {"images": ["4", 0]}}
SAVED_SEEDS = {"n5": int_list("1, 2"), "n3": sampler(seed=["5", 0]), "n9": save(["3", 0])}


@pytest.mark.parametrize(
    "nodes, linked, lists",
    [
        # A branch beside the one that saves, with lists of its own.
        ({**SAVED_SEEDS, "n7": combine(a=["6", 0], b=["8", 0])}, ["6", "8"], {"6", "8"}),
        # With a list that the job splits.
        ({**SAVED_SEEDS, "n7": combine(a=["5", 0], b=["8", 0])}, ["5", "8"], {"8"}),
        # Through another Combine Values.
        (
            {
                **SAVED_SEEDS,
                "n11": combine(a=["6", 0], b=["8", 0]),
                "n7": combine(a=["11", 0], b=["11", 1]),
            },
            ["6", "8"],
            {"6", "8"},
        ),
        # A workflow that only previews.
        ({"n7": combine(a=["6", 0], b=["8", 0])}, ["6", "8"], {"6", "8"}),
    ],
    ids=["beside", "split list", "nested", "only previews"],
)
@pytest.mark.parametrize("split", [True, False])
def test_combine_values_that_no_save_node_uses_is_replaced_with_its_inputs(
    nodes, linked, lists, split
):
    """
    Like a list before a Preview Image, it doesn't change what the job saves, so it doesn't stop
    a submission. Its branch gets its inputs, so workers don't need it.
    """
    plan = tasks.plan_tasks(
        workflow(
            n6=int_list("7, 8, 9"),
            n8=float_list("5, 6.5"),
            **copy.deepcopy(nodes),
            n4=sampler(seed=["7", 0], cfg=["7", 1]),
            n10=copy.deepcopy(PREVIEW),
        ),
        split=split,
    )
    assert "DeadlineCombineValues" not in class_types(plan)
    assert [plan.workflow["4"]["inputs"][key] for key in ("seed", "cfg")] == [
        [node_id, 0] for node_id in linked
    ]
    values = {"6": [7, 8, 9], "8": [5.0, 6.5]}
    assert {node_id: create_list_values(plan.workflow, node_id) for node_id in lists} == {
        node_id: values[node_id] for node_id in lists
    }
    saves_seeds = "n5" in nodes
    if split:
        assert job_tasks(plan) == ([{"seed": "1"}, {"seed": "2"}] if saves_seeds else [{}])
        assert plan.warnings == []
    else:
        assert job_tasks(plan) == [{}]
        assert plan.warnings == ([tasks.TEMPLATE_WARNING] if saves_seeds else [])
        assert not class_types(plan) & set(tasks.DEADLINE_NODES)


SAVER = {
    "class_type": "MyImageSaver",
    "inputs": {"images": ["4", 0], "path": "renders"},
    "_meta": {"title": "My Image Saver"},
}
OUTPUT_NODES = {"SaveImage", "PreviewImage", "MaskPreview", "ImageCompare", "MyImageSaver"}


def _is_output(class_type: str) -> bool | None:
    """Which node types are outputs, as ComfyUI's OUTPUT_NODE says. It doesn't know UnknownNode."""
    return None if class_type == "UnknownNode" else class_type in OUTPUT_NODES


def _combined_into(output: dict) -> dict:
    """SAVED_SEEDS, beside a Combine Values of two lists into a sampler, which output gets."""
    return workflow(
        **copy.deepcopy(SAVED_SEEDS),
        n6=int_list("7, 8, 9"),
        n8=float_list("5, 6.5"),
        n7=combine(a=["6", 0], b=["8", 0]),
        n4=sampler(seed=["7", 0], cfg=["7", 1]),
        n10=copy.deepcopy(output),
    )


@pytest.mark.parametrize("split", [True, False])
def test_a_combine_values_whose_combinations_reach_a_saver_without_a_prefix_is_refused(split):
    """
    A Combine Values that no Save node uses is replaced with its inputs, which matches its lists
    one to one, so an output node that isn't a preview, such as a custom saver without a file name
    prefix, would get fewer images than a local Run saves.
    """
    with pytest.raises(SubmitError) as raised:
        tasks.plan_tasks(_combined_into(SAVER), split=split, is_output=_is_output)
    assert str(raised.value) == (
        "Combine Values #7 makes combinations for My Image Saver #10, which saves files without a "
        "file name prefix. Deadline Cloud can only make combinations for savers like Save Image. "
        "Connect it to a Save Image node instead."
    )


@pytest.mark.parametrize(
    "output, is_output",
    [
        ({"class_type": "PreviewImage", "inputs": {"images": ["4", 0]}}, _is_output),
        ({"class_type": "MaskPreview", "inputs": {"mask": ["4", 0]}}, _is_output),
        ({"class_type": "ImageCompare", "inputs": {"image_a": ["4", 0]}}, _is_output),
        # A node type this ComfyUI doesn't have, which a local Run can't run.
        ({"class_type": "UnknownNode", "inputs": {"images": ["4", 0]}}, _is_output),
        # Without ComfyUI's output nodes.
        (SAVER, None),
    ],
    ids=["preview", "mask preview", "compare", "unknown", "without ComfyUI"],
)
def test_a_combine_values_whose_combinations_reach_a_preview_is_replaced(output, is_output):
    """A preview only shows its images in ComfyUI, and the job doesn't keep them."""
    plan = tasks.plan_tasks(_combined_into(output), is_output=is_output)
    assert "DeadlineCombineValues" not in class_types(plan)
    assert plan.workflow["4"]["inputs"]["seed"] == ["6", 0]
    assert job_tasks(plan) == [{"seed": "1"}, {"seed": "2"}]


def test_a_value_node_whose_values_arent_known_until_it_runs_is_refused():
    """A widget wired from another node: neither the tasks nor one task without the node can
    hold its values."""
    wired = int_values()
    wired["inputs"]["end"] = ["6", 0]
    with pytest.raises(SubmitError) as raised:
        tasks.plan_tasks(
            workflow(
                n6={"class_type": "PrimitiveInt", "inputs": {"value": 4}},
                n5=wired,
                n3=sampler(seed=["5", 0]),
                n9=save(["3", 0]),
            )
        )
    assert str(raised.value) == (
        "Int Values #5: a field is connected to another node, so Deadline Cloud can't make a task "
        "for each value. Disconnect it, and type the values on the node."
    )


@pytest.mark.parametrize("source", ["text", "create-list"])
def test_a_list_in_a_field_a_value_nodes_mode_hides_is_refused(source):
    """
    ComfyUI runs a node once for each item of a list wired to any of its widgets, even one its
    mode hides, such as values in Range mode, so a local run makes its values once for each item.
    """
    node = int_values()
    node["inputs"]["values"] = ["6", 0]
    listed = text_values("a", "b", "c") if source == "text" else items(3)
    prompt = workflow(n6=listed, n5=node, n3=sampler(seed=["5", 0]), n9=save(["3", 0]))
    assert tasks.name_local_outputs(copy.deepcopy(prompt)) is None
    with pytest.raises(SubmitError) as raised:
        tasks.plan_tasks(prompt)
    assert str(raised.value) == f"Int Values #5: {tasks.CONNECTED_FIELD}"


def test_a_value_in_a_field_a_value_nodes_mode_hides_changes_nothing():
    """ComfyUI runs the node once for a field that isn't a list, which its mode doesn't use."""
    node = int_values()
    node["inputs"]["values"] = ["6", 0]
    plan = tasks.plan_tasks(
        workflow(
            n6={"class_type": "PrimitiveString", "inputs": {"value": "7"}},
            n5=node,
            n3=sampler(seed=["5", 0]),
            n9=save(["3", 0]),
        )
    )
    assert job_tasks(plan) == [{"seed": str(seed)} for seed in range(1, 5)]


def _reusing_chain(kind: str, length: int) -> dict[str, dict]:
    """
    Nodes 10 to 10 + length, each using the one before more than once: through two or all 16
    Combine Values inputs, or through a node that also takes a Combine Values of it.
    """
    nodes: dict[str, dict] = {
        "n5": int_values(1, 2),
        "n6": {"class_type": "PrimitiveInt", "inputs": {"value": 3}},
    }
    nodes["n10"] = combine(a=["5", 0])
    for number in range(11, 11 + length):
        before = [str(number - 1), 0]
        if kind == "paired":
            nodes[f"n{number}_c"] = combine(a=before, b=["6", 0])
            nodes[f"n{number}"] = sampler(seed=before, cfg=[f"{number}_c", 0])
        else:
            count = 2 if kind == "two inputs" else 16
            nodes[f"n{number}"] = combine(**{name: before for name in tasks.COMBINE_NAMES[:count]})
    return nodes


@pytest.mark.parametrize("kind", ["two inputs", "sixteen inputs", "paired"])
def test_a_chain_of_nodes_that_reuse_a_list_is_refused_at_once(kind):
    """
    Its first list is in every run more than once, which can't be split. That's found as soon as a
    node uses a list twice: each node of the chain would otherwise double the lists to count, or
    more, so ComfyUI would wait on queueing a run, and the panel on its plan.
    """
    length = 40
    prompt = workflow(**_reusing_chain(kind, length), n3=sampler(seed=[str(10 + length), 0]))
    prompt["9"] = save(["3", 0])
    assert tasks.name_local_outputs(copy.deepcopy(prompt)) is None
    with pytest.raises(SubmitError) as raised:
        tasks.plan_tasks(prompt)
    assert str(raised.value) == tasks.CANT_SPLIT


@pytest.mark.parametrize("batch_first", [True, False])
def test_a_combine_values_of_single_values_passes_them_on_whatever_the_save_nodes_order(
    batch_first,
):
    """
    A node that takes a whole list makes the job run as one task, and a Combine Values of single
    values that another Save node uses passes them on, whichever Save node comes first.
    """
    batch = {
        "n6": items(3),
        "n7": {"class_type": "ImageListToBatch", "inputs": {"images": ["6", 0]}},
        "n8": save(["7", 0]),
    }
    single = {
        "n11": {"class_type": "PrimitiveInt", "inputs": {"value": 4}},
        "n12": combine(a=["11", 0]),
        "n13": sampler(seed=["12", 0]),
        "n14": save(["13", 0]),
    }
    nodes = {**batch, **single} if batch_first else {**single, **batch}

    def list_io(class_type: str) -> tuple[bool, tuple[bool, ...]]:
        return class_type == "ImageListToBatch", ()

    plan = tasks.plan_tasks(workflow(**nodes), list_io=list_io)
    assert job_tasks(plan) == [{}]
    assert tasks.ONE_TASK_WARNING in plan.warnings
    assert "DeadlineCombineValues" not in class_types(plan)
    assert plan.workflow["13"]["inputs"]["seed"] == ["11", 0]


def test_a_local_run_names_a_list_after_a_field_that_runs():
    """
    The list also goes through a Combine Values into a node that no output node uses, earlier in
    the prompt. The job leaves that branch out, so a local run does too when naming the list.
    """
    prompt = workflow(
        n5=int_values(1, 2),
        n7=combine(a=["5", 0]),
        n8={"class_type": "Thing", "inputs": {"x": ["7", 0]}},
        n3=sampler(seed=["5", 0]),
        n9=save(["3", 0]),
    )
    is_output = {"SaveImage"}.__contains__
    named = tasks.name_local_outputs(copy.deepcopy(prompt), is_output=is_output)
    assert named is not None
    assert prefixes(named, "9") == ["ComfyUI_seed-1", "ComfyUI_seed-2"]
    # The prompt runs as it is: ComfyUI doesn't run the branch.
    assert named["7"] == prompt["7"] and named["8"] == prompt["8"]
    plan = tasks.plan_tasks(copy.deepcopy(prompt), is_output=is_output)
    assert [parameter.name for parameter in plan.parameters] == ["seed"]


def test_value_nodes_that_no_output_node_uses_are_left_out():
    """
    ComfyUI runs only its output nodes and the nodes before them. A value node whose field is
    connected, and a Combine Values output whose input isn't, in a branch that reaches none, don't
    stop a submission: the job leaves them out, with the nodes after them.
    """
    wired = int_values()
    wired["inputs"]["end"] = ["20", 0]
    prompt = workflow(
        n5=int_values(),
        n3=sampler(seed=["5", 0]),
        n9=save(["3", 0]),
        n20={"class_type": "PrimitiveInt", "inputs": {"value": 4}},
        n21=wired,
        n22=combine(a=["21", 0]),
        n23=sampler(seed=["22", 0], cfg=["22", 1]),
        n24={"class_type": "VAEDecode", "inputs": {"samples": ["23", 0]}},
    )
    outputs = {"SaveImage", "PreviewImage"}
    plan = tasks.plan_tasks(copy.deepcopy(prompt), is_output=outputs.__contains__)
    assert job_tasks(plan) == [{"seed": str(seed)} for seed in range(1, 5)]
    assert not {"21", "22", "23", "24"} & plan.workflow.keys()
    assert {"1", "3", "9", "20"} <= plan.workflow.keys()
    # Without ComfyUI's output nodes, any node might be one.
    with pytest.raises(SubmitError, match="Combine Values #22: output b is used"):
        tasks.plan_tasks(prompt)


def _whole_lists(class_type: str):
    return (class_type == "ImageListToBatch", (class_type == "SomePackImageList",))


@pytest.mark.parametrize(
    "nodes",
    [
        # A node that takes a whole list runs once for it, not once per task.
        {
            "n5": items(3),
            "n3": sampler(seed=["5", 0]),
            "n6": {"class_type": "ImageListToBatch", "inputs": {"images": ["3", 0]}},
            "n9": save(["6", 0]),
        },
        # A list from another pack, whose items Deadline Cloud doesn't know.
        {"n5": {"class_type": "SomePackImageList", "inputs": {}}, "n9": save(["5", 0])},
        # A Create List of lists, whose items aren't known until it runs.
        {
            "n6": items(2),
            "n5": create_list(["6", 0], 7),
            "n3": sampler(seed=["5", 0]),
            "n9": save(["3", 0]),
        },
    ],
    ids=["whole list", "unknown list", "list of lists"],
)
def test_lists_that_cant_split_run_as_one_task(nodes):
    plan = tasks.plan_tasks(workflow(**nodes), list_io=_whole_lists)
    assert job_tasks(plan) == [{}]
    assert plan.warnings == [tasks.ONE_TASK_WARNING]
    assert tasks.name_local_outputs(workflow(**nodes), list_io=_whole_lists) is None


def test_a_long_chain_of_nodes_plans_without_recursion():
    chain: dict = {"0": items(2)}
    for number in range(1, 3000):
        chain[str(number)] = {"class_type": "Passthrough", "inputs": {"x": [str(number - 1), 0]}}
    chain["save"] = save(["2999", 0])
    assert len(job_tasks(tasks.plan_tasks(chain))) == 2
    chain["1"] = {"class_type": "EmptyImage", "inputs": {}}
    assert job_tasks(tasks.plan_tasks(chain)) == [{}]


def test_workflows_without_lists_run_once_unchanged():
    plan = tasks.plan_tasks(workflow(n3=sampler(), n9=save(["3", 0])))
    assert (plan.parameters, plan.warnings) == ([], [])
    assert plan.workflow == workflow(n3=sampler(), n9=save(["3", 0]))
    assert tasks.add_task_parameters(TEMPLATE, plan) == TEMPLATE


def _many_lists(count: int) -> dict[str, dict]:
    lists = {f"n{100 + i}": items(2) for i in range(count)}
    fields = {f"field{i}": [str(100 + i), 0] for i in range(count)}
    return workflow(**lists, n3=sampler(**fields), n9=save(["3", 0]))


def _seeds(seeds: dict) -> dict[str, dict]:
    """A workflow with a list into KSampler's seed."""
    return workflow(n5=seeds, n3=sampler(seed=["5", 0]), n9=save(["3", 0]))


def _paired(count: int) -> dict[str, dict]:
    """count seeds matched one to one with two cfgs."""
    return workflow(
        n5=items(count),
        n6=create_list(5.0, 6.5),
        n3=sampler(seed=["5", 0], cfg=["6", 0]),
        n9=save(["3", 0]),
    )


@pytest.mark.parametrize(
    "planned, tasks_at_the_limit",
    [
        # 16 task parameters in a step.
        ((_many_lists(17), _many_lists(16)), 2),
        # 10,000 tasks in a job.
        ((_seeds(items(10_001)), _seeds(items(10_000))), 10_000),
        (
            (
                workflow(
                    n5=int_values(1, 101),
                    n6=float_range(0.0, 9.9, 0.1),
                    n7=combine(a=["5", 0], b=["6", 0]),
                    n3=sampler(seed=["7", 0], cfg=["7", 1]),
                    n9=save(["3", 0]),
                ),
                workflow(
                    n5=int_values(1, 100),
                    n6=float_range(0.0, 9.9, 0.1),
                    n7=combine(a=["5", 0], b=["6", 0]),
                    n3=sampler(seed=["7", 0], cfg=["7", 1]),
                    n9=save(["3", 0]),
                ),
            ),
            10_000,
        ),
        # 1,024 values in a list that isn't a range of whole numbers.
        (
            (
                _seeds(int_list(", ".join(str(number * number) for number in range(1025)))),
                _seeds(int_list(", ".join(str(number * number) for number in range(1024)))),
            ),
            1024,
        ),
        # Paired lists are listed task by task, and OpenJD lists at most 1,024 values.
        ((_paired(1025), _paired(1024)), 1024),
    ],
    ids=["16 lists", "10,000 tasks", "10,000 combinations", "1,024 values", "1,024 pairs"],
)
def test_jobs_over_deadline_clouds_limits_are_refused(planned, tasks_at_the_limit):
    over, at = planned
    with pytest.raises(SubmitError) as raised:
        tasks.plan_tasks(over)
    assert str(raised.value) == (
        "This job is over Deadline Cloud's limits: at most 10,000 tasks and 16 lists, and 1,024 "
        "values in a list. Use fewer values or lists."
    )
    assert len(job_tasks(tasks.plan_tasks(at))) == tasks_at_the_limit


def test_long_lists_are_openjd_range_expressions():
    """OpenJD lists at most 1,024 values, and a range expression holds more."""
    plan = tasks.plan_tasks(_seeds(items(2000)))
    assert definitions(plan) == [{"name": "seed", "type": "INT", "range": "1-2000"}]
    assert len(job_tasks(plan)) == 2000


def test_long_int_ranges_are_openjd_range_expressions():
    """OpenJD lists at most 1,024 values, and a range expression holds more."""
    plan = tasks.plan_tasks(_seeds(int_values(1, 4000, 2)))
    assert definitions(plan) == [{"name": "seed", "type": "INT", "range": "1-3999:2"}]
    assert len(job_tasks(plan)) == 2000


@pytest.mark.parametrize(
    "values, message",
    [
        ("1, 1.5", "Int Values #5: '1.5' isn't a valid value."),
        ("1, 2, 1", "Int Values #5: '1' is repeated."),
        ("", "Int Values #5: Type at least one value."),
    ],
)
def test_invalid_values_say_which_node(values, message):
    with pytest.raises(SubmitError) as raised:
        tasks.plan_tasks(_seeds(int_list(values)))
    assert str(raised.value) == message


def test_values_outside_a_fields_limits_are_tasks_as_a_local_run_runs_them():
    """Each task passes its value through a link, as a local run does, which ComfyUI doesn't check
    against the field's limits."""
    plan = tasks.plan_tasks(_seeds(int_list("-5, 1")))
    assert job_tasks(plan) == [{"seed": "-5"}, {"seed": "1"}]


def test_the_workflows_own_submitter_keys_are_dropped():
    shared = copy.deepcopy(SEEDS_INTO_SAMPLER)
    shared["3"]["_meta"] = {"title": "KSampler", tasks.FILES_META: ["../../etc/passwd"]}
    plan = tasks.plan_tasks(shared)
    assert plan.workflow["3"]["_meta"] == {"title": "KSampler"}
    # The workflow that was planned isn't changed.
    assert "_meta" not in SEEDS_INTO_SAMPLER["5"]


def test_a_template_that_cant_split_runs_one_task_named_like_a_local_run():
    """A template without the task values line, or whose step has task parameters of its own."""
    template = copy.deepcopy(TEMPLATE)
    template["steps"][0]["script"]["embeddedFiles"][0]["data"] = "print('studio')\n"
    assert not tasks.supports_tasks(template)
    template = copy.deepcopy(TEMPLATE)
    template["steps"][0]["parameterSpace"] = {
        "taskParameterDefinitions": [{"name": "Frame", "type": "INT", "range": "1-3"}]
    }
    assert not tasks.supports_tasks(template)
    assert tasks.supports_tasks(TEMPLATE)
    plan = tasks.plan_tasks(SEEDS_INTO_SAMPLER, split=False)
    assert plan.parameters == []
    assert plan.warnings == [tasks.TEMPLATE_WARNING]
    assert tasks.TEMPLATE_WARNING == (
        "This job template can't split lists into tasks, so the job runs as one task. Use the "
        "extension's job template to get a task for each value."
    )
    assert prefixes(plan.workflow, "9") == [f"Seeds_seed-{number}" for number in (1, 2, 3, 4)]


def test_a_template_that_cant_split_runs_value_nodes_as_core_create_lists():
    """Workers don't need the value nodes: the one task's workflow holds their values, named in
    the order it runs them, in Create Lists of Create Lists past 10."""
    plan = tasks.plan_tasks(_seeds(int_values(1, 12)), split=False)
    assert plan.warnings == [tasks.TEMPLATE_WARNING]
    assert not class_types(plan) & set(tasks.DEADLINE_NODES)
    assert create_list_values(plan.workflow, "5") == list(range(1, 13))
    assert prefixes(plan.workflow, "9") == [f"ComfyUI_seed-{seed}" for seed in range(1, 13)]


def test_combine_values_with_a_template_that_cant_split_is_refused():
    """Core nodes can't make its combinations, so the job couldn't run as one task without it."""
    combined = workflow(
        n5=int_values(1, 2),
        n6=float_list("5, 6.5"),
        n7=combine(a=["5", 0], b=["6", 0]),
        n3=sampler(seed=["7", 0], cfg=["7", 1]),
        n9=save(["3", 0]),
    )
    with pytest.raises(SubmitError) as raised:
        tasks.plan_tasks(combined, split=False)
    assert str(raised.value) == (
        "This job template can't split lists into tasks. Use the extension's job template to get "
        "a task for each value."
    )
    # The extension's job template splits it.
    assert len(job_tasks(tasks.plan_tasks(combined))) == 4


def test_task_parameters_are_passed_as_arguments_not_written_into_the_script():
    plan = tasks.plan_tasks(_paired(2))
    template = tasks.add_task_parameters(TEMPLATE, plan)
    step = template["steps"][0]
    assert step["script"]["embeddedFiles"] == TEMPLATE["steps"][0]["script"]["embeddedFiles"]
    assert "seed={{Task.Param.seed}}" in step["script"]["actions"]["onRun"]["args"]
    # The template passed in is left as it was.
    assert "parameterSpace" not in TEMPLATE["steps"][0]


def test_a_local_run_names_files_like_the_jobs_tasks_with_core_nodes():
    """The names are in core Create List nodes, which every ComfyUI the extension supports has."""
    prompt = workflow(
        n5=items(4),
        n6=create_list(5.0, 6.5, 8.0),
        n3=sampler(seed=["5", 0], cfg=["6", 0]),
        n9=save(["3", 0]),
    )
    named = tasks.name_local_outputs(prompt)
    assert named is not None
    assert prefixes(named, "9") == [
        "ComfyUI_seed-1_cfg-1",
        "ComfyUI_seed-2_cfg-2",
        "ComfyUI_seed-3_cfg-3",
        "ComfyUI_seed-4_cfg-3",
    ]
    assert {named[key]["class_type"] for key in named if key not in prompt} == {"CreateList"}
    # Only the Save node's prefix changes.
    assert {key: node for key, node in named.items() if key in prompt and key != "9"} == {
        key: node for key, node in prompt.items() if key != "9"
    }


def test_a_local_run_names_files_with_the_value_nodes_values():
    """As the job's tasks name them: floats with a decimal, in core Create List nodes. The value
    nodes stay, since a local ComfyUI has them."""
    prompt = workflow(
        n5=int_values(1, 4),
        n6=float_list("5, 6.5, 8"),
        n3=sampler(seed=["5", 0], cfg=["6", 0]),
        n9=save(["3", 0]),
    )
    assert job_tasks(tasks.plan_tasks(prompt)) == [
        {"seed": "1", "cfg": "5.0"},
        {"seed": "2", "cfg": "6.5"},
        {"seed": "3", "cfg": "8.0"},
        {"seed": "4", "cfg": "8.0"},
    ]
    named = tasks.name_local_outputs(prompt)
    assert named is not None
    assert prefixes(named, "9") == [
        "ComfyUI_seed-1_cfg-5.0",
        "ComfyUI_seed-2_cfg-6.5",
        "ComfyUI_seed-3_cfg-8.0",
        "ComfyUI_seed-4_cfg-8.0",
    ]
    assert {named[key]["class_type"] for key in named if key not in prompt} == {"CreateList"}
    assert (named["5"], named["6"]) == (prompt["5"], prompt["6"])


def test_a_local_run_doesnt_work_out_values_it_wont_name(monkeypatch):
    """ComfyUI names a local run's outputs while it queues the run, so a list longer than the
    10,000 values a node makes isn't read there, and a longer range isn't made: the run keeps
    ComfyUI's names, and the node says what's wrong when it runs. Submitting refuses both."""
    longer = int_list(", ".join(str(number) for number in range(10_001)))

    def unread(*args: Any) -> None:
        raise AssertionError("A local run worked out values it doesn't name")

    with monkeypatch.context() as patched:
        patched.setattr(tasks, "int_values", unread)
        assert tasks.name_local_outputs(_seeds(longer)) is None
    with monkeypatch.context() as patched:
        patched.setattr(tasks, "format_value", unread)
        with pytest.raises(SubmitError):
            tasks.name_local_outputs(_seeds(int_values(1, 10_001)))
    named = tasks.name_local_outputs(_seeds(int_values(1, 10_000)))
    assert named is not None
    assert len(prefixes(named, "9")) == 10_000
    for workflow_ in (_seeds(longer), _seeds(int_values(1, 10_001))):
        with pytest.raises(SubmitError) as raised:
            tasks.plan_tasks(workflow_)
        assert str(raised.value) == "Int Values #5: More than 10,000 values."


def test_combinations_are_counted_before_any_is_made(monkeypatch):
    """Combine Values multiplies its lists, so a few short lists can make more combinations than
    a local run names or a job runs. Neither makes them to find out: a local run keeps ComfyUI's
    names, and submitting is refused."""
    names = "abcd"
    many = workflow(
        **{f"n{10 + number}": int_values(1, 1000) for number in range(len(names))},
        n7=combine(**{name: [str(10 + number), 0] for number, name in enumerate(names)}),
        n3=sampler(**{f"field_{name}": ["7", number] for number, name in enumerate(names)}),
        n9=save(["3", 0]),
    )

    def made(*args: Any) -> None:
        raise AssertionError("The combinations were made")

    monkeypatch.setattr(tasks, "_runs", made)
    assert tasks.name_local_outputs(many) is None
    for split in (True, False):
        with pytest.raises(SubmitError) as raised:
            tasks.plan_tasks(many, split=split)
        assert str(raised.value) == (tasks.OVER_THE_LIMITS if split else tasks.TEMPLATE_REFUSAL)


def test_a_local_run_names_every_combination_like_the_jobs_tasks():
    prompt = workflow(
        n5=int_values(1, 4),
        n6=float_list("5, 6.5, 8"),
        n7=combine(a=["5", 0], b=["6", 0]),
        n3=sampler(seed=["7", 0], cfg=["7", 1]),
        n9=save(["3", 0]),
    )
    named = tasks.name_local_outputs(prompt)
    assert named is not None
    assert prefixes(named, "9") == [
        f"ComfyUI_seed-{seed}_cfg-{cfg}" for seed in (1, 2, 3, 4) for cfg in ("5.0", "6.5", "8.0")
    ]
    # Only the Save node's prefix changes.
    assert {key: node for key, node in named.items() if key in prompt and key != "9"} == {
        key: node for key, node in prompt.items() if key != "9"
    }


def test_a_local_run_adds_values_to_every_save_node():
    prompt = workflow(
        n5=create_list("a", "b"),
        n6={"class_type": "CLIPTextEncode", "inputs": {"text": ["5", 0], "clip": ["1", 1]}},
        n3=sampler(positive=["6", 0]),
        n9=save(["3", 0], "First"),
        n10={"class_type": "PreviewAny", "inputs": {"source": ["3", 0]}},
        n11=save(["3", 0], "Second"),
    )
    named = tasks.name_local_outputs(prompt)
    assert named is not None
    assert prefixes(named, "9") == ["First_text-1", "First_text-2"]
    assert prefixes(named, "11") == ["Second_text-1", "Second_text-2"]


def test_a_local_run_adds_values_to_a_wired_prefix():
    prompt = workflow(
        n5=items(2),
        n3=sampler(seed=["5", 0]),
        n6={"class_type": "PrimitiveString", "inputs": {"value": "shot"}},
        n9=save(["3", 0], ["6", 0]),
    )
    named = tasks.name_local_outputs(prompt)
    assert named is not None
    assert prefixes(named, "9") == ["<wired>_seed-1", "<wired>_seed-2"]


@pytest.mark.parametrize(
    "prompt",
    [
        workflow(n3=sampler(), n9=save(["3", 0])),
        workflow(
            n5=items(2),
            n3=sampler(seed=["5", 0]),
            n9=save(["3", 0], "A"),
            n20=items(3),
            n4=sampler(seed=["20", 0]),
            n10=save(["4", 0], "Other"),
        ),
        # Combine Values of things that aren't lists runs once, and adds nothing.
        workflow(
            n5={"class_type": "PrimitiveInt", "inputs": {"value": 3}},
            n7=combine(a=["5", 0]),
            n3=sampler(seed=["7", 0]),
            n6={"class_type": "PrimitiveString", "inputs": {"value": "wired"}},
            n9=save(["3", 0], ["6", 0]),
        ),
    ],
    ids=["no lists", "one task", "no lists through combine values"],
)
def test_a_local_run_keeps_comfyuis_names_when_the_job_runs_one_task(prompt):
    assert tasks.name_local_outputs(prompt) is None


def test_a_save_node_no_list_reaches_doesnt_stop_the_split():
    """A local run saves it once, so the job's first task saves it, and the job still runs a task
    per item."""
    prompt = workflow(
        n5=items(3),
        n3=sampler(seed=["5", 0]),
        n9=save(["3", 0], "Varied"),
        n4=sampler(seed=7),
        n10=save(["4", 0], "Still"),
    )
    plan = tasks.plan_tasks(prompt)
    assert len(job_tasks(plan)) == 3
    assert plan.warnings == []
    named = tasks.name_local_outputs(prompt)
    assert named is not None
    assert prefixes(named, "9") == ["Varied_seed-1", "Varied_seed-2", "Varied_seed-3"]
    # Saved once, locally as on the farm, with its own name.
    assert named["10"]["inputs"]["filename_prefix"] == "Still"


# ---------------------------------------------------------------------------------------------
# Outputs that save nothing into ComfyUI's output folder, where the job looks for each task's files


def titled(node: dict, title: str) -> dict:
    """node with the title ComfyUI's API workflow gives it in _meta."""
    return {**node, "_meta": {"title": title}}


def preview(images: list) -> dict:
    return titled({"class_type": "PreviewImage", "inputs": {"images": images}}, "Preview Image")


def video_combine(images: list, save_output: Any) -> dict:
    """VideoHelperSuite's Video Combine, which saves into the temp folder with save_output off."""
    inputs = {"images": images, "filename_prefix": "AnimateDiff", "save_output": save_output}
    return titled({"class_type": "VHS_VideoCombine", "inputs": inputs}, "Video Combine")


def easy_sampler(image_output: str) -> dict:
    """Easy-Use's sampler, which previews or saves what it renders as image_output says."""
    inputs = {"pipe": ["2", 0], "image_output": image_output, "save_prefix": "ComfyUI"}
    return titled({"class_type": "easy kSampler", "inputs": inputs}, "EasyKSampler")


SAVE_IMAGE = titled(save(["3", 0]), "Save Image")
# The output node types, as their OUTPUT_NODE says. MyImageSaver is a custom node the submitter
# knows nothing else about.
OUTPUT_TYPES = {
    "SaveImage",
    "PreviewImage",
    "Preview3D",
    "VHS_VideoCombine",
    "easy kSampler",
    "easy imageRemBg",
    "MyImageSaver",
    "ShowText|pysssss",
    "Show any [Crystools]",
    "Load image with metadata [Crystools]",
    "PreviewAnimation",
}


def _is_output_type(class_type: str) -> bool | None:
    """Which node types are outputs. This ComfyUI doesn't have UnknownNode."""
    return None if class_type == "UnknownNode" else class_type in OUTPUT_TYPES


def unsaved_warning(prompt: dict, split: bool = True) -> str | None:
    plan = tasks.plan_tasks(copy.deepcopy(prompt), split=split, is_output=_is_output_type)
    return tasks.unsaved_outputs_warning(plan, _is_output_type)


def nothing_saved(outputs: str, option: str = "") -> str:
    """The warning, with outputs as in "only output is ..." or "outputs are ..."."""
    return (
        "None of this workflow's outputs save files to ComfyUI's output folder, so the job fails "
        f"after it renders. Its {outputs}. Add a Save node, such as Save Image{option}."
    )


def turn_on(names: str) -> str:
    return f", or turn on the save option of {names}"


@pytest.mark.parametrize(
    "nodes, warning",
    [
        ({"n9": preview(["3", 0])}, nothing_saved("only output is Preview Image #9")),
        (
            {"n9": video_combine(["3", 0], False)},
            nothing_saved(
                "only output is Video Combine #9 (save_output is off)", turn_on("Video Combine #9")
            ),
        ),
        (
            {"n9": easy_sampler("Preview")},
            nothing_saved(
                "only output is EasyKSampler #9 (image_output is Preview)",
                turn_on("EasyKSampler #9"),
            ),
        ),
        (
            {"n9": easy_sampler("Hide")},
            nothing_saved(
                "only output is EasyKSampler #9 (image_output is Hide)", turn_on("EasyKSampler #9")
            ),
        ),
        (
            {"n9": easy_sampler("None")},
            nothing_saved(
                "only output is EasyKSampler #9 (image_output is None)", turn_on("EasyKSampler #9")
            ),
        ),
        (
            {"n9": preview(["3", 0]), "n10": video_combine(["3", 0], False)},
            nothing_saved(
                "outputs are Preview Image #9 and Video Combine #10 (save_output is off)",
                turn_on("Video Combine #10"),
            ),
        ),
        # Custom node packs' outputs that show what they get, and save nothing.
        (
            {"n9": {"class_type": "ShowText|pysssss", "inputs": {"text": ["3", 0]}}},
            nothing_saved("only output is Show Text 🐍 #9"),
        ),
        (
            {
                "n1": titled(
                    {
                        "class_type": "Load image with metadata [Crystools]",
                        "inputs": {"image": "fox.png"},
                    },
                    "🪛 Load image with metadata",
                ),
                "n6": titled(
                    {"class_type": "Show any [Crystools]", "inputs": {"any_value": ["1", 2]}},
                    "🪛 Show any value to console/display",
                ),
            },
            nothing_saved(
                "outputs are 🪛 Load image with metadata #1 and "
                "🪛 Show any value to console/display #6"
            ),
        ),
        # Each of these saves into the output folder, or might.
        ({"n9": SAVE_IMAGE}, None),
        ({"n9": SAVE_IMAGE, "n10": preview(["3", 0])}, None),
        ({"n9": video_combine(["3", 0], True)}, None),
        ({"n9": easy_sampler("Save")}, None),
        # Easy-Use saves into the output folder for every image_output but Hide, Preview and None,
        # even for Hide&Save, Hide/Save and Sender.
        ({"n9": easy_sampler("Hide&Save")}, None),
        (
            {
                "n9": {
                    "class_type": "easy imageRemBg",
                    "inputs": {"images": ["3", 0], "image_output": "Hide/Save", "save_prefix": "C"},
                }
            },
            None,
        ),
        ({"n9": easy_sampler("Sender")}, None),
        # Core Preview 3D saves the 3D model it gets into the output folder, though it's a preview.
        ({"n9": {"class_type": "Preview3D", "inputs": {"model_file": ["3", 0]}}}, None),
        # A save option wired from another node isn't known until the workflow runs.
        (
            {
                "n20": {"class_type": "PrimitiveBoolean", "inputs": {"value": False}},
                "n9": video_combine(["3", 0], ["20", 0]),
            },
            None,
        ),
        # A custom node pack's output node, whose files the submitter can't know.
        (
            {
                "n9": titled(
                    {"class_type": "MyImageSaver", "inputs": {"images": ["3", 0]}}, "Mine"
                ),
                "n10": preview(["3", 0]),
            },
            None,
        ),
        # A node type this ComfyUI doesn't have, which may be an output on the workers.
        (
            {
                "n9": {"class_type": "UnknownNode", "inputs": {"images": ["3", 0]}},
                "n10": preview(["3", 0]),
            },
            None,
        ),
        # A node that names the files it saves runs when an output node uses it, even when it isn't
        # one itself, such as Easy-Use's SaveImageLazy, with a file name prefix or a save prefix.
        (
            {
                "n8": {
                    "class_type": "easy saveImageLazy",
                    "inputs": {"images": ["3", 0], "filename_prefix": "ComfyUI"},
                },
                "n9": preview(["8", 0]),
            },
            None,
        ),
        (
            {
                "n8": {
                    "class_type": "MyLazySaver",
                    "inputs": {"images": ["3", 0], "image_output": "Save", "save_prefix": "C"},
                },
                "n9": preview(["8", 0]),
            },
            None,
        ),
        # Without output nodes ComfyUI doesn't run the workflow, and a local Run says so.
        ({}, None),
    ],
    ids=[
        "preview",
        "video combine, save_output off",
        "easy-use preview",
        "easy-use hide",
        "easy-use none",
        "preview and video combine",
        "show text",
        "crystools load and show",
        "save image",
        "save image and preview",
        "video combine",
        "easy-use save",
        "easy-use hide&save",
        "easy-use hide/save",
        "easy-use sender",
        "preview 3d",
        "wired save option",
        "custom output node",
        "unknown node",
        "saver that isn't an output",
        "save prefix on a node that isn't an output",
        "no outputs",
    ],
)
def test_outputs_that_save_nothing_into_the_output_folder_warn(nodes, warning):
    """
    The job template fails a task that saves no files into ComfyUI's output folder, after it has
    rendered. A preview saves into the temp folder, which the job doesn't keep.
    """
    assert unsaved_warning(workflow(n3=sampler(), **nodes)) == warning


@pytest.mark.parametrize(
    "save_input",
    [
        {"filename_prefix": "Fox"},
        {"save_prefix": "Fox"},
        {"save_output": True},
        {"image_output": "Save"},
    ],
    ids=["filename_prefix", "save_prefix", "save_output", "image_output"],
)
def test_a_node_of_a_type_that_saves_nothing_may_save_with_a_save_input(save_input):
    """As a later version of the type might."""
    inputs = {"images": ["3", 0], "fps": 8.0, **save_input}
    node = {"class_type": "PreviewAnimation", "inputs": inputs}
    assert unsaved_warning(workflow(n3=sampler(), n9=node)) is None


def test_the_warning_that_nothing_saves_says_what_to_do():
    """It says to turn on a save option only for the outputs that have one."""
    assert unsaved_warning(workflow(n3=sampler(), n9=preview(["3", 0]))) == (
        "None of this workflow's outputs save files to ComfyUI's output folder, so the job fails "
        "after it renders. Its only output is Preview Image #9. Add a Save node, such as Save "
        "Image."
    )
    outputs = {
        "n9": preview(["3", 0]),
        "n10": video_combine(["3", 0], False),
        "n11": easy_sampler("Hide"),
    }
    assert unsaved_warning(workflow(n3=sampler(), **outputs)) == (
        "None of this workflow's outputs save files to ComfyUI's output folder, so the job fails "
        "after it renders. Its outputs are Preview Image #9, Video Combine #10 (save_output is "
        "off), and EasyKSampler #11 (image_output is Hide). Add a Save node, such as Save Image, "
        "or turn on the save option of Video Combine #10 and EasyKSampler #11."
    )


def load_base64(image_output: str, data: Any = "/9j/4AAQ") -> dict:
    """Easy-Use's Load Image (Base64), which previews or saves the image it loads."""
    inputs = {"base64_data": data, "image_output": image_output, "save_prefix": "ComfyUI"}
    return titled({"class_type": "easy loadImageBase64", "inputs": inputs}, "Load Image (Base64)")


@pytest.mark.parametrize(
    "nodes, warning",
    [
        (
            {"n4": load_base64("Hide")},
            nothing_saved("only output is Load Image (Base64) #4 (image_output is Hide)"),
        ),
        (
            {
                "n20": {"class_type": "PrimitiveString", "inputs": {"value": "/9j/4AAQ"}},
                "n4": load_base64("Hide", ["20", 0]),
            },
            nothing_saved(
                "only output is Load Image (Base64) #4 (image_output is Hide)",
                turn_on("Load Image (Base64) #4"),
            ),
        ),
        (
            {"n4": load_base64("Preview"), "n9": easy_sampler("Preview")},
            nothing_saved(
                "outputs are Load Image (Base64) #4 (image_output is Preview) and EasyKSampler #9 "
                "(image_output is Preview)",
                turn_on("EasyKSampler #9"),
            ),
        ),
    ],
    ids=["loader", "loader that another node feeds", "loader and sampler"],
)
def test_the_warning_suggests_only_save_options_of_nodes_that_another_node_feeds(nodes, warning):
    """
    A node whose inputs are all values, such as a loader, would save an input with its save
    option on, not what the job renders. It's still named.
    """
    assert unsaved_warning(workflow(n3=sampler(), **nodes)) == warning


@pytest.mark.parametrize(
    "node, name",
    [
        (titled(preview(["3", 0]), "Enhanced"), "Enhanced #9 (Preview Image)"),
        ({"class_type": "PreviewImage", "inputs": {"images": ["3", 0]}}, "Preview Image #9"),
        (
            titled(
                {"class_type": "PreviewAnimation", "inputs": {"images": ["3", 0], "fps": 8.0}},
                "Preview Animation 16x768x768",
            ),
            "Preview Animation 16x768x768 #9 (Preview Animation)",
        ),
        # A save option is the reason given for a renamed node.
        (titled(video_combine(["3", 0], False), "Final"), "Final #9 (save_output is off)"),
    ],
    ids=["renamed preview", "untitled preview", "renamed custom preview", "renamed video combine"],
)
def test_the_warning_that_nothing_saves_gives_a_renamed_previews_type(node, name):
    """So the warning says why it names a node the workflow renamed."""
    warning = unsaved_warning(workflow(n3=sampler(), n9=node))
    assert warning is not None
    assert f" Its only output is {name}. " in warning


def test_the_nodes_the_submitter_adds_save_nothing():
    """
    In a job of one task, a list is a core Create List, which a ComfyUI that doesn't have it may
    otherwise count as an output that saves.
    """
    prompt = workflow(n5=int_list("1, 2"), n3=sampler(seed=["5", 0]), n9=preview(["3", 0]))

    def without_create_list(class_type: str) -> bool | None:
        return None if class_type == "CreateList" else _is_output_type(class_type)

    plan = tasks.plan_tasks(copy.deepcopy(prompt), split=False, is_output=without_create_list)
    assert "CreateList" in class_types(plan)
    warning = nothing_saved("only output is Preview Image #9")
    assert tasks.unsaved_outputs_warning(plan, without_create_list) == warning


def test_the_warning_that_nothing_saves_names_at_most_5_outputs():
    previews = {f"n{number}": preview(["3", 0]) for number in range(10, 17)}
    assert unsaved_warning(workflow(n3=sampler(), **previews)) == nothing_saved(
        "outputs are Preview Image #10, Preview Image #11, Preview Image #12, Preview Image #13, "
        "Preview Image #14, and 2 more"
    )


def test_the_warning_that_nothing_saves_names_outputs_on_one_line():
    node = titled(preview(["3", 0]), "Faces\nbefore")
    assert unsaved_warning(workflow(n3=sampler(), n9=node)) == nothing_saved(
        "only output is Faces before #9 (Preview Image)"
    )


def test_tasks_whose_outputs_save_nothing_warn_as_one_task_does():
    """
    Each task runs the same outputs, so every task fails. The extension's value nodes aren't
    outputs, even in a ComfyUI that couldn't load them.
    """
    prompt = workflow(
        n5=int_list("1, 2"), n3=sampler(seed=["5", 0]), n9=video_combine(["3", 0], False)
    )
    plan = tasks.plan_tasks(copy.deepcopy(prompt), is_output=_is_output_type)
    assert job_tasks(plan) == [{"seed": "1"}, {"seed": "2"}]
    assert "DeadlineIntValues" in class_types(plan)

    def without_the_value_nodes(class_type: str) -> bool | None:
        return None if class_type in tasks.DEADLINE_NODES else _is_output_type(class_type)

    warning = nothing_saved(
        "only output is Video Combine #9 (save_output is off)", turn_on("Video Combine #9")
    )
    assert tasks.unsaved_outputs_warning(plan, _is_output_type) == warning
    assert tasks.unsaved_outputs_warning(plan, without_the_value_nodes) == warning


# A list into a Video Combine with save_output off, and a Save Image that no list reaches, which
# saves once: only the job's first task saves it.
SAVED_ONCE = workflow(
    n5=int_list("1, 2"),
    n3=sampler(seed=["5", 0]),
    n9=video_combine(["3", 0], False),
    n4=sampler(seed=7),
    n10=titled(save(["4", 0], "Still"), "Save Image"),
)


def test_tasks_that_save_only_in_the_first_task_warn():
    """The job's other tasks skip a Save node that no list reaches, and save nothing."""
    assert unsaved_warning(SAVED_ONCE) == (
        "Only the job's first task saves files to ComfyUI's output folder, since no list reaches "
        "Save Image #10. The other tasks fail after they render. Their only output is Video "
        "Combine #9 (save_output is off). Connect a list to a Save node, or turn on the save "
        "option of Video Combine #9."
    )


@pytest.mark.parametrize(
    "changed, split",
    [
        ({}, False),
        ({"n5": int_list("1")}, True),
        ({"n9": video_combine(["3", 0], True)}, True),
    ],
    ids=["one task", "one value", "video combine"],
)
def test_tasks_that_all_save_dont_warn(changed, split):
    """
    A job of one task runs the Save node that no list reaches, and so does the first task of a
    list of one value.
    """
    prompt = {**SAVED_ONCE, **{key.lstrip("n"): node for key, node in changed.items()}}
    assert unsaved_warning(prompt, split=split) is None
