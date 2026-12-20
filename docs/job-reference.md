# Job reference

This page describes the job that the extension submits, for pipeline TDs and anyone who sets up the
queue and fleets.

- [What happens when you submit](#what-happens-when-you-submit)
- [The job template](#the-job-template)
- [Workers](#workers)
- [Job parameters](#job-parameters)
- [Timeouts](#timeouts)
- [The task's log](#the-tasks-log)
- [Workflows with lists](#workflows-with-lists)
- [Host requirements](#host-requirements)
- [The job bundle](#the-job-bundle)

## What happens when you submit

1. The extension converts the open workflow to API format, the same as
   **Workflow > Export (API)**.
2. It creates a [job bundle](#the-job-bundle) with a copy of the job template, with a task
   parameter for each of the workflow's [lists](#workflows-with-lists), the workflow, and the
   models and custom node packs it attaches.
3. It submits the job bundle with the Deadline Cloud library, with the job's
   [parameters](#job-parameters) filled in. The library uploads the [attachments](attachments.md)
   and creates the job.
4. It deletes the job bundle once the job is created.

The library runs in a separate process. See
[What the installer installs](installation.md#what-the-installer-installs).

## The job template

The extension includes one job template, `comfy_cli_job_template.yaml` in
`src/deadline/comfyui_submitter/`, written in
[Open Job Description](https://github.com/OpenJobDescription/openjd-specifications/wiki). To submit
your studio's own version instead, see [Custom job templates](configuration.md#custom-job-templates).

- Its job environment, `ComfyUIServer`, starts ComfyUI in the background with `comfy launch`, once
  for each session, with the attached models, custom nodes and input files. It installs the
  attached custom node packs' requirements first. ComfyUI reads the input files from the
  **Input Directory**. A job that splits a [Load Image (from Folder)](tasks.md) into tasks reads
  them from a folder in the session instead, with a hard link to, or a copy of, each input file
  the workflow names, so the job never writes into the input folder, even when it's on shared
  storage.
- Its step, `RunWorkflow`, runs the workflow with `comfy run`, in one task, or in a task for each
  value, or each combination of values, of its [lists](#workflows-with-lists). Each task checks
  that the workflow saved at least one file in the **Output Directory**.

## Workers

- **Linux workers on service-managed fleets** get Python, ComfyUI and comfy-cli from the `comfy`
  conda package, through the queue's conda queue environment, so the workers' own Python version
  doesn't matter. Deadline Cloud publishes the `comfy` package for Linux only, to the
  `deadline-cloud-v2` channel.
- **Other Linux and macOS workers**, such as those of a
  [customer-managed fleet](https://docs.aws.amazon.com/deadline-cloud/latest/userguide/manage-cmf.html),
  run the job with a ComfyUI that you provide. They need `bash`, `curl`, and ComfyUI with
  comfy-cli 1.22 or later, with `comfy` and the Python that ComfyUI runs with (`python`) on the
  `PATH`, and `COMFYUI_LOCATION` set to the ComfyUI folder. Install these on the workers, or set
  them up with a queue environment. A conda queue environment installs the job's
  **Conda Packages**, `comfy` by default, on these workers too, so use a queue without one, or
  channels with a `comfy` package built for them. You can build the `comfy` package from the
  [`conda_recipes/comfy`](https://github.com/aws-deadline/deadline-cloud-samples/tree/mainline/conda_recipes/comfy)
  sample. Set its ComfyUI version to 0.45 or later, as its
  [Changing versions](https://github.com/aws-deadline/deadline-cloud-samples/blob/mainline/conda_recipes/comfy/README.md#changing-versions)
  describes.
- **Windows workers** can't run the job yet.

## Job parameters

The job's name, description, priority and other settings come from the panel. See
[Job name](panel.md#job-name) and [Job Properties](panel.md#job-properties). The extension fills
in these job parameters:

| Parameter | Value | In the panel | In a [custom template](configuration.md#custom-job-templates) |
|---|---|---|---|
| `WorkflowFile` | The API-format workflow in the job bundle | No | Required |
| `OutputDir` | ComfyUI's output directory | **Job Properties > Output Directory** | Optional. Without it, outputs aren't returned. |
| `InputDir` | ComfyUI's input directory, so load nodes on the worker find the attached input files | No | Optional. Without it, input files aren't mapped on the worker. |
| `ModelDirectory` | A staged model folder when original model folders cannot be mapped | No | Without it, models aren't attached. Older templates use this folder to load the staged models. |
| `ComfyModelRoot0`, … | Original model folders, mapped by Deadline Cloud to their worker locations | No | Generated for templates supporting `COMFYUI_MODEL_ROOTS`; only the selected model files are attached. |
| `CustomNodesDirectory` | The job bundle's folder of attached custom node packs, when the job attaches any | No | Without it, custom nodes aren't attached. The template has to add that folder to ComfyUI's `custom_nodes` paths. |
| `CondaPackages` | A `comfy` package no newer than your ComfyUI's release, such as `comfy<0.47`. See [Conda Packages](panel.md#conda-packages). | **Job submission settings** | Limited to your ComfyUI's release only when its default is `comfy` |
| `CondaChannels` | See [Conda channels](configuration.md#conda-channels) | **Job submission settings** | A queue environment parameter, not the template's |
| `ServerStartTimeout`, `WorkflowTimeout` | The template's defaults | **Advanced settings > Timeouts** | Shown under **Timeouts** when the template defines them |

What you change in the panel wins. The panel can't change `WorkflowFile`, or the template's
hidden paths: `InputDir`, `ModelDirectory` and `CustomNodesDirectory`.

The template's other parameters are hidden and keep their defaults. See
[Custom job templates](configuration.md#custom-job-templates).

The supplied template attaches models from their original file paths, so the persistent
job-attachments hash cache can reuse hashes across submissions and workflows. It adds hidden
PATH parameters for the folders those models are loaded from. The worker uses their mapped
locations in ComfyUI's extra model paths configuration. Moving a model or changing its
modification time can require hashing it again.

When models are attached from where they are (the supplied template), other model folder types
that are registered on this machine at or inside one of those folders are mapped to the same place
under its mapped location, with no parameter of their own. For example, Impact Subpack's
`ultralytics_bbox` is the `bbox` folder inside `ultralytics`: when a model is attached from
`ultralytics`, `COMFYUI_MODEL_ROOTS` also maps `ultralytics_bbox` to a variable such as
`COMFYUI_MODEL_ROOT_0_1: '{{Param.ComfyModelRoot0}}/bbox'`. A variable name that the template
already uses keeps its value, and the folder takes the next free number. When there's no room in
`COMFYUI_MODEL_ROOTS` for every folder type, the ones whose folder holds an attached model are kept
first. A custom template that supports `COMFYUI_MODEL_ROOTS` needs no change for this.

Older custom templates retain the staged `ModelDirectory` layout. Staging is also used when
the source file's layout does not match its logical model name, adding the folder parameters
would exceed the template's parameter limit, or the list of attached model folders would exceed
OpenJD's 2048 characters. Staged models are mapped only for the folder types they're found in,
not for the folder types registered inside those folders. Such submissions can still rehash
unchanged models.

## Timeouts

| Parameter | Default | Allowed |
|---|---|---|
| **Server Start Timeout** | 10 minutes (600 seconds) | 30 seconds to 2 hours |
| **Workflow Timeout** | 6 hours (21600 seconds) | 1 minute to 23 hours |

`comfy run` also waits up to **Workflow Timeout** for ComfyUI to report progress, since loading a
large model can take minutes without any. Raise it for long video workflows.

A task that fails with the Workflow Timeout was still running the workflow, or one of its nodes
had hung. Its `comfy:` lines show which: the workflow's progress, node by node, either goes on
until the timeout, or stops. A longer timeout helps only a workflow that's slow. See
[Task failures](troubleshooting.md#task-failures).

ComfyUI runs workflows in one thread, its prompt worker. When a node ends that thread with an
error that ComfyUI doesn't catch, such as `SystemExit`, ComfyUI still answers, but runs nothing
more, and the task would wait out the Workflow Timeout. So the job adds a custom node that stops
ComfyUI when that happens: `deadline_prompt_worker_watch.py`, in the `custom_nodes` folder of
ComfyUI's base directory in the session. The task then fails within seconds, with "Lost
connection to ComfyUI server", and its `comfyui:` lines show `[Deadline Cloud] ComfyUI's prompt
worker stopped, so ComfyUI stops too:` and the traceback. The session's end then says "ComfyUI had
already stopped." With `--disable-all-custom-nodes` in **Extra ComfyUI Arguments**, the job names
the custom node in `--whitelist-custom-nodes`, with the custom nodes that you list there, so none
of the names you list can start with `-`.

The custom node doesn't stop ComfyUI, and the task waits for the Workflow Timeout as before:

- in a job from a [custom job template](configuration.md#custom-job-templates) whose server
  environment doesn't pass it to its Enter script, such as one made from an older version of the
  extension's template;
- on a ComfyUI build with a custom node policy in allowlist mode (`app/governance.py`), which
  refuses it unless the policy lists its digest, and logs "Custom node pack
  'deadline_prompt_worker_watch.py' is not permitted by your organization's policy." Its digest
  changes whenever the custom node does, with a new version of the extension;
- on a ComfyUI whose `main.py` has no `prompt_worker` function. The session's start then shows
  `[Deadline Cloud] ComfyUI's main module has no prompt_worker function, …`.

## The task's log

The session's log in Deadline Cloud monitor shows each task's log as the task runs:

- Lines that start with `comfy:` are from the job's scripts and from comfy-cli. `comfy run` prints
  each of its events, such as the workflow's progress, as one line of JSON.
- Lines that start with `comfyui:` are ComfyUI's own log: what ComfyUI and the custom node packs
  print, such as `got prompt`, a node's error and its traceback, or a warning. A workflow can
  succeed with warnings, such as `Lora "…" not found, skipping.` from rgthree's
  **Power Lora Loader**, or `warning, embedding:… does not exist, ignoring`. See
  [A task succeeds, but its outputs aren't what you expect](troubleshooting.md#a-task-succeeds-but-its-outputs-arent-what-you-expect).

Each line of ComfyUI's log shows where it was logged:

- The `ComfyUIServer` environment's start shows what ComfyUI printed as it started, such as the
  custom node packs' start-up messages and `Import times for custom nodes:`. When ComfyUI stops
  before it's ready, as when it or a custom node raises an error as it starts, the log shows above
  the environment's error.
- Each task shows what ComfyUI logged since the last task, as ComfyUI logs it, and the rest when
  the task ends, such as `Prompt executed in … seconds`. A task that fails, times out or is
  canceled shows it too, above its error.
- The environment's end shows the rest, before it stops ComfyUI. Once ComfyUI is stopped, it shows
  what ComfyUI logged as it stopped, then removes the log file from the ComfyUI folder.

Each of these saves how far it showed the log, and the next one shows what came after. When one
is killed before it saves its place, such as a canceled task that doesn't stop in time, the next
one shows those lines again: lines can repeat, but none are skipped.

ComfyUI holds what a custom node prints with `print()` until it next logs an info or a warning
line, or until about 8 KB of it builds up. ComfyUI runs with `--log-stdout`, so that each of those
lines writes out what was printed before it: a custom node's message shows with ComfyUI's next log
line, which can come some time after the node printed it.

Each of these shows at most ComfyUI's first 1 MiB of log, then its last 256 KiB, and a line that
says how much it left out between them. A line longer than 64 KiB is cut. Terminal colors are taken
out. A progress bar shows once for each run of its redraws, as it last looked. A bar's last redraw
reaches the log only when ComfyUI next writes to the same output, so a bar can show as it looked
just before it ended, such as at 95%, and its last state can show later, on a line of its own, or
not at all.

The job's log holds ComfyUI's console output, including whatever custom node packs print, which
anyone with access to the queue's logs can read, so packs shouldn't print secrets. Showing the log
never changes whether a task succeeds.

## Workflows with lists

To run a workflow with different seeds, cfg values, prompts or other values, add the extension's
**Int Values**, **Float Values** or **Text Values** node, and connect it to the field to vary, such
as KSampler's **seed**. Locally, **Run** renders every value, as ComfyUI does with any list. On
Deadline Cloud, each value runs as its own task in the job's `RunWorkflow` step, and tasks run in
parallel on as many workers as the queue's fleets provide. The items of a **Create List** and the
images in a **Load Image (from Folder)** folder run as tasks the same way.

- To render every combination of two or more lists, such as every seed with every cfg value,
  connect them through **Combine Values**. Without it, lists that meet are matched one to one,
  first with first, as ComfyUI matches them locally, and a shorter list repeats its last value.
  The panel and the quick submit popover warn when lists are matched this way, but you can still
  submit.
- Each task adds its values to every Save node's file name prefix, so tasks don't overwrite each
  other: `ComfyUI_seed-1_cfg-6.5_00001_.png`. A local **Run** uses the same names.
- Workers don't need the value nodes or Combine Values: the task script replaces each value node
  with a core Create List of the task's value, connects the fields after Combine Values to what its
  inputs then are, and the job doesn't attach this extension as a custom node pack.
- A job has up to 16 lists and 10,000 tasks.
- When the lists can't be split into tasks that render what a local **Run** does, such as lists in
  branches that never meet, the job runs them in one task, and the panel warns about it. A
  **Combine Values** that a Save node uses can't run in one task, so the panel refuses the
  workflow then.

See [Run lists as tasks](tasks.md) for each node, examples, output file names and troubleshooting.

## Host requirements

The panel's **Advanced settings > Host requirements** sets the job's
[host requirements](https://docs.aws.amazon.com/deadline-cloud/latest/developerguide/host-requirements-overview.html).
It starts from the job template's. The extension's template sets none, so the job can run on any
worker in the queue's fleets unless you set some.

- Changing a field replaces the template's host requirements with what's in the form.
  **Reset all to defaults** goes back to the template's.
- Clearing every field lets any worker run the job.
- The form starts from the template's first step, and what you set applies to every step of the
  job.

Ask for workers with a GPU. A starting point is a minimum of 1 for **GPUs**, and a
**GPU memory (GiB)** minimum that fits the workflow's models. Start with system RAM at least twice
the GPU memory; larger workflows may need more. With no host requirements, a task can
land on a worker without a GPU, or on one that [can't run the job](#workers), such as a Windows
worker. When the queue's fleets have other workers too, also choose the **Operating system** of the
workers that have ComfyUI, such as **linux** for the `comfy` conda package.

Large models need a bigger worker: a video model with a large text encoder can run out of memory
or take hours on a 16 GiB GPU. For those workflows, ask for at least 24 GiB of GPU memory and
64 GiB of memory. See
[Use a GPU accelerator](https://docs.aws.amazon.com/deadline-cloud/latest/userguide/smf-gpu.html)
for the GPU instances.

The fields set the standard OpenJD
[amount](https://github.com/OpenJobDescription/openjd-specifications/wiki/2023-09-Template-Schemas#3311-amountcapabilityname)
and
[attribute](https://github.com/OpenJobDescription/openjd-specifications/wiki/2023-09-Template-Schemas#3321-attributecapabilityname)
capabilities, such as `amount.worker.gpu` for **GPUs**, and **Custom host requirements** adds your
own. **Memory (GiB)** and **GPU memory (GiB)** are sent in MiB.

## The job bundle

Each submission's
[job bundle](https://docs.aws.amazon.com/deadline-cloud/latest/developerguide/build-job-bundle.html)
is a folder in `deadline_submissions` in ComfyUI's user directory, which is `ComfyUI/user` by
default. The user directory moves with ComfyUI's `--user-directory` or `--base-directory` options,
and Comfy Desktop keeps it in its own location. The bundle's folder is named
`<UTC date and time>_<workflow name>`, such as `20261203T101500123456Z_my_workflow`, and holds:

| File | Contents |
|---|---|
| `template.yaml` | The job template, with the description and host requirements you set, and a task parameter for each of the workflow's [lists](#workflows-with-lists) |
| `<workflow name>_api.json` | The workflow in API format, with its values [as your ComfyUI reads them](#the-workflows-values) |
| `asset_references.yaml` | The files the job attaches |
| `local_models/` | Staged models, when the template cannot map their original folders |
| `local_nodes/` | The attached custom node packs |

Models attached from their original paths remain outside the bundle. Keep those files available
until the bundle is submitted.

The bundle is deleted once its job is created, or when you cancel. A failed submission's bundle is
kept, so you can look into it, and deleted once it's a day old, the next time ComfyUI starts or you
submit. For who can read a bundle, see
[Job bundles and the config file](security.md#job-bundles-and-the-config-file).

### The workflow's values

When ComfyUI runs a workflow, it converts a value of another type for an `INT`, `FLOAT`, `STRING`
or `BOOLEAN` input, such as `0` for a `BOOLEAN`, which it reads as false. For a `BOOLEAN`, any text
that isn't empty reads as true, including `"false"`, as it does in a local **Run**. A workflow can
hold such values when a node's inputs changed after it was saved. The workers' `comfy run` checks
each value's type before it runs the workflow, and refuses most of them. So
`<workflow name>_api.json` holds each one as your ComfyUI converts it, and your saved workflow isn't
changed.

The extension reads the inputs' types from your ComfyUI and its custom nodes. The values of nodes
that your ComfyUI doesn't have, and the values that it refuses, are left as they are.
