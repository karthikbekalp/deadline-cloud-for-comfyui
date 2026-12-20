# Configuration

Most artists don't need to configure anything: the panel's settings cover the job. This page is
for pipeline TDs who set up the extension for a studio.

- [The config file](#the-config-file)
- [Environment variables](#environment-variables)
- [Conda channels](#conda-channels)
- [Custom job templates](#custom-job-templates)

## The config file

The extension reads `deadline_cloud_submitter.json` in its own folder:

| Installation | Config file |
|---|---|
| Deadline Cloud submitter installer | In the extension's folder in the installer's installation folder, next to its `dependencies` folder. Create it if you need it. |
| From source | `ComfyUI/custom_nodes/deadline-cloud-for-comfyui/deadline_cloud_submitter.json`, which the setup script writes |

It's a JSON object with these keys, both optional:

| Key | Description |
|---|---|
| `deadline_cli` | The Deadline Cloud CLI executable to run, when the extension uses the CLI. A relative path is relative to the config file's folder. |
| `conda_channels` | The **Conda Channels** to use for every job instead of the queue's. See [Conda channels](#conda-channels). |

For example:

```json
{
  "deadline_cli": ".deadline-cli/bin/deadline",
  "conda_channels": "s3://amzn-s3-demo-bucket/conda conda-forge"
}
```

## Environment variables

These override the config file. Set them in the environment that starts ComfyUI.

| Environment variable | Default | Description |
|---|---|---|
| `COMFYUI_DEADLINE_CLI` | `deadline_cli` in the config file, then `deadline` on the `PATH` | The Deadline Cloud CLI executable, when the extension uses the CLI. |
| `COMFYUI_DEADLINE_PYTHON` | The CLI's own Python | The Python that runs the Deadline Cloud library, when the extension uses the CLI. It needs the `deadline` package. |
| `COMFYUI_DEADLINE_CONDA_CHANNELS` | `conda_channels` in the config file | The **Conda Channels** to use for every job. |
| `COMFYUI_DEADLINE_CONFIG` | `deadline_cloud_submitter.json` in the extension's folder | Another config file to read. |
| `COMFYUI_DEADLINE_JOB_TEMPLATE` | The extension's job template | A job template file, YAML or JSON, to submit instead. See [Custom job templates](#custom-job-templates). |

The extension uses the CLI only in a [source installation](installation.md#installing-from-source),
or [when the installer needs it](installation.md#when-the-installer-needs-the-deadline-cloud-cli).

## Conda channels

By default, jobs use the queue's own **Conda Channels**, plus `deadline-cloud-v2` just before
`deadline-cloud` when the queue's channels list `deadline-cloud` and not `deadline-cloud-v2`, the
channel with the [`comfy` package](job-reference.md#workers). The panel shows the value under
**Job submission settings**. To host your own channel, see
[Create a conda channel using S3](https://docs.aws.amazon.com/deadline-cloud/latest/developerguide/configure-jobs-s3-channel.html).

Channels that you configure, with `conda_channels`, `COMFYUI_DEADLINE_CONDA_CHANNELS` or the setup
script's `--conda-channels`, are used as you give them, without `deadline-cloud-v2` added, and the
`comfy` package has to be in one of them. So are channels that an artist types in the panel.

For the **Conda Packages** that jobs install, see [Conda Packages](panel.md#conda-packages).

## Custom job templates

Set `COMFYUI_DEADLINE_JOB_TEMPLATE` to submit your studio's own job template instead of the
extension's, such as a copy of
[`comfy_cli_job_template.yaml`](../src/deadline/comfyui_submitter/comfy_cli_job_template.yaml)
with other defaults. For the template format, see
[Open Job Description](https://github.com/OpenJobDescription/openjd-specifications/wiki) and
[Job template elements](https://docs.aws.amazon.com/deadline-cloud/latest/developerguide/build-job-bundle-template.html).
The extension fills in a parameter only when the template defines it. For what each parameter
needs in a custom template, see [Job parameters](job-reference.md#job-parameters).

The extension's template also has these hidden parameters, which a custom template can give other
defaults:

- `ExtraModelPathsConfig`: a path, on the worker, to an
  [`extra_model_paths.yaml`](https://docs.comfy.org/development/core-concepts/models) file, such as
  for models on shared storage.
- `AttachCustomNodes`: see
  [Custom nodes that the workers already have](attachments.md#custom-nodes-that-the-workers-already-have).
- `ComfyUIArgs`: extra command line arguments for the ComfyUI server, such as `--lowvram`. Options
  that enable CORS or TLS, serve or download another front end, move the user or temp directory or
  the database, add an extra model paths file, or enable ComfyUI-Manager are refused, and so is a
  custom node name in `--whitelist-custom-nodes` that starts with `-`.

The panel shows the template's other visible parameters under
**Advanced settings > Job parameters**, and its host requirements under
**Advanced settings > Host requirements**.

A workflow's [lists](tasks.md) run as tasks only when a step's task script has the extension's
`TASK_VALUES = {}` line, on a line of its own, and that step has no task parameters of its own.
The extension adds a task parameter for each list to that step, and passes each task's values to
its script as `NAME=VALUE` arguments, so base the step on the extension's `RunWorkflow`. Otherwise
the lists run whole, in one task, or in each task of a step with task parameters of its own, and
the panel warns about it. A workflow with a **Combine Values** that a Save node uses can't be
submitted with such a template. See
[When the job runs as one task](tasks.md#when-the-job-runs-as-one-task).
