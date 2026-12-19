# Attachments

The submitter finds the input files, models and custom node packs the workflow uses, and
attaches them to the job as
[job attachments](https://docs.aws.amazon.com/deadline-cloud/latest/userguide/storage-job-attachments.html)
from this machine. The job doesn't download models or custom nodes from the internet. Anyone who
can use the queue can read them: see [What the job shares](security.md#what-the-job-shares).

Check and change what the job attaches under
[Advanced settings > Attachments](panel.md#attachments) in the panel. For the panel's warnings
about what it can't attach, see
[Troubleshooting](troubleshooting.md#warnings-about-models-or-custom-nodes).

- [Input files](#input-files)
- [Outputs](#outputs)
- [Models](#models)
- [Custom nodes](#custom-nodes)
  - [What's left out of a pack](#whats-left-out-of-a-pack)
  - [requirements.txt](#requirementstxt)
  - [Custom nodes that the workers already have](#custom-nodes-that-the-workers-already-have)

## Input files

The submitter reads only the inputs that ComfyUI's node definitions mark as files, such as
**Load Image**'s image, **Load Video**'s file and **Load Audio**'s audio, and the folder that a
folder loader reads, such as **Load Image (from Folder)**. It attaches the files they name in
ComfyUI's input directory, or, with `[output]` or `[temp]`, in its output or temp directory. Text
in other inputs, such as a prompt, never attaches a file.

- A folder loader's folder is attached as the files in it. A folder with more than 10,000 files
  isn't attached, and neither is any folder once the workflow's folders hold more than 50,000
  entries in all. Add such a folder yourself with **Add folder…** if the job needs it.
- An absolute path, or a link that leads out of ComfyUI's input, output and temp folders, isn't
  attached. Attach it yourself with **Add files…** or **Add folder…**.
- Every input path the job attaches has to exist: a missing one stops the submission.

On the worker,
[path mapping](https://docs.aws.amazon.com/deadline-cloud/latest/developerguide/storage-profiles-and-path-mapping.html)
points the job's [`InputDir`](job-reference.md#job-parameters) at the attached files, so load nodes
find them by the names in the workflow.

The job bundle lists the attached files in `asset_references.yaml`. See
[The job bundle](job-reference.md#the-job-bundle).

## Outputs

ComfyUI on the worker writes the outputs of the workflow's Save nodes to the job's
**Output Directory**, ComfyUI's output directory unless you change it, and they're returned
through job attachments.
[Download them](https://docs.aws.amazon.com/deadline-cloud/latest/userguide/download-finished-output.html)
to that folder.

Previews aren't returned: ComfyUI saves them in its temp folder. A task whose workflow saves no
files into the output folder fails after it renders, and the panel warns when it can tell. See
[A warning that nothing saves files](troubleshooting.md#a-warning-that-nothing-saves-files).

## Models

The submitter finds each model file the workflow loads in ComfyUI's model folders, the way ComfyUI
would, and attaches it from where it is. On the worker, ComfyUI finds it in the same type of model
folder (`checkpoints`, `loras` and so on), and loads each model by the name already in the
workflow. An older custom job template instead gets a copy of each model in the job bundle, under
its [`ModelDirectory`](job-reference.md#job-parameters). On Windows, where ComfyUI names a model in
a subfolder with `\`, such as `SD1.5\model.safetensors`, the job's copy of the workflow names it
with `/`, as the workers do: `SD1.5/model.safetensors`. Your saved workflow isn't changed.

When models are attached from where they are (the supplied template), a type of model folder that
a custom node pack registers inside an attached model folder is in the same place on the worker.
Impact Subpack, for example, lists its detector models from `ultralytics_bbox`, the `bbox` folder
inside `ultralytics`, and loads them through `ultralytics`, so the job attaches
`ultralytics/bbox/face_yolov8m.pt`. On the worker, `ultralytics_bbox` is the attached `ultralytics`
folder's `bbox`, and the node lists `bbox/face_yolov8m.pt` as it does here. Only the model files the
workflow names are attached, not the rest of those folders.

Staged models don't get those folder types, so a node that lists its models from one of them finds
none on the worker. Models are staged for an older custom template, when there are more model
folders than the template has room for, and when a model's file isn't spelled the way the workflow
names it. On Windows, for example, Impact Subpack names a model `bbox/face_yolov8m.pt` even when its
folder is `models\ultralytics\BBox`. Rename the folder `bbox` to attach the model from where it is.

The workflow loads each model that a node's inputs name, including a name inside an input that
holds several values, such as each LoRA in rgthree's **Power Lora Loader**. A LoRA that's switched
off there isn't loaded, so it isn't attached and gets no warning. A URL that a node downloads a
model from isn't attached and gets no warning: the node downloads it on the worker. A prompt isn't
a model name either, even when it ends with one.

A model that isn't in ComfyUI's model folders on this machine isn't attached, and the job fails
unless the workers already have it. Workers can have models on shared storage through a
[custom job template](configuration.md#custom-job-templates) that sets `ExtraModelPathsConfig`.

## Custom nodes

The submitter attaches the custom node pack of every custom node the workflow runs, however it was
installed: from the Comfy Registry, a git checkout or your studio's own. It takes each pack from
the folder ComfyUI loaded it from, and places it in the job bundle under the job's
[`CustomNodesDirectory`](job-reference.md#job-parameters). A single-file custom node is attached as
its one `.py` file.

On the worker, ComfyUI loads the packs from where they're mapped, and the job installs each pack's
`requirements.txt` into a virtual environment layered on the conda environment. pip can't replace
the conda environment's packages, such as `torch`, but a pack's own code, and any package pip
builds from source, runs as the job's user and can write wherever that user can.

- A pack whose files can't be found on this machine isn't attached.
- This extension isn't attached for its Int Values, Float Values, Text Values and Combine Values
  nodes: [workers don't need them](tasks.md#workers-dont-need-the-nodes).
- The job fails with the import error when a custom node doesn't load on the worker.
- A job that uses one of a pack's nodes uploads the whole pack. The panel warns about a pack over
  1 GB or 10,000 files, such as one that downloads models into its own folder.
- A single-file custom node has no `requirements.txt`, so its own imports have to exist on the
  workers.

### What's left out of a pack

Staging leaves out:

- version control folders (`.git`, `.hg`, `.svn`), caches (`__pycache__`, `.mypy_cache`,
  `.pytest_cache`, `.ruff_cache`), `node_modules`, compiled Python (`*.pyc`) and Python virtual
  environments
- files named like credential stores, such as `.env`, `*.pem`, `*.key`, `id_rsa`, `hf_token`,
  `api_key.txt`, `.npmrc`, `.netrc`, `credentials` and `service_account*.json`. A pack's own code,
  such as a `credentials.py`, is kept.
- links that point outside the pack

A pack can still keep a key somewhere else, such as in its `config.json`, which is attached as it
is. Keep API keys in environment variables on the workers instead, and remove a pack with its **✕**
under **Advanced settings > Attachments** to leave it out of the job. The job then fails unless
the workers already have that pack.

### requirements.txt

A pack's `requirements.txt` uses
[pip's requirements file format](https://pip.pypa.io/en/stable/reference/requirements-file-format/),
limited to package requirements, `--hash` options, and `name @ URL` requirements for `https` and
`git+https` URLs.

Every attached pack's file is checked before any are installed. The job fails when one has a pip
option, such as `--extra-index-url` or `-r`, a local path or file, an environment variable, another
kind of URL, or isn't UTF-8 text. pip installs a checked copy of each file, never the pack's own.
It still uses the package index the workers are set up with, such as through `PIP_INDEX_URL` in a
queue environment.

### Custom nodes that the workers already have

When the workers already provide every custom node and its dependencies, such as through a custom
nodes conda package added to **Conda Packages**, a
[custom job template](configuration.md#custom-job-templates) can set `AttachCustomNodes` to false
by default. The job then ignores `CustomNodesDirectory`, and the packs aren't uploaded.
