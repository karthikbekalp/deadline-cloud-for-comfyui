# Attachments

The submitter finds the input files, models and custom node packs the workflow uses, and
attaches them to the job as
[job attachments](https://docs.aws.amazon.com/deadline-cloud/latest/userguide/storage-job-attachments.html)
from this machine. The job doesn't download models or custom nodes from the internet, though a
node can download its own models on the worker when it runs: see [Models](#models). Anyone who
can use the queue can read the attachments: see
[What the job shares](security.md#what-the-job-shares).

Check and change what the job attaches under
[Advanced settings > Attachments](panel.md#attachments) in the panel. For the panel's warnings
about what it can't attach, see
[Troubleshooting](troubleshooting.md#warnings-about-models-or-custom-nodes).

- [Input files](#input-files)
- [Outputs](#outputs)
- [Models](#models)
  - [Embeddings](#embeddings)
- [Custom nodes](#custom-nodes)
  - [What's left out of a pack](#whats-left-out-of-a-pack)
  - [requirements.txt](#requirementstxt)
  - [Custom nodes that the workers already have](#custom-nodes-that-the-workers-already-have)

## Input files

The submitter reads only the inputs that ComfyUI's node definitions mark as files, such as
**Load Image**'s image, **Load Video**'s file and **Load Audio**'s audio, and the folder that a
folder loader reads, such as **Load Image (from Folder)**. It attaches the files they name in
ComfyUI's input directory, or, with `[output]` or `[temp]`, in its output or temp directory,
whatever their extension. Text in other inputs, such as a prompt, never attaches an input file. A
prompt can name an [embedding](#embeddings), which is attached as a model.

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

A model's file name ends with `.safetensors`, `.ckpt`, `.pt`, `.pt2`, `.pth`, `.bin`, `.pkl`,
`.sft`, `.gguf` or `.onnx`. So the ONNX models that Impact Pack's **ONNXDetectorProvider** lists
from its `onnx` folder, such as `yolov8n-face-lindevs.onnx`, are attached as other models are. A
model file that a node loads from ComfyUI's input folder, such as a `.onnx` file uploaded through a
file input, or one of the input folder's files that a node lists, is attached as an
[input file](#input-files) instead, and gets no model warning. A loader that lists a model folder,
such as **Load Checkpoint**, loads its model from there, so a copy of the model in the input
folder isn't attached. When a model folder has a node's choice, and so does the input folder, the
submitter takes it that the node lists the input folder only when the input folder has every
model file that the input offers, and either a model folder doesn't have them all by the same
names, or the input folder has another of its choices that isn't a model file, such as an image.

A model that isn't in ComfyUI's model folders on this machine isn't attached, and the job fails
unless the workers already have it. Workers can have models on shared storage through a
[custom job template](configuration.md#custom-job-templates) that sets `ExtraModelPathsConfig`.

Some nodes offer a fixed list of model names, and their pack downloads the one the workflow
chooses when the node runs. controlnet_aux's **DWPose Estimator** offers `yolox_l.onnx` and
`dw-ll_ucoco_384_bs5.torchscript.pt`, among others, and downloads them into its own `ckpts`
folder. The SAM2 loader offers `sam2_hiera_small.safetensors` and 7 others, and downloads them into
`models/sam2`, which isn't one of ComfyUI's model folders. The job doesn't attach such a model, and
on the worker the pack downloads it, which needs internet access there.

Other packs download models that no node input names. AdvancedLivePortrait, for example, downloads
its models from Hugging Face into `models/liveportrait` while its nodes run. The workflow doesn't
name these models, so they aren't attached and get no warning, and the pack downloads them on the
worker too.

On the worker, ComfyUI's `models` folder is a folder in the session, which the worker deletes when
the session ends. So a pack that downloads into it, such as AdvancedLivePortrait or the SAM2
loader, downloads its models again in each session, unless `--models-directory` moves that folder,
or `ExtraModelPathsConfig` registers a folder that the pack looks in, as AdvancedLivePortrait does
for `liveportrait`. That adds the download time to each session.

The submitter can't tell whether a node downloads a model. It doesn't warn about one that the
workflow names only as one of a node's own choices, when neither of these has it:

- one of ComfyUI's model folders on this machine, by its name or by its name without its
  leading folders, such as `face_yolov8m.pt` for `bbox/face_yolov8m.pt`;
- a folder in `models` that isn't a model folder, which the node could list it from. The node
  lists the folder when it has the model and every other model file that the same input offers.

A node's choice that's in ComfyUI's input folder is attached as an input file instead, unless it's
a copy of a model folder's model, as above. One that a link leads out of the input folder to isn't
attached, and gets the warning about that link instead.

So a node that offers fixed names and expects you to put the file somewhere yourself, rather
than downloading it, gets no warning either, and the job fails on the worker if it doesn't have
the file.

When one of ComfyUI's model folders on this machine has the model, it's attached as any other
model is, or, when the folder has it only by its name without its leading folders, it gets the
usual warning. A loader that lists a model folder, such as **Load Checkpoint**, offers only the
files in it, so a model this machine doesn't have still gets a warning. A node that lists a
folder in `models` that isn't a model folder, such as comfy_mtb's face restoration loader with
`models/face_restore`, gets a warning that names the folder, since the job can't attach its
models.

### Embeddings

A prompt can name a textual-inversion embedding, such as `embedding:easynegative` or
`(embedding:badhandv4:1.2)`. The submitter reads the workflow's text the way ComfyUI's text
encoders read a prompt, and attaches each embedding it names from ComfyUI's `embeddings` folders,
as it does a model. On the worker, ComfyUI finds it in the attached `embeddings` folder by the
same name.

- ComfyUI looks for the name as it's written, then with `.safetensors`, `.pt` and `.bin`, in each
  `embeddings` folder and in every folder inside one. So `embedding:easynegative` attaches
  `embeddings/easynegative.safetensors`, or `embeddings/styles/easynegative.safetensors`, and
  `embedding:styles/ink` attaches `embeddings/styles/ink.pt`. A name that's in two of those
  folders is attached from both, since ComfyUI can load either one. The submitter searches at
  most 10,000 folders, and says so when an embedding it didn't find could be in the rest.
- A name that leads out of the folder it's looked for in, such as `../x`, or that's a path of its
  own, such as `C:\x` or `/x`, names no file. A link in an `embeddings` folder can lead anywhere,
  though, so a file that a link leads to outside the folders is attached only when its name ends
  in a model extension, such as `.safetensors` or `.pt`. Otherwise, the panel warns.
- A name ends at a space, `<` or `[`, or at the parenthesis or `:weight` around it.
  `embedding:` starts a name only at the start of the prompt, after a space, or right inside or
  after a pair of parentheses, as in `(embedding:x:1.2)` or `(lowres:1.2)embedding:x`, and only
  in lowercase: `Embedding:x` and `my_embedding:x` don't name one, and neither does other text
  about embeddings. A name with commas around it, as in `embedding:easynegative,`, is looked for
  as it's written first, then without the commas at either end.
- Every text input is read, not only a text encoder's, since custom nodes pass prompts on, such as
  Impact Pack's wildcard encoder and Easy-Use's prompt nodes. Each line of a
  [Text Values](tasks.md#text-values) node is read as its own prompt. A prompt that's put
  together while the workflow runs, such as by a wildcard, can name embeddings that the submitter
  doesn't see.
- The job's copy of the workflow names each embedding that this machine has as the workers,
  which run Linux, load it. On Windows, the `\` in a name is written with `/`, as in
  `embedding:styles/ink`, since the workers would look for a file named `styles\ink`. The rest
  of the prompt isn't changed, and neither is your saved workflow.
- ComfyUI on Windows and macOS finds a file whatever the capitals of its name, and the workers
  don't. So when a prompt says `embedding:EasyNegative` and the file is
  `easynegative.safetensors`, the job attaches the file, and its copy of the workflow says
  `embedding:easynegative`. ComfyUI doesn't make the name part of the prompt's text, so the image
  is the same. When the files have more than one spelling, such as `EasyNegative.pt` and
  `styles/EASYNEGATIVE.pt`, or on Linux, where a local run doesn't load it either, the panel warns
  instead. Write the name as the file is spelled.

An embedding that isn't attached gets a warning in the panel. On the worker, ComfyUI leaves an
embedding it doesn't find out of the prompt and renders anyway, and says so only in its server's
log. When this machine has the embedding, the job then renders a different image from a local
run.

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
