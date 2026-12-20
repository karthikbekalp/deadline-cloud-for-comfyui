# Troubleshooting

For the value nodes' messages, and messages about workflows with lists, such as a Create List, and
their tasks, see [Run lists as tasks](tasks.md#troubleshooting).

- [In ComfyUI](#in-comfyui)
  - [The button or the panel doesn't appear](#the-button-or-the-panel-doesnt-appear)
  - [You can't log in, or your credentials don't work](#you-cant-log-in-or-your-credentials-dont-work)
  - [A request is refused with HTTP 403](#a-request-is-refused-with-http-403)
  - [There's no file dialog](#theres-no-file-dialog)
  - [The Deadline Cloud CLI wasn't found](#the-deadline-cloud-cli-wasnt-found)
  - [Warnings about models or custom nodes](#warnings-about-models-or-custom-nodes)
  - [A warning that nothing saves files](#a-warning-that-nothing-saves-files)
- [On the workers](#on-the-workers)
  - [The job's tasks wait and don't start](#the-jobs-tasks-wait-and-dont-start)
  - [Task failures](#task-failures)
  - [A task succeeds, but its outputs aren't what you expect](#a-task-succeeds-but-its-outputs-arent-what-you-expect)

## In ComfyUI

### The button or the panel doesn't appear

- Restart ComfyUI after installing or upgrading, and reload the browser page.
- Check that ComfyUI is 0.45 or later.
- Check the ComfyUI server log for lines that start with `Deadline Cloud Submitter:`. When the
  button and the panel appear but the **Int Values**, **Float Values**, **Text Values** and
  **Combine Values** nodes don't, look for
  `Deadline Cloud Submitter: failed to load the value nodes`.
- With the Deadline Cloud submitter installer, check that its installation folder is still where
  you installed it. If you moved or deleted it, the log says "Deadline Cloud payload is missing at
  …". Run the submitter installer again.
- Check that you chose the right ComfyUI folder when you installed. See
  [Choosing the ComfyUI folder](installation.md#choosing-the-comfyui-folder).

### You can't log in, or your credentials don't work

- For how **Log in** works, see [Job submission settings](panel.md#job-submission-settings). The
  machine that runs ComfyUI needs
  [Deadline Cloud monitor](https://docs.aws.amazon.com/deadline-cloud/latest/userguide/submitter.html#install-deadline-cloud-monitor)
  and a desktop.
- When the panel says "The Deadline Cloud credentials (…) don't work (…)", check the AWS profile in
  Deadline Cloud monitor or in your Deadline Cloud configuration, then click **Check again**.
- To switch profile, see [Limitations](../README.md#limitations).

### A request is refused with HTTP 403

"Deadline Cloud uses the ComfyUI server's AWS credentials and only accepts requests from that
machine." See [Local access](security.md#local-access).

"Deadline Cloud doesn't accept requests from other websites." The request didn't come from
ComfyUI's own page. Open ComfyUI at the same address that it serves, such as
`http://127.0.0.1:8188`, rather than through another site.

### There's no file dialog

"There's no file dialog on the ComfyUI machine. On Linux, install zenity." The file dialogs use
osascript on macOS, PowerShell on Windows, and `zenity` on Linux. Install `zenity`, or type the path
into a field such as **Output Directory**. Attachments can only be added with the file dialog.

### The Deadline Cloud CLI wasn't found

With the Deadline Cloud submitter installer, the message starts with why the installer's
dependencies can't be used. See
[When the installer needs the Deadline Cloud CLI](installation.md#when-the-installer-needs-the-deadline-cloud-cli).
In a source installation, run the [setup script](installation.md#installing-from-source) again.

### Warnings about models or custom nodes

The warnings are under **Job name** in the panel. The popover says how many there are.

- "… won't be attached. Put it in this machine's ComfyUI models folder …": the workflow loads a
  model that isn't in ComfyUI's model folders on this machine. Put the model in the right folder
  in ComfyUI's `models` folder, such as `models/diffusion_models` or `models/vae`, and click
  **Read the workflow again**. Otherwise, the job fails unless the workers already have it.
  A model that the workflow names only as one of a node's own choices, such as DWPose
  Estimator's `yolox_l.onnx`, gets no warning when no model folder has it and the node doesn't
  list it from another folder in `models`: the submitter takes it that the node's pack downloads
  it on the worker. See [Models](attachments.md#models).
- "… won't be attached, since it's in …, which isn't one of ComfyUI's model folders …": a node
  lists its models from a folder that ComfyUI doesn't register as a type of model folder, such
  as comfy_mtb's `models/face_restore`. The job can't attach those models, so it fails unless
  the workers already have them in that folder.
- "Not attaching …", or "… won't be attached, since you removed it under Attachments …": you
  removed the model under **Advanced settings > Attachments**. **Add back** attaches it again.
- "… won't be attached, since it couldn't be copied into the job bundle …": the model is on this
  machine, but copying it into the job bundle failed, for example when the disk is full. The
  ComfyUI server log says why. Fix that, then submit again.
- "… won't be attached, since the job template has no ModelDirectory parameter …": a
  [custom job template](configuration.md#custom-job-templates) can't attach models unless it
  defines `ModelDirectory`.
- "embedding:… won't be attached …": a prompt names a textual-inversion embedding that the job
  can't attach, for the reason the warning gives. ComfyUI on the workers leaves it out of the
  prompt. When this machine has the embedding, the job then renders a different image from a
  local run. Put the file in ComfyUI's `models/embeddings` folder and click **Read the workflow
  again**, or, when the warning says the workers tell capitals apart, write the name in the
  prompt as the file is spelled. See [Embeddings](attachments.md#embeddings).
- A custom node pack that can't be found, or that you removed: the job fails unless the workers
  already have the pack, such as from a custom nodes conda package.
- A custom node pack that's large: see [Custom nodes](attachments.md#custom-nodes).
- "This is ComfyUI …, and the Deadline Cloud conda channels have comfy 0.45 and later …": update
  ComfyUI to 0.45 or later, or choose a release in **Conda Packages**. See
  [Conda Packages](panel.md#conda-packages).

### A warning that nothing saves files

"None of this workflow's outputs save files to ComfyUI's output folder, …": each task of the job
returns the files the workflow saves into ComfyUI's output folder, and fails when there are none,
after it has rendered. The warning names the workflow's outputs, each of which saves its files in
ComfyUI's temp folder, or saves none, and says what to do:

- A preview or a text display: Add a Save node, such as **Save Image**. These are core
  **Preview Image**, **Preview as Text**, **Preview Audio**, **Preview Mask**, **Compare Images**,
  **Preview 3D (Advanced)**, **Preview Splat** and **Preview Point Cloud**, and these custom
  nodes: Custom-Scripts' **Show Text**, Crystools' **Show any value to console/display**,
  **Preview from image** and **Load image with metadata**, KJNodes' **Preview Animation** and
  **ImageAndMaskPreview**, Impact Pack's **SEGSPreview**, essentials' **Mask Preview** and
  rgthree's **Image Comparer**. A renamed one has its type after its name, as in
  `Enhanced #7 (Preview Image)`.
- VideoHelperSuite's **Video Combine** with **save_output** off: Turn **save_output** on.
- An Easy-Use node with **image_output** set to **Preview**, **Hide** or **None**: Set it to
  **Save**.

The warning suggests turning on a save option only for a node that another node feeds. A loader,
such as Easy-Use's **Load Image (Base64)**, would save the image it loads, not what the job
renders, so the warning names it but suggests only a Save node.

The warning doesn't stop you submitting. It only shows when the panel knows that none of the
outputs save files. Other custom node packs' previews and text displays get no warning, but a
workflow that ends only in them fails the same way.

For "Only the job's first task saves files to ComfyUI's output folder, …", see
[Run lists as tasks](tasks.md#troubleshooting).

## On the workers

### The job's tasks wait and don't start

No worker in the queue's fleets meets the job's host requirements. Check them under
[Advanced settings > Host requirements](job-reference.md#host-requirements).

### Task failures

Read the task's log in Deadline Cloud monitor. Lines that start with `comfyui:` are ComfyUI's own
log, such as a node's error and its traceback, just above the task's error. See
[The task's log](job-reference.md#the-tasks-log). The job's own messages include:

| Message | What to do |
|---|---|
| "ComfyUI may require more system RAM to run this workflow." | Use a fleet with workers with more memory. See [Host requirements](job-reference.md#host-requirements). |
| "A custom node failed to import" | The log above it has the import error. Check that the pack works with the worker's ComfyUI, and that its `requirements.txt` installs. |
| "The requirements of … use pip options, paths or URLs that jobs don't install" | Change the pack's `requirements.txt`. See [requirements.txt](attachments.md#requirementstxt). |
| "Couldn't install the requirements of …" or "The custom nodes' dependencies conflict" | Check the pip output in the log. Two packs can need versions of a package that can't be installed together. |
| "ComfyUI stopped before it was ready." | The `comfyui:` lines above it end with why, such as a custom node's error, a GPU that ComfyUI can't use, or an option in **Extra ComfyUI Arguments** that the worker's ComfyUI doesn't know. Fix that. |
| "The ComfyUI server didn't start within …" | ComfyUI said it was ready, but didn't answer within **Server Start Timeout**. Check the `comfyui:` lines above it, and raise **Server Start Timeout** under **Advanced settings > Timeouts**. |
| "Workflow has … validation error(s) against server", with a hint such as "node 40: adapt_denoise_steps: expected BOOLEAN, got int" | The worker's `comfy run` checks every node against the worker's ComfyUI and custom nodes before it runs the workflow, so the workflow can run in your ComfyUI and still fail here. A common cause is a value on a node that no output uses: `comfy run` checks it, but ComfyUI skips the node. Another is a version of a custom node pack on the workers that differs from this machine's, such as one that the job doesn't attach. Fix or remove the value or node that the hint names, or attach the pack. See [The workflow's values](job-reference.md#the-workflows-values). |
| "comfy run failed: ws_disconnected Lost connection to ComfyUI server …" | ComfyUI stopped while it ran the workflow. The `comfyui:` lines above it end with why, unless ComfyUI was killed, as when the worker runs out of memory, which leaves no line: then use a worker with more memory. `[Deadline Cloud] ComfyUI's prompt worker stopped, so ComfyUI stops too:` and a traceback mean that a node ended the thread that runs workflows, with an error that ComfyUI doesn't catch, such as `SystemExit`. The traceback ends in that node. For example, essentials' **RemBG Session** calls `sys.exit(1)`, through rembg, when `onnxruntime` isn't installed: add `onnxruntime` to the pack's `requirements.txt`. See [Timeouts](job-reference.md#timeouts). |
| "The workflow didn't finish within the Workflow Timeout of … seconds." | The workflow was still running when the timeout ended it, or a node had stopped making progress. The `comfy:` lines above it show each node as it starts, and its progress, such as a sampler's steps. If they go on until the timeout, the workflow is slow: raise **Workflow Timeout**, or use a bigger worker. If they stop long before it, a node hung, such as one that waits for a download or another process, and a longer timeout won't help: check that node, and its `comfyui:` lines. See [Timeouts](job-reference.md#timeouts). |
| "The workflow produced no output files. Add a Save node, such as SaveImage." | Add a Save node, such as **Save Image**, to the workflow, or turn on a node's save option. See [A warning that nothing saves files](#a-warning-that-nothing-saves-files). |

A task on a Windows worker fails: see [Workers](job-reference.md#workers) and
[Host requirements](job-reference.md#host-requirements).

### A task succeeds, but its outputs aren't what you expect

A node can skip a model that it doesn't find, and the workflow still succeeds. Look for warnings in
the task's `comfyui:` lines, such as:

- `Lora "…" not found, skipping.`, from rgthree's **Power Lora Loader**.
- `warning, embedding:… does not exist, ignoring`, for an embedding that a prompt names.

Attach what they name, or install it on the workers, then submit again. The custom node packs'
start-up messages are in the session's first lines, before its first task. See
[The task's log](job-reference.md#the-tasks-log).
