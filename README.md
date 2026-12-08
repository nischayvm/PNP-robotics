# PNP-robotics

Estimate the position and orientation of the **pump base** from a recorded RGB-D sequence on native Windows. The segmentation network locates the base. A separate pose network receives the pixels inside its mask and predicts 3D correspondences for the rigid pose fit. In the desktop viewer, choose a starting frame, draw a base outline if needed, and pick a 3D anchor to follow as the pump moves.

- [Workstation setup, training, and viewer controls](WORKSTATION.md)
- [Blender base export and coordinate checks](NEURAL_NETWORK.md)

## Context for Copilot

The task is **base-only pose estimation** using a 600-frame synthetic sequence. Development happens in this repository. The CAD files, captures, generated labels, model checkpoints, and reports stay on the company workstation. Use the existing captures for workstation testing and generic paths in repository examples.

- The dataset is a local `pump/video/` folder. RGB, metric depth, and saved poses share six-digit frame IDs. Use the lossless 16-bit metric depth in millimeters for geometry. The colorized depth is for the viewer.
- The only Blender output needed is `Pump_base.obj`, containing the base from `Pump.obj` in the original axes, scale, and coordinates. Blender and Isaac Sim are unnecessary for training or inference after that export. Check OBJ alignment against the saved poses before generating labels.
- Keep the pose model isolated from pixels outside the base mask. The saved poses map pump-root coordinates to OpenCV camera coordinates in meters. Use them to create labels, score predictions, or preview an anchor in **Saved poses** mode. In **Neural network** mode the model estimates poses from RGB and metric depth.
- Keep the data split by contiguous time blocks. The test frames are `000480–000599`. The workstation launcher exposes `prepare`, `train`, `evaluate`, `predict`, and `viewer`.

The first milestone is to export the pump base in Blender so we can generate training labels from the existing RGB-D captures and saved poses. Run the export on the company Windows workstation. Keep the source CAD, captures, Blender files, and generated outputs on that workstation.

## Ask Copilot to create the Blender script

Copy this prompt into Copilot:

> Create `scripts/export_pump_base.py` for Blender 4.x or newer. It must run from PowerShell using Blender’s bundled Python in background mode.
>
> 1. Accept `--input` for a local `Pump.obj` and `--list` to print the imported mesh object names and their vertex and face counts. Import OBJ objects and groups separately where possible.
> 2. Accept one or more `--mesh` arguments with exact Blender object names and an `--output` path for `Pump_base.obj`. Export only those meshes. If a name is missing or ambiguous, stop with an error and print the available names. I’ll identify which mesh is the base.
> 3. If the base is part of one connected mesh, let me select and separate the base faces in Blender, name the resulting object `PumpBase`, and save a local `.blend` file. Support `--blend` in place of `--input` so I can export `PumpBase` from that file with the same script.
> 4. Preserve the base’s original position, orientation, and size relative to `Pump.obj`. For OBJ input, use the same Forward and Up axes at import and export, with scale `1.0` and no size clamp. For `.blend` input, use the export axes that match the source OBJ import. Keep the source files intact and print the selected names, mesh counts, and output path.
> 5. Include PowerShell examples for listing meshes, exporting by name, and exporting from a `.blend` file. Use placeholder paths and test with a simple synthetic mesh.

## Check the result locally

1. Import `Pump.obj` and `Pump_base.obj` into the same Blender scene using identical import settings. The exported mesh should sit exactly over the intended base.
2. Before generating labels, project the exported base onto a few RGB frames using `cam_K.txt` and the matching ground-truth pose files. This checks that the source OBJ axes, units, and origin agree with the dataset poses.
3. Once the overlay lines up, use the base mesh to generate labels for the Windows-native RGB-D model. Use the **16-bit metric depth** for training and the **colorized depth** for the viewer, where the operator picks a frame and a 3D anchor on the base.
