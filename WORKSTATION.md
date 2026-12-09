# Windows workstation runbook

Use 64-bit Python 3.12 with Tk support and an NVIDIA driver compatible with the CUDA wheel. Run the examples from the repository root in PowerShell. The example assumes the company dataset and run directory are stored outside the checkout.

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available()); print(torch.ones(1, device='cuda'))"

$sequence = 'D:\local\robotics\pump\video'
$mesh = 'D:\local\robotics\Pump_base.obj'
$runs = 'D:\local\pump-runs'
~~~

Use your approved package sources. The CUDA command is the pinned Windows default. GPU training and prediction require a successful CUDA check. The viewer also supports CPU inference and playback from saved poses. [Official PyTorch Windows builds](https://pytorch.org/get-started/previous-versions/#v280)

## Open the viewer

~~~powershell
.\run.ps1 viewer --sequence $sequence
~~~

- **Open sequence** selects the folder containing `rgb/` and `cam_K.txt`. Use **Choose depth** to point to an aligned folder of 16-bit PNGs. If the captures include only `depth.mkv`, choose **Extract MKV** and a local output folder. That operation requires FFmpeg and FFprobe on PATH and creates a new `metric_depth` folder.
- **Saved poses** previews the supplied ground truth before you have a checkpoint. Use the timeline or enter a six-digit frame ID. Choose **Outline base**, click around the base in either pane, and choose **Use outline**. Then use **Pick point** to place the anchor inside the outline on a pixel with valid metric depth.
- **Neural network** estimates the pose from RGB and depth. Choose `best.pt`, set CPU or CUDA, adjust the mask cutoff and fit tolerance if needed, then choose **Apply pose settings**. The model mask can be used to pick an anchor. An optional outline restricts the fit on the frame where it was drawn.
- The anchor reprojects as you scrub or play the sequence. A dashed amber ring marks occlusion. **Save anchor** and **Load anchor** persist the point in pump-root coordinates. Use an anchor only with sequences that share that pump coordinate frame.

## Prepare, train, and evaluate

Export and verify the mesh first. [Blender base export instructions](NEURAL_NETWORK.md)

Set the depth path to the existing `depth` folder if it contains aligned 16-bit PNGs. Otherwise extract the video once and point to the result. Omit the extraction command if you already extracted it in the viewer.

~~~powershell
$depth = Join-Path $sequence 'depth'

# If aligned PNGs are missing, use these two lines instead.
$depth = Join-Path $runs 'metric_depth'
.\run.ps1 decode-depth --sequence $sequence --out $depth
~~~

Prepare only a few frames first. Open the overlay PNGs and confirm that the tinted pixels follow the intended base. If the overlay is empty or offset, check the OBJ coordinate frame, scale, and saved poses before continuing.

~~~powershell
$check = Join-Path $runs 'label-check'
.\run.ps1 prepare --sequence $sequence --depth-dir $depth --mesh $mesh --frames 0:5 --out $check
.\run.ps1 train --prepared $check --out (Join-Path $runs 'gpu-check') --device cuda --smoke
~~~

Run the full sequence after the check succeeds. Use fresh output folders for each run.

~~~powershell
$prepared = Join-Path $runs 'prepared'
$training = Join-Path $runs 'training'
.\run.ps1 prepare --sequence $sequence --depth-dir $depth --mesh $mesh --out $prepared
.\run.ps1 train --prepared $prepared --out $training --device cuda --epochs 40 --batch-size 4
$checkpoint = Join-Path $training 'best.pt'
.\run.ps1 evaluate --prepared $prepared --checkpoint $checkpoint --out (Join-Path $runs 'evaluation') --device cuda
.\run.ps1 predict --sequence $sequence --depth-dir $depth --checkpoint $checkpoint --out (Join-Path $runs 'predictions') --device cuda
.\run.ps1 viewer --sequence $sequence --depth-dir $depth --checkpoint $checkpoint
~~~

Lower `--batch-size` if training runs out of GPU memory. The split uses frames 0–359 for training, 380–459 for validation, and 480–599 for final evaluation. The saved checkpoint combines a segmentation network and a separate coordinate network. Prediction writes the pump-root-to-OpenCV-camera pose in meters, or a status explaining why a fit was unavailable. Evaluation reports mask IoU, pose error, and coverage, with mesh-mask and fixed-pose comparisons.

## Export an overlay video

Run `render-video` to export an H.264 MP4 without starting the viewer. Use the three `pump_root_m` values from your saved anchor as `--anchor X Y Z`. The example uses `--mesh-scale 0.001` for a mesh in millimeters. Use `--mesh-scale 1` if your OBJ is already in meters.

~~~powershell
$file = Join-Path $runs 'pump-preview.mp4'
.\run.ps1 render-video --frames (Join-Path $sequence 'rgb') --depth-dir $depth --intrinsics (Join-Path $sequence 'cam_K.txt') --checkpoint $checkpoint --mesh $mesh --mesh-scale 0.001 --anchor 0 0 0 --start 0 --end 59 --out $file
~~~

Replace the example anchor and frame range with your values. `--frames` also accepts an RGB video such as `rgb.mp4`. Video frame IDs start at zero and the range is inclusive. Supply the aligned 16-bit depth PNGs with `--depth-dir` if they are stored elsewhere. The exporter uses available poses within the selected range to fill gaps and logs original and displayed statuses in a sibling `.log` file.

Use `--no-mesh`, `--no-axes`, or `--no-readout` to hide those layers. The default is 30 fps and CUDA. Set `--device cpu` for CPU inference or `--ffmpeg <path>` if FFmpeg is outside PATH.
