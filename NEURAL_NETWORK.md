# Pump-base neural network

The goal is to estimate the 3D position and orientation of the pump base from the existing RGB-D captures. The base mesh is used to create training labels. You only need the local `Pump.obj` and the recorded dataset. An Isaac Sim scene is unnecessary.

## Export the base in Blender

1. **Import `Pump.obj`.** Go to **File → Import → Wavefront (.obj)**. Set **Scale** to `1.0` and note the **Forward** and **Up** axis settings.
2. **Select the base geometry.** If the base is a separate object, select it in **Object Mode**. If the pump imports as one object, enter **Edit Mode**, deselect everything, hover over the base, and press **L** to select the connected geometry. Repeat for disconnected pieces that belong to the base. If **L** selects the whole pump, use **Face Select** to select only the base faces. Press **P → Selection** to separate the selected geometry.
3. **Export the selection.** Return to **Object Mode**, select only the base object or objects, and go to **File → Export → Wavefront (.obj)**. Enable **Selected Only**. Use **Scale = 1.0** and the same **Forward** and **Up** axes as import. Save as `Pump_base.obj`. Keep the geometry in its original position, orientation, and size relative to `Pump.obj`.
4. **Verify the export.** Reimport `Pump_base.obj` with the same settings. It should sit directly over the intended base in the full pump model. Keep both OBJ files and any intermediate Blender files on the company workstation.

## Why the base mesh matters

The saved poses describe the pump root in camera coordinates. Keeping the base in the same coordinate frame lets the training scripts project it onto each RGB frame using `cam_K.txt` and the matching saved pose. The scripts can then compare the projected surface against recorded metric depth to label the visible base pixels.

Before generating labels for the entire sequence, check the full `Pump.obj` overlay against a few RGB frames. If it appears shifted, rotated, or scaled, resolve the OBJ-to-pump-root alignment before using `Pump_base.obj` to generate labels.

## How the model will use it

The segmentation model will locate the base in RGB-D. The pose model will use only RGB and metric depth inside the base mask. The viewer will show colorized depth and let the operator pick an anchor on the base. The anchor is a single 3D point that follows the estimated pose.

Keep the captures, generated labels, checkpoints, and reports on the company workstation.
