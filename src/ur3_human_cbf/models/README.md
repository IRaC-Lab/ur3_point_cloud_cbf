# YOLO TensorRT Model Directory

Place a machine-compatible **`yolov8n-seg.engine`** in this folder **before building** the `ur3_human_cbf` package, or point `YOLO_ENGINE` to an engine stored elsewhere:

```bash
export YOLO_ENGINE="/absolute/path/to/yolov8n-seg.engine"
```

The `.engine` binary is deliberately excluded from Git because TensorRT engines are generally not portable between GPU architectures or runtime versions. Build a separate engine on the target PC or Jetson as necessary; the launch files use `yolo_imgsz:=416` by default.

See [the main README](../../../README.md) for export, dependencies and configuration instructions.
