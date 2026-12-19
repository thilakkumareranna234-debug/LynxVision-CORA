# LynxVision CORA

LynxVision studies how a reverse-parking prototype handles changes in estimated obstacle distance when perception takes time. It processes recorded video and logs simulated decisions. It assumes a vehicle speed and uses experimental depth and image-space heuristics. It cannot establish safe clearance or control a vehicle.

## Start with a synthetic example

Open a terminal in the folder containing this file. The following scripts use only the Python standard library. Python 3.11 is the project reference environment. On Windows, use `py -3.11` in place of `python` if needed.

```powershell
python CORA_Research/src/cora_rm_controlled_benchmark.py
```

The example compares four decision policies on nine scripted scenarios, including a temporary dropout and a false near detection. Look for `controlled_summary.csv` in `CORA_Research/perception_audit/controlled_policy_tests/`. The under-restriction and over-restriction counts compare each policy with the scripted reference state.

Two other small experiments are available.

```powershell
python CORA_Research/src/cora_rm_equal_budget_benchmark.py --trials 10
python CORA_Research/src/adaptive_speed_control.py
```

The first compares verification schedules with a fixed number of scripted calls. The second checks example responses to latency, uncertainty and stale measurements. These tests describe simulated behavior only.

## Prepare the video pipeline

Use the project's existing environment if available. For a fresh environment, install the direct dependencies in a separate virtual environment. Exact package versions were unavailable, so this list does not reproduce a locked environment.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

For the video commands below, use the environment's Python interpreter. The OpenVINO wrappers request a compatible Intel GPU for depth and a CPU for segmentation. The video examples require locally prepared models and a clip that you have permission to process.

| Local path from the project root | Purpose |
| --- | --- |
| `yolo26n.pt` | YOLO26n detection weights |
| `models/openvino_depth_v16/depth_anything_v2.xml` and matching `.bin` | OpenVINO depth model |
| `models/openvino_segformer_v17/segformer.xml` and matching `.bin` | OpenVINO segmentation model |
| `input/rear_camera/IMG_example.mp4` | Replace this example path with your own recording |

The models and video are external inputs. Use trusted, compatible exports. The wrappers check input shapes. Transformers also loads processor or configuration files for `depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf` and `nvidia/segformer-b0-finetuned-ade-512-512`. The first run may need internet access if the files are absent from the local cache.

## Run from the project root

| Experiment | Command | Output folder |
| --- | --- | --- |
| V17 baseline | `python src/lynxvision_v17.py input/rear_camera/IMG_example.mp4` | `output/` |
| V17 dashboard | `python src/lynxvision_v17_demo.py input/rear_camera/IMG_example.mp4` | `output/` |
| V17 timing | `python src/lynxvision_v17_timing.py input/rear_camera/IMG_example.mp4` | `CORA_Research/results/` and `CORA_Research/timing_output/` |
| CORA distributed V4, first three seconds | `python src/lynxvision_cora_distributed_v4.py input/rear_camera/IMG_example.mp4 --seconds 3` | `CORA_Research/final_integration_distributed_v4/` |

Omit `--seconds 3` to process the full clip. CORA saves its decisions to `integrated_decisions.csv` in a timestamped run folder. The V17 scripts can overwrite earlier outputs with the same name. Use a fresh working directory for new experiments.

CORA looks for `IMG_*_V17_timing.csv` from other clips in `CORA_Research/results/`. Without a reference interval, its initial recommendation is STOP until timing information is available. Retained risk can keep a restriction active after an obstacle clears.

Some dashboard labels are inherited from older versions. V17 can show “V15” and distributed V4 can show “FOCUS V3”. Record the command and output folder when comparing results.

## Keep private inputs and outputs local

Before adding files to Git, review the file list and append any missing patterns below to the root `.gitignore`. Select only reviewed source files and documentation when uploading through the browser.

```gitignore
.env
.env.*
.venv/
__pycache__/
*.pyc
*.pt
*.onnx
*.mp4
*.mov
/input/
/models/
/output/
/runs/
/CORA_Research/results/
/CORA_Research/timing_output/
/CORA_Research/perception_audit/
/CORA_Research/final_integration_*/
```
