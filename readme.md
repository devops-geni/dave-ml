# ⚽️ Football Analysis System

## Overview
This system automatically extracts highlight moments, player crops, and analytical statistics from full-match football (soccer) videos. It combines three deep-learning pipelines:

1. **Object Detection** – YOLO-v11 (large or nano) to track players and the ball.
2. **Action Recognition & Localization** – MoViNet-A2 models to classify and localize football actions.
3. **Depth-Aware Metrics** – Depth-Anything to estimate 3-D distances on the pitch.

The workflow is fully configurable through a single **`configs.json`** file.

---

## Folder Structure
```
new_pipeline/
├── readme.md
├── entry.py                           # CLI entry-point
├── fastapi_app.py                     # REST API wrapper
├── configs.json                       # 📝 Edit this before every run
├── models_weights/
│   ├── depth_anything_checkpoints/    # Directory with Depth-Anything checkpoints
│   ├── movinet_weights/               # Directory with MoViNet AR & LOC checkpoints
│   └── yolo_weights/                  # Directory with YOLO weights
└── src/
│   ├── depth_anything_v2/             # Directory with Depth-Anything model code
│   ├── movinet/                       # Wrapper class around MoViNet-A2 recognition and localization models
│   ├── object_detector/               # Wrapper class around YOLO detection model
│   ├── team_assigner/                 # Class for team affiliation logic
│   ├── utils/                         # File with useful functions
│   ├── video_processor/               # Main body of code
```

---

## Configuration (`configs.json`)
Set necessary parameters before running. 

| Key                         | Type    | Description 
|-----------------------------|---------|---------------------------------------------------------------------------------------
| `INPUT_VIDEO_PATH`          | `str`   | Absolute or relative path to the input video file
| `OUTPUT_DIRECTORY`          | `str`   | Directory where highlight clips & player crops will be saved. **Default** "outputs"
| `YOLO_VERSION`              | `str`   | Large (`l`) or Nano (`n`) yolo complexity. **Default** "l"
| `YOLO_WEIGHTS_DIR`          | `str`   | Directory containing YOLO weight files. **Default** "models_weights/yolo_weights"
| `MoViNet_CLS_PATH`          | `str`   | Path to MoViNet classification weights. **Default** "models_weights/movinet_weights/MoViNet_Cls_val_acc_0_7718.pth"
| `MoViNet_LOC_PATH`          | `str`   | Path to MoViNet localisation weights. **Default** "models_weights/movinet_weights/MoViNet_Loc_val_loss_0_0025.pth"
| `DEPTH_ANYTHING_CHECKPOINT` | `str`   | Depth-Anything model size ('vit' + 's'/'b'/'l'/'g'). If not `vits`, download checkpoint into `DEPTH_ANYTHING_DIRECTORY`
| `DEPTH_ANYTHING_DIRECTORY`  | `str`   | Folder for Depth-Anything checkpoints
| `CLIP_LENGTH`               | `int`   | Number of frames per clip fed to MoViNet. **Do not change.**. **Default** 60
| `CLIP_OVERLAP`              | `int`   | Overlap (frames) between consecutive clips. In range 0-60. **Default** 0
| `AR_THRESHOLD`              | `float` | Minimum action confidence required to keep a highlight. **Default** 0.88
| `NUM_PROCESSES`             | `int`   | Extra GPU worker processes. **Guideline:** `floor(VRAM / 6 GB) – 1`
| `GPU_NUMBER`                | `int`   | Index of the GPU to run system on
| `APPLY_FIELD_MASK`          | `bool`  | Crop detections to the visible pitch only. **Default** true


---

## Quick-Start
### 1. Pure Python
1. edit configs.json to your needs
2. execute entry.py 
```bash
python entry.py
```
Logs & progress appear in your terminal. Results land in `OUTPUT_DIRECTORY`.

### 2. REST API (FastAPI)
1. edit configs.json to your needs
2. Start the server:
   ```bash
   python fastapi_app.py
   ```
3. From any HTTP client, send a **POST** request to `http://<external-ip>:8000/` (where <external-ip> is your VM external ip).
4. Response will load after video processing finished. Response example:
   ```json
   {
     "message": "Video processing finished",
     "task_id": "a2f7e3d1"
   }
   ```
5. Watch logs in the server console. When finished, open:
   * **Statistics and highlights JSON:** `http://<external-ip>:8000/<task_id>` (where <task_id> is the id given in the response)
   * **Highligh clips / player images:** saved in `OUTPUT_DIRECTORY`

---

## Output Schema
The endpoint returns a dictionary:
```jsonc
{
  "statistics": 
  {
    "overall": 
    {
      "passes": int,
      "goals": int,
      "saves": int,
      "tackles": int,
      "assists": int
    }, 
    "Team1": 
    {
      "passes": int,
      "goals": int,
      "saves": int,
      "tackles": int,
      "assists": int
    }, 
    "Team2": 
    {
      "passes": int,
      "goals": int,
      "saves": int,
      "tackles": int,
      "assists": int
    }
  },
  "highlights": 
  [
    [
      clipStartFrame, clipEndFrame, actionName, confidence,inClipActionStartFrame, inClipActionEndFrame, playerImageNumpyArray
    ],
    ...
  ]
}
```
* **`clipStartFrame` / `clipEndFrame`** – absolute frame indices in the source video.
* **`actionName`** – e.g. `goal`, `save`, `assist`.
* **`confidence`** – model probability ∈ [0, 1].
* **`inClipActionStartFrame` / `inClipActionEndFrame`** – action boundaries within the clip.
* **`playerImageNumpyArray`** – NumPy array (player crop) of the player who supposedly made the action.

---

## GPU & Performance Notes
| VRAM (GB) | Suggested `NUM_PROCESSES` |
|-----------|---------------------------|
|    16     |           1-2             |
|    24     |            3              |
|    48     |            7              |

Setting a value that is too high causes CUDA OOM errors.

---

## Troubleshooting
|                     Symptom                         |          Cause           |                   Fix                            |
|-----------------------------------------------------|--------------------------|--------------------------------------------------|
| **CUDA out-of-memory**                              | `NUM_PROCESSES` too high | Decrease by 1-2 and retry                        |
| **Error! GPU not found.**                           | GPU not found by system  | Check if GPU is being accessed and retry         |
| **Error! Input video FPS must be divisible by 30!** | System logic requirement | Input a video with correct fps (e.g. 30, 60, 90) |

---

Happy analyzing! ⚽🎬