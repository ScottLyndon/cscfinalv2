# Roboflow Drone Detection Setup

## Quick Start

### 1. Install Required Libraries
```bash
pip install inference opencv-python
```

### 2. Run the Script
```bash
python detect_objects.py
```

## What This Does
✅ Downloads the `aerial-person-slim/2` model (optimized for drone footage)
✅ Processes your `drone_footage.mp4` locally
✅ Creates annotated output video: `output_annotated.mp4`
✅ Prints detection counts every 30 frames
✅ Runs offline after first download

## Output
The script will show:
```
Running Roboflow workflow locally...
Output: 1920x1080
Frame 30 - Objects: 5
Frame 60 - Objects: 3
Frame 90 - Objects: 7
...
✅ Done: output_annotated.mp4
```

## Notes
- First run downloads the model (~500MB)
- Processing runs locally on your computer
- No API calls needed
- Works with Python 3.13+
