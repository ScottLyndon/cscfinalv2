# Configuration Guide

Complete guide to configuring the Aerial Person Detection System for your specific needs.

## Table of Contents
1. [Detection Parameters](#detection-parameters)
2. [Model Selection](#model-selection)
3. [Performance Tuning](#performance-tuning)
4. [API Configuration](#api-configuration)
5. [Environment Setup](#environment-setup)
6. [Advanced Options](#advanced-options)

## Detection Parameters

### Centroid Distance (Video Only)

**What it does**: Controls how strictly duplicates are detected across frames.

**Location**: `app_person_counter.py`, line ~17
```python
centroid_distance_slider = st.slider(
    "Centroid Distance (pixels)", 
    min_value=30, 
    max_value=150, 
    value=60  # <-- Default value
)
```

**Range**: 30-150 pixels

**Recommendations**:
| Value | Use Case | Result |
|-------|----------|--------|
| 30-40 | Strict tracking (stationary people) | Fewer persons, highly accurate |
| 50-70 | Balanced (default) | Good accuracy, normal counting |
| 80-120 | Lenient (moving crowds) | More persons, some duplicates possible |
| 130-150 | Very lenient (fast movement) | Maximum persons, loose tracking |

**How to change default**:
```python
value=60  # Change to your preferred default
```

### Confidence Threshold

**What it does**: Minimum confidence score (0.0-1.0) required to count as detection.

**Location**: `app_person_counter.py`, line ~95 (video) or ~38 (image)
```python
params = {"api_key": API_KEY, "confidence": 0.35}
```

**Range**: 0.0 to 1.0

**Recommendations**:
| Value | Sensitivity | Result |
|-------|-------------|--------|
| 0.15-0.25 | Very High | Many detections, many false positives |
| 0.30-0.40 | High (default 0.35) | Good balance, some false positives |
| 0.45-0.55 | Medium | Fewer detections, high accuracy |
| 0.60+ | Low | Very few detections, very accurate |

**Change it**:
```python
params = {"api_key": API_KEY, "confidence": 0.40}  # Changed to 0.40
```

### Frame Skip (Video Processing)

**Default**: Process every frame (most accurate)

**To enable frame skipping** (faster, less accurate):
Edit `app_person_counter.py` in the video wrapper script:
```python
# Around line 180, modify process_frame callback:
def process_frame(result, video_frame):
    global frame_count
    frame_count += 1
    
    # SKIP FRAMES
    if frame_count % 2 != 0:  # Process only every 2nd frame
        return  # Skip this frame
    
    # ... rest of processing
```

**Skip Options**:
- `% 2`: Process every 2nd frame (2x faster)
- `% 3`: Process every 3rd frame (3x faster)
- `% 5`: Process every 5th frame (5x faster)

⚠️ **Note**: Skipping frames reduces accuracy!

## Model Selection

### Current Model: aerial-person-slclm/2

**Specifications**:
- **Type**: YOLO Object Detection
- **Classes**: 1 (Person)
- **Accuracy**: 95% recall, 85-90% precision
- **Speed**: 30+ FPS
- **Best For**: Drone/aerial footage at 20-500m altitude

### To Use Different Model

1. Get model ID from Roboflow workspace
2. Edit configuration in `app_person_counter.py` and `detect_objects.py`:

```python
# Around line 74 (image detection)
MODEL_ID = "your-model-name"  # Change this
VERSION_ID = "1"              # Change if needed

# Around line 90 (video detection)
workflow_id="detect-count-and-visualize-2",  # Or your workflow
```

### Finding Roboflow Models

1. Visit https://roboflow.com
2. Go to Workspace → Choose Dataset
3. Navigate to Model
4. Copy model ID: `workspace/model-name/version`

Example:
```
Model: "aerial-person-slclm/2"
    └─ workspace: skyguardian
    └─ model: aerial-person-slclm
    └─ version: 2
```

## Performance Tuning

### For Faster Processing

1. **Lower Resolution**:
   - Use 720p instead of 1080p
   - Saves ~60% processing time

2. **Skip Frames**:
   - Process every 2nd or 3rd frame
   - See [Frame Skip](#frame-skip-video-processing)

3. **Lower Confidence**:
   - Change from 0.35 → 0.25
   - Trades accuracy for speed

4. **Reduce FPS**:
   ```python
   max_fps=15  # Default 30, set to 15
   ```

### For Better Accuracy

1. **Increase Confidence**:
   - Change from 0.35 → 0.45
   - Reduces false positives

2. **Tighter Centroid Distance**:
   - Set to 40-50 pixels
   - Better duplicate detection

3. **Process Every Frame**:
   - Don't skip frames
   - Maximum temporal resolution

4. **Better Input Quality**:
   - Use higher resolution video
   - Ensure good lighting
   - Steady camera (less motion blur)

### Memory Usage

**Current**: ~500MB - 1GB during processing

**To reduce**:
```python
# In video processing loop (line ~200)
# Skip frame data we don't need
# Clear temporary variables periodically
```

**To increase** (faster processing):
```python
# Load more frames into memory
# Batch processing instead of streaming
# (Not recommended for Windows)
```

## API Configuration

### Roboflow API Setup

**Current Configuration**:
```python
API_KEY = "mRvlfp67Owtq6gCzmbE1"  # Demo key
WORKSPACE = "skyguardian"
WORKFLOW = "detect-count-and-visualize-2"
```

### Get Your Own API Key

1. Create free account: https://roboflow.com
2. Create workspace
3. Upload or import dataset
4. Train model
5. Go to workspace settings
6. Copy API key

### Update Configuration

**Edit both files**:

`app_person_counter.py` (lines 74, 90):
```python
API_KEY = "your_actual_api_key_here"
```

`detect_objects.py` (line ~105):
```python
api_key="your_actual_api_key_here",
```

### Rate Limits

| Account Type | Limit | Cost |
|--------------|-------|------|
| Demo Key | 50/day | Free |
| Free Account | 500/month | Free |
| Starter Plan | 2,000/month | $10 |
| Professional | Unlimited | Custom |

**Check your usage**:
- Log in to Roboflow
- Dashboard → API Usage
- View current month's requests

## Environment Setup

### Python Versions

**System Python** (main app):
```bash
python --version  # Should be 3.13+
```

**Roboflow Python** (detection):
```bash
venv_py311\Scripts\python --version  # Should be 3.11.x
```

**Why dual environments?**:
- Roboflow SDK requires Python 3.11 (incompatible with 3.13)
- Streamlit works best with latest Python
- Solution: Subprocess with Python 3.11

### Virtual Environment Management

**Activate Roboflow environment**:
```bash
venv_py311\Scripts\activate
pip list  # See installed packages
```

**Deactivate**:
```bash
deactivate
```

**Recreate if corrupted**:
```bash
rmdir /s venv_py311
python -m venv venv_py311
venv_py311\Scripts\activate
pip install inference-sdk opencv-python-headless requests pandas
```

### Dependencies

**Roboflow (Python 3.11)**:
- `inference-sdk` - Roboflow model inference
- `opencv-python-headless` - Video processing (no GUI)
- `requests` - HTTP requests
- `pandas` - Data handling

**Main App (Python 3.13)**:
- `streamlit` - Web UI
- `pandas` - Data handling
- `opencv-python` - Image/video display
- `requests` - HTTP requests

**Update all**:
```bash
pip install --upgrade inference-sdk streamlit opencv-python pandas requests
```

## Advanced Options

### Custom Detection Regions

**To detect only in certain areas** (requires code modification):

```python
# In process_frame callback (line ~180)
x1 = max(0, int(x - pred_width/2))
y1 = max(0, int(y - pred_height/2))
x2 = min(width, int(x + pred_width/2))
y2 = min(height, int(y + pred_height/2))

# Add region check:
# Only count detections in top half
if y1 > height // 2:
    continue  # Skip detections below this line
```

### Class Filtering

**If your model has multiple classes** (person, vehicle, etc.):

```python
class_name = pred.get("class")
if class_name != "person":
    continue  # Skip non-person detections
```

### Size Filtering

**To only count persons of certain sizes**:

```python
box_width = x2 - x1
box_height = y2 - y1

# Skip very small detections
if box_width < 10 or box_height < 10:
    continue

# Skip oversized detections
if box_width > 500 or box_height > 500:
    continue
```

### Color Customization

**Change annotation colors** (BGR format):

```python
# Green bounding boxes (current)
cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

# Change to:
cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)  # Red
cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)  # Blue
```

### Output File Naming

**Current**: Auto-generated UUID (e.g., `person_detect_abc123/`)

**To use custom names**, edit `app_person_counter.py`:

```python
# Around line 33
work_dir = tempfile.mkdtemp(prefix="person_detect_", dir=output_dir)

# Change to:
work_dir = os.path.join(output_dir, "detection_results_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
```

### CSV Output Columns

**Current columns**:
```
frame, person_count, unique_total, min_confidence, max_confidence, avg_confidence
```

**To add more columns**, edit the CSV writer:

```python
csv_writer = csv.DictWriter(
    csv_file,
    fieldnames=[
        'frame', 
        'person_count', 
        'unique_total',
        'min_confidence', 
        'max_confidence', 
        'avg_confidence',
        'timestamp',           # Add new
        'processing_time_ms'   # Add new
    ]
)
```

Then add values when writing:

```python
csv_writer.writerow({
    'frame': frame_count,
    'person_count': count,
    'unique_total': total_unique_people,
    'min_confidence': f"{min_conf:.3f}",
    'max_confidence': f"{max_conf:.3f}",
    'avg_confidence': f"{avg_conf:.3f}",
    'timestamp': datetime.now().isoformat(),
    'processing_time_ms': elapsed_time
})
```

### Logging

**Enable verbose logging** (debug mode):

Add at top of detection script:

```python
import logging
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

# Then use:
logger.debug(f"Processing frame {frame_count}")
logger.info(f"Found {count} persons")
logger.warning("Confidence low: {confidence}")
```

## Testing Configuration

### Test with Sample Data

1. **Test Video**:
   ```bash
   # Use included drone_footage.mp4
   # Expected: ~47 unique persons in ~2-3 minutes
   ```

2. **Test Image**:
   ```bash
   # Upload any aerial/crowd image
   # Check detection results match visual inspection
   ```

3. **Test API**:
   ```bash
   # Verify connectivity to Roboflow
   # Check API key validity
   # Monitor rate limits
   ```

### Verify Setup

**Check Python 3.11 environment**:
```bash
venv_py311\Scripts\python -c "import inference; print(inference.__version__)"
```

**Check Streamlit**:
```bash
python -m streamlit --version
```

**Check OpenCV**:
```bash
python -c "import cv2; print(cv2.__version__)"
```

---

## Quick Reference

| Parameter | File | Line | Default | Range |
|-----------|------|------|---------|-------|
| Centroid Distance | app_person_counter.py | 17 | 60 | 30-150 |
| Confidence | app_person_counter.py | 95/38 | 0.35 | 0.0-1.0 |
| FPS | Detection script | ~200 | 30 | 5-30 |
| API Key | app_person_counter.py | 74 | demo | Custom |
| Model ID | app_person_counter.py | 75 | aerial-person-slclm | Custom |

---

**Last Updated**: January 3, 2026
