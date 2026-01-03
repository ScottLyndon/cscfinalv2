# API Reference & Developer Guide

Technical documentation for developers working with the Aerial Person Detection System.

## Table of Contents
1. [Detection Functions](#detection-functions)
2. [Data Structures](#data-structures)
3. [API Endpoints](#api-endpoints)
4. [Code Examples](#code-examples)
5. [Integration Guide](#integration-guide)

---

## Detection Functions

### `process_frame(result, video_frame)` - Video

**Purpose**: Callback function for each video frame processed

**Parameters**:
```python
result : dict
    {
        'count_objects': int,        # People detected in frame
        'predictions': object,        # Detection predictions
        'output_image': object        # Annotated frame image
    }

video_frame : numpy.ndarray
    Original video frame (H x W x 3)
```

**Global Variables**:
```python
global out                          # VideoWriter object
global frame_count                  # Current frame number
global csv_writer                   # CSV writer object
global unique_person_centroids      # List of (x,y) tuples
global total_unique_people          # Running count
```

**Returns**: None (modifies globals)

**Example**:
```python
def process_frame(result, video_frame):
    global frame_count, total_unique_people
    
    frame_count += 1
    count = result.get("count_objects", 0)
    
    # Track unique persons
    predictions = result.get("predictions")
    if predictions and hasattr(predictions, 'xyxy'):
        for box_coords in predictions.xyxy:
            x1, y1, x2, y2 = box_coords
            centroid = ((x1+x2)//2, (y1+y2)//2)
            
            # Check if new person
            is_new = all(
                distance(centroid, existing) > CENTROID_DISTANCE 
                for existing in unique_person_centroids
            )
            
            if is_new:
                unique_person_centroids.append(centroid)
                total_unique_people += 1
    
    # Write frame to output video
    if result.get("output_image"):
        frame = result["output_image"].numpy_image
        out.write(frame)
```

---

### `get_centroid(box)` - Helper

**Purpose**: Calculate center point of bounding box

**Parameters**:
```python
box : tuple
    (x1, y1, x2, y2) - coordinates of box corners
```

**Returns**:
```python
tuple : (cx, cy)
    Center coordinates of box
```

**Example**:
```python
x1, y1, x2, y2 = box_coords
centroid = get_centroid((x1, y1, x2, y2))
# Returns: ((x1+x2)//2, (y1+y2)//2)
```

---

### `is_same_person(c1, c2, threshold)` - Helper

**Purpose**: Check if two detections are same person

**Parameters**:
```python
c1 : tuple
    (x1, y1) - First centroid

c2 : tuple
    (x2, y2) - Second centroid

threshold : int
    Maximum distance to consider same person (default: 60 pixels)
```

**Returns**:
```python
bool
    True if distance < threshold, False otherwise
```

**Formula**:
```
distance = sqrt((x1-x2)² + (y1-y2)²)
same = distance < threshold
```

**Example**:
```python
c1 = (100, 150)
c2 = (105, 155)
threshold = 60

is_same = is_same_person(c1, c2, threshold)
# distance = sqrt((100-105)² + (150-155)²)
#          = sqrt(25 + 25)
#          = sqrt(50)
#          = 7.07
# Result: True (7.07 < 60)
```

---

## Data Structures

### Prediction Object

**From Roboflow API** (predictions):
```python
class Predictions:
    xyxy : list              # [[x1,y1,x2,y2], ...]
    confidence : list        # [0.95, 0.87, ...]
    class_name : list        # ['person', ...]
    box_count : int          # Number of detections
```

**Access example**:
```python
predictions = result.get("predictions")
if predictions:
    for i, coords in enumerate(predictions.xyxy):
        x1, y1, x2, y2 = coords
        confidence = predictions.confidence[i]
        print(f"Person {i}: confidence={confidence:.2f}")
```

---

### Result Dictionary

**Video (InferencePipeline callback)**:
```python
result = {
    "count_objects": 5,
    "predictions": Predictions(...),
    "output_image": AnnotatedImage(...),
    "frame_number": 42
}
```

**Image (REST API response)**:
```python
result = {
    "predictions": [
        {
            "x": 150.5,
            "y": 200.3,
            "width": 40.0,
            "height": 60.0,
            "confidence": 0.95,
            "class": "person",
            "class_id": 0
        },
        ...
    ],
    "image": {"width": 1920, "height": 1080},
    "visualization_url": "..."
}
```

---

### CSV Row Format

**Columns**:
```python
{
    'frame': 1,                          # Frame number
    'person_count': 5,                   # People in frame
    'unique_total': 7,                   # Cumulative unique
    'min_confidence': '0.872',           # Lowest confidence
    'max_confidence': '0.989',           # Highest confidence
    'avg_confidence': '0.925'            # Average confidence
}
```

---

## API Endpoints

### Roboflow Video Inference

**Pipeline Initialization**:
```python
from inference import InferencePipeline

pipeline = InferencePipeline.init_with_workflow(
    workspace_name="skyguardian",
    workflow_id="detect-count-and-visualize-2",
    api_key="your_api_key_here",
    video_reference="path/to/video.mp4",
    max_fps=30,
    on_prediction=process_frame_callback
)

pipeline.start()    # Begin processing
pipeline.join()     # Wait for completion
```

**Parameters**:
| Parameter | Type | Required | Default | Notes |
|-----------|------|----------|---------|-------|
| workspace_name | str | ✅ | - | Roboflow workspace ID |
| workflow_id | str | ✅ | - | Workflow identifier |
| api_key | str | ✅ | - | Roboflow API key |
| video_reference | str | ✅ | - | Path or URL to video |
| max_fps | int | ❌ | 30 | Frames per second to process |
| on_prediction | callable | ✅ | - | Callback for each frame |

---

### Roboflow Image Detection (REST)

**Request**:
```http
POST https://detect.roboflow.com/{model_id}/{version_id}
?api_key={api_key}&confidence={confidence}

Content-Type: multipart/form-data
Body:
  file: <image_bytes>
```

**Python Example**:
```python
import requests

url = "https://detect.roboflow.com/aerial-person-slclm/2"
params = {
    "api_key": "your_api_key_here",
    "confidence": 0.35
}

files = {"file": ("image.jpg", image_bytes, "image/jpeg")}

response = requests.post(url, params=params, files=files)
result = response.json()
```

**Response**:
```json
{
    "predictions": [
        {
            "x": 150.5,
            "y": 200.3,
            "width": 40.0,
            "height": 60.0,
            "confidence": 0.95,
            "class": "person",
            "class_id": 0
        }
    ],
    "image": {
        "width": 1920,
        "height": 1080
    }
}
```

---

## Code Examples

### Example 1: Basic Video Detection

```python
from inference import InferencePipeline
import cv2

# Setup
out = None
detections = []

def callback(result, frame):
    global out
    
    # Get detections
    count = result.get("count_objects", 0)
    detections.append({"frame": len(detections), "count": count})
    
    # Write annotated frame
    if result.get("output_image"):
        frame_data = result["output_image"].numpy_image
        
        if out is None:
            h, w = frame_data.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter('output.mp4', fourcc, 30, (w, h))
        
        out.write(frame_data)

# Run detection
pipeline = InferencePipeline.init_with_workflow(
    workspace_name="skyguardian",
    workflow_id="detect-count-and-visualize-2",
    api_key="your_api_key",
    video_reference="video.mp4",
    max_fps=30,
    on_prediction=callback
)

pipeline.start()
pipeline.join()

if out:
    out.release()

print(f"Detected {len(detections)} frames")
```

---

### Example 2: Unique Person Tracking

```python
def track_unique_persons(result):
    global unique_centroids, unique_count
    
    predictions = result.get("predictions")
    if not predictions:
        return
    
    THRESHOLD = 60  # pixels
    
    for box in predictions.xyxy:
        x1, y1, x2, y2 = box
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        
        # Check if new person
        is_new = True
        for existing_cx, existing_cy in unique_centroids:
            dist = ((cx - existing_cx)**2 + (cy - existing_cy)**2)**0.5
            if dist < THRESHOLD:
                is_new = False
                break
        
        if is_new:
            unique_centroids.append((cx, cy))
            unique_count += 1

# Usage
unique_centroids = []
unique_count = 0

# In callback:
track_unique_persons(result)
```

---

### Example 3: Image Detection with REST API

```python
import requests
import cv2

def detect_image(image_path, api_key):
    # Read image
    img = cv2.imread(image_path)
    _, img_bytes = cv2.imencode('.jpg', img)
    
    # Call API
    url = "https://detect.roboflow.com/aerial-person-slclm/2"
    params = {"api_key": api_key, "confidence": 0.35}
    files = {"file": ("image.jpg", img_bytes.tobytes(), "image/jpeg")}
    
    response = requests.post(url, params=params, files=files)
    result = response.json()
    
    # Draw detections
    predictions = result.get("predictions", [])
    for pred in predictions:
        x = int(pred["x"])
        y = int(pred["y"])
        w = int(pred["width"])
        h = int(pred["height"])
        conf = pred["confidence"]
        
        # Draw box
        x1 = x - w//2
        y1 = y - h//2
        x2 = x + w//2
        y2 = y + h//2
        
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(img, f"{conf:.2f}", (x1, y1-10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    
    # Save
    cv2.imwrite("output.jpg", img)
    
    return len(predictions)

# Usage
count = detect_image("input.jpg", "your_api_key")
print(f"Found {count} persons")
```

---

### Example 4: Batch Processing

```python
import os
from pathlib import Path

def batch_detect_images(folder_path, api_key):
    results = []
    
    for image_file in Path(folder_path).glob("*.jpg"):
        print(f"Processing {image_file.name}...")
        
        count = detect_image(str(image_file), api_key)
        results.append({
            "image": image_file.name,
            "detections": count
        })
    
    return results

# Usage
results = batch_detect_images("./images", "your_api_key")
for r in results:
    print(f"{r['image']}: {r['detections']} persons")
```

---

## Integration Guide

### Integrate with Custom Application

**Step 1: Create detection module**:
```python
# detect_module.py
from inference import InferencePipeline
import cv2

class PersonDetector:
    def __init__(self, api_key, workspace, workflow):
        self.api_key = api_key
        self.workspace = workspace
        self.workflow = workflow
        self.results = []
    
    def detect_video(self, video_path):
        def callback(result, frame):
            count = result.get("count_objects", 0)
            self.results.append({
                "frame": len(self.results),
                "count": count
            })
        
        pipeline = InferencePipeline.init_with_workflow(
            workspace_name=self.workspace,
            workflow_id=self.workflow,
            api_key=self.api_key,
            video_reference=video_path,
            on_prediction=callback
        )
        
        pipeline.start()
        pipeline.join()
        
        return self.results
```

**Step 2: Use in your app**:
```python
from detect_module import PersonDetector

detector = PersonDetector(
    api_key="your_key",
    workspace="skyguardian",
    workflow="detect-count-and-visualize-2"
)

results = detector.detect_video("video.mp4")
total_persons = max(r["count"] for r in results)
print(f"Max persons in frame: {total_persons}")
```

---

### Output to Custom Format

**Convert CSV to JSON**:
```python
import csv
import json

def csv_to_json(csv_path, json_path):
    with open(csv_path, 'r') as f:
        reader = csv.DictReader(f)
        data = list(reader)
    
    with open(json_path, 'w') as f:
        json.dump(data, f, indent=2)
```

**Upload to Database**:
```python
import sqlite3

def save_to_sqlite(csv_path, db_path):
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS detections (
            frame INTEGER,
            person_count INTEGER,
            unique_total INTEGER,
            min_confidence REAL,
            max_confidence REAL,
            avg_confidence REAL
        )
    ''')
    
    with open(csv_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            cursor.execute('''
                INSERT INTO detections VALUES (?, ?, ?, ?, ?, ?)
            ''', (
                int(row['frame']),
                int(row['person_count']),
                int(row['unique_total']),
                float(row['min_confidence']),
                float(row['max_confidence']),
                float(row['avg_confidence'])
            ))
    
    conn.commit()
    conn.close()
```

---

## Performance Metrics

### Detection Speed

**Video Processing**:
```
FPS = frames / duration
Example: 900 frames in 180 seconds = 5 FPS (includes tracking)
```

**Image Processing**:
```
Time = API latency + I/O
Example: 2-5 seconds per image
```

### Memory Usage

**Peak Memory**:
```
Video: frame_height × frame_width × 3 × 2
Example: 1080p = 1920 × 1080 × 3 × 2 = ~12MB per frame
```

---

## Error Handling

```python
from inference import InferencePipeline

try:
    pipeline = InferencePipeline.init_with_workflow(...)
    pipeline.start()
    pipeline.join()
except FileNotFoundError as e:
    print(f"Video file not found: {e}")
except Exception as e:
    print(f"Detection error: {e}")
    # Fallback logic
finally:
    if out:
        out.release()
```

---

## Version Compatibility

| Component | Version | Tested | Status |
|-----------|---------|--------|--------|
| Python | 3.11.x | 3.11.4 | ✅ Tested |
| Roboflow SDK | 0.10+ | 0.14.5 | ✅ Tested |
| OpenCV | 4.5+ | 4.8.0 | ✅ Tested |
| Streamlit | 1.28+ | 1.30+ | ✅ Tested |

---

**Last Updated**: January 3, 2026  
**API Version**: 1.0
