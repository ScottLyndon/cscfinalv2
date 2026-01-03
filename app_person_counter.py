import streamlit as st
import os
import tempfile
import shutil
import subprocess
import pandas as pd
from pathlib import Path

st.set_page_config(page_title="Person Counter", layout="wide")
st.title("Person Detection & Counter")
st.markdown("Upload a video to detect and count unique persons using Roboflow AI")

# Sidebar settings
st.sidebar.header("Settings")
centroid_distance = st.sidebar.slider("Centroid Distance (pixels)", 30, 150, 60,
                                       help="Distance threshold to consider detections as same person")

# Main content
st.subheader("Upload Video or Image")
uploaded_file = st.file_uploader("Choose a video or image file", type=["mp4", "avi", "mov", "mkv", "jpg", "jpeg", "png", "bmp"])

if uploaded_file is not None:
    file_type = "image" if uploaded_file.name.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')) else "video"
    st.success(f"{file_type.capitalize()} loaded: {uploaded_file.name} ({uploaded_file.size / 1024 / 1024:.1f} MB)")
    
    if st.button("Run Detection", key="detect_btn"):
        # Use persistent output directory instead of temp
        project_dir = r"C:\Users\SM\Desktop\Searchie\YOLOv8-HumanDetection"
        output_dir = os.path.join(project_dir, "app_outputs")
        os.makedirs(output_dir, exist_ok=True)
        
        # Create working directory in output_dir
        work_dir = tempfile.mkdtemp(prefix="person_detect_", dir=output_dir)
        
        try:
            # Paths depend on file type
            is_image = file_type == "image"
            input_file = os.path.join(work_dir, "input_file" + os.path.splitext(uploaded_file.name)[1])
            output_image = os.path.join(work_dir, "output_annotated.jpg")
            output_video = os.path.join(work_dir, "output_annotated.mp4")
            output_csv = os.path.join(work_dir, "detection_counts.csv")
            
            # Save uploaded file
            with open(input_file, "wb") as f:
                f.write(uploaded_file.getbuffer())
            
            if is_image:
                st.info("Processing image...")
            else:
                st.info("Processing video... This may take a few minutes depending on video length.")
            
            progress_bar = st.progress(0)
            status_placeholder = st.empty()
            
            # Create a wrapper script for image OR video detection
            wrapper_script = os.path.join(work_dir, "run_detection.py")
            
            if is_image:
                # Image detection using Roboflow REST API
                wrapper_content = f'''
import sys
import os
sys.path.insert(0, r"C:\\Users\\SM\\Desktop\\Searchie\\YOLOv8-HumanDetection")
os.chdir(r"{work_dir}")
sys.stdout = open(sys.stdout.fileno(), mode='w', buffering=1)

import cv2
import requests
import json

INPUT_IMAGE = r"{input_file}"
OUTPUT_IMAGE = r"{output_image}"

# No centroid filtering needed for images - all detections are unique persons in a single frame
API_KEY = "mRvlfp67Owtq6gCzmbE1"
MODEL_ID = "aerial-person-slclm"
VERSION_ID = "2"

print("=" * 60)
print("ROBOFLOW PERSON DETECTION - IMAGE (REST API)")
print("=" * 60)
print(f"Input: {{INPUT_IMAGE}}")
print(f"Output: {{OUTPUT_IMAGE}}")
print("=" * 60)
sys.stdout.flush()

try:
    # Read image as raw bytes
    print("Reading image...")
    with open(INPUT_IMAGE, "rb") as img_file:
        img_data = img_file.read()
    
    # Call Roboflow API with image as form data
    url = f"https://detect.roboflow.com/{{MODEL_ID}}/{{VERSION_ID}}"
    params = {{"api_key": API_KEY, "confidence": 0.35}}
    
    files = {{"file": ("image.jpg", img_data, "image/jpeg")}}
    
    print("Sending request to Roboflow API...")
    sys.stdout.flush()
    
    response = requests.post(url, params=params, files=files, timeout=30)
    print(f"Response status: {{response.status_code}}")
    sys.stdout.flush()
    
    response.raise_for_status()
    
    result = response.json()
    print(f"Detections received: {{len(result.get('predictions', []))}}")
    sys.stdout.flush()
    
    # Load original image for annotation
    frame = cv2.imread(INPUT_IMAGE)
    if frame is None:
        raise Exception(f"Could not load image from {{INPUT_IMAGE}}")
    
    height, width = frame.shape[:2]
    
    # For images: ALL detections are unique persons (no temporal tracking needed)
    # Simply count and annotate all detected persons
    predictions = result.get("predictions", [])
    valid_detections = 0
    
    for pred in predictions:
        # Extract bounding box
        x = pred.get("x", 0)
        y = pred.get("y", 0)
        pred_width = pred.get("width", 0)
        pred_height = pred.get("height", 0)
        confidence = pred.get("confidence", 0)
        
        x1 = max(0, int(x - pred_width/2))
        y1 = max(0, int(y - pred_height/2))
        x2 = min(width, int(x + pred_width/2))
        y2 = min(height, int(y + pred_height/2))
        
        box_width = x2 - x1
        box_height = y2 - y1
        
        # Skip only if bounding box is invalid (no area)
        if box_width <= 0 or box_height <= 0:
            continue
        
        valid_detections += 1
        
        # Draw bounding box with unique ID
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        
        # Add label with person number and confidence
        label = f"Person {{valid_detections}} ({{confidence:.2f}})"
        cv2.putText(frame, label, (x1, max(y1-8, 20)), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
    # Add summary text at top
    cv2.putText(frame, f"Total Persons Detected: {{valid_detections}}", (20, 40), 
               cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
    
    # Save annotated image
    cv2.imwrite(OUTPUT_IMAGE, frame)
    print(f"Annotated image saved to {{OUTPUT_IMAGE}}")
    sys.stdout.flush()
    
except Exception as e:
    print(f"ERROR: {{str(e)}}")
    import traceback
    traceback.print_exc()
    raise

print("=" * 60)
print(f"SUCCESS: Detection complete!")
print(f"Total unique persons detected: {{valid_detections}}")
print("=" * 60)
'''
            else:
                # Video detection (original logic)
                wrapper_content = f'''
import sys
import os
sys.path.insert(0, r"C:\\Users\\SM\\Desktop\\Searchie\\YOLOv8-HumanDetection")
os.chdir(r"{work_dir}")
sys.stdout = open(sys.stdout.fileno(), mode='w', buffering=1)

from inference import InferencePipeline
import cv2
import csv

INPUT_VIDEO = r"{input_file}"
OUTPUT_VIDEO = r"{output_video}"
OUTPUT_CSV = r"{output_csv}"
CENTROID_DISTANCE = {centroid_distance}

out = None
frame_count = 0
csv_file = None
csv_writer = None
unique_person_centroids = []
total_unique_people = 0

def get_centroid(box):
    x1, y1, x2, y2 = box
    return ((x1 + x2) // 2, (y1 + y2) // 2)

def is_same_person(centroid1, centroid2, threshold=CENTROID_DISTANCE):
    dist = ((centroid1[0] - centroid2[0])**2 + (centroid1[1] - centroid2[1])**2)**0.5
    return dist < threshold

def process_frame(result, video_frame):
    global out, frame_count, csv_writer, unique_person_centroids, total_unique_people
    frame_count += 1
    
    count = result.get("count_objects", 0)
    
    if frame_count == 1:
        print(f"DEBUG: Result keys: {{list(result.keys())}}")
        print(f"DEBUG: Has output_image: {{'output_image' in result}}")
        import sys
        sys.stdout.flush()
    
    predictions = result.get("predictions")
    if predictions and hasattr(predictions, 'xyxy') and len(predictions.xyxy) > 0:
        for box_coords in predictions.xyxy:
            x1, y1, x2, y2 = box_coords
            centroid = get_centroid((x1, y1, x2, y2))
            
            is_new = True
            for existing_centroid in unique_person_centroids:
                if is_same_person(centroid, existing_centroid):
                    is_new = False
                    break
            
            if is_new:
                unique_person_centroids.append(centroid)
                total_unique_people += 1
    
    if csv_writer:
        predictions = result.get("predictions")
        confidences = []
        if predictions and hasattr(predictions, 'confidence'):
            if predictions.confidence is not None:
                confidences = predictions.confidence.tolist() if hasattr(predictions.confidence, 'tolist') else list(predictions.confidence)
        
        avg_conf = (sum(confidences) / len(confidences)) if confidences else 0
        min_conf = min(confidences) if confidences else 0
        max_conf = max(confidences) if confidences else 0
        
        csv_writer.writerow({{
            'frame': frame_count,
            'person_count': count,
            'unique_total': total_unique_people,
            'min_confidence': f"{{min_conf:.3f}}",
            'max_confidence': f"{{max_conf:.3f}}",
            'avg_confidence': f"{{avg_conf:.3f}}"
        }})
    
    if frame_count % 30 == 0:
        import sys
        print(f"Processed {{frame_count}} frames: {{count}} people in current frame, {{total_unique_people}} unique total")
        sys.stdout.flush()
    
    if result.get("output_image"):
        frame = result["output_image"].numpy_image
        cv2.putText(frame, f"Frame Count: {{count}}", (20, 40), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2)
        cv2.putText(frame, f"Total Unique: {{total_unique_people}}", (20, 90), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 2)
        cv2.putText(frame, f"Frame: {{frame_count}}", (20, 140), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 1)
        
        if out is None:
            height, width = frame.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, 30, (width, height))
            print(f"Output video initialized: {{width}}x{{height}}")
            sys.stdout.flush()
        
        out.write(frame)

print("=" * 60)
print("ROBOFLOW PERSON DETECTION - VIDEO")
print("=" * 60)
print(f"Input: {{INPUT_VIDEO}}")
print(f"Output: {{OUTPUT_VIDEO}}")
print(f"CSV: {{OUTPUT_CSV}}")
print("=" * 60)
sys.stdout.flush()

csv_file = open(OUTPUT_CSV, 'w', newline='')
csv_writer = csv.DictWriter(
    csv_file,
    fieldnames=['frame', 'person_count', 'unique_total', 'min_confidence', 'max_confidence', 'avg_confidence']
)
csv_writer.writeheader()

try:
    print("Initializing pipeline with workflow...")
    sys.stdout.flush()
    pipeline = InferencePipeline.init_with_workflow(
        workspace_name="skyguardian",
        workflow_id="detect-count-and-visualize-2",
        api_key="mRvlfp67Owtq6gCzmbE1",
        video_reference=INPUT_VIDEO,
        max_fps=30,
        on_prediction=process_frame
    )
    
    print("Starting video inference...")
    sys.stdout.flush()
    pipeline.start()
    pipeline.join()
    print("Inference complete!")
    sys.stdout.flush()

except Exception as e:
    print(f"ERROR: {{str(e)}}")
    import traceback
    traceback.print_exc()
    raise

finally:
    if out:
        out.release()
    csv_file.close()

print("=" * 60)
print(f"SUCCESS: Detection complete!")
print(f"Total unique persons: {{total_unique_people}}")
print(f"Total frames processed: {{frame_count}}")
print("=" * 60)
'''
            
            with open(wrapper_script, 'w') as f:
                f.write(wrapper_content)
            
            # Python 3.11 executable
            python_exe = r"C:\Users\SM\Desktop\Searchie\YOLOv8-HumanDetection\venv_py311\Scripts\python.exe"
            
            # Run detection with real-time output
            progress_bar.progress(25)
            status_placeholder.info("Running detection pipeline...")
            
            process = subprocess.Popen(
                [python_exe, wrapper_script],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                universal_newlines=True
            )
            
            # Read output in real-time
            all_output = []
            progress_value = 25
            
            for line in iter(process.stdout.readline, ''):
                if not line:
                    break
                    
                line = line.strip()
                all_output.append(line)
                
                if line:
                    # Update status with latest message
                    status_placeholder.info(f"Processing... {line[:80]}")
                    
                    # Update progress bar
                    if "Processed" in line and "frames" in line:
                        try:
                            # Extract frame count and update progress
                            parts = line.split()
                            if len(parts) > 1:
                                progress_value = min(75, 25 + (len(all_output) // 5))
                                progress_bar.progress(progress_value / 100.0)
                        except:
                            pass
            
            process.wait()
            result_returncode = process.returncode
            result_stdout = "\n".join(all_output)
            result_stderr = ""
            
            progress_bar.progress(0.75)
            
            # Check results
            if result_returncode == 0 and "SUCCESS" in result_stdout:
                progress_bar.progress(100)
                status_placeholder.success("Detection complete!")
                
                if is_image:
                    # Display results for image
                    st.subheader("Annotated Image")
                    if os.path.exists(output_image):
                        try:
                            st.image(output_image, use_column_width=True)
                        except Exception as e:
                            st.error(f"Error displaying image: {e}")
                            st.write(f"Image file: {output_image}")
                    else:
                        st.warning("Output image file not found")
                    
                    st.subheader("Detection Results")
                    # Extract counts from the output
                    import re
                    unique_match = re.search(r"Total unique persons detected: (\d+)", result_stdout)
                    
                    unique = int(unique_match.group(1)) if unique_match else 0
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("Persons Detected", unique)
                    with col2:
                        st.metric("All Unique", "Yes")
                    
                    st.info("For images: All detected persons are counted as unique (single frame, no tracking needed)")
                    
                    # Download button for image
                    if os.path.exists(output_image):
                        with open(output_image, "rb") as f:
                            st.download_button(
                                label="Download Annotated Image",
                                data=f.read(),
                                file_name="detection_output.jpg",
                                mime="image/jpeg"
                            )
                
                else:
                    # Display results for video (original logic)
                    st.subheader("Annotated Video")
                    if os.path.exists(output_video):
                        try:
                            st.video(output_video)
                        except Exception as e:
                            st.error(f"Error displaying video: {e}")
                            st.write(f"Video file: {output_video}")
                            st.write(f"File size: {os.path.getsize(output_video)} bytes")
                    else:
                        st.error("Output video file not found")
                    
                    st.subheader("Results")
                    if os.path.exists(output_csv):
                        df = pd.read_csv(output_csv)
                        # Display stats
                        col1, col2, col3, col4 = st.columns(4)
                        with col1:
                            st.metric("Total Frames", len(df))
                        with col2:
                            st.metric("Unique People", int(df['unique_total'].max()))
                        with col3:
                            st.metric("Max in Frame", int(df['person_count'].max()))
                        with col4:
                            avg_conf = pd.to_numeric(df['avg_confidence']).mean()
                            st.metric("Avg Confidence", f"{avg_conf:.2%}")
                        
                        # Display data table
                        st.subheader("Frame-by-Frame Data")
                        st.dataframe(df, width='stretch')
                        
                        # Download buttons
                        col1, col2 = st.columns(2)
                        with col1:
                            st.download_button(
                                label="Download CSV Results",
                                data=df.to_csv(index=False),
                                file_name="detection_results.csv",
                                mime="text/csv"
                            )
                        
                        with col2:
                            if os.path.exists(output_video):
                                with open(output_video, "rb") as f:
                                    st.download_button(
                                        label="Download Video",
                                        data=f.read(),
                                        file_name="detection_output.mp4",
                                        mime="video/mp4"
                                    )
                    else:
                        st.error("Could not load results CSV")
            else:
                progress_bar.progress(0)
                status_placeholder.error("Detection failed!")
                
                st.error("Error Details:")
                if result_stderr:
                    st.code(result_stderr, language="text")
                if result_stdout:
                    st.code(result_stdout, language="text")
        
        except subprocess.TimeoutExpired:
            st.error("Detection timed out (exceeded 1 hour)")
        except Exception as e:
            st.error(f"Unexpected error: {str(e)}")
        
        finally:
            # Keep output directory for Streamlit to access
            # Files are preserved in app_outputs folder
            pass

st.divider()
st.markdown("""
### How to use:
1. Upload a **video** (MP4, AVI, MOV, MKV) or **image** (JPG, PNG, BMP)
2. Adjust centroid distance if needed (default: 60 pixels)
3. Run detection by clicking the button
4. View annotated output and statistics
5. Download results

### What it does:
- **Video**: Detects persons in each frame, tracks unique individuals across frames (centroid-based), counts total unique persons, creates annotated video with real-time statistics, exports frame-by-frame detection data to CSV
- **Image**: Detects all persons in the image, tracks bounding boxes, returns annotated image with count and unique detection labels

### Performance:
- Trained on drone footage for aerial person detection
- Fast processing (30+ FPS for video, instant for image)
- Robust centroid tracking prevents double-counting
- Configurable sensitivity via centroid distance threshold
""")

