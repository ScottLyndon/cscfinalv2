#!/usr/bin/env python3
"""
YOLOv8 Person Detection on Drone Footage
Detects and counts people in video with unique person tracking
"""

from ultralytics import YOLO
import cv2
import os
import csv

# Configuration
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_VIDEO = os.path.join(SCRIPT_DIR, "..", "drone_footage.mp4")
OUTPUT_VIDEO = os.path.join(SCRIPT_DIR, "output_persons_detected.mp4")
OUTPUT_CSV = os.path.join(SCRIPT_DIR, "detection_counts.csv")
MODEL_PATH = os.path.join(SCRIPT_DIR, "best.pt")
CONFIDENCE_THRESHOLD = 0.25  # Lower threshold to catch more people
FRAME_SKIP = 1  # Process every frame for accuracy
CENTROID_DISTANCE = 60  # Centroid proximity for tracking same person
MAX_BOX_AREA = 15000  # Max pixels for box (filters out large buildings)
MIN_BOX_AREA = 80  # Min pixels for box (filters out tiny noise)

print(f"Confidence threshold: {CONFIDENCE_THRESHOLD}")
print(f"Box area range: {MIN_BOX_AREA}-{MAX_BOX_AREA} pixels")
print(f"Centroid distance: {CENTROID_DISTANCE} pixels")
print(f"Processing every {FRAME_SKIP} frame(s) for accuracy...")
print(f"Input video: {INPUT_VIDEO}")
print(f"Output video: {OUTPUT_VIDEO}")
print(f"Output CSV: {OUTPUT_CSV}")

# Load YOLOv8 model
print("\nLoading YOLOv8 model...")
print(f"Model path: {MODEL_PATH}")
model = YOLO(MODEL_PATH)

# Open video
cap = cv2.VideoCapture(INPUT_VIDEO)
if not cap.isOpened():
    print(f"ERROR: Cannot open video: {INPUT_VIDEO}")
    exit(1)

# Video properties
fps = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

print(f"\nVideo Info:")
print(f"  Resolution: {width}x{height}")
print(f"  FPS: {fps}")
print(f"  Total Frames: {total_frames}")

# Create video writer
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, fps, (width, height))

# Open CSV file
csv_file = open(OUTPUT_CSV, 'w', newline='')
csv_writer = csv.DictWriter(csv_file, fieldnames=['frame', 'person_count', 'min_confidence', 'max_confidence', 'avg_confidence'])
csv_writer.writeheader()

# Detection tracking
frame_count = 0
total_unique_people = 0
unique_person_centroids = []  # Track centroid positions of unique people

def get_centroid(x1, y1, x2, y2):
    """Calculate centroid of bounding box"""
    return ((x1 + x2) // 2, (y1 + y2) // 2)

def is_same_person(centroid1, centroid2, threshold=CENTROID_DISTANCE):
    """Check if two centroids are close enough to be same person"""
    dist = ((centroid1[0] - centroid2[0])**2 + (centroid1[1] - centroid2[1])**2)**0.5
    return dist < threshold

print("\nStarting detection...")
print("-" * 50)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    
    frame_count += 1
    
    # Run YOLOv8 detection on every frame
    results = model(frame, conf=CONFIDENCE_THRESHOLD, verbose=False)
    
    # Get detections
    detections = results[0]
    boxes = detections.boxes
    
    person_count = 0
    confidences = []
    last_boxes = []  # Reset boxes for this frame
    
    # Process detections
    if boxes is not None and len(boxes) > 0:
        for box in boxes:
            # YOLO person class is 0
            cls = int(box.cls[0])
            if cls == 0:  # Person class
                # Get box coordinates
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                box_area = (x2 - x1) * (y2 - y1)
                
                # Filter by box size (exclude very large boxes like buildings)
                if box_area < MIN_BOX_AREA or box_area > MAX_BOX_AREA:
                    continue
                
                person_count += 1
                conf = float(box.conf[0])
                confidences.append(conf)
                
                # Store box info for drawing
                last_boxes.append((x1, y1, x2, y2, conf))
                
                # Track unique people by centroid proximity
                centroid = get_centroid(x1, y1, x2, y2)
                is_new_person = True
                
                for existing_centroid in unique_person_centroids:
                    if is_same_person(centroid, existing_centroid):
                        is_new_person = False
                        break
                
                if is_new_person:
                    unique_person_centroids.append(centroid)
    
    # Update unique person count
    total_unique_people = len(unique_person_centroids)
    
    # Save to CSV
    avg_conf = (sum(confidences) / len(confidences)) if confidences else 0.0
    min_conf = min(confidences) if confidences else 0.0
    max_conf = max(confidences) if confidences else 0.0
    
    csv_writer.writerow({
        'frame': frame_count,
        'person_count': person_count,
        'min_confidence': f"{min_conf:.3f}",
        'max_confidence': f"{max_conf:.3f}",
        'avg_confidence': f"{avg_conf:.3f}"
    })
    
    # Draw detections on frame
    for box_data in last_boxes:
        x1, y1, x2, y2, conf = box_data
        
        # Draw bounding box (green)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        # Draw confidence (white)
        cv2.putText(frame, f"{conf:.2f}", (x1, y1-5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    
    # Draw statistics on frame
    cv2.putText(frame, f"Frame: {frame_count}/{total_frames}", (15, 30), 
               cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    cv2.putText(frame, f"Persons in Frame: {person_count}", (15, 70), 
               cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2)
    cv2.putText(frame, f"Total Unique Persons: {total_unique_people}", (15, 115), 
               cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 2)
    
    # Write frame to video
    out.write(frame)
    
    # Print progress every 30 frames
    if frame_count % 30 == 0:
        progress = (frame_count / total_frames) * 100
        print(f"Frame {frame_count:4d}/{total_frames} ({progress:5.1f}%) - {person_count} people | Total unique: {total_unique_people}")

# Cleanup
cap.release()
out.release()
csv_file.close()

print("-" * 50)
print(f"\n✓ Detection complete!")
print(f"  Frames processed: {frame_count}")
print(f"  Total unique persons detected: {total_unique_people}")
print(f"  Output video: {OUTPUT_VIDEO}")
print(f"  Output CSV: {OUTPUT_CSV}")
