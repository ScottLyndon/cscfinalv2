from inference import InferencePipeline
import cv2
import os
import csv

INPUT_VIDEO = os.path.join(os.path.dirname(__file__), "..", "drone_footage.mp4")
OUTPUT_VIDEO = "output_annotated.mp4"
OUTPUT_CSV = "detection_counts.csv"

out = None
frame_count = 0
csv_file = None
csv_writer = None
unique_person_centroids = []  # Track centroid of each unique person
total_unique_people = 0
CENTROID_DISTANCE = 60  # Max distance to consider same person

def get_centroid(box):
    """Get centroid from bounding box coordinates"""
    x1, y1, x2, y2 = box
    return ((x1 + x2) // 2, (y1 + y2) // 2)

def is_same_person(centroid1, centroid2, threshold=CENTROID_DISTANCE):
    """Check if two centroids are close enough to be same person"""
    dist = ((centroid1[0] - centroid2[0])**2 + (centroid1[1] - centroid2[1])**2)**0.5
    return dist < threshold

def process_frame(result, video_frame):
    global out, frame_count, csv_writer, unique_person_centroids, total_unique_people
    frame_count += 1
    
    count = result.get("count_objects", 0)
    
    # Track unique people by their bounding box centroids
    predictions = result.get("predictions")
    if predictions and hasattr(predictions, 'xyxy') and len(predictions.xyxy) > 0:
        for box_coords in predictions.xyxy:
            x1, y1, x2, y2 = box_coords
            centroid = get_centroid((x1, y1, x2, y2))
            
            # Check if this person is already tracked
            is_new_person = True
            for existing_centroid in unique_person_centroids:
                if is_same_person(centroid, existing_centroid):
                    is_new_person = False
                    break
            
            # Add new unique person
            if is_new_person:
                unique_person_centroids.append(centroid)
                total_unique_people += 1
    
    # Save to CSV file
    if csv_writer:
        predictions = result.get("predictions")
        confidences = []
        if predictions:
            # predictions is a Detections object with confidence attribute
            if hasattr(predictions, 'confidence') and predictions.confidence is not None:
                confidences = predictions.confidence.tolist() if hasattr(predictions.confidence, 'tolist') else list(predictions.confidence)
        
        avg_conf = (sum(confidences) / len(confidences)) if confidences else 0
        min_conf = min(confidences) if confidences else 0
        max_conf = max(confidences) if confidences else 0
        
        csv_writer.writerow({
            'frame': frame_count,
            'person_count': count,
            'unique_total': total_unique_people,
            'min_confidence': f"{min_conf:.3f}",
            'max_confidence': f"{max_conf:.3f}",
            'avg_confidence': f"{avg_conf:.3f}"
        })
    
    # Print summary every 30 frames
    if frame_count % 30 == 0:
        print(f"Frame {frame_count}: {count} people in frame | Total unique: {total_unique_people}")
    
    # The workflow outputs an image
    if result.get("output_image"):
        frame = result["output_image"].numpy_image
        
        # Draw person count on the frame
        cv2.putText(frame, f"Frame Count: {count}", (20, 40), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2)
        cv2.putText(frame, f"Total Unique: {total_unique_people}", (20, 90), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 2)
        cv2.putText(frame, f"Frame: {frame_count}", (20, 140), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 1)
        
        if out is None:
            height, width = frame.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, 30, (width, height))
            print(f"Output: {width}x{height}")
        
        out.write(frame)

print("Running Roboflow workflow locally...")

# Open CSV file for logging
csv_file = open(OUTPUT_CSV, 'w', newline='')
csv_writer = csv.DictWriter(csv_file, fieldnames=['frame', 'person_count', 'unique_total', 'min_confidence', 'max_confidence', 'avg_confidence'])
csv_writer.writeheader()

pipeline = InferencePipeline.init_with_workflow(
    api_key="mRvlfp67Owtq6gCzmbE1",
    workspace_name="skyguardian",
    workflow_id="detect-count-and-visualize-2",
    video_reference=INPUT_VIDEO,
    max_fps=30,
    on_prediction=process_frame
)

pipeline.start()
pipeline.join()

if out:
    out.release()
    print(f"[DONE] {OUTPUT_VIDEO}")

if csv_file:
    csv_file.close()
    print(f"[SAVED] {OUTPUT_CSV}")

print(f"\n===== FINAL SUMMARY =====")
print(f"Total Unique People Detected: {total_unique_people}")
print(f"Total Frames Processed: {frame_count}")

cv2.destroyAllWindows()
