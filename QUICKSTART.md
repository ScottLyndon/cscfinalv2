# Quick Start Guide

Get the Aerial Person Detection System up and running in 5 minutes.

## 📋 Prerequisites

- ✅ Windows 10/11
- ✅ Python 3.11+ installed
- ✅ Internet connection
- ✅ 2GB free disk space

## 🚀 5-Minute Setup

### Step 1: Open Terminal (1 min)
```bash
# Open PowerShell or Command Prompt
# Navigate to project folder
cd c:\Users\SM\Desktop\Searchie\YOLOv8-HumanDetection
```

### Step 2: Start the App (30 sec)
```bash
python -m streamlit run app_person_counter.py --server.port=8502
```

**You should see**:
```
  You can now view your Streamlit app in your browser.
  Local URL: http://localhost:8502
```

### Step 3: Open Browser (30 sec)
Click the link or open: **http://localhost:8502**

### Step 4: Upload & Detect (3 min)
1. Click "Browse Files"
2. Select a video (MP4, AVI, MOV, MKV) or image (JPG, PNG)
3. Click "Run Detection"
4. Wait for results

## 📹 First Test

### Test with Sample Video
```bash
# Use the included drone_footage.mp4
# Expected results:
# - Detections: ~47 unique persons
# - Processing time: 2-3 minutes
# - Output: annotated video + CSV data
```

### Test with Your Own Image
```bash
# Upload any aerial or crowd photo
# Expected: Detection results within 5 seconds
```

## ✅ Common First-Time Questions

**Q: Where are the results?**
A: In the app, scroll down after detection completes. Download buttons appear at the bottom.

**Q: Can I cancel detection?**
A: Yes, refresh the page in your browser to stop.

**Q: How long will it take?**
A: ~3 minutes per minute of 1080p video. Images are instant (~5 seconds).

**Q: Where are the downloaded files?**
A: Check your browser's Downloads folder. Look for `detection_output.*` files.

**Q: Can I adjust sensitivity?**
A: Yes! Use the "Centroid Distance" slider (30-150 pixels). Higher = more detections.

## 🎯 Quick Settings

**Default Settings (Recommended)**:
- Centroid Distance: 60 pixels
- Confidence: 0.35 (35%)

**Adjust if**:
- **Too many duplicates**: Lower centroid distance (30-40)
- **Missing people**: Raise centroid distance (80-100)
- **Too many false detections**: Raise confidence in code (0.45)

## 🔧 Stop the App

```bash
# In the terminal, press:
Ctrl + C

# If it doesn't work:
Get-Process python | Stop-Process -Force
```

## 📊 Understanding Results

### Video Results
```
Total Frames: 900
Unique People: 47
Max in Frame: 8
Avg Confidence: 87%
```

### Image Results
```
Persons Detected: 12
All Unique: Yes
```

## 💾 Download Your Results

After detection completes:

1. **Annotated Video** (MP4)
   - Click "Download Video"
   - Shows bounding boxes around people

2. **Detection Data** (CSV)
   - Click "Download CSV Results"
   - Frame-by-frame statistics
   - Open in Excel

3. **Annotated Image** (JPG)
   - Click "Download Annotated Image"
   - Shows person count and boxes

## 🆘 If Something Goes Wrong

### App Won't Start
```bash
# Kill old processes
Get-Process python | Stop-Process -Force

# Wait a moment
Start-Sleep -Seconds 2

# Try again
python -m streamlit run app_person_counter.py --server.port=8502
```

### Port Already in Use
```bash
# Use different port
python -m streamlit run app_person_counter.py --server.port=8503
```

### Detection Fails
1. Check internet connection
2. Try with sample video first
3. Check if image/video is valid
4. See [TROUBLESHOOTING.md](TROUBLESHOOTING.md)

## 📚 Next Steps

- ✅ Try with your own videos/images
- ✅ Adjust sensitivity settings (see [CONFIGURATION.md](CONFIGURATION.md))
- ✅ Read full [README.md](README.md)
- ✅ Check [TROUBLESHOOTING.md](TROUBLESHOOTING.md) for issues

## 🎓 Common Workflows

### Workflow 1: Detect People in Drone Video
```
1. Upload drone video
2. Wait 2-3 minutes
3. View results
4. Download annotated video
5. Share with team
```

### Workflow 2: Count Crowd in Photo
```
1. Upload photo
2. Wait <5 seconds
3. View person count
4. Download annotated image
```

### Workflow 3: Analyze Detection Quality
```
1. Upload video
2. Adjust centroid distance slider
3. Compare results
4. Find optimal setting
5. Export data
```

## 💡 Pro Tips

1. **Larger videos = more accurate**: 1080p detects better than 720p
2. **Good lighting helps**: Dark videos detect fewer people
3. **Steady camera works best**: Shaky videos may duplicate persons
4. **Test first**: Try sample video before processing large files
5. **Save settings**: Note your preferred centroid distance for future runs

## 🔐 API Key

The app includes a demo API key for testing. For production use:

1. Visit https://roboflow.com
2. Create free account
3. Get your API key
4. Edit `app_person_counter.py` line 74
5. Replace demo key with yours

## 🎬 Example Workflow

**Your First Detection** (5 minutes):

```
T=0:00 → Open terminal
T=0:30 → Start app (python -m streamlit run...)
T=1:00 → Browser opens to http://localhost:8502
T=1:30 → Upload drone_footage.mp4
T=2:00 → Click "Run Detection"
T=5:00 → Detection complete!
T=5:30 → View results (47 unique persons)
T=6:00 → Download annotated video
T=6:30 → Done!
```

## 📞 Getting Help

**Check these first**:
1. [TROUBLESHOOTING.md](TROUBLESHOOTING.md) - Solutions for common issues
2. [CONFIGURATION.md](CONFIGURATION.md) - How to adjust settings
3. [README.md](README.md) - Full documentation

**For Roboflow issues**:
- https://github.com/roboflow/inference/issues

## ✨ You're Ready!

Start the app and try your first detection now:

```bash
python -m streamlit run app_person_counter.py --server.port=8502
```

Open: http://localhost:8502

Happy detecting! 🎯

---

**First Run Time**: ~5 minutes  
**Detection Time**: 2-3 min/min video, <5 sec for images  
**Difficulty**: ⭐ Very Easy

