# Troubleshooting Guide

Complete guide to resolving common issues with the Aerial Person Detection System.

## Quick Diagnostics

### Run This First
```bash
# Check Python version
python --version

# Check Streamlit
python -m streamlit --version

# Check Roboflow environment
venv_py311\Scripts\python -c "import inference; print('OK')"

# Check if port is in use
netstat -ano | findstr :8502
```

---

## Common Issues & Solutions

### 1. App Won't Start

#### Error: "Port 8502 already in use"
```
Error: Address already in use
```

**Cause**: Another Streamlit app or process is using the port

**Solution**:
```bash
# Kill all Python processes
Get-Process python | Stop-Process -Force

# Wait a moment
Start-Sleep -Seconds 2

# Start app again
python -m streamlit run app_person_counter.py --server.port=8502
```

**Alternative**: Use different port
```bash
python -m streamlit run app_person_counter.py --server.port=8503
```

---

#### Error: "ModuleNotFoundError: No module named 'streamlit'"
```
ModuleNotFoundError: No module named 'streamlit'
```

**Cause**: Streamlit not installed

**Solution**:
```bash
# Install missing package
pip install streamlit

# Verify installation
python -c "import streamlit; print(streamlit.__version__)"
```

---

#### Error: "ModuleNotFoundError: No module named 'inference'"
```
ModuleNotFoundError: No module named 'inference'
```

**Cause**: Roboflow SDK not installed in Python 3.11 environment

**Solution**:
```bash
# Activate Python 3.11 environment
venv_py311\Scripts\activate

# Install Roboflow
pip install inference-sdk

# Verify
python -c "import inference; print('OK')"
```

---

### 2. Detection Issues

#### No Persons Detected in Image/Video

**Cause 1**: Image/video quality too low
- People not visible clearly
- Image too dark or blurry
- People too small relative to image size

**Solution**:
- Upload clearer, brighter image
- Use higher resolution image
- Ensure people are clearly visible

**Cause 2**: Confidence threshold too high
- Model is uncertain, filtered out

**Solution**:
- Lower confidence threshold (0.35 → 0.25)
- Edit `app_person_counter.py` line 95:
```python
params = {"api_key": API_KEY, "confidence": 0.25}  # Was 0.35
```

**Cause 3**: Wrong model for your image type
- Using aerial model on ground-level photos

**Solution**:
- Use proper model for your data type
- Switch to person detection model if needed

---

#### Too Many False Positives (Detecting Non-People)

**Cause**: Confidence threshold too low

**Solution**:
- Raise confidence threshold (0.35 → 0.45)
- Edit `app_person_counter.py` line 95:
```python
params = {"api_key": API_KEY, "confidence": 0.45}  # Was 0.35
```

---

#### Detected Count Way Too High (Lots of Duplicates)

**Cause**: Centroid distance too high (lenient)

**Solution**:
- Lower centroid distance slider (60 → 40)
- OR in code (app_person_counter.py, line 17):
```python
value=40  # Was 60, stricter tracking
```

---

#### Detected Count Way Too Low (Missing People)

**Cause 1**: Centroid distance too low (strict)

**Solution**:
- Raise centroid distance slider (60 → 80)
- OR in code:
```python
value=80  # Was 60, more lenient
```

**Cause 2**: Confidence threshold too high

**Solution**:
- Lower threshold (0.35 → 0.25)

---

### 3. API Errors

#### Error: "400 Client Error: Bad Request"
```
ERROR: 400 Client Error: Bad Request
```

**Most Common**: Invalid form field name or image format

**Solution**:
- Already fixed in current version
- Ensure image format is JPG/PNG/BMP
- Check internet connection
- Try again in a few seconds

---

#### Error: "403 Forbidden"
```
403 Client Error: Forbidden
```

**Cause**: Invalid or expired API key

**Solution**:
1. Check API key in `app_person_counter.py`:
```python
API_KEY = "mRvlfp67Owtq6gCzmbE1"  # Should be valid
```

2. Generate new API key:
   - Visit https://roboflow.com
   - Log in to workspace
   - Settings → API Keys
   - Copy new key
   - Update in code

---

#### Error: "429 Too Many Requests"
```
429 Client Error: Too Many Requests
```

**Cause**: Exceeded rate limit

**Solution**:
- Wait a few hours for limit to reset
- Upgrade Roboflow account (https://roboflow.com/pricing)
- Use larger batches instead of individual requests

**Check usage**:
- Log in to Roboflow
- Dashboard → API Usage
- See requests used this month

---

#### Error: "Connection timeout"
```
requests.exceptions.ConnectionError: Connection timeout
```

**Cause**: No internet connection or Roboflow API down

**Solution**:
1. Check internet connection:
```bash
ping google.com
```

2. Check if Roboflow is down:
   - Visit https://status.roboflow.com
   - Check their API status

3. Retry after waiting (Roboflow down = temporary)

---

### 4. Video Processing Issues

#### Video Won't Play in Streamlit

**Cause 1**: Video file not created

**Check**:
- Look in `app_outputs/person_detect_[uuid]/`
- File exists: `output_annotated.mp4`?
- File size > 0 bytes?

**Solution**:
- Check detection errors in console
- Ensure detection completed successfully
- Check if "SUCCESS" message appeared

**Cause 2**: Video file corrupted

**Solution**:
```bash
# Verify video file with ffmpeg
ffmpeg -i output_annotated.mp4 -f null -

# If error, file is corrupted
# Re-run detection to regenerate
```

---

#### Video Processing Takes Too Long

**Normal Times**:
- 1 minute video @ 1080p: 5-10 minutes
- 1 minute video @ 720p: 2-3 minutes

**To speed up**:

Option 1: Lower resolution input
```bash
# Convert video to 720p first
ffmpeg -i input.mp4 -vf scale=1280:720 input_720p.mp4
```

Option 2: Skip frames
- Edit detection script (process_frame callback)
- Add: `if frame_count % 2 != 0: return`
- Now processes every 2nd frame (2x faster)

Option 3: Lower confidence
- Change from 0.35 → 0.25

---

#### Video Has Wrong Colors or Artifacts

**Cause**: Codec issues

**Solution**:
- Use different codec in `detect_objects.py`:
```python
# Current
fourcc = cv2.VideoWriter_fourcc(*'mp4v')

# Try alternatives
fourcc = cv2.VideoWriter_fourcc(*'MJPG')  # MJPEG
fourcc = cv2.VideoWriter_fourcc(*'MPEG')  # MPEG
```

---

### 5. CSV Export Issues

#### CSV File Empty or Missing

**Cause 1**: Detection failed

**Check**:
- Look for error messages in console
- Check if detection completed
- File exists: `detection_counts.csv`?

**Solution**:
- Re-run detection
- Check for error messages

**Cause 2**: No persons detected

**Solution**:
- Check image/video quality
- Lower confidence threshold
- Verify correct model being used

---

#### CSV File Has Wrong Data

**Cause**: Incomplete processing

**Solution**:
- Ensure detection runs to completion
- Check for "SUCCESS" message
- Re-run if interrupted

---

### 6. Memory & Performance

#### App Crashes During Processing

**Cause**: Out of memory

**Symptoms**:
- Detection stops mid-way
- App closes suddenly
- System becomes very slow

**Solution**:
1. Close other applications
2. Process smaller videos
3. Restart computer
4. Upgrade RAM if frequent

---

#### Detection Stuck (Not Progressing)

**Cause**: Infinite loop or API hang

**Solution**:
```bash
# Kill the process
Get-Process python | Stop-Process -Force

# Restart
python -m streamlit run app_person_counter.py --server.port=8502
```

---

#### High CPU/Memory Usage

**Normal**: 50-70% CPU, 500MB-1GB RAM

**To reduce**:
- Close browser tabs
- Close other applications
- Process smaller files
- Lower video resolution

---

### 7. File & Disk Issues

#### Error: "Permission Denied"
```
PermissionError: [Errno 13] Permission denied
```

**Cause**: Can't write to output directory

**Solution**:
1. Check folder permissions:
   - Right-click `app_outputs`
   - Properties → Security
   - Ensure "Full Control" for your user

2. Change output directory:
   - Edit `app_person_counter.py` line 31
   - Use different folder path

---

#### Error: "No Space Left on Device"
```
OSError: [Errno 28] No space left on device
```

**Cause**: Disk full

**Solution**:
```bash
# Check disk space
Get-Volume

# Clean up
# Delete old detection results in app_outputs/
# Delete temp files
# Empty Recycle Bin
```

---

#### Files Not Saving

**Cause 1**: Wrong directory path

**Check**:
- File path correct?
- Directory exists?
- Write permissions?

**Solution**:
- Use absolute paths
- Create directory first
- Check permissions

**Cause 2**: App crashes before saving

**Solution**:
- Check for errors
- Ensure full completion
- Verify disk space

---

### 8. Environment Issues

#### "Python 3.11 not found" or "venv_py311 doesn't exist"

**Solution**:
```bash
# Create Python 3.11 virtual environment
python -m venv venv_py311

# Activate it
venv_py311\Scripts\activate

# Install dependencies
pip install inference-sdk opencv-python-headless requests pandas
```

---

#### "Command not recognized: streamlit"

**Cause**: Streamlit installed in wrong environment

**Solution**:
```bash
# Ensure you're using system Python (not venv_py311)
python -m streamlit --version

# If still fails
pip install streamlit
```

---

#### Different Results on Different Runs

**Cause 1**: Model has slight randomness

**Solution**:
- Normal behavior
- Results should be ~similar

**Cause 2**: API key changed

**Solution**:
- Verify API key in code
- Check Roboflow workspace

---

### 9. Windows-Specific Issues

#### "charmap codec can't encode character" (Emoji Error)

**Cause**: Emoji or special characters in output

**Status**: Already fixed in current version

**If still occurs**:
- Remove emoji from code
- Use ASCII characters only

---

#### "Script execution policy" Error

```
cannot be loaded because running scripts is disabled
```

**Solution**:
```powershell
# Run PowerShell as Administrator
# Then:
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

---

### 10. Network Issues

#### "Failed to connect to Roboflow"

**Cause**: Network/firewall issue

**Check**:
```bash
# Test connection to Roboflow
ping api.roboflow.com

# Test HTTPS connection
curl https://api.roboflow.com
```

**Solution**:
1. Check internet connection
2. Disable VPN if active
3. Check firewall settings
4. Try from different network

---

## Getting Help

### Debug Information to Provide

When reporting an issue, provide:

1. **Error message** (full text)
2. **Python version**: `python --version`
3. **OS info**: Windows 10/11, build number
4. **Steps to reproduce** (exact sequence)
5. **System specs**: CPU, RAM, disk space
6. **Console output** (copy entire error log)
7. **Screenshots** of error message

### Where to Get Support

**For Roboflow Issues**:
- https://github.com/roboflow/inference/issues
- https://roboflow.com/contact

**For Streamlit Issues**:
- https://discuss.streamlit.io/
- https://github.com/streamlit/streamlit/issues

**For General Help**:
- Check this guide first
- Review log files
- Try with sample data

---

## Log File Locations

### Streamlit Logs
```
C:\Users\[username]\.streamlit\logs\
```

### Application Output
- Check terminal/console window
- All output printed to console

### Detection Logs
- Check `app_outputs/person_detect_[uuid]/` folder
- Look at printed output during processing

---

## Testing Checklist

✅ **Before reporting issue**:

- [ ] Restarted app (`Get-Process python | Stop-Process -Force`)
- [ ] Closed other applications
- [ ] Checked internet connection
- [ ] Updated all packages (`pip install --upgrade`)
- [ ] Tried with sample data (`drone_footage.mp4`)
- [ ] Checked Python version (3.11+ for Roboflow, 3.13 for app)
- [ ] Verified API key is valid
- [ ] Checked disk space (>2GB free)
- [ ] Confirmed file permissions
- [ ] Tried from fresh browser window

---

## Recovery Steps

### Nuclear Option (Full Reset)

```bash
# 1. Stop everything
Get-Process python | Stop-Process -Force

# 2. Delete virtual environment
rmdir /s /q venv_py311

# 3. Recreate environment
python -m venv venv_py311
venv_py311\Scripts\activate

# 4. Reinstall Roboflow dependencies
pip install inference-sdk opencv-python-headless requests pandas

# 5. Clear app outputs (optional)
rmdir /s /q app_outputs

# 6. Start fresh
python -m streamlit run app_person_counter.py --server.port=8502
```

---

**Last Updated**: January 3, 2026

**Common Fix Time**: 2-5 minutes for most issues
