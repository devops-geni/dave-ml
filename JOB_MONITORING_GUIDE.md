# Job Monitoring & Logging Guide

This guide explains the new job tracking and logging features added to the Football Analysis System.

## Overview

The system now provides:
- **Real-time job tracking** with detailed progress information
- **Comprehensive logging** at multiple levels (DEBUG, INFO, WARNING, ERROR, CRITICAL)
- **Job history** with search and filtering capabilities
- **Performance metrics** for each processing stage
- **Error tracking** with full tracebacks for debugging

## New API Endpoints

### 1. Job Status Endpoint
```
GET /{task_id}/status
```
Returns detailed information about a specific job including:
- Current status and processing stage
- Progress for each stage (with percentage)
- Video metadata (resolution, FPS, duration)
- Processing metrics (clips processed, actions detected, highlights generated)
- Error information if the job failed

Example response:
```json
{
  "job_id": "a2f7e3d1-...",
  "status": "processing_clips",
  "created_at": "2024-01-20T10:30:00",
  "current_stage": "action_detection",
  "stages": {
    "initialization": {
      "name": "initialization",
      "description": "Initializing models and loading configurations",
      "status": "completed",
      "duration_seconds": 5.2,
      "progress_percentage": 100
    },
    "action_detection": {
      "name": "action_detection",
      "description": "Detecting actions using MoViNet",
      "status": "in_progress",
      "progress": 45,
      "total": 120,
      "progress_percentage": 37.5,
      "current_item": "Clip 2700-2760"
    }
  },
  "video_metadata": {
    "filename": "match_2024.mp4",
    "duration_seconds": 5400,
    "fps": 30,
    "total_frames": 162000,
    "width": 1920,
    "height": 1080
  }
}
```

### 2. Job Logs Endpoint
```
GET /{task_id}/logs?level=INFO&limit=100
```
Returns log entries for a specific job with optional filtering:
- `level`: Filter by log level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
- `limit`: Maximum number of log entries to return

### 3. List All Jobs
```
GET /jobs/list?status=completed&limit=50
```
Lists all jobs with optional filtering:
- `status`: Filter by job status (pending, processing, completed, failed, cancelled)
- `limit`: Maximum number of jobs to return

### 4. Active Jobs
```
GET /jobs/active
```
Returns all currently processing jobs with detailed progress information.

### 5. Cancel Job
```
DELETE /jobs/{task_id}
```
Cancels a running job (cannot cancel completed or failed jobs).

## Job Status Values

Jobs progress through the following statuses:

1. **pending** - Job created but not started
2. **initializing** - Loading models and configurations
3. **loading_video** - Reading and validating video file
4. **processing_clips** - Extracting video clips
5. **detecting_actions** - Running MoViNet action detection
6. **tracking_players** - Running YOLO player/ball tracking
7. **assigning_teams** - Assigning players to teams
8. **depth_estimation** - Estimating depth for 3D metrics
9. **generating_highlights** - Creating highlight clips
10. **processing_assists** - Analyzing pass-to-goal connections
11. **finalizing** - Generating final statistics
12. **completed** - Job finished successfully
13. **failed** - Job failed with error
14. **cancelled** - Job cancelled by user

## Monitoring Script Usage

The `monitor_jobs.py` script provides an easy way to monitor jobs:

```bash
# List all active jobs
python monitor_jobs.py active

# List recent jobs (with optional status filter)
python monitor_jobs.py list 20 failed

# Monitor a specific job (updates every 2 seconds)
python monitor_jobs.py monitor <job_id>

# Get current status of a job
python monitor_jobs.py status <job_id>

# View logs for a job
python monitor_jobs.py logs <job_id> ERROR
```

## Log Files

Logs are stored in the `logs/` directory:

- **football_analysis.log** - All logs in JSON format (rotates at 10MB)
- **errors.log** - Only ERROR and CRITICAL logs with full tracebacks
- **performance.log** - Performance metrics for each operation
- **server.log** - FastAPI server logs (if using uvicorn)

## Integration Examples

### Python Client Example
```python
import requests
import time

# Submit a video for processing
response = requests.post(
    "http://localhost:8000/",
    files={"video": open("match.mp4", "rb")}
)
job_id = response.json()["task_id"]

# Monitor job progress
while True:
    status_response = requests.get(f"http://localhost:8000/{job_id}/status")
    job_data = status_response.json()
    
    print(f"Status: {job_data['status']}")
    
    if job_data['status'] in ['completed', 'failed']:
        break
        
    # Show current stage progress
    current_stage = job_data.get('current_stage')
    if current_stage and current_stage in job_data['stages']:
        stage = job_data['stages'][current_stage]
        print(f"Current: {stage['description']} - {stage['progress_percentage']:.1f}%")
    
    time.sleep(2)

# Get results if successful
if job_data['status'] == 'completed':
    results = requests.get(f"http://localhost:8000/{job_id}").json()
    print(f"Highlights generated: {len(results['results']['highlights'])}")
```

### JavaScript/Frontend Example
```javascript
// Submit video and monitor progress
async function processVideo(videoFile) {
    const formData = new FormData();
    formData.append('video', videoFile);
    
    // Submit video
    const response = await fetch('http://localhost:8000/', {
        method: 'POST',
        body: formData
    });
    
    const { task_id } = await response.json();
    
    // Poll for status
    const pollInterval = setInterval(async () => {
        const statusResponse = await fetch(`http://localhost:8000/${task_id}/status`);
        const jobData = await statusResponse.json();
        
        updateUI(jobData);
        
        if (['completed', 'failed', 'cancelled'].includes(jobData.status)) {
            clearInterval(pollInterval);
            handleCompletion(jobData);
        }
    }, 2000);
}
```

## Error Handling

When a job fails, the system captures:
- Error message
- Full Python traceback
- Stage where the error occurred
- Timestamp of failure

Example error response:
```json
{
  "job_id": "...",
  "status": "failed",
  "error": "Error! Input video FPS must be divisible by 30! Your video fps: 25",
  "error_traceback": "Traceback (most recent call last):\n  File ...",
  "stages": {
    "video_loading": {
      "status": "failed",
      "error": "Error! Input video FPS must be divisible by 30! Your video fps: 25"
    }
  }
}
```

## Performance Monitoring

The system tracks performance metrics for each operation:
- Model initialization time
- Video processing time per frame
- Time per processing stage
- GPU utilization (if available)

Access performance logs:
```bash
tail -f logs/performance.log | jq '.'
```

## Troubleshooting

### Common Issues

1. **Job stuck in processing**
   - Check logs: `python monitor_jobs.py logs <job_id>`
   - Look for GPU memory errors
   - Verify NUM_PROCESSES setting

2. **Cannot find job**
   - Jobs are stored in memory by default
   - Restart clears all job history
   - Use job persistence (saved to `jobs_backup.json`)

3. **Logs not appearing**
   - Check `logs/` directory permissions
   - Verify logging is enabled in config
   - Check disk space

### Debug Mode

Enable debug logging for more detailed information:
```python
# In fastapi_app.py
setup_logging(log_level="DEBUG", log_dir="logs")
```

## Best Practices

1. **Monitor long-running jobs** - Use the monitoring script or integrate status checks
2. **Check logs on failure** - Error logs contain valuable debugging information
3. **Set appropriate NUM_PROCESSES** - Based on available GPU memory
4. **Clean up old jobs** - Use the cleanup endpoint periodically
5. **Handle network interruptions** - Implement retry logic in clients

## API Changes Summary

The following endpoints remain unchanged for backward compatibility:
- `GET /` - Process video with default config
- `POST /` - Process uploaded video
- `GET /{task_id}` - Get results (legacy format)

New monitoring endpoints are additive and don't break existing integrations.
