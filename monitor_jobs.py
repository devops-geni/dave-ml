#!/usr/bin/env python3
"""
Job monitoring script for Football Analysis API
This script demonstrates how to monitor jobs and view their progress
"""

import requests
import time
import sys
import json
from datetime import datetime
from typing import Optional

API_BASE_URL = "http://localhost:8000"


def format_duration(seconds: Optional[float]) -> str:
    """Format duration in seconds to human readable string"""
    if seconds is None:
        return "N/A"
    
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    
    if hours > 0:
        return f"{hours}h {minutes}m {secs}s"
    elif minutes > 0:
        return f"{minutes}m {secs}s"
    else:
        return f"{secs}s"


def print_job_status(job_data: dict, detailed: bool = False):
    """Print job status in a formatted way"""
    job_id = job_data['job_id']
    status = job_data['status']
    created_at = job_data['created_at']
    processing_time = job_data.get('processing_time_seconds')
    
    print(f"\n{'='*60}")
    print(f"Job ID: {job_id}")
    print(f"Status: {status}")
    print(f"Created: {created_at}")
    print(f"Processing Time: {format_duration(processing_time)}")
    
    if job_data.get('video_metadata'):
        meta = job_data['video_metadata']
        print(f"\nVideo Info:")
        print(f"  - File: {meta.get('filename', 'N/A')}")
        print(f"  - Duration: {format_duration(meta.get('duration_seconds'))}")
        print(f"  - Resolution: {meta.get('width')}x{meta.get('height')}")
        print(f"  - FPS: {meta.get('fps')}")
        print(f"  - Total Frames: {meta.get('total_frames')}")
    
    if job_data.get('metrics'):
        metrics = job_data['metrics']
        print(f"\nProcessing Metrics:")
        print(f"  - Clips Processed: {metrics.get('total_clips_processed', 0)}")
        print(f"  - Actions Detected: {metrics.get('actions_detected', 0)}")
        print(f"  - Highlights Generated: {metrics.get('highlights_generated', 0)}")
    
    if detailed and job_data.get('stages'):
        print(f"\nProcessing Stages:")
        for stage_name, stage in job_data['stages'].items():
            if stage['status'] != 'pending':
                progress = ""
                if stage['total'] > 0:
                    progress = f" ({stage['progress']}/{stage['total']} - {stage['progress_percentage']:.1f}%)"
                
                duration = format_duration(stage.get('duration_seconds'))
                print(f"  - {stage['description']}: {stage['status']}{progress} [{duration}]")
                
                if stage.get('error'):
                    print(f"    ERROR: {stage['error']}")
    
    if job_data.get('error'):
        print(f"\nError: {job_data['error']}")
        if detailed and job_data.get('error_traceback'):
            print(f"\nTraceback:\n{job_data['error_traceback']}")


def monitor_job(job_id: str, interval: int = 2):
    """Monitor a specific job until completion"""
    print(f"Monitoring job {job_id}...")
    
    while True:
        try:
            response = requests.get(f"{API_BASE_URL}/{job_id}/status")
            if response.status_code == 404:
                print(f"Job {job_id} not found!")
                break
                
            response.raise_for_status()
            job_data = response.json()
            
            # Clear screen (works on most terminals)
            print("\033[2J\033[H", end="")
            
            print_job_status(job_data, detailed=True)
            
            status = job_data['status']
            if status in ['completed', 'failed', 'cancelled']:
                print(f"\n\nJob {status}!")
                break
            
            time.sleep(interval)
            
        except requests.exceptions.RequestException as e:
            print(f"Error fetching job status: {e}")
            break
        except KeyboardInterrupt:
            print("\n\nMonitoring stopped by user")
            break


def list_active_jobs():
    """List all active jobs"""
    try:
        response = requests.get(f"{API_BASE_URL}/jobs/active")
        response.raise_for_status()
        data = response.json()
        
        print(f"\nActive Jobs: {data['active_jobs_count']}")
        
        if data['active_jobs_count'] == 0:
            print("No active jobs running")
        else:
            for job in data['jobs']:
                print_job_status(job, detailed=False)
                
    except requests.exceptions.RequestException as e:
        print(f"Error fetching active jobs: {e}")


def list_all_jobs(limit: int = 10, status_filter: Optional[str] = None):
    """List all jobs with optional filtering"""
    try:
        params = {"limit": limit}
        if status_filter:
            params["status"] = status_filter
            
        response = requests.get(f"{API_BASE_URL}/jobs/list", params=params)
        response.raise_for_status()
        data = response.json()
        
        print(f"\nTotal Jobs: {data['total_jobs']}")
        
        for job in data['jobs']:
            created = datetime.fromisoformat(job['created_at']).strftime("%Y-%m-%d %H:%M:%S")
            status_emoji = {
                "completed": "✅",
                "failed": "❌",
                "processing": "⚡",
                "pending": "⏳",
                "cancelled": "🚫"
            }.get(job['status'], "❓")
            
            print(f"\n{status_emoji} {job['job_id']}")
            print(f"   Status: {job['status']}")
            print(f"   Created: {created}")
            print(f"   Video: {job.get('video_filename', 'N/A')}")
            if job.get('error'):
                print(f"   Error: {job['error']}")
                
    except requests.exceptions.RequestException as e:
        print(f"Error fetching jobs: {e}")


def view_job_logs(job_id: str, level: Optional[str] = None, limit: int = 50):
    """View logs for a specific job"""
    try:
        params = {"limit": limit}
        if level:
            params["level"] = level
            
        response = requests.get(f"{API_BASE_URL}/{job_id}/logs", params=params)
        response.raise_for_status()
        data = response.json()
        
        print(f"\nLogs for Job {job_id} (showing {len(data['logs'])} of {data['total_logs']} logs)")
        print("="*80)
        
        for log in data['logs']:
            timestamp = datetime.fromisoformat(log['timestamp']).strftime("%H:%M:%S.%f")[:-3]
            level = log['level']
            message = log['message']
            
            # Color coding for log levels
            level_colors = {
                "DEBUG": "\033[36m",    # Cyan
                "INFO": "\033[32m",     # Green
                "WARNING": "\033[33m",  # Yellow
                "ERROR": "\033[31m",    # Red
                "CRITICAL": "\033[35m"  # Magenta
            }
            color = level_colors.get(level, "")
            reset = "\033[0m" if color else ""
            
            print(f"{timestamp} [{color}{level:8}{reset}] {message}")
            
            if log.get('extra'):
                print(f"            Extra: {json.dumps(log['extra'], indent=12)}")
                
    except requests.exceptions.RequestException as e:
        print(f"Error fetching logs: {e}")


def main():
    """Main function with CLI interface"""
    if len(sys.argv) < 2:
        print("Football Analysis Job Monitor")
        print("\nUsage:")
        print("  python monitor_jobs.py active                    - List active jobs")
        print("  python monitor_jobs.py list [limit] [status]     - List all jobs")
        print("  python monitor_jobs.py monitor <job_id>          - Monitor specific job")
        print("  python monitor_jobs.py status <job_id>           - Get job status")
        print("  python monitor_jobs.py logs <job_id> [level]     - View job logs")
        sys.exit(1)
    
    command = sys.argv[1]
    
    if command == "active":
        list_active_jobs()
    
    elif command == "list":
        limit = int(sys.argv[2]) if len(sys.argv) > 2 else 10
        status_filter = sys.argv[3] if len(sys.argv) > 3 else None
        list_all_jobs(limit, status_filter)
    
    elif command == "monitor":
        if len(sys.argv) < 3:
            print("Error: job_id required")
            sys.exit(1)
        monitor_job(sys.argv[2])
    
    elif command == "status":
        if len(sys.argv) < 3:
            print("Error: job_id required")
            sys.exit(1)
        
        response = requests.get(f"{API_BASE_URL}/{sys.argv[2]}/status")
        if response.status_code == 404:
            print(f"Job {sys.argv[2]} not found!")
        else:
            response.raise_for_status()
            print_job_status(response.json(), detailed=True)
    
    elif command == "logs":
        if len(sys.argv) < 3:
            print("Error: job_id required")
            sys.exit(1)
        
        job_id = sys.argv[2]
        level = sys.argv[3] if len(sys.argv) > 3 else None
        view_job_logs(job_id, level)
    
    else:
        print(f"Unknown command: {command}")
        sys.exit(1)


if __name__ == "__main__":
    main()
