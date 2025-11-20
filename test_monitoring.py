#!/usr/bin/env python3
"""
Test script to demonstrate the new monitoring capabilities
"""

import requests
import time
import json

API_URL = "http://localhost:8000"

def test_monitoring():
    """Test the monitoring features with the default video"""
    print("Testing Football Analysis Monitoring System")
    print("="*50)
    
    # 1. Start processing with default video
    print("\n1. Starting video processing...")
    response = requests.get(f"{API_URL}/")
    data = response.json()
    job_id = data['task_id']
    print(f"   Job ID: {job_id}")
    print(f"   Status URL: {API_URL}{data['status_url']}")
    print(f"   Logs URL: {API_URL}{data['logs_url']}")
    
    # 2. Monitor job progress
    print("\n2. Monitoring job progress...")
    previous_stage = None
    
    while True:
        # Get job status
        status_response = requests.get(f"{API_URL}/{job_id}/status")
        job_data = status_response.json()
        
        current_status = job_data['status']
        current_stage = job_data.get('current_stage')
        
        # Print stage changes
        if current_stage != previous_stage:
            print(f"\n   Stage: {current_stage or 'N/A'}")
            previous_stage = current_stage
        
        # Print progress for current stage
        if current_stage and current_stage in job_data['stages']:
            stage = job_data['stages'][current_stage]
            if stage['total'] > 0:
                progress = stage['progress_percentage']
                bar_length = 30
                filled = int(bar_length * progress / 100)
                bar = '█' * filled + '░' * (bar_length - filled)
                print(f"   [{bar}] {progress:.1f}% - {stage['current_item']}", end='\r')
        
        # Check if job is complete
        if current_status in ['completed', 'failed', 'cancelled']:
            print(f"\n\n   Final Status: {current_status}")
            break
        
        time.sleep(1)
    
    # 3. Show final metrics
    if job_data['status'] == 'completed':
        print("\n3. Job Metrics:")
        metrics = job_data.get('metrics', {})
        print(f"   - Processing Time: {job_data.get('processing_time_seconds', 0):.2f}s")
        print(f"   - Clips Processed: {metrics.get('total_clips_processed', 0)}")
        print(f"   - Actions Detected: {metrics.get('actions_detected', 0)}")
        print(f"   - Highlights Generated: {metrics.get('highlights_generated', 0)}")
        
        # Get results
        results_response = requests.get(f"{API_URL}/{job_id}")
        results = results_response.json()
        
        if results['status'] == 'completed':
            stats = results['results']['statistics']['overall']
            print("\n4. Match Statistics:")
            for action, count in stats.items():
                print(f"   - {action.capitalize()}: {count}")
    
    # 4. Show some logs
    print("\n5. Recent Logs:")
    logs_response = requests.get(f"{API_URL}/{job_id}/logs", params={"limit": 5})
    logs_data = logs_response.json()
    
    for log in logs_data['logs'][-5:]:  # Show last 5 logs
        timestamp = log['timestamp'].split('T')[1].split('.')[0]
        print(f"   [{timestamp}] {log['level']:8} - {log['message']}")
    
    # 5. Show error details if failed
    if job_data['status'] == 'failed':
        print("\n6. Error Details:")
        print(f"   Error: {job_data.get('error', 'Unknown error')}")
        if job_data.get('error_traceback'):
            print("\n   Traceback:")
            for line in job_data['error_traceback'].split('\n')[:10]:
                print(f"   {line}")


if __name__ == "__main__":
    try:
        test_monitoring()
    except requests.exceptions.ConnectionError:
        print("Error: Cannot connect to API. Make sure the server is running.")
        print("Start the server with: python fastapi_app.py")
    except KeyboardInterrupt:
        print("\n\nTest interrupted by user")
    except Exception as e:
        print(f"Error: {e}")
