"""
Job tracking system for football analysis pipeline.
Tracks job status, progress, and detailed processing stages.
"""

import json
import os
from datetime import datetime, timedelta
from enum import Enum
from typing import Dict, List, Optional, Any
import threading
import time


class JobStatus(Enum):
    """Enum for job statuses"""
    PENDING = "pending"
    INITIALIZING = "initializing"
    LOADING_VIDEO = "loading_video"
    PROCESSING_CLIPS = "processing_clips"
    DETECTING_ACTIONS = "detecting_actions"
    TRACKING_PLAYERS = "tracking_players"
    ASSIGNING_TEAMS = "assigning_teams"
    DEPTH_ESTIMATION = "depth_estimation"
    GENERATING_HIGHLIGHTS = "generating_highlights"
    PROCESSING_ASSISTS = "processing_assists"
    FINALIZING = "finalizing"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class ProcessingStage:
    """Represents a processing stage with timing and progress information"""
    def __init__(self, name: str, description: str):
        self.name = name
        self.description = description
        self.start_time = None
        self.end_time = None
        self.progress = 0
        self.total = 0
        self.current_item = ""
        self.error = None
        
    def start(self, total: int = 0):
        """Start this processing stage"""
        self.start_time = datetime.now()
        self.total = total
        self.progress = 0
        
    def update(self, progress: int, current_item: str = ""):
        """Update progress for this stage"""
        self.progress = progress
        self.current_item = current_item
        
    def complete(self):
        """Mark this stage as complete"""
        self.end_time = datetime.now()
        self.progress = self.total if self.total > 0 else 100
        
    def fail(self, error: str):
        """Mark this stage as failed"""
        self.end_time = datetime.now()
        self.error = error
        
    def to_dict(self) -> Dict:
        """Convert to dictionary for JSON serialization"""
        duration = None
        if self.start_time:
            if self.end_time:
                duration = (self.end_time - self.start_time).total_seconds()
            else:
                duration = (datetime.now() - self.start_time).total_seconds()
                
        return {
            "name": self.name,
            "description": self.description,
            "start_time": self.start_time.isoformat() if self.start_time else None,
            "end_time": self.end_time.isoformat() if self.end_time else None,
            "duration_seconds": duration,
            "progress": self.progress,
            "total": self.total,
            "progress_percentage": (self.progress / self.total * 100) if self.total > 0 else 0,
            "current_item": self.current_item,
            "error": self.error,
            "status": "failed" if self.error else ("completed" if self.end_time else ("in_progress" if self.start_time else "pending"))
        }


class Job:
    """Represents a video processing job with detailed tracking"""
    def __init__(self, job_id: str, config: Dict[str, Any]):
        self.job_id = job_id
        self.config = config
        self.status = JobStatus.PENDING
        self.created_at = datetime.now()
        self.started_at = None
        self.completed_at = None
        self.error = None
        self.error_traceback = None
        self.result = None
        
        # Video metadata
        self.video_metadata = {
            "filename": None,
            "duration_seconds": None,
            "fps": None,
            "total_frames": None,
            "width": None,
            "height": None
        }
        
        # Processing stages
        self.stages: Dict[str, ProcessingStage] = {
            "initialization": ProcessingStage("initialization", "Initializing models and loading configurations"),
            "video_loading": ProcessingStage("video_loading", "Loading and validating video file"),
            "clip_extraction": ProcessingStage("clip_extraction", "Extracting video clips for processing"),
            "action_detection": ProcessingStage("action_detection", "Detecting actions using MoViNet"),
            "player_tracking": ProcessingStage("player_tracking", "Tracking players and ball using YOLO"),
            "team_assignment": ProcessingStage("team_assignment", "Assigning players to teams"),
            "depth_estimation": ProcessingStage("depth_estimation", "Estimating depth for 3D metrics"),
            "highlight_generation": ProcessingStage("highlight_generation", "Generating highlight clips"),
            "assist_processing": ProcessingStage("assist_processing", "Processing assists and pass connections"),
            "finalization": ProcessingStage("finalization", "Finalizing results and generating statistics")
        }
        
        # Current stage tracking
        self.current_stage = None
        
        # Processing metrics
        self.metrics = {
            "total_clips_processed": 0,
            "actions_detected": 0,
            "highlights_generated": 0,
            "players_tracked": 0,
            "processing_time_seconds": 0
        }
        
    def start(self):
        """Mark job as started"""
        self.started_at = datetime.now()
        self.status = JobStatus.INITIALIZING
        
    def update_status(self, status: JobStatus):
        """Update job status"""
        self.status = status
        
    def start_stage(self, stage_name: str, total: int = 0):
        """Start a processing stage"""
        if stage_name in self.stages:
            self.stages[stage_name].start(total)
            self.current_stage = stage_name
            
    def update_stage(self, stage_name: str, progress: int, current_item: str = ""):
        """Update progress for a stage"""
        if stage_name in self.stages:
            self.stages[stage_name].update(progress, current_item)
            
    def complete_stage(self, stage_name: str):
        """Complete a processing stage"""
        if stage_name in self.stages:
            self.stages[stage_name].complete()
            
    def fail_stage(self, stage_name: str, error: str):
        """Mark a stage as failed"""
        if stage_name in self.stages:
            self.stages[stage_name].fail(error)
            
    def complete(self, result: Any = None):
        """Mark job as completed"""
        self.completed_at = datetime.now()
        self.status = JobStatus.COMPLETED
        self.result = result
        if self.started_at:
            self.metrics["processing_time_seconds"] = (self.completed_at - self.started_at).total_seconds()
            
    def fail(self, error: str, traceback: str = None):
        """Mark job as failed"""
        self.completed_at = datetime.now()
        self.status = JobStatus.FAILED
        self.error = error
        self.error_traceback = traceback
        if self.current_stage:
            self.fail_stage(self.current_stage, error)
            
    def update_video_metadata(self, metadata: Dict[str, Any]):
        """Update video metadata"""
        self.video_metadata.update(metadata)
        
    def update_metrics(self, metrics: Dict[str, Any]):
        """Update processing metrics"""
        self.metrics.update(metrics)
        
    def to_dict(self) -> Dict:
        """Convert job to dictionary for JSON serialization"""
        processing_time = None
        if self.started_at:
            if self.completed_at:
                processing_time = (self.completed_at - self.started_at).total_seconds()
            else:
                processing_time = (datetime.now() - self.started_at).total_seconds()
                
        return {
            "job_id": self.job_id,
            "status": self.status.value,
            "created_at": self.created_at.isoformat(),
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
            "processing_time_seconds": processing_time,
            "current_stage": self.current_stage,
            "stages": {name: stage.to_dict() for name, stage in self.stages.items()},
            "video_metadata": self.video_metadata,
            "metrics": self.metrics,
            "error": self.error,
            "error_traceback": self.error_traceback,
            "config": self.config
        }


class JobTracker:
    """Singleton job tracker to manage all jobs"""
    _instance = None
    _lock = threading.Lock()
    
    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance.jobs = {}
                    cls._instance.job_logs = {}
                    cls._instance._initialized = False
        return cls._instance
    
    def __init__(self):
        if self._initialized:
            return
        self.jobs: Dict[str, Job] = {}
        self.job_logs: Dict[str, List[Dict]] = {}
        self._initialized = True
        
    def create_job(self, job_id: str, config: Dict[str, Any]) -> Job:
        """Create a new job"""
        job = Job(job_id, config)
        self.jobs[job_id] = job
        self.job_logs[job_id] = []
        return job
        
    def get_job(self, job_id: str) -> Optional[Job]:
        """Get a job by ID"""
        return self.jobs.get(job_id)
        
    def get_all_jobs(self) -> List[Job]:
        """Get all jobs"""
        return list(self.jobs.values())
        
    def add_log(self, job_id: str, level: str, message: str, extra: Dict = None):
        """Add a log entry for a job"""
        if job_id in self.job_logs:
            log_entry = {
                "timestamp": datetime.now().isoformat(),
                "level": level,
                "message": message,
                "extra": extra or {}
            }
            self.job_logs[job_id].append(log_entry)
            
    def get_logs(self, job_id: str, level: str = None, limit: int = None) -> List[Dict]:
        """Get logs for a job, optionally filtered by level"""
        logs = self.job_logs.get(job_id, [])
        if level:
            logs = [log for log in logs if log["level"] == level]
        if limit:
            logs = logs[-limit:]
        return logs
        
    def cleanup_old_jobs(self, hours: int = 24):
        """Remove jobs older than specified hours"""
        cutoff_time = datetime.now() - timedelta(hours=hours)
        jobs_to_remove = []
        
        for job_id, job in self.jobs.items():
            if job.created_at < cutoff_time:
                jobs_to_remove.append(job_id)
                
        for job_id in jobs_to_remove:
            del self.jobs[job_id]
            if job_id in self.job_logs:
                del self.job_logs[job_id]
                
    def save_to_file(self, filepath: str = "jobs_backup.json"):
        """Save all jobs to a JSON file for persistence"""
        data = {
            "jobs": {job_id: job.to_dict() for job_id, job in self.jobs.items()},
            "logs": self.job_logs
        }
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
            
    def load_from_file(self, filepath: str = "jobs_backup.json"):
        """Load jobs from a JSON file"""
        if os.path.exists(filepath):
            with open(filepath, 'r') as f:
                data = json.load(f)
                # Note: This would need more complex deserialization for full Job objects
                # For now, it's mainly for backup/recovery purposes


# Global job tracker instance
job_tracker = JobTracker()
