import os
script_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(script_dir)
from fastapi import FastAPI, BackgroundTasks, UploadFile, File, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import json
import uuid
import shutil
import tempfile
from pathlib import Path
import traceback
from typing import Optional, List
from datetime import datetime
from dotenv import load_dotenv
import requests

from src.job_tracker import job_tracker, JobStatus
from src.logging_config import setup_logging, get_logger

# Load environment variables from .env file
load_dotenv(override=True)

# Setup logging
setup_logging(log_level="INFO", log_dir="logs")
system_logger = get_logger(__name__)

app = FastAPI(title="Football Analysis API", version="1.0.0")

# Add CORS to allow browser clients to call the API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Consider restricting in production
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"]
)

# Legacy result storage for backward compatibility
result = {}

# Firebase service instance
firebase_service = None

@app.get("/health")
def health():
    return {"status": "ok"}

# ---------------------------
# Resumable upload endpoints
# ---------------------------

RESUMABLE_DIR = Path("resumable")
RESUMABLE_DIR.mkdir(exist_ok=True)

from pydantic import BaseModel

class InitRequest(BaseModel):
    filename: str
    totalSize: int
    chunkSize: int
    mimeType: str | None = None

@app.post("/uploads/resumable/init")
async def resumable_init(req: InitRequest):
    session_id = str(uuid.uuid4())
    session_dir = RESUMABLE_DIR / session_id
    session_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "filename": req.filename,
        "totalSize": req.totalSize,
        "chunkSize": req.chunkSize,
        "mimeType": req.mimeType,
        "receivedBytes": 0,
        "receivedChunks": {}
    }
    with open(session_dir / "meta.json", "w") as f:
        json.dump(meta, f)
    system_logger.info(f"Initialized resumable session {session_id} for {req.filename}")
    return {"sessionId": session_id}

@app.post("/uploads/resumable/chunk")
async def resumable_chunk(sessionId: str, index: int, chunk: UploadFile = File(...)):
    session_dir = RESUMABLE_DIR / sessionId
    if not session_dir.exists():
        raise HTTPException(status_code=404, detail="Session not found")
    meta_path = session_dir / "meta.json"
    try:
        with open(meta_path, "r") as f:
            meta = json.load(f)
    except Exception:
        raise HTTPException(status_code=500, detail="Corrupted session metadata")

    chunk_path = session_dir / f"chunk_{index}"
    with open(chunk_path, "wb") as out:
        shutil.copyfileobj(chunk.file, out)

    # Update metadata
    meta["receivedChunks"][str(index)] = os.path.getsize(chunk_path)
    meta["receivedBytes"] = sum(meta["receivedChunks"].values())
    with open(meta_path, "w") as f:
        json.dump(meta, f)

    return {"received": meta["receivedBytes"]}

@app.get("/uploads/resumable/status")
async def resumable_status(sessionId: str):
    session_dir = RESUMABLE_DIR / sessionId
    if not session_dir.exists():
        raise HTTPException(status_code=404, detail="Session not found")
    with open(session_dir / "meta.json", "r") as f:
        meta = json.load(f)
    return {
        "receivedBytes": meta.get("receivedBytes", 0),
        "receivedChunkIndexes": sorted([int(i) for i in meta.get("receivedChunks", {}).keys()])
    }

class CompleteRequest(BaseModel):
    sessionId: str

@app.post("/uploads/resumable/complete")
async def resumable_complete(body: CompleteRequest, background_tasks: BackgroundTasks):
    sessionId = body.sessionId
    session_dir = RESUMABLE_DIR / sessionId
    if not session_dir.exists():
        raise HTTPException(status_code=404, detail="Session not found")
    meta_path = session_dir / "meta.json"
    with open(meta_path, "r") as f:
        meta = json.load(f)

    # Stitch chunks
    uploads_dir = Path("uploads"); uploads_dir.mkdir(exist_ok=True)
    final_path = uploads_dir / meta["filename"]
    with open(final_path, "wb") as out:
        # Write chunks in index order
        for idx in sorted(int(i) for i in meta["receivedChunks"].keys()):
            with open(session_dir / f"chunk_{idx}", "rb") as c:
                shutil.copyfileobj(c, out)

    # Kick off processing using existing flow
    task_id = str(uuid.uuid4())
    try:
        # Prepare configuration
        config_path = 'configs.json'
        with open(config_path, 'r') as f:
            config = json.load(f)
        config['INPUT_VIDEO_PATH'] = str(final_path)

        # Create job in tracker
        job = job_tracker.create_job(task_id, config)
        job.update_video_metadata({
            "filename": meta["filename"],
            "content_type": meta.get("mimeType"),
            "size_bytes": meta.get("totalSize")
        })

        # Add the time-consuming task to the background
        background_tasks.add_task(process_video, task_id, config_path, str(final_path))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to start processing: {e}")

    system_logger.info(f"Completed resumable upload {sessionId} -> {final_path}, task {task_id}")
    return {
        "message": "Upload completed, processing started",
        "task_id": task_id,
        "status_url": f"/{task_id}/status",
        "logs_url": f"/{task_id}/logs"
    }

# Startup event to load any persisted jobs
@app.on_event("startup")
async def startup_event():
    global firebase_service
    
    system_logger.info("Football Analysis API starting up")
    
    # Initialize Firebase service (lazy import to avoid heavy deps at startup)
    try:
        # Load config to check Firebase settings
        with open("configs.json", 'r') as f:
            config = json.load(f)
        
        if config.get('FIREBASE_ENABLED', False):
            try:
                from src.firebase_service import FirebaseService
                firebase_service = FirebaseService(config)
                # Sanity log: bucket and database from env
                bucket = os.getenv('FIREBASE_STORAGE_BUCKET')
                db_url = os.getenv('FIREBASE_DATABASE_URL')
                system_logger.info(f"Firebase service initialized (bucket='{bucket}', database='{db_url}')")
            except Exception as fe:
                system_logger.warning(f"Firebase service import/init failed: {fe}")
                firebase_service = None
        else:
            system_logger.info("Firebase integration disabled in config")
    except Exception as e:
        system_logger.warning(f"Could not initialize Firebase service: {e}")
        firebase_service = None
    
    # Optionally load persisted jobs
    try:
        job_tracker.load_from_file("jobs_backup.json")
        system_logger.info(f"Loaded {len(job_tracker.jobs)} persisted jobs")
    except Exception as e:
        system_logger.warning(f"Could not load persisted jobs: {e}")

# Shutdown event to save jobs
@app.on_event("shutdown")
async def shutdown_event():
    system_logger.info("Football Analysis API shutting down")
    try:
        job_tracker.save_to_file("jobs_backup.json")
        system_logger.info("Saved jobs to backup file")
    except Exception as e:
        system_logger.error(f"Could not save jobs: {e}")


async def process_video(task_id, json_path, video_path=None):
    # Get job from tracker
    job = job_tracker.get_job(task_id)
    if not job:
        system_logger.error(f"Job {task_id} not found in tracker")
        return
        
    # Create job-specific logger
    logger = get_logger(__name__, task_id)
    
    try:
        logger.info("Starting video processing job")
        job.start()
        job.update_status(JobStatus.INITIALIZING)
        # Lazy import to avoid heavy dependencies at startup
        from entry import execute_system
        
        # Prepare configuration
        config = None
        temp_config_path = None
        
        if video_path:
            logger.info(f"Processing uploaded video: {video_path}")
            # Read the existing config
            with open(json_path, 'r') as f:
                config = json.load(f)
            
            # Update the input video path
            config['INPUT_VIDEO_PATH'] = video_path
            # Isolate outputs per job
            config['OUTPUT_DIRECTORY'] = f"outputs/{task_id}"
            
            # Create a temporary config file for this task
            temp_config_path = f"temp_config_{task_id}.json"
            with open(temp_config_path, 'w') as f:
                json.dump(config, f, indent=2)
            
            logger.debug(f"Created temporary config: {temp_config_path}")
            
            # Process with the updated config
            objects = execute_system(temp_config_path, task_id)
        else:
            logger.info("Processing video from default config")
            # Load, isolate output per job, and use a temp config
            try:
                with open(json_path, 'r') as f:
                    config = json.load(f)
            except Exception:
                config = {}
            # Ensure per-job output directory
            config['OUTPUT_DIRECTORY'] = f"outputs/{task_id}"
            temp_config_path = f"temp_config_{task_id}.json"
            with open(temp_config_path, 'w') as f:
                json.dump(config, f, indent=2)
            logger.debug(f"Created temporary config: {temp_config_path}")
            objects = execute_system(temp_config_path, task_id)
        
        # Update job with results
        job.complete(objects)
        result[task_id] = objects  # Legacy support
        
        # Upload results to Firebase if enabled
        if firebase_service and firebase_service.firebase_enabled:
            try:
                logger.info("Uploading results to Firebase...")
                output_dir = (config or {}).get('OUTPUT_DIRECTORY', 'outputs')
                firebase_results = firebase_service.upload_analysis_results(task_id, objects, output_dir)
                logger.info(f"Firebase upload completed: {len(firebase_results.get('files', {}))} files uploaded")
                # Propagate compilation URL and manifest back into legacy results for clients using /{task_id}
                try:
                    hv = firebase_results.get('highlightsVideoUrl')
                    if hv:
                        objects['highlightsVideoUrl'] = hv
                    mf = firebase_results.get('manifest')
                    if mf:
                        objects['manifest'] = mf
                    # Update legacy storage
                    result[task_id] = objects
                except Exception:
                    pass
            except Exception as e:
                logger.error(f"Firebase upload failed: {e}")
                # Continue with local results even if Firebase fails
        
        # Create/update symlinks to the latest job outputs for easy frontend access
        try:
            latest_alias = Path('outputs') / 'latest'
            effective_output_dir = Path((config or {}).get('OUTPUT_DIRECTORY', 'outputs'))
            if latest_alias.exists() or latest_alias.is_symlink():
                try:
                    latest_alias.unlink()
                except Exception:
                    pass
            # Ensure parent exists and then create symlink
            latest_alias.parent.mkdir(parents=True, exist_ok=True)
            # Use absolute path for stability
            latest_alias.symlink_to(effective_output_dir.resolve(), target_is_directory=True)
            logger.info(f"Updated latest outputs alias -> {effective_output_dir}")

            # Also point legacy outputs/images to the latest images for backward compatibility
            legacy_images = Path('outputs') / 'images'
            latest_images = effective_output_dir / 'images'
            try:
                if legacy_images.exists() and not legacy_images.is_symlink():
                    # Move existing legacy folder aside once
                    backup = legacy_images.parent / f"images_legacy"
                    if not backup.exists():
                        legacy_images.rename(backup)
                    else:
                        # If backup exists, attempt to remove legacy to replace with symlink
                        try:
                            import shutil as _shutil
                            _shutil.rmtree(legacy_images)
                        except Exception:
                            pass
                # Create or update symlink to latest images
                if legacy_images.exists() or legacy_images.is_symlink():
                    try:
                        if legacy_images.is_symlink():
                            legacy_images.unlink()
                    except Exception:
                        pass
                if latest_images.exists():
                    legacy_images.symlink_to(latest_images.resolve(), target_is_directory=True)
                    logger.info(f"Updated legacy images alias -> {latest_images}")
            except Exception as e:
                logger.warning(f"Could not update legacy images alias: {e}")
        except Exception as e:
            logger.warning(f"Could not update latest outputs alias: {e}")
        
        logger.info("Video processing completed successfully")
        
    except Exception as e:
        error_msg = str(e)
        error_tb = traceback.format_exc()
        logger.error(f"Video processing failed: {error_msg}\n{error_tb}")
        
        job.fail(error_msg, error_tb)
        result[task_id] = {"error": error_msg, "status": "failed"}  # Legacy support
        
    finally:
        # Clean up temporary files
        if temp_config_path and os.path.exists(temp_config_path):
            try:
                os.remove(temp_config_path)
                logger.debug(f"Cleaned up temporary config: {temp_config_path}")
            except Exception as e:
                logger.warning(f"Failed to clean up temp config: {e}")
                
        # Optionally clean up uploaded video file if requested via env var
        delete_uploaded = os.getenv("DELETE_UPLOADED_VIDEO_AFTER_PROCESSING", "false").lower() == "true"
        if delete_uploaded and video_path and os.path.exists(video_path):
            try:
                os.remove(video_path)
                logger.debug(f"Cleaned up uploaded video: {video_path}")
            except Exception as e:
                logger.warning(f"Failed to clean up uploaded video: {e}")
    

@app.get("/")
async def process_video_get(json_path: str = None, background_tasks: BackgroundTasks = None):
    """GET endpoint for processing with default video (for backward compatibility)"""
    # Gate GET-triggered runs to avoid accidental executions (e.g., health checks, crawlers)
    if os.getenv("ENABLE_GET_RUNS", "false").lower() != "true":
        raise HTTPException(status_code=403, detail="GET-triggered runs are disabled. Set ENABLE_GET_RUNS=true to enable.")
    if json_path is None:
        json_path = 'configs.json'
        
    task_id = str(uuid.uuid4())
    
    # Load config for job tracking
    try:
        with open(json_path, 'r') as f:
            config = json.load(f)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid config file: {str(e)}")
    
    # Create job in tracker
    job = job_tracker.create_job(task_id, config)
    
    # Legacy support
    result[task_id] = {"status": "processing"}
    
    # Add the time-consuming task to the background
    background_tasks.add_task(process_video, task_id, json_path)
    
    system_logger.info(f"Created job {task_id} via GET endpoint")
    
    return {
        "message": "Video processing started", 
        "task_id": task_id,
        "status_url": f"/{task_id}/status",
        "logs_url": f"/{task_id}/logs"
    }


@app.post("/")
async def process_video_post(
    request: Request,
    background_tasks: BackgroundTasks,
    video: Optional[UploadFile] = File(None),
    config_overrides: str = None,
    video_url: Optional[str] = None
):
    """POST endpoint for processing video
    
    Accepts either:
    - Multipart file upload via `video`
    - Or a direct URL via `video_url` (e.g., GCP bucket/object URL)
    """
    
    # If JSON payload, extract fields when not provided via params/form
    try:
        if (not video_url or config_overrides is None) and request.headers.get("content-type", "").startswith("application/json"):
            try:
                body = await request.json()
                if not video_url:
                    video_url = body.get("video_url")
                if config_overrides is None and "config_overrides" in body:
                    # Accept both dict and string; store as string for downstream consistency
                    co = body.get("config_overrides")
                    config_overrides = json.dumps(co) if isinstance(co, (dict, list)) else co
            except Exception:
                pass
    except Exception:
        pass

    # If a video URL is provided, schedule download + processing using existing flow
    if video_url:
        task_id = str(uuid.uuid4())
        try:
            # Seed job for tracking
            config_path = 'configs.json'
            try:
                with open(config_path, 'r') as f:
                    config = json.load(f)
            except Exception:
                config = {}
            job_tracker.create_job(task_id, config)

            # Legacy support
            result[task_id] = {"status": "processing"}

            # Kick off background download and processing
            background_tasks.add_task(download_and_process, task_id, video_url, config_path, config_overrides)

            system_logger.info(f"Created job {task_id} via POST / using video_url: {video_url}")
            return {
                "message": "Video URL accepted, download and processing started",
                "task_id": task_id,
                "status_url": f"/{task_id}/status",
                "logs_url": f"/{task_id}/logs"
            }
        except Exception as e:
            system_logger.error(f"Error creating job from video_url: {str(e)}")
            raise HTTPException(status_code=500, detail=f"Error processing video URL: {str(e)}")

    # Validate file type when using direct upload
    if not video or not video.content_type or not video.content_type.startswith('video/'):
        if video and (not video.content_type or not video.content_type.startswith('video/')):
            raise HTTPException(status_code=400, detail="File must be a video")
        # No video provided and no video_url path taken -> bad request
        if not video:
            raise HTTPException(status_code=400, detail="Either 'video' file or 'video_url' must be provided")
    
    # Create unique task ID
    task_id = str(uuid.uuid4())
    
    try:
        # Create uploads directory if it doesn't exist
        uploads_dir = Path("uploads")
        uploads_dir.mkdir(exist_ok=True)
        
        # Save uploaded file with unique name
        file_extension = Path(video.filename).suffix if (video and video.filename) else '.mp4'
        video_filename = f"video_{task_id}{file_extension}"
        video_path = uploads_dir / video_filename
        
        # Save the uploaded file
        with open(video_path, "wb") as buffer:
            shutil.copyfileobj(video.file, buffer)
        
        # Prepare configuration
        config_path = 'configs.json'
        with open(config_path, 'r') as f:
            config = json.load(f)
            
        if config_overrides:
            try:
                # Parse config overrides (JSON string)
                overrides = json.loads(config_overrides)
                config.update(overrides)
                
                temp_config_path = f"temp_config_{task_id}.json"
                with open(temp_config_path, 'w') as f:
                    json.dump(config, f, indent=2)
                config_path = temp_config_path
            except json.JSONDecodeError:
                raise HTTPException(status_code=400, detail="Invalid config_overrides JSON")
        
        # Update config with uploaded video path
        config['INPUT_VIDEO_PATH'] = str(video_path)
        
        # Create job in tracker
        job = job_tracker.create_job(task_id, config)
        job.update_video_metadata({
            "filename": video.filename,
            "content_type": video.content_type,
            "size_bytes": video.size if hasattr(video, 'size') else None
        })
        
        # Legacy support
        result[task_id] = {"status": "processing"}
        
        # Add the time-consuming task to the background
        background_tasks.add_task(process_video, task_id, config_path, str(video_path))
        
        try:
            vname = video.filename if video else None
        except Exception:
            vname = None
        system_logger.info(f"Created job {task_id} via POST endpoint for video: {vname}")
        
        return {
            "message": "Video upload successful, processing started",
            "task_id": task_id,
            "filename": video.filename,
            "status_url": f"/{task_id}/status",
            "logs_url": f"/{task_id}/logs"
        }
        
    except Exception as e:
        # Clean up on error
        if 'video_path' in locals() and video_path.exists():
            video_path.unlink()
        system_logger.error(f"Error creating job: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error processing video: {str(e)}")

def download_and_process(task_id: str, video_url: str, base_config_path: str, config_overrides: Optional[str] = None):
    """Download the video and start processing in background."""
    logger = get_logger(__name__, task_id)
    job = job_tracker.get_job(task_id)
    try:
        if job:
            job.start_stage("downloading")
            job.update_status(JobStatus.INITIALIZING)
        uploads_dir = Path("uploads")
        uploads_dir.mkdir(exist_ok=True)
        video_path = uploads_dir / f"video_{task_id}.mp4"

        logger.info(f"Downloading video from URL: {video_url}")
        with requests.get(video_url, stream=True, timeout=(10, 300)) as r:
            r.raise_for_status()
            with open(video_path, 'wb') as f:
                for chunk in r.iter_content(chunk_size=1024*1024):
                    if chunk:
                        f.write(chunk)
        logger.info(f"Download complete: {video_path}")

        # Load and optionally override config
        with open(base_config_path, 'r') as f:
            config = json.load(f)
        if config_overrides:
            try:
                overrides = json.loads(config_overrides)
                config.update(overrides)
            except json.JSONDecodeError:
                logger.warning("Invalid config_overrides JSON; ignoring overrides")
        config['INPUT_VIDEO_PATH'] = str(video_path)

        # Write temp config
        temp_config_path = f"temp_config_{task_id}.json"
        with open(temp_config_path, 'w') as f:
            json.dump(config, f, indent=2)

        # Update job metadata
        if job:
            job.update_video_metadata({
                "filename": video_path.name,
                "content_type": "video/mp4",
                "source": "by-url"
            })
            job.complete_stage("downloading")

        # Kick off processing (reuses existing background logic)
        import asyncio
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        loop.run_until_complete(process_video(task_id, temp_config_path, str(video_path)))
        loop.close()
    except Exception as e:
        error_msg = str(e)
        error_tb = traceback.format_exc()
        logger.error(f"Background download/process failed: {error_msg}\n{error_tb}")
        if job:
            job.fail(error_msg, error_tb)

@app.post("/by-url")
async def process_video_by_url(
    background_tasks: BackgroundTasks,
    video_url: str,
    config_overrides: Optional[str] = None
):
    """Start processing from a remote video URL. Returns immediately with task_id.

    Pass a signed/accessible URL via query params: /by-url?video_url=... .
    """
    task_id = str(uuid.uuid4())
    try:
        # Seed job with base config for tracking
        with open('configs.json', 'r') as f:
            seed_config = json.load(f)
        job_tracker.create_job(task_id, seed_config)
        result[task_id] = {"status": "processing"}

        background_tasks.add_task(download_and_process, task_id, video_url, 'configs.json', config_overrides)
        system_logger.info(f"Created job {task_id} via POST /by-url for video: {video_url}")

        return {
            "message": "Download scheduled, processing will start shortly",
            "task_id": task_id,
            "status_url": f"/{task_id}/status",
            "logs_url": f"/{task_id}/logs"
        }
    except Exception as e:
        system_logger.error(f"Error scheduling job from URL: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error scheduling video from URL: {str(e)}")

@app.get("/{task_id}")
def task_status(task_id: str):
    """Get the status and results of a video processing task (legacy endpoint)"""
    task = result.get(task_id)
    if task is None:
        return {"status": "not found", "message": "Task ID not found"}
    
    # If task is still processing (empty dict or status="processing")
    if not task or task.get("status") == "processing":
        return {"status": "processing", "message": "Video analysis in progress"}
    
    # If task failed
    if task.get("status") == "failed":
        return {
            "status": "failed",
            "message": "Video analysis failed",
            "error": task.get("error", "Unknown error")
        }
    
    # Task completed successfully
    try:
        # Lazy import to avoid importing torch via utils at startup
        from src.utils import convert_ndarray
        converted = convert_ndarray(task)
        return {
            "status": "completed",
            "message": "Video analysis completed successfully",
            "results": converted
        }
    except Exception as e:
        return {
            "status": "error",
            "message": "Error processing results",
            "error": str(e)
        }


@app.get("/{task_id}/status")
def get_job_status(task_id: str):
    """
    Get detailed status of a video processing job
    
    Returns comprehensive information about the job including:
    - Current status and processing stage
    - Progress for each stage
    - Video metadata
    - Processing metrics
    - Error information if failed
    """
    job = job_tracker.get_job(task_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job {task_id} not found")
    
    return JSONResponse(content=job.to_dict())


@app.get("/{task_id}/logs")
def get_job_logs(
    task_id: str, 
    level: Optional[str] = None,
    limit: Optional[int] = 100
):
    """
    Get logs for a specific job
    
    Args:
        task_id: The job ID
        level: Optional log level filter (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        limit: Maximum number of log entries to return (default: 100)
    """
    job = job_tracker.get_job(task_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job {task_id} not found")
    
    logs = job_tracker.get_logs(task_id, level=level, limit=limit)
    
    return {
        "job_id": task_id,
        "total_logs": len(logs),
        "filter": {
            "level": level,
            "limit": limit
        },
        "logs": logs
    }


@app.get("/jobs/list")
def list_jobs(
    status: Optional[str] = None,
    limit: Optional[int] = 50
):
    """
    List all jobs with optional filtering
    
    Args:
        status: Optional status filter (pending, processing, completed, failed)
        limit: Maximum number of jobs to return
    """
    jobs = job_tracker.get_all_jobs()
    
    # Filter by status if provided
    if status:
        try:
            status_enum = JobStatus(status)
            jobs = [job for job in jobs if job.status == status_enum]
        except ValueError:
            raise HTTPException(status_code=400, detail=f"Invalid status: {status}")
    
    # Sort by created_at descending (newest first)
    jobs.sort(key=lambda x: x.created_at, reverse=True)
    
    # Apply limit
    jobs = jobs[:limit]
    
    # Convert to dict format
    jobs_data = [
        {
            "job_id": job.job_id,
            "status": job.status.value,
            "created_at": job.created_at.isoformat(),
            "started_at": job.started_at.isoformat() if job.started_at else None,
            "completed_at": job.completed_at.isoformat() if job.completed_at else None,
            "current_stage": job.current_stage,
            "video_filename": job.video_metadata.get("filename"),
            "error": job.error
        }
        for job in jobs
    ]
    
    return {
        "total_jobs": len(jobs_data),
        "jobs": jobs_data
    }


@app.get("/jobs/active")
def get_active_jobs():
    """Get all currently active (processing) jobs with detailed progress"""
    jobs = job_tracker.get_all_jobs()
    
    # Filter for active jobs
    active_statuses = [
        JobStatus.PENDING,
        JobStatus.INITIALIZING,
        JobStatus.LOADING_VIDEO,
        JobStatus.PROCESSING_CLIPS,
        JobStatus.DETECTING_ACTIONS,
        JobStatus.TRACKING_PLAYERS,
        JobStatus.ASSIGNING_TEAMS,
        JobStatus.DEPTH_ESTIMATION,
        JobStatus.GENERATING_HIGHLIGHTS,
        JobStatus.PROCESSING_ASSISTS,
        JobStatus.FINALIZING
    ]
    
    active_jobs = [job for job in jobs if job.status in active_statuses]
    
    # Sort by started_at (oldest first)
    active_jobs.sort(key=lambda x: x.started_at or x.created_at)
    
    return {
        "active_jobs_count": len(active_jobs),
        "jobs": [job.to_dict() for job in active_jobs]
    }


@app.delete("/jobs/{task_id}")
def cancel_job(task_id: str):
    """Cancel a running job"""
    job = job_tracker.get_job(task_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job {task_id} not found")
    
    # Check if job can be cancelled
    if job.status in [JobStatus.COMPLETED, JobStatus.FAILED]:
        raise HTTPException(
            status_code=400, 
            detail=f"Cannot cancel job in {job.status.value} status"
        )
    
    # Mark job as cancelled
    job.status = JobStatus.CANCELLED
    job.completed_at = datetime.now()
    
    # Add to legacy result
    result[task_id] = {"status": "cancelled"}
    
    system_logger.info(f"Job {task_id} cancelled by user")
    
    return {
        "message": f"Job {task_id} cancelled",
        "job_id": task_id
    }


@app.get("/delete_all_results")
def delete_results():
    """Delete all results and job history (for testing/cleanup)"""
    global result
    result = {}
    
    # Also clear job tracker
    old_count = len(job_tracker.jobs)
    job_tracker.jobs.clear()
    job_tracker.job_logs.clear()
    
    system_logger.warning(f"Deleted all results and {old_count} jobs from tracker")
    
    return {
        "message": "All results and job history deleted",
        "deleted_jobs": old_count
    }


# Firebase-specific endpoints
@app.get("/api/firebase/status")
def get_firebase_status():
    """Get Firebase service status and configuration"""
    if not firebase_service:
        return {
            "firebase_enabled": False,
            "message": "Firebase service not initialized"
        }
    
    return {
        "firebase_enabled": firebase_service.firebase_enabled,
        "project_id": os.getenv('FIREBASE_PROJECT_ID'),
        "storage_bucket": os.getenv('FIREBASE_STORAGE_BUCKET'),
        "database_url": os.getenv('FIREBASE_DATABASE_URL')
    }


@app.get("/api/firebase/results/{task_id}")
def get_firebase_results(task_id: str):
    """Get analysis results from Firebase"""
    if not firebase_service or not firebase_service.firebase_enabled:
        raise HTTPException(status_code=400, detail="Firebase service not available")
    
    results = firebase_service.get_analysis_results(task_id)
    if not results:
        raise HTTPException(status_code=404, detail=f"Results not found in Firebase for task {task_id}")
    
    return results


@app.get("/api/firebase/tasks")
def list_firebase_tasks(limit: int = 50):
    """List recent analysis tasks from Firebase"""
    if not firebase_service or not firebase_service.firebase_enabled:
        raise HTTPException(status_code=400, detail="Firebase service not available")
    
    tasks = firebase_service.list_analysis_tasks(limit)
    return {
        "total_tasks": len(tasks),
        "tasks": tasks
    }


@app.delete("/api/firebase/results/{task_id}")
def delete_firebase_results(task_id: str):
    """Delete analysis results from Firebase"""
    if not firebase_service or not firebase_service.firebase_enabled:
        raise HTTPException(status_code=400, detail="Firebase service not available")
    
    success = firebase_service.delete_analysis_results(task_id)
    if not success:
        raise HTTPException(status_code=500, detail=f"Failed to delete results for task {task_id}")
    
    return {
        "message": f"Results deleted from Firebase for task {task_id}",
        "task_id": task_id
    }


if __name__ == "__main__":
    import uvicorn
    # Disable auto-reload to prevent restarts on log file updates that break client requests
    uvicorn.run("fastapi_app:app", host="0.0.0.0", port=8000, reload=False)

