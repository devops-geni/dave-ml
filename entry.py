import os
script_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(script_dir)
import json
from time import time
import cv2
import traceback
from typing import Optional

from src.object_detector import PlayerBallTracker
from src.movinet import ActionDetector
from src.team_assigner import TeamAssigner
from src.depth_anything_v2.dpt import DepthAnythingV2
from src.video_processor import VideoProcessor
from src.utils import scale
from src.job_tracker import job_tracker, JobStatus
from src.logging_config import get_logger, log_performance

import torch
import torchvision.transforms as T


def execute_system(json_path, task_id: Optional[str] = None):
    """
    Execute the football analysis system
    
    Args:
        json_path: Path to configuration JSON file
        task_id: Optional task ID for job tracking
    """
    # Setup logging
    logger = get_logger(__name__, task_id)
    logger.info(f"Starting football analysis system with config: {json_path}")
    
    # Get job tracker if task_id provided
    job = None
    if task_id:
        job = job_tracker.get_job(task_id)
        if job:
            job.update_status(JobStatus.INITIALIZING)
            job.start_stage("initialization")
    
    try:
        # Open and read json file from path
        with open(json_path, 'r') as file:
            config = json.load(file)
        
        logger.debug(f"Loaded configuration: {json.dumps(config, indent=2)}")
        
        # Initialize variables from json file
        input_video = config.get("INPUT_VIDEO_PATH")
        output_directory = config.get("OUTPUT_DIRECTORY")
        yolo_version = config.get("YOLO_VERSION")
        yolo_directory = config.get("YOLO_WEIGHTS_DIR")
        movinet_cls_path = config.get("MoViNet_CLS_PATH")
        movinet_loc_path = config.get("MoViNet_LOC_PATH")
        depth_config = config.get("DEPTH_ANYTHING_CHECKPOINT")
        depth_directory = config.get("DEPTH_ANYTHING_DIRECTORY")
        clip_length = config.get("CLIP_LENGTH")
        clip_overlap = config.get("CLIP_OVERLAP")
        ar_threshold = config.get("AR_THRESHOLD")
        num_processes = config.get("NUM_PROCESSES")
        gpu_number = config.get("GPU_NUMBER")
        apply_field_mask = config.get("APPLY_FIELD_MASK")
    
        # Select compute device (GPU if available, otherwise CPU)
        logger.info("Checking GPU availability...")
        if torch.cuda.is_available():
            gpu_count = torch.cuda.device_count()
            logger.info(f"Found {gpu_count} GPU(s)")
            if gpu_number in range(gpu_count):
                device = torch.device(f"cuda:{gpu_number}")
                gpu_name = torch.cuda.get_device_name(gpu_number)
                logger.info(f"Using GPU {gpu_number}: {gpu_name}")
            else:
                raise Exception(f"GPU {gpu_number} not found. Available GPUs: 0-{gpu_count-1}")
        else:
            device = torch.device("cpu")
            logger.warning("No CUDA-capable GPU found; falling back to CPU. Performance will be reduced.")
    
        # Initialize models for video processing
        logger.info("Initializing models...")
        init_start = time()
        
        # MoViNet Action Recognition
        logger.info("Loading MoViNet action recognition models...")
        movinet_AR = ActionDetector(movinet_cls_path, movinet_loc_path, device)
        logger.info("MoViNet models loaded successfully")
        
        # YOLO Object Detection
        yolo_path = os.path.join(yolo_directory, f"yolo11_{yolo_version}.pt")
        logger.info(f"Loading YOLO model from: {yolo_path}")
        yolo_tracker = PlayerBallTracker(yolo_path, device)
        logger.info("YOLO tracker loaded successfully")
        
        # Team Assignment
        team_assigner = TeamAssigner()
        logger.info("Team assigner initialized")

        # Depth Estimation
        depth_model_configs = {
            'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
            'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
            'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
            'vitg': {'encoder': 'vitg', 'features': 384, 'out_channels': [1536, 1536, 1536, 1536]}
        }
        depth_anything_v2_path = os.path.join(depth_directory, f"depth_anything_v2_{depth_config}.pth")
        logger.info(f"Loading Depth-Anything model: {depth_config} from {depth_anything_v2_path}")
        depth_anything = DepthAnythingV2(**depth_model_configs[depth_config])
        depth_anything.load_state_dict(torch.load(depth_anything_v2_path, map_location=device, weights_only=True))
        depth_anything = depth_anything.to(device).eval()
        logger.info("Depth-Anything model loaded successfully")
        
        init_duration = time() - init_start
        log_performance(logger, "model_initialization", init_duration)
        
        if job:
            job.complete_stage("initialization")
    
        # Validate video file
        if job:
            job.start_stage("video_loading")
            job.update_status(JobStatus.LOADING_VIDEO)
            
        logger.info(f"Loading video: {input_video}")
        cap = cv2.VideoCapture(input_video)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video file: {input_video}")
            
        # Get video metadata
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = round(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration = total_frames / fps if fps > 0 else 0
        cap.release()
        
        logger.info(f"Video metadata - Resolution: {width}x{height}, FPS: {fps}, " 
                   f"Total frames: {total_frames}, Duration: {duration:.2f}s")
        
        if job:
            job.update_video_metadata({
                "duration_seconds": duration,
                "fps": fps,
                "total_frames": total_frames,
                "width": width,
                "height": height
            })
            job.complete_stage("video_loading")
            
        # Initialize transformations
        transform = T.Compose([
            T.ToTensor(), 
            T.Lambda(scale), # scale frame to [0, 1]
            T.Resize((224, 224)) # resize frame to (224, 224)
        ])
        
        # Create video processor with job tracking
        video_processor = VideoProcessor(
            transform,
            movinet_AR,
            yolo_tracker,
            team_assigner,
            depth_anything,
            clip_length,
            clip_overlap,
            ar_threshold,
            num_processes,
            apply_field_mask,
            device,
            task_id=task_id  # Pass task_id for job tracking
        )
        
        # Process video
        logger.info("Starting video processing...")
        process_start = time()
        objects = video_processor.process_video(input_video, output_directory)
        process_duration = time() - process_start
        
        log_performance(logger, "video_processing", process_duration, {
            "total_frames": total_frames,
            "fps": fps,
            "num_processes": num_processes
        })
        
        logger.info(f"Video processing completed in {process_duration:.2f}s")
        logger.info(f"Results: {len(objects.get('highlights', []))} highlights generated")
        
        return objects
        
    except Exception as e:
        error_msg = str(e)
        error_tb = traceback.format_exc()
        logger.error(f"System execution failed: {error_msg}\n{error_tb}")
        
        if job:
            job.fail(error_msg, error_tb)
            
        raise


if __name__ == "__main__":
    import sys
    
    # Allow passing config path as command line argument
    config_path = sys.argv[1] if len(sys.argv) > 1 else 'configs.json'
    
    # Setup standalone logging
    from src.logging_config import setup_logging
    setup_logging()
    
    logger = get_logger(__name__)
    logger.info(f"Running standalone with config: {config_path}")
    
    sys_start = time()
    try:
        objects_dict = execute_system(config_path)
        print("\n" + "="*50)
        print("PROCESSING COMPLETED SUCCESSFULLY")
        print("="*50)
        print(f"\nStatistics:")
        print(json.dumps(objects_dict.get('statistics', {}), indent=2))
        print(f"\nHighlights: {len(objects_dict.get('highlights', []))} generated")
        print(f"\nOverall system run time: {time() - sys_start:.2f} seconds")
    except Exception as e:
        print("\n" + "="*50)
        print("PROCESSING FAILED")
        print("="*50)
        print(f"Error: {str(e)}")
        print("\nCheck logs for detailed error information")
        sys.exit(1)
