from ultralytics import YOLO
import supervision as sv
import numpy as np
import pandas as pd
import cv2
import torch
from src.utils import is_box_in_field
from boxmot import BotSort
from pathlib import Path


# def get_optimal_batch_size(device, frames):
#     # Get GPU memory information
#     if device == 'cuda' and torch.cuda.is_available():
#         total_memory = torch.cuda.get_device_properties(0).total_memory  # Total GPU memory
#         free_memory = torch.cuda.memory_allocated(0)  # Memory currently allocated
#         available_memory = total_memory - free_memory
#         # Decide on batch size based on available memory
#         # Example: assuming each image takes roughly 1 MB of memory
#         optimal_batch_size = available_memory // (frames[0].nbytes)  # Adjust as necessary
#         return max(1, optimal_batch_size)  # Ensure at least batch size 1
#     else:
#         # For CPU, handle memory dynamically based on usage or any other strategy
#         return 1


class PlayerBallTracker:
    """
    A class that handles player and ball detection and tracking using YOLO and ByteTrack.

    This class combines YOLO object detection with ByteTrack tracking to maintain consistent
    player and ball identities across frames while processing detections in batches.
    """
    def __init__(self, model_path, device, track=False):
        """
        Initialize the PlayerTracker with YOLO model and ByteTrack tracker.

        Args:
            model_path (str): Path to the YOLO model weights.
            device (str): Device to execute model on. 'cuda' or 'cpu'
        """
        self.device = device
        self.model = YOLO(model_path)
        self.model.to(self.device)
        # self.tracker = sv.ByteTrack()
        self.track = track
        
        if self.track:
            self.tracker = BotSort(
                reid_weights=Path("osnet_x0_25_msmt17.pt"),
                device=device,
                half=False
            )
        
    def reset_tracker(self):
        self.tracker = BotSort(
            reid_weights=Path("osnet_x0_25_msmt17.pt"),
            device=self.device,
            half=False
        )
        
    def detect_frames(self, frames: list[np.ndarray]):
        """
        Detect players in a sequence of frames using batch processing.

        Args:
            frames (list): List of video frames to process.
            batch_size (int): The amount of frames to be processed simultaneously

        Returns:
            list: YOLO detection results for each frame.
        """
        # # batch_size = get_optimal_batch_size(self.device, frames)
        # batch_size = 20
        # detections = []
        # for i in range(0, len(frames), batch_size):
        #     detections_batch = self.model.predict(frames[i:i+batch_size],conf=0.5)
        #     detections += detections_batch
        # # detections = self.model.predict(frames, conf=0.5) # , batch=batch_size
        detections = self.model(frames, conf=0.4, device=self.device)
        return detections
    
    def get_field_mask(self, frame):
        hsv_image = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        lower_green = np.array([35, 50, 50])
        upper_green = np.array([85, 255, 255])
        green_mask = cv2.inRange(hsv_image, lower_green, upper_green)
        
        kernel = np.ones((5, 5), np.uint8)
        dilated_mask = cv2.dilate(green_mask, kernel, iterations=3)
        refined_mask = cv2.erode(dilated_mask, kernel, iterations=1)
        
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(refined_mask)
        largest_label = np.argmax(stats[1:, cv2.CC_STAT_AREA]) + 1
        final_mask = (labels == largest_label).astype(np.uint8) * 255
        
        return final_mask

    def get_object_tracks(self, frames, apply_field_mask=True):
        """
        Get player and ball tracking results for a sequence of frames.

        Args:
            frames (list): List of video frames to process.
            batch_size (int): The amount of frames to be processed simultaneously

        Returns:
            list 1: List of dictionaries containing player tracking information for each frame,
                where each dictionary maps player IDs to their bounding box coordinates.
            list 2: List of dictionaries containing ball tracking information for each frame.
        """
        # frames = [cv2.resize(frame, (640, 640)) for frame in frames]
        detections = self.detect_frames(frames)

        player_tracks = []
        ball_tracks = []
        
        final_mask = None
        
        # Player and ball tracks
        for frame_num, detection in enumerate(detections):
            cls_names = detection.names
            cls_names_inv = {v:k for k,v in cls_names.items()}

            # Covert to supervision Detection format
            detection_supervision = sv.Detections.from_ultralytics(detection)
            
            # Track people
            # detection_with_tracks = self.tracker.update_with_detections(detection_supervision)
            
            players_xyxy = [box.tolist() for idx, box in zip(detection.boxes.cls, detection.boxes.xyxy) if idx == 0]
            
            if self.track:
                players_xyxy = torch.tensor(players_xyxy).cpu().numpy()
                
                conf = [conf.tolist() for idx, conf in zip(detection.boxes.cls, detection.boxes.conf) if idx == 0]
                conf = torch.tensor(conf).cpu().numpy()
                
                classes = torch.tensor([0 for _ in players_xyxy]).cpu().numpy()
                
                dets = np.column_stack((players_xyxy, conf, classes))
                
                res = self.tracker.update(dets, frames[frame_num].copy())
                
                boxes = [x[:4] for x in res]
                track_ids = [x[4] for x in res]

            player_tracks.append({})
            
            if apply_field_mask:
                final_mask = self.get_field_mask(frames[frame_num].copy())
            
            if self.track:
                for box, track_id in zip(boxes, track_ids):
                    if is_box_in_field(box, final_mask):
                        player_tracks[frame_num][track_id] = {'bbox': box}
            else:
                for i, box in enumerate(players_xyxy):
                    if is_box_in_field(box, final_mask):
                        player_tracks[frame_num][i] = {'bbox': box}

            # for frame_detection in detection_with_tracks:
            #     bbox = frame_detection[0].tolist()
            #     cls_id = frame_detection[3]
            #     track_id = frame_detection[4]

            #     if cls_id == cls_names_inv['person'] and is_box_in_field(bbox, final_mask):
            #         player_tracks[frame_num][track_id] = {"bbox":bbox}
        
            # Track balls
            ball_tracks.append({})
            chosen_bbox = None
            max_confidence = 0
            
            for frame_detection in detection_supervision:
                bbox = frame_detection[0].tolist()
                cls_id = frame_detection[3]
                confidence = frame_detection[2]
                
                if cls_id == cls_names_inv['ball']:
                    if max_confidence < confidence:
                        chosen_bbox = bbox
                        max_confidence = confidence

            if chosen_bbox is not None:
                ball_tracks[frame_num][1] = {"bbox":chosen_bbox}
        
        if self.track:
            self.reset_tracker()
        
        return player_tracks, ball_tracks
        
    def interpolate_ball_tracks(self, ball_positions):
        """
        Interpolate missing ball positions to create smooth tracking results.

        Args:
            ball_positions (list): List of ball positions with potential gaps.

        Returns:
            list: List of ball positions with interpolated values filling the gaps.
        """
        ball_positions = [x.get(1,{}).get('bbox',[]) for x in ball_positions]
        df_ball_positions = pd.DataFrame(ball_positions,columns=['x1','y1','x2','y2'])
        
        # Interpolate missing values
        df_ball_positions = df_ball_positions.interpolate()
        df_ball_positions = df_ball_positions.bfill()

        ball_positions = [{1: {"bbox":x}} for x in df_ball_positions.to_numpy().tolist()]
        return ball_positions
    
    def remove_wrong_ball_detections(self,ball_positions):
        """
        Filter out incorrect ball detections based on maximum allowed movement distance.

        Args:
            ball_positions (list): List of detected ball positions across frames.

        Returns:
            list: Filtered ball positions with incorrect detections removed.
        """
        
        maximum_allowed_distance = 25
        last_good_frame_index = -1

        for i in range(len(ball_positions)):
            current_box = ball_positions[i].get(1, {}).get('bbox', [])

            if len(current_box) == 0:
                continue

            if last_good_frame_index == -1:
                # First valid detection
                last_good_frame_index = i
                continue

            last_good_box = ball_positions[last_good_frame_index].get(1, {}).get('bbox', [])
            frame_gap = i - last_good_frame_index
            adjusted_max_distance = maximum_allowed_distance * frame_gap

            if np.linalg.norm(np.array(last_good_box[:2]) - np.array(current_box[:2])) > adjusted_max_distance:
                ball_positions[i] = {}
            else:
                last_good_frame_index = i

        return ball_positions

