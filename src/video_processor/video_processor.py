import cv2
import torch.multiprocessing as mp
from time import time
import torch
import os
from typing import Optional
from src.utils import get_closest_players, get_xyxy_center
from src.job_tracker import job_tracker, JobStatus
from src.logging_config import get_logger, log_performance
import numpy as np


class VideoProcessor:
    def __init__(
        self,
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
        task_id: Optional[str] = None
    ):
        self.device = device
        self.transform = transform
        self.movinet = movinet_AR
        self.yolo = yolo_tracker
        self.team_assigner = team_assigner
        self.depth_anything = depth_anything#.to(self.device)
        self.clip_length = clip_length
        self.clip_overlap = clip_overlap
        self.ar_thresh = ar_threshold
        self.num_processes = num_processes
        self.apply_field_mask = apply_field_mask
        self.task_id = task_id
        self.logger = get_logger(__name__, task_id)
        self.job = job_tracker.get_job(task_id) if task_id else None
    
    def process_clip_with_AR(
        self,
        frames_idxs,
        input_path,
        output_dir,
        frame_checker,
        return_list
    ):
        # Create logger for this process (multiprocessing safe)
        proc_logger = get_logger(f"{__name__}.worker", self.task_id)
        idx_to_cls = ['pass', 'goal', 'save', 'tackle', 'none']
        
        proc_logger.info(f"Worker started, processing {len(frames_idxs)} clips")

        for clip_idx, frames_idx in enumerate(frames_idxs):
            self.movinet.model_cls.clean_activation_buffers()
            self.movinet.model_loc.clean_activation_buffers()
            
            start_frame, end_frame = frames_idx
            clip_frames = []
            
            proc_logger.debug(f"Processing clip {clip_idx+1}/{len(frames_idxs)}: frames {start_frame}-{end_frame}")
            
            # Update job progress if available
            if self.job and self.task_id:
                processed_clips = clip_idx + sum(len(frames_idxs) for _ in range(self.num_processes))
                self.job.update_stage("action_detection", processed_clips, f"Clip {start_frame}-{end_frame}")
            
            cap = cv2.VideoCapture(input_path)
            if not cap.isOpened():
                error_msg = f"Couldn't open video capture for {input_path} in range {frames_idx}"
                proc_logger.error(error_msg)
                raise Exception(error_msg)
            
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))

            for i in range(start_frame, end_frame):
                ret, frame = cap.read()
                if not ret:
                    break
                if i % frame_checker == 0:
                    # processed_frame = cv2.resize(frame, (640, 640))
                    clip_frames.append(frame)
            
            logits_cls, logits_loc = self.movinet.predict(clip_frames, self.transform)
            
            action_start, action_end = map(lambda x: round(x*60), logits_loc.tolist()[0])
            if action_start < 1 or action_end > 60 or action_start >= action_end:
                action_start = -1
                action_end = -1
            
            probs = torch.nn.functional.softmax(logits_cls, dim=1)
            idx = probs.argmax(dim=1).item()
            class_name = idx_to_cls[idx]
            conf = probs.max().item()

            conf = round(conf, 4)
            
            proc_logger.debug(f"Clip {start_frame}-{end_frame}: Detected {class_name} with confidence {conf}")
            
            # Save clip into output directory if it is a goal or a save
            if class_name in ("goal", "save") and conf >= self.ar_thresh:
                proc_logger.info(f"High-confidence {class_name} detected at frames {start_frame}-{end_frame} (conf: {conf})")
                # Create 30 frames of padding before and 15 frames after goal or save actions
                pad_before, pad_after = None, None
                total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
                if start_frame >= 30*frame_checker:
                    temp_start = start_frame-30*frame_checker
                    temp_end = start_frame
                    cap.set(cv2.CAP_PROP_POS_FRAMES, temp_start)
                    pad_before = []
                    for i in range(temp_start, temp_end):
                        ret, frame = cap.read()
                        if not ret:
                            break
                        if i % frame_checker == 0:
                            pad_before.append(frame)
                elif total_frames - end_frame >= 15*frame_checker:
                    temp_start = end_frame
                    temp_end = temp_start + 15*frame_checker
                    cap.set(cv2.CAP_PROP_POS_FRAMES, temp_start)
                    pad_after = []
                    for i in range(temp_start, temp_end):
                        ret, frame = cap.read()
                        if not ret:
                            break
                        if i % frame_checker == 0:
                            pad_after.append(frame)
                cap.release()
                
                _, ball_tracks = self.yolo.get_object_tracks(clip_frames, self.apply_field_mask)
                
                balls_length = len([x for x in ball_tracks if x != {}])
                if balls_length > 1:
                    ball_tracks = self.yolo.interpolate_ball_tracks(ball_tracks)
                
                # Save video in format 9:16
                # If video width is more than height (e.g. 1920x1080) and all ball centers are found
                ball_centers = [get_xyxy_center(ball_dict) for ball_dict in ball_tracks]
                
                x = height // 16
                new_width = x * 9
                new_height = x * 16
                new_width  -= new_width  % 2
                new_height -= new_height % 2
                    
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                os.makedirs(output_dir, exist_ok=True)
                path = os.path.join(output_dir, f"{class_name}_{start_frame}-{end_frame}.mp4")
                out = cv2.VideoWriter(path, fourcc, 30, (new_width, new_height))
                    
                frames_padded = []
                ball_centers_padded = []
                if pad_before:
                    for frame in pad_before:
                        frames_padded.append(frame)
                        ball_centers_padded.append(ball_centers[0])
                for frame, center in zip(clip_frames, ball_centers):
                    frames_padded.append(frame)
                    ball_centers_padded.append(center)
                if pad_after:
                    for frame in pad_after:
                        frames_padded.append(frame)
                        ball_centers_padded.append(ball_centers[-1])
                
                for j in range(len(frames_padded)):
                    frame = frames_padded[j]
                    ball_center = ball_centers_padded[j]
                    
                    img = frame.copy()
                    if ball_center is None:
                        temp = [ball_c for ball_c in ball_centers_padded if ball_c is not None]
                        if temp:
                            ball_x, ball_y = temp[-1]
                        else:
                            ball_x, ball_y = height // 2, width // 2
                    else:
                        ball_x, ball_y = ball_center
                    
                    x_start = int(max(0, min(ball_x-new_width//2, width-new_width)))
                    y_start = int(max(0, min(ball_y-new_height//2, height-new_height)))
                    
                    x_end = x_start + new_width
                    y_end = y_start + new_height
                        
                    img = img[y_start:y_end, x_start:x_end, :]
                    out.write(img)
                
                out.release()
            cap.release()
            
            if class_name in ("goal", "pass") and conf >= self.ar_thresh:
                arStartPlayer = None
                if action_start != -1:
                    num_around = 2
                    arStart_idxs = list(set([max(0, i) for i in range(action_start-num_around-1, action_start+num_around)]))
                    
                    startFrames = [clip_frames[i] for i in arStart_idxs]
                    
                    start_depths = [self.depth_anything.infer_image(frame) for frame in startFrames]
                    
                    start_p_tracks, start_ball_tracks = self.yolo.get_object_tracks(startFrames, self.apply_field_mask)
                    balls_length = len([x for x in start_ball_tracks if x != {}])
                    if balls_length > 1:
                        start_ball_tracks = self.yolo.interpolate_ball_tracks(start_ball_tracks)
                    
                    start_p_assignments = self.team_assigner.get_player_teams_across_frames(startFrames, start_p_tracks)
                    
                    team, box, num = get_closest_players(
                        start_p_tracks,
                        start_p_assignments,
                        start_ball_tracks,
                        start_depths)
                        
                    try:
                        x1, y1, x2, y2 = map(int, box)
                        start_player_img = startFrames[num][y1:y2, x1:x2, :].copy()
                        os.makedirs(os.path.join(output_dir, 'images'), exist_ok=True)
                        cv2.imwrite(f'{output_dir}/images/{class_name}_{start_frame}-{end_frame}-start.jpg', start_player_img)
                        arStartPlayer = (team, start_player_img)
                    except:
                        pass
                return_list.append([start_frame, end_frame, class_name, conf, action_start, action_end, arStartPlayer, None])
            
            elif class_name in ("save", "tackle") and conf >= self.ar_thresh:
                arEndPlayer = None
                if action_start != -1:
                    num_around = 2
                    arEnd_idxs = list(set([min(59, i) for i in range(action_end-num_around-1, action_end+num_around)]))
                    
                    endFrames = [clip_frames[i] for i in arEnd_idxs]
                    
                    end_depths = [self.depth_anything.infer_image(frame) for frame in endFrames]
                    
                    end_p_tracks, end_ball_tracks = self.yolo.get_object_tracks(endFrames, self.apply_field_mask)
                    balls_length = len([x for x in end_ball_tracks if x != {}])
                    if balls_length > 1:
                        end_ball_tracks = self.yolo.interpolate_ball_tracks(end_ball_tracks)
                    
                    end_p_assignments = self.team_assigner.get_player_teams_across_frames(endFrames, end_p_tracks)
                    
                    team, box, num = get_closest_players(end_p_tracks,
                                                        end_p_assignments,
                                                        end_ball_tracks,
                                                        end_depths)
                    try:
                        x1, y1, x2, y2 = map(int, box)
                        end_player_img = endFrames[num][y1:y2, x1:x2, :].copy()
                        os.makedirs(os.path.join(output_dir, 'images'), exist_ok=True)
                        cv2.imwrite(f'{output_dir}/images/{class_name}_{start_frame}-{end_frame}-end.jpg', end_player_img)
                        arEndPlayer = (team, end_player_img)
                    except:
                        pass
                
                return_list.append([start_frame, end_frame, class_name, conf, action_start, action_end, None, arEndPlayer])
            else:
                return_list.append([start_frame, end_frame, class_name, conf, action_start, action_end, None, None])
            # Clear CUDA cache only when CUDA is available
            try:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
    
    def process_assists(
        self,
        list_assists,
        input_path,
        output_dir,
        frame_checker,
        return_list=None
    ):
        assists_to_return = []
        for pass_, goal in list_assists:
            self.movinet.model_cls.clean_activation_buffers()
            self.movinet.model_loc.clean_activation_buffers()
            
            startFrame = pass_[0]
            endFrame = goal[1]
            conf, action_start, action_end = pass_[3:]
            
            cap = cv2.VideoCapture(input_path)
            total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            if total_frames > endFrame + 15*frame_checker:
                endFrame += 15*frame_checker
                
            if not cap.isOpened():
                raise Exception(f"Couldn't open video capture for {input_path} in range {startFrame}-{endFrame}")
            
            cap.set(cv2.CAP_PROP_POS_FRAMES, startFrame)
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            
            frames = []
            for i in range(startFrame, endFrame):
                ret, frame = cap.read()
                if not ret:
                    break
                if i % frame_checker == 0:
                    # processed_frame = cv2.resize(frame, (640, 640))
                    frames.append(frame)
            cap.release()
            
            player_tracks, ball_tracks = self.yolo.get_object_tracks(frames, self.apply_field_mask)
                
            balls_length = len([x for x in ball_tracks if x != {}])
            if balls_length > 1:
                ball_tracks = self.yolo.interpolate_ball_tracks(ball_tracks)
            
            # Save video in format 9:16
            # If video width is more than height (e.g. 1920x1080) and all ball centers are found
            ball_centers = [get_xyxy_center(ball_dict) for ball_dict in ball_tracks]
                
            x = height // 16
            new_width = x * 9
            new_height = x * 16
                
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            os.makedirs(output_dir, exist_ok=True)
            path = os.path.join(output_dir, f"assist_{startFrame}-{endFrame}.mp4")
            out = cv2.VideoWriter(path, fourcc, 30, (new_width, new_height))
                
            for j in range(len(frames)):
                frame = frames[j]
                ball_center = ball_centers[j]
                
                img = frame.copy()
                if ball_center is None:
                    temp = [ball_c for ball_c in ball_centers if ball_c is not None]
                    if temp:
                        ball_x, ball_y = temp[-1]
                    else:
                        ball_x, ball_y = width//2, height//2
                else:
                    ball_x, ball_y = ball_center
                
                x_start = int(max(0, min(ball_x-new_width//2, width-new_width)))
                y_start = int(max(0, min(ball_y-new_height//2, height-new_height)))
                
                x_end = x_start + new_width
                y_end = y_start + new_height
                
                img = img[y_start:y_end, x_start:x_end, :]
                out.write(img)
            
            out.release()
            
            arStartPlayer = None
            if action_start != -1:
                num_around = 2
                arStart_idxs = list(set([max(0, i) for i in range(action_start-num_around-1, action_start+num_around)]))
                
                startFrames = [frames[i] for i in arStart_idxs]
                
                start_depths = [self.depth_anything.infer_image(frame) for frame in startFrames]
                
                start_p_tracks = [player_tracks[i] for i in arStart_idxs]
                start_ball_tracks = [ball_tracks[i] for i in arStart_idxs]
                
                start_p_assignments = self.team_assigner.get_player_teams_across_frames(startFrames,start_p_tracks)
                
                team, box, num = get_closest_players(start_p_tracks,
                                                    start_p_assignments,
                                                    start_ball_tracks,
                                                    start_depths)
                try:
                    x1, y1, x2, y2 = map(int, box)
                    start_player_img = startFrames[num][y1:y2, x1:x2, :].copy()
                    cv2.imwrite(f'{output_dir}/images/assist_{startFrame}-{endFrame}-start.jpg', start_player_img)
                    arStartPlayer = (team, start_player_img)
                except:
                    pass
            
            if return_list:
                return_list.append([startFrame, endFrame, 'assist', conf, action_start, action_end, arStartPlayer, None])
            else:
                assists_to_return.append([startFrame, endFrame, 'assist', conf, action_start, action_end, arStartPlayer, None])
            try:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
        if not return_list:
            return assists_to_return
    
    def process_video(
        self,
        input_path,
        output_dir
    ):
        self.logger.info(f"Starting video processing for: {input_path}")
        
        # Get total frames and fps of video
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            raise ValueError(f"Error! Could not open video {input_path}")
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = round(cap.get(cv2.CAP_PROP_FPS))
        cap.release()
        
        if fps % 30 != 0:
            raise Exception(f"Error! Input video FPS must be divisible by 30! Your video fps: {fps}")
        # Initialize value to exclude every nth frame from videos with 30*n fps
        frame_checker = int(fps // 30)
        
        self.logger.info(f"Video info - FPS: {fps}, Total frames: {total_frames}, Frame checker: {frame_checker}")
        
        # Update clip length and overlap with respect to frame checker value
        self.clip_length *= frame_checker
        self.clip_overlap *= frame_checker
        
        # Initialize empty highlights and statistics to fill later
        highlights = []
        statistics = {"overall": {"passes": 0,
                                "goals": 0,
                                "saves": 0,
                                "tackles": 0,
                                "assists": 0},
                    "Team1": {"passes": 0,
                                "goals": 0,
                                "saves": 0,
                                "tackles": 0,
                                "assists": 0},
                    "Team2": {"passes": 0,
                                "goals": 0,
                                "saves": 0,
                                "tackles": 0,
                                "assists": 0}}
        
        # Create (startFrame, endFrame) ranges for all 60-frame clips of input video
        ranges = []
        for start in range(0, total_frames-self.clip_length+1, self.clip_length-self.clip_overlap):
            ranges.append((start, start+self.clip_length))
        
        # Uncomment if you want to add the last clip if total_frames % CLIP_LENGTH != 0
        # if total_frames % CLIP_LENGTH != 0:
        #     ranges.append((total_frames-CLIP_LENGTH, total_frames-1))
        
        self.logger.info(f"Created {len(ranges)} clips for processing")
        
        if self.job:
            self.job.start_stage("clip_extraction", len(ranges))
            self.job.update_status(JobStatus.PROCESSING_CLIPS)
        
        # Initialize necessary stuff for multiprocessing with pytorch
        try:
            mp.set_start_method("spawn")
        except RuntimeError:
            pass
        manager = mp.Manager()
        manager_list = manager.list()
        
        # Split ranges into NUM_PROCESSES amount of subranges for multiprocessing
        subranges = []
        for i in range(self.num_processes):
            temp = []
            for k in range(len(ranges)//self.num_processes):
                temp.append(ranges[i+self.num_processes*k])
            subranges.append(temp)
        
        leftovers = len(ranges)%self.num_processes
        if leftovers > 0:
            for i, el in enumerate(ranges[-leftovers:]):
                subranges[i].append(el)
        
        # Start multiprocessing
        self.logger.info(f"Starting {self.num_processes} worker processes for action detection")
        if self.job:
            self.job.start_stage("action_detection", len(ranges))
            self.job.update_status(JobStatus.DETECTING_ACTIONS)
            
        processes = []
        for i in range(self.num_processes):
            p = mp.Process(target=self.process_clip_with_AR, args=(
                    subranges[i],
                    input_path,
                    output_dir,
                    frame_checker,
                    manager_list))
            p.start()
            processes.append(p)
            self.logger.debug(f"Started worker process {i+1}/{self.num_processes}")
        
        # Wait for all processes to complete
        for i, p in enumerate(processes):
            p.join()
            self.logger.debug(f"Worker process {i+1}/{self.num_processes} completed")
            
        if self.job:
            self.job.complete_stage("action_detection")
        
        # Turn the result of multiprocessing into list and sort by startFrame
        actions = list(manager_list)
        actions.sort(key=lambda x: x[0])
        
        self.logger.info(f"Detected {len(actions)} total actions")
        if self.job:
            self.job.update_metrics({"actions_detected": len(actions)})
        
                # Logic for class assist (if goal occurred closely after a pass, the pass would become an assist)
        if self.job:
            self.job.start_stage("assist_processing")
            self.job.update_status(JobStatus.PROCESSING_ASSISTS)
            
        self.logger.info("Processing assists...")
        assists = []
        assist_proximity = 2
        for i in range(assist_proximity, len(actions)):
            if actions[i][2] == "goal":
                for j in range(1, assist_proximity+1):
                    if actions[i-j][2] == "pass" and actions[i-j][3] >= self.ar_thresh:
                        actions[i-j][2] = "assist"
                        assists.append((actions[i-j][:6], actions[i]))  
                        break
        
        self.logger.info(f"Found {len(assists)} assists")
        
        if len(assists) > 2 * self.num_processes:
            assist_list = manager.list()
            subassists = [[assists[i+self.num_processes*k] for k in range(len(assists)//self.num_processes)] for i in range(self.num_processes)]
            
            leftovers = len(assists)%self.num_processes
            if leftovers > 0:
                for i, el in enumerate(assists[-leftovers:]):
                    subassists[i].append(el)
            
            # Start multiprocessing
            self.logger.info(f"Processing assists with {self.num_processes} workers")
            processes = []
            for i in range(self.num_processes):
                p = mp.Process(target=self.process_assists, args=(
                    subassists[i],
                    input_path,
                    output_dir,
                    frame_checker,
                    assist_list))
                p.start()
                processes.append(p)
            
            for p in processes:
                p.join()
            
            # Turn the result of multiprocessing into list and sort by startFrame
            assists = list(assist_list)
            assists.sort(key=lambda x: x[0])
        elif assists:
            assists = self.process_assists(
                assists,
                input_path,
                output_dir,
                frame_checker)
        
        if assists:
            for i in range(len(actions)):
                for assist in assists:
                    if actions[i][0] == assist[0]:
                        actions[i] = assist
                        
        if self.job:
            self.job.complete_stage("assist_processing")
        
        # Logic for populating statistics and highlights
        if self.job:
            self.job.start_stage("finalization")
            self.job.update_status(JobStatus.FINALIZING)
            
        self.logger.info("Generating final statistics and highlights...")
        into_stat = {"pass": "passes", "goal": "goals", "save": "saves", "tackle": "tackles", "assist": "assists"}
        
        highlight_count = 0
        for startFrame, endFrame, name, conf, action_start, action_end, f1Tup, f2Tup in actions:
            if name == 'none' or conf < self.ar_thresh:
                continue
            statistics["overall"][into_stat[name]] += 1
            if name == 'pass' and f1Tup is not None:
                team = f1Tup[0]
                statistics[team][into_stat[name]] += 1
            elif name == 'tackle' and f2Tup is not None:
                team = f2Tup[0]
                statistics[team][into_stat[name]] += 1
            elif name in ("goal", "assist"):
                if f1Tup is not None:
                    statistics[f1Tup[0]][into_stat[name]] += 1
                highlights.append([startFrame, endFrame, name, conf, action_start, action_end, f1Tup])
            elif name == 'save':
                if f2Tup is not None:
                    statistics[f2Tup[0]][into_stat[name]] += 1
                highlights.append([startFrame, endFrame, name, conf, action_start, action_end, f2Tup])
                highlight_count += 1
                
        # actions = [stuff[:6] for stuff in actions] # only keep start_frame, end_frame, class_name, conf
        # highlights = [stuff[:4] for stuff in highlights]
        
        self.logger.info(f"Generated {highlight_count} highlights")
        self.logger.info(f"Final statistics: {statistics['overall']}")
        
        if self.job:
            self.job.update_metrics({
                "highlights_generated": highlight_count,
                "total_clips_processed": len(ranges)
            })
            self.job.complete_stage("finalization")
            
        allDict = {"statistics": statistics, "highlights": highlights}
        
        return allDict
        
        