import torch
import cv2
import numpy as np
import sys
import math

sys.path.append("/home/kyrylo/dev/pipeline")


def convert_ndarray(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {k: convert_ndarray(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_ndarray(i) for i in obj]
    elif isinstance(obj, tuple):
        return tuple(convert_ndarray(i) for i in obj)
    elif hasattr(obj, '__dict__'):
        return convert_ndarray(vars(obj))
    else:
        return obj


def get_xyxy_center(ball_dict):
    if ball_dict == {}:
        return None
    x1, y1, x2, y2 = map(int, ball_dict[1]['bbox'])
    center_x = round(x1 + (x2-x1)/2)
    center_y = round(y1 + (y2-y1)/2)
    return center_x, center_y


def calc_closest(ball, b_depth, players, player_depths, p_boxes):
    distances = {}
    for i in range(len(players)):
        p_key, p_center = players[i]
        p_depth = player_depths[i]
        
        cord0 = float(ball[0]) - float(p_center[0])
        cord1 = float(ball[1]) - float(p_center[1])
        cord2 = float(b_depth) - float(p_depth)
        
        distance = (cord0 ** 2 + cord1 ** 2 + cord2 ** 2) ** 0.5
        distances[p_key] = distance
    
    try:
        closest = min(distances, key=distances.get)
    except Exception:
        return (None, None), float('inf')
    return p_boxes[list(distances.keys()).index(closest)], closest
    


def get_closest_players(player_tracks: list[dict],
                        player_assignments: list[dict],
                        ball_tracks: list[dict],
                        depth_maps: list[np.ndarray]):
    closest_players_boxes = []
    distances = []
    
    for i in range(len(player_tracks)):
        if 1 not in ball_tracks[i].keys():
            closest_players_boxes.append(None)
            continue
        ball_box = ball_tracks[i][1]['bbox']
        x1, y1, x2, y2 = map(int, ball_box)
        b_center = (x1 + (x2 - x1) // 2, y1 + (y2 - y1) // 2)
        
        depth = depth_maps[i]
        depth = (depth - depth.min()) / (depth.max() - depth.min()) * 255.0
        depth = depth.astype(np.uint8)
        
        b_depth = depth[b_center[1], b_center[0]]
        
        player_boxes = [(key, list(map(int, player_tracks[i][key]['bbox']))) for key in player_tracks[i].keys()]
        player_centers = [(key, (x1 + (x2 - x1) // 2, y1 + (y2 - y1) // 2)) for key, (x1, y1, x2, y2) in player_boxes]
        player_depths = [depth[center[1], center[0]] for _, center in player_centers]
        
        (key, box), dist = calc_closest(b_center, b_depth, player_centers, player_depths, player_boxes)
        if key == None or box == None:
            closest_players_boxes.append(None)
            distances.append(float('inf'))
            continue
        distances.append(dist)
        team = player_assignments[i][key]
        closest_players_boxes.append((team, box))
    
    try:
        num = np.argmin(distances)
    except:
        return None, None, None
    
    if closest_players_boxes[num] is None or distances[num] == float('inf'):
        team, box, num = None, None, None
    else:
        team, box = closest_players_boxes[num]
    
    return team, box, num


def is_box_in_field(box, mask):
    if mask is None:
        return True
    x1, y1, x2, y2 = map(int, box)
    roi = mask[y1:y2, x1:x2]
    return np.any(roi > 0)


def scale(x):
    return x/255.


def create_chunks(frames, length, overlap):
    clips = []
    idxs = []
    overlap = length - overlap
    for i in range(len(frames)//overlap):
        start = i*overlap
        finish = start+length
        if len(frames) >= finish:
            idxs.append(f"{start}-{finish-1}")
            clips.append([frame.copy() for frame in frames[start:finish]])
        elif start+overlap < len(frames):
            start = len(frames)-length
            finish = len(frames)-1
            idxs.append(f"{start}-{finish}")
            clips.append([frame.copy() for frame in frames[-length:]])
    return clips, idxs


def get_bbox_center(bbox):
    x1, y1, x2, y2 = map(int, bbox)
    center = (x2-x1, y2-y1)
    return center


def get_distance(center1, center2):
    x1, y1 = center1
    x2, y2 = center2
    return ((x2-x1)**2 + (y2-y1)**2) ** 0.5


def calc_direction(ball_box1, ball_box2):
    x1, y1, x2, y2 = map(int, ball_box1)
    center1 = (x1+(x2-x1)//2, y1+(y2-y1)//2)
    
    x1, y1, x2, y2 = map(int, ball_box2)
    center2 = (x1+(x2-x1)//2, y1+(y2-y1)//2)
    
    dx = center2[0] - center1[0]
    dy = center2[1] - center1[1]
    
    return math.atan2(dy, dx) * 180/math.pi


def calc_proximity(ball_box, player_boxes, indexes):
    x1, y1, x2, y2 = map(int, ball_box)
    b_center = (x1+(x2-x1)//2, y1+(y2-y1)//2)
    
    distances = []
    for p_box in player_boxes:
        x1, y1, x2, y2 = map(int, p_box)
        p_center = (x1+(x2-x1)//2, y1+(y2-y1)//2)
        distance = ((b_center[0]-p_center[0])**2 + (b_center[1]-p_center[1])**2) ** 0.5
        # p_legs = (x1+(x2-x1)//2, y2)
        # distance = ((b_center[0]-p_legs[0])**2 + (b_center[1]-p_legs[1])**2) ** 0.5
        distances.append(distance)
    return indexes[distances.index(min(distances))]


# def classify_pass_team(clip_frames, ball_tracks, player_tracks, player_assignments):
#     proximity = {}
#     player_id = None
#     player_team = None
#     for i in range(len(clip_frames)):
#         try:
#             ball_box = ball_tracks[i][1]['bbox']
#         except:
#             continue
#         player_boxes = [player_tracks[i][key]['bbox'] for key in player_tracks[i].keys()]
#         idxs = list(player_tracks[i].keys())
        
#         prox = calc_proximity(ball_box, player_boxes, idxs)
        
#         if prox in proximity.keys():
#             proximity[prox] += 1
#         else:
#             proximity[prox] = 1
    
#     if len(proximity) == 0:
#         return None, clip_frames
    
#     player_id = list(proximity.keys())[list(proximity.values()).index(max(list(proximity.values())))]
#     for i in range(len(player_assignments)-1, 0, -1):
#         try:
#             player_team = player_assignments[i][player_id]
#             break
#         except:
#             continue
    
#     for i in range(len(clip_frames)):
#         try:
#             ball_box = ball_tracks[i][1]['bbox']
#             bx1, by1, bx2, by2 = map(int, ball_box)
#             cv2.rectangle(clip_frames[i], (bx1,by1), (bx2,by2), (0,0,255), 3)
#         except:
#             pass
            
#         if player_id in player_tracks[i].keys():
#             player_box = player_tracks[i][player_id]['bbox']
#             x1, y1, x2, y2 = map(int, player_box)
#             cv2.rectangle(clip_frames[i], (x1,y1), (x2,y2), (255,0,0), 5)
    
#     return player_team, clip_frames


# def classify_goal_team(clip_frames, ball_tracks, player_tracks, player_assignments):
#     length = len(clip_frames)
#     proximity = {}
#     for i in range(len(clip_frames)):
#         try:
#             ball_box = ball_tracks[i][1]['bbox']
#             bx1, by1, bx2, by2 = map(int, ball_box)
#             cv2.rectangle(clip_frames[i], (bx1,by1), (bx2,by2), (0,0,255), 3)
#         except:
#             pass
            
#     for i in range(length-1, length-11, -1):
#         try:
#             ball_box = ball_tracks[i][1]['bbox']
#         except:
#             continue
#         player_boxes = [player_tracks[i][key]['bbox'] for key in player_tracks[i].keys()]
#         idxs = list(player_tracks[i].keys())
        
#         prox = calc_proximity(ball_box, player_boxes, idxs)
        
#         if prox in proximity.keys():
#             proximity[prox] += 1
#         else:
#             proximity[prox] = 1
        
#         x1, y1, x2, y2 = map(int, player_tracks[i][prox]['bbox'])
#         cv2.rectangle(clip_frames[i], (x1, y1), (x2, y2), (255,0,0), 4)
    
#     if len(proximity) == 0:
#         return None, clip_frames
#     goalkeeper_id = list(proximity.keys())[list(proximity.values()).index(max(list(proximity.values())))]
#     for i in range(len(player_assignments)-1, 0, -1):
#         try:
#             goalkeeper_team = player_assignments[i][goalkeeper_id]
#             break
#         except:
#             pass
    
#     scorer_team_class = {"Team1": "Team2", "Team2": "Team1"}
#     team_id = scorer_team_class[goalkeeper_team]
#     return team_id, clip_frames
        


# def classify_save_team(clip_frames, ball_tracks, player_tracks, player_teams):
#     degrees_threshold = 30 # degrees
    
#     proximity = {}
#     player_id = None
#     player_team = None
    
#     for i in range(len(clip_frames)-1, len(clip_frames)-40, -1):
#         player_boxes = [player_tracks[i][key]['bbox'] for key in player_tracks[i].keys()]
#         idxs = list(player_tracks[i].keys())
        
#         try:
#             ball_box_now = ball_tracks[i][1]['bbox']
#             ball_box_next = ball_tracks[i-1][1]['bbox']
#         except:
#             if ball_tracks[i]:
#                 prox = calc_proximity(ball_tracks[i][1]['bbox'], player_boxes, idxs)
                
#                 if prox in proximity.keys():
#                     proximity[prox] += 1
#                 else:
#                     proximity[prox] = 1
#             continue
        
#         if calc_direction(ball_box_now, ball_box_next) > degrees_threshold:
#             player_id = calc_proximity(ball_box_now, player_boxes, idxs)
#             player_team = player_teams[i][player_id]
#             break
#         else:
#             prox = calc_proximity(ball_tracks[i][1]['bbox'], player_boxes, idxs)
#             if prox in proximity.keys():
#                 proximity[prox] += 1
#             else:
#                 proximity[prox] = 1
    
#     if len(proximity) == 0:
#         return None, clip_frames
    
#     if player_team == None:
#         player_id = list(proximity.keys())[list(proximity.values()).index(max(list(proximity.values())))]
#         for i in range(len(clip_frames)-1, 0, -1):
#             if player_id in player_tracks[i].keys():
#                 player_team = player_teams[i][player_id]
#                 break
        
#     for i in range(len(clip_frames)):
#         try:
#             ball_box = ball_tracks[i][1]['bbox']
#             bx1, by1, bx2, by2 = map(int, ball_box)
#             cv2.rectangle(clip_frames[i], (bx1,by1), (bx2,by2), (0,0,255), 3)
#         except:
#             pass
            
#         if player_id in player_tracks[i].keys():
#             player_box = player_tracks[i][player_id]['bbox']
#             x1, y1, x2, y2 = map(int, player_box)
#             cv2.rectangle(clip_frames[i], (x1,y1), (x2,y2), (255,0,0), 5)
    
#     return player_team, clip_frames


# def classify_tackle_team(clip_frames, ball_tracks, player_tracks, player_teams):
#     proximity = {}
#     player_id = None
#     player_team = None
#     for i in range(len(clip_frames)):
#         try:
#             ball_box = ball_tracks[i][1]['bbox']
#         except:
#             continue
#         player_boxes = [player_tracks[i][key]['bbox'] for key in player_tracks[i].keys()]
#         idxs = list(player_tracks[i].keys())
        
#         prox = calc_proximity(ball_box, player_boxes, idxs)
        
#         if prox in proximity.keys():
#             proximity[prox] += 1
#         else:
#             proximity[prox] = 1
    
#     if len(proximity) == 0:
#         return None, clip_frames
#     player_id = list(proximity.keys())[list(proximity.values()).index(max(list(proximity.values())))]
    
#     for i in range(len(clip_frames)):
#         if player_id in player_teams[i].keys():
#             player_team = player_teams[i][player_id]
#             break
    
#     for i in range(len(clip_frames)):
#         try:
#             ball_box = ball_tracks[i][1]['bbox']
#             bx1, by1, bx2, by2 = map(int, ball_box)
#             cv2.rectangle(clip_frames[i], (bx1,by1), (bx2,by2), (0,0,255), 3)
#         except:
#             pass
            
#         if player_id in player_tracks[i].keys():
#             player_box = player_tracks[i][player_id]['bbox']
#             x1, y1, x2, y2 = map(int, player_box)
#             cv2.rectangle(clip_frames[i], (x1,y1), (x2,y2), (255,0,0), 5)
    
#     return player_team, clip_frames


# def classify_assist_team(clip_frames, ball_tracks, player_tracks, player_teams):
#     player_team, clip_half1 = classify_pass_team(clip_frames[:60],
#                                                  ball_tracks[:60],
#                                                  player_tracks[:60],
#                                                  player_teams[:60])
#     _, clip_half2 = classify_goal_team(clip_frames[60:],
#                                        ball_tracks[60:],
#                                        player_tracks[60:],
#                                        player_teams[60:])
#     for frame in clip_half2:
#         clip_half1.append(frame)
#     return player_team, clip_half1


# if __name__ == "__main__":
#     from tracker import PlayerBallTracker
#     from team_assigner import TeamAssigner
#     from drawers import PlayerTracksDrawer
    
#     path = "/home/kyrylo/dev/pipeline/new_out/90-150-tackle.mp4"
#     cap = cv2.VideoCapture(path)
#     fps = cap.get(cv2.CAP_PROP_FPS)
#     frames = []
#     while True:
#         ret, frame = cap.read()
#         if not ret:
#             break
#         frames.append(frame)
    
#     model_path = "/home/kyrylo/dev/pipeline/models_weights/yolo_detection/yolo11_l.pt"
#     model = PlayerBallTracker(model_path, 'cuda')
#     team_assigner = TeamAssigner()
    
#     player_tracks, ball_tracks = model.get_object_tracks(frames)
#     ball_tracks = model.interpolate_ball_tracks(ball_tracks)
    
#     player_assignment = team_assigner.get_player_teams_across_frames(frames, player_tracks)
    
#     drawer = PlayerTracksDrawer()
#     frames = drawer.draw(frames, player_tracks, player_assignment)
    
#     # team_class, frames = classify_tackle_team(frames, ball_tracks, player_tracks, player_assignment)
    
#     # print(team_class)
    
#     # fourcc = cv2.VideoWriter_fourcc(*"mp4v")
#     # h, w, _ = frames[0].shape
#     # out_path = "/home/kyrylo/dev/pipeline/temp_out/tackle_team.mp4"
#     # out = cv2.VideoWriter(out_path, fourcc, fps, (w, h))
    
#     # for frame in frames:
#     #     out.write(frame)
#     cap.release()
#     # out.release()
#     cv2.destroyAllWindows()
