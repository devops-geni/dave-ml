import cv2
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import numpy as np


class TeamAssigner:
    """
    A class that assigns players to teams based on their jersey colors using KMeans.

    The class uses a Kmeans clustering model to classify players into teams based on the mean
    pixel values in their bounding box. 

    Attributes:
        team_colors (dict): Dictionary storing team color information.
        player_team_dict (dict): Dictionary mapping player IDs to their team assignments.
        team_1_class_name (str): Description of Team 1's jersey appearance.
        team_2_class_name (str): Description of Team 2's jersey appearance.
    """
    def __init__(self):
        self.team_colors = {}
        self.player_team_dict = {}
        
        self.first_iter = True
        self.scaler = StandardScaler()
        self.kmeans = KMeans(n_clusters=2)
    
    def get_player_means(self, image):
        height, width, _ = image.shape
        hlow, hmax, wlow, wmax = round(height/4), round(height/2), round(width/4), round(3*width/4)
        img = image[hlow:hmax, wlow:wmax].copy()
        
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mean_colors = img.mean(axis=(0, 1))
        return mean_colors

    def get_player_crops(self, video_frames, player_tracks):
        crops = []
        for i, (frame, tracks) in enumerate(zip(video_frames, player_tracks)):
            for dct in tracks.values():
                # x, y, x2, y2 = list(map(round, dct['bbox']))
                x, y, x2, y2 = list(map(lambda v: max(0, round(v)), dct['bbox']))
                crops.append(frame[y:y2, x:x2].copy())
                
        return crops
    
    def get_player_teams_across_frames(self, video_frames, player_tracks):
        """
        Processes all video frames to assign teams to players.

        Args:
            video_frames (list): List of video frames to process.
            player_tracks (list): List of player tracking information for each frame.

        Returns:
            list: List of dictionaries mapping player IDs to team assignments for each frame.
        """
        crops = self.get_player_crops(video_frames, player_tracks)
        
        if not crops:
            player_assignments = []
            for tracks in player_tracks:
                temp_dict = {}
                for key in tracks.keys():
                    temp_dict[key] = "Team1"
                player_assignments.append(temp_dict)
            return player_assignments
        
        means = [self.get_player_means(crop) for crop in crops]
        
        if self.first_iter:
            scaled_means = self.scaler.fit_transform(means)
            df = pd.DataFrame(scaled_means, columns=['r', 'g', 'b'])
            
            try:
                labels = self.kmeans.fit_predict(df)
                self.first_iter = False
            except:
                player_assignments = []
                for tracks in player_tracks:
                    temp_dict = {}
                    for key in tracks.keys():
                        temp_dict[key] = "Team1"
                    player_assignments.append(temp_dict)
                return player_assignments

            df['class'] = labels
            player_assignments = []
            counter = 0
            for tracks in player_tracks:
                temp_dict = {}
                for key in tracks.keys():
                    team = "Team1" if int(df['class'][counter]) == 0 else "Team2"
                    temp_dict[key] = team
                    counter += 1
                player_assignments.append(temp_dict)
            
            return player_assignments
        else:
            scaled_means = self.scaler.transform(means)
            df = pd.DataFrame(scaled_means, columns=['r', 'g', 'b'])
                
            try:
                labels = self.kmeans.predict(df)
            except:
                player_assignments = []
                for tracks in player_tracks:
                    temp_dict = {}
                    for key in tracks.keys():
                        temp_dict[key] = "Team1"
                    player_assignments.append(temp_dict)
                return player_assignments

            df['class'] = labels
            player_assignments = []
            counter = 0
            for tracks in player_tracks:
                temp_dict = {}
                for key in tracks.keys():
                    team = "Team1" if int(df['class'][counter]) == 0 else "Team2"
                    temp_dict[key] = team
                    counter += 1
                player_assignments.append(temp_dict)
            
            return player_assignments
