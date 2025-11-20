import torch
from movinets import MoViNet
from movinets.config import _C
import numpy as np
import torchvision.transforms as T


class ActionDetector():
    """
    A class that handles action classification using MoViNet.
    """
    def __init__(self, cls_path: str, loc_path: str, device: str):
        """
        Initialize the action recognition model.
        
        Args:
            cls_path (str): Path to the MoViNet classification model weights.
            loc_path (str): Path to the MoViNet localization model weights.
            model_name (str): Name of the model, e.g. 'a0' or 'a2'.
            device (str): Device to execute the model on, e.g. 'cuda' or 'cpu'.
        """
        self.device = device
        
        # Ensure weights can be loaded on CPU when CUDA isn't available
        self.model_cls = torch.load(cls_path, map_location=device, weights_only=False)
        self.model_cls.to(self.device)
        self.model_cls.eval()
        
        self.model_loc = torch.load(loc_path, map_location=device, weights_only=False)
        self.model_loc.to(self.device)
        self.model_loc.eval()
    
    # def split_into_clips_dict(self, frames: list[np.ndarray]):
    #     """
    #     clips -> dict{"startFrame-endFrame": list[np.ndarray]}
    #     """
    #     clips = {}
    #     if len(frames) < self.clip_length:
    #         return clips
        
    #     for i in range(len(frames)//self.overlap):
    #         start = i*self.overlap
    #         finish = start+self.clip_length
    #         if len(frames) >= finish:
    #             clips[f"{start}-{finish-1}"] = frames[start:finish]
    #         elif start+self.overlap < len(frames):
    #             start = len(frames)-self.clip_length
    #             finish = len(frames)-1
    #             clips[f"{start}-{finish}"] = frames[-self.clip_length:]
            
    #     return clips 
    
    def preprocess_clip(self, clip: list[np.ndarray], transform: T.Compose):
        preprocessed_clip = [transform(frame) for frame in clip]
        
        # Stack frames -> shape: [num_frames, C, H, W]
        clip_tensor = torch.stack(preprocessed_clip)
        
        # Model expects input shape: [batch=1, C, T, H, W]
        clip_tensor = clip_tensor.permute(1, 0, 2, 3).unsqueeze(0)
        
        return clip_tensor.to(self.device)
        
    def predict(self, clip: list[np.ndarray], transform: T.Compose):
        preprocessed_clip = self.preprocess_clip(clip, transform)
        
        with torch.no_grad():
            logits_cls = self.model_cls(preprocessed_clip)
            output_cls = logits_cls.to(self.device)
        
        with torch.no_grad():
            logits_loc = self.model_loc(preprocessed_clip)
            output_loc = logits_loc.to(self.device)

        return output_cls, output_loc
        
        
