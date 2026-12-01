# video_lip_reader_adapter.py
import numpy as np
import time
from lip_reader import LipReader as OriginalLipReader

class LipReaderAdapter:
    """
    Adapter class that wraps the original LipReader to make it compatible
    with the video prediction pipeline.
    """
    def __init__(self, model_path):
        # Initialize the original lip reader
        self.original_reader = OriginalLipReader(model_path)
        
    def predict(self, frames):
        """
        Adapt the predict method to accept frames as input
        
        Args:
            frames: Array of preprocessed lip frames
            
        Returns:
            Prediction string
        """
        # Set the frame buffer to the provided frames
        self.original_reader.frame_buffer = frames.tolist()
        
        # Force speaking state to be active
        self.original_reader.is_speaking = True
        self.original_reader.speak_frame_count = len(frames)
        
        # Call the original predict method
        prediction = self.original_reader.predict()
        
        # Clean up the prediction string (remove confidence values)
        if "(" in prediction:
            prediction = prediction.split("(")[0].strip()
            
        return prediction