import cv2
import dlib
import numpy as np

class FaceDetector:
    def __init__(self, predictor_path="models/shape_predictor_68_face_landmarks.dat"):
        # Initialize dlib's face detector and facial landmark predictor
        self.detector = dlib.get_frontal_face_detector()
        self.predictor = dlib.shape_predictor(predictor_path)
    
    def extract_lips(self, frame):
        """Extract lip regions from the input frame."""
        if frame is None:
            return []
            
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        faces = self.detector(gray)
        
        lip_frames = []
        for face in faces:
            # Get facial landmarks
            landmarks = self.predictor(gray, face)
            
            # Extract coordinates for lips (points 48-68 in the 68-point model)
            lip_points = []
            for i in range(48, 68):
                x = landmarks.part(i).x
                y = landmarks.part(i).y
                lip_points.append((x, y))
                
            # Create bounding box for lips
            x_min = min([p[0] for p in lip_points])
            y_min = min([p[1] for p in lip_points])
            x_max = max([p[0] for p in lip_points])
            y_max = max([p[1] for p in lip_points])
            
            # Add some margin
            margin = 10
            x_min = max(0, x_min - margin)
            y_min = max(0, y_min - margin)
            x_max = min(frame.shape[1], x_max + margin)
            y_max = min(frame.shape[0], y_max + margin)
            
            # Extract lip region
            lip_frame = frame[y_min:y_max, x_min:x_max]
            
            # Draw rectangle around lips (for visualization)
            frame_with_rect = frame.copy()
            cv2.rectangle(frame_with_rect, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
            
            lip_frames.append({
                "lip_frame": lip_frame,
                "display_frame": frame_with_rect,
                "coordinates": (x_min, y_min, x_max, y_max)
            })
        
        return lip_frames