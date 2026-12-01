# utils/preprocessing.py
import cv2
import numpy as np

def extract_lip_frames(face_image, landmarks):
    """
    Extract lip region from a face image using facial landmarks
    
    Args:
        face_image: Image containing the face
        landmarks: Facial landmarks points (typically points 48-68 for mouth region)
        
    Returns:
        Cropped image containing only the lips region
    """
    # Get the mouth landmarks (typically points 48-68)
    mouth_points = landmarks[48:68]
    
    # Get bounding box of mouth
    x_min = np.min(mouth_points[:, 0])
    y_min = np.min(mouth_points[:, 1])
    x_max = np.max(mouth_points[:, 0])
    y_max = np.max(mouth_points[:, 1])
    
    # Add padding
    padding = 10
    x_min = max(0, x_min - padding)
    y_min = max(0, y_min - padding)
    x_max = min(face_image.shape[1], x_max + padding)
    y_max = min(face_image.shape[0], y_max + padding)
    
    # Crop the lip region
    lip_region = face_image[int(y_min):int(y_max), int(x_min):int(x_max)]
    
    return lip_region

def normalize_frames(lip_image, target_size=(100, 50)):
    """
    Normalize lip frames for consistent input to the model
    
    Args:
        lip_image: Extracted lip region image
        target_size: Size to reshape the image to
        
    Returns:
        Normalized lip image ready for model input
    """
    if lip_image is None or lip_image.size == 0:
        return None
        
    # Resize to target size
    resized = cv2.resize(lip_image, target_size)
    
    # Convert to grayscale if not already
    if len(resized.shape) == 3:
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    else:
        gray = resized
    
    # Normalize pixel values to [0,1]
    normalized = gray.astype(np.float32) / 255.0
    
    return normalized


# utils/preprocessing.py
# import cv2
# import numpy as np
# import dlib

# # Load the dlib face detector and facial landmark predictor
# face_detector = dlib.get_frontal_face_detector()
# landmark_predictor = dlib.shape_predictor("models/shape_predictor_68_face_landmarks.dat")  # You'll need to download this file

# def extract_lip_frames_with_dlib(image):
#     """
#     Extract lip region from an image using dlib for face detection and landmark extraction
    
#     Args:
#         image: Input image/video frame
        
#     Returns:
#         Cropped image containing only the lips region, or None if no face detected
#     """
#     # Convert to grayscale for detection
#     gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
#     # Detect faces
#     faces = face_detector(gray)
    
#     if len(faces) == 0:
#         return None  # No face detected
    
#     # Get the first face (you might want to modify this for multiple faces)
#     face = faces[0]
    
#     # Get facial landmarks
#     landmarks = landmark_predictor(gray, face)
    
#     # Convert landmarks to numpy array
#     points = []
#     for i in range(68):
#         x = landmarks.part(i).x
#         y = landmarks.part(i).y
#         points.append((x, y))
    
#     points = np.array(points)
    
#     # Get the mouth landmarks (48-68 in dlib's 68 point model)
#     mouth_points = points[48:68]
    
#     # Get bounding box of mouth
#     x_min = np.min(mouth_points[:, 0])
#     y_min = np.min(mouth_points[:, 1])
#     x_max = np.max(mouth_points[:, 0])
#     y_max = np.max(mouth_points[:, 1])
    
#     # Add padding
#     padding = 10
#     x_min = max(0, x_min - padding)
#     y_min = max(0, y_min - padding)
#     x_max = min(image.shape[1], x_max + padding)
#     y_max = min(image.shape[0], y_max + padding)
    
#     # Crop the lip region
#     lip_region = image[int(y_min):int(y_max), int(x_min):int(x_max)]
    
#     return lip_region

# def extract_lip_frames_from_video(video_path, output_dir=None, sample_rate=1):
#     """
#     Extract lip frames from a video file
    
#     Args:
#         video_path: Path to video file
#         output_dir: Directory to save extracted frames (if None, frames are not saved)
#         sample_rate: Extract every nth frame
        
#     Returns:
#         List of normalized lip frames
#     """
#     cap = cv2.VideoCapture(video_path)
#     frames = []
#     frame_count = 0
    
#     while cap.isOpened():
#         ret, frame = cap.read()
#         if not ret:
#             break
            
#         if frame_count % sample_rate == 0:
#             lip_region = extract_lip_frames_with_dlib(frame)
            
#             if lip_region is not None:
#                 normalized = normalize_frames(lip_region)
#                 frames.append(normalized)
                
#                 # Save frame if output directory is provided
#                 if output_dir:
#                     cv2.imwrite(f"{output_dir}/frame_{frame_count}.jpg", lip_region)
        
#         frame_count += 1
    
#     cap.release()
#     return frames

# def normalize_frames(lip_image, target_size=(100, 50)):
#     """
#     Normalize lip frames for consistent input to the model
    
#     Args:
#         lip_image: Extracted lip region image
#         target_size: Size to reshape the image to
        
#     Returns:
#         Normalized lip image ready for model input
#     """
#     if lip_image is None or lip_image.size == 0:
#         return None
        
#     # Resize to target size
#     resized = cv2.resize(lip_image, target_size)
    
#     # Convert to grayscale if not already
#     if len(resized.shape) == 3:
#         gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
#     else:
#         gray = resized
    
#     # Normalize pixel values to [0,1]
#     normalized = gray.astype(np.float32) / 255.0
    
#     return normalized