import cv2
import numpy as np
import os
import time
import sys

# Make sure utils is in the Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Import preprocessing functions
try:
    from utils.preprocessing import normalize_frames
except ImportError:
    # Define the functions directly if import fails
    def normalize_frames(lip_image, target_size=(100, 50)):
        if lip_image is None or lip_image.size == 0:
            return None
        # Resize and normalize
        try:
            resized = cv2.resize(lip_image, target_size)
            if len(resized.shape) == 3:
                gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
            else:
                gray = resized
            return gray.astype(np.float32) / 255.0
        except Exception as e:
            print(f"Error normalizing frame: {e}")
            return None

# Import the lip reader adapter
try:
    from video_lip_reader_adapter import LipReaderAdapter
except ImportError:
    # Create a placeholder adapter if import fails
    class LipReaderAdapter:
        def __init__(self, model_path):
            self.model_path = model_path
            print(f"Initializing Lip Reader Adapter with model: {model_path}")
            
        def predict(self, frames):
            # This is a placeholder - implement real prediction
            return f"Placeholder prediction ({len(frames)} frames)"

class VideoLipReader:
    def __init__(self, face_detector_model, lip_reader_model):
        # Import face_detector here to avoid circular imports
        from face_detector import FaceDetector
        
        # Initialize the detector with your model path
        self.face_detector = FaceDetector(face_detector_model)
        
        # Initialize the lip reader adapter
        try:
            self.lip_reader = LipReaderAdapter(lip_reader_model)
        except Exception as e:
            print(f"Error initializing LipReaderAdapter: {e}")
            # Create a simple placeholder lip reader
            self.lip_reader = type('', (), {
                'predict': lambda frames: f"Placeholder prediction (frames: {len(frames)})"
            })()
        
    def process_video(self, video_path):
        """Process a recorded video file and predict spoken words"""
        # Check if file exists
        if not os.path.exists(video_path):
            print(f"Error: Video file not found at {video_path}")
            return None
            
        # Open video file
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print("Error: Could not open video file")
            return None
            
        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"Processing video with {frame_count} frames...")
        
        # Extract frames
        all_lip_frames = []
        speaking_segments = []
        current_segment = None
        
        frame_index = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            try:
                # Use your extract_lips method directly
                lip_frames = self.face_detector.extract_lips(frame)
                
                if lip_frames and len(lip_frames) > 0:
                    # Your method returns a list of dictionaries, so get the first one
                    lip_data = lip_frames[0]
                    lip_frame = lip_data["lip_frame"]
                    
                    # Check if speaking
                    is_speaking = self.detect_speaking(lip_frame)
                    
                    # Track speaking segments
                    if is_speaking and current_segment is None:
                        current_segment = [frame_index]
                    elif not is_speaking and current_segment is not None:
                        current_segment.append(frame_index-1)
                        speaking_segments.append(current_segment)
                        current_segment = None
                    
                    # Normalize lip frame
                    normalized_frame = normalize_frames(lip_frame)
                    all_lip_frames.append(normalized_frame)
                else:
                    all_lip_frames.append(None)
                    
            except Exception as e:
                print(f"Error processing frame {frame_index}: {str(e)}")
                all_lip_frames.append(None)
                
            frame_index += 1
        
        # Close the last segment if needed
        if current_segment is not None:
            current_segment.append(frame_index-1)
            speaking_segments.append(current_segment)
            
        cap.release()
        
        # If no speaking segments were found, create one for the whole video
        if not speaking_segments:
            # Find continuous segments of valid frames
            valid_frames = [i for i, f in enumerate(all_lip_frames) if f is not None]
            if valid_frames:
                # For simplicity, just use all valid frames as one segment
                speaking_segments = [[valid_frames[0], valid_frames[-1]]]
            else:
                print("No valid lip frames found in the video")
                return ["No valid lip frames found in the video"]
        
        # Process each speaking segment
        predictions = []
        for segment in speaking_segments:
            start, end = segment
            segment_frames = [f for f in all_lip_frames[start:end+1] if f is not None]
            
            if len(segment_frames) > 0:
                try:
                    # Convert to the format expected by your model
                    segment_array = np.array(segment_frames)
                    
                    # Add channel dimension if needed
                    if len(segment_array.shape) == 3:  # [frames, height, width]
                        segment_array = np.expand_dims(segment_array, axis=-1)  # Add channel
                    
                    # Make the prediction
                    prediction = self.lip_reader.predict(segment_array)
                    predictions.append(prediction)
                except Exception as e:
                    print(f"Error during prediction: {str(e)}")
                    predictions.append(f"Error: {str(e)}")
                
        return predictions
    
    def detect_speaking(self, lip_frame):
        """Detect if the person is speaking based on lip movement"""
        # This is a placeholder - implement your actual speaking detection logic
        # For now, assume any valid lip frame means the person is speaking
        return lip_frame is not None and lip_frame.size > 0
    
    def record_video(self, output_path, duration=5):
        """Record a video from webcam for lip reading prediction"""
        cap = cv2.VideoCapture(0)
        
        # Check if camera opened successfully
        if not cap.isOpened():
            print("Error: Could not open camera")
            return False
            
        # Get camera properties
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        # Define codec and create VideoWriter object
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))
        
        start_time = time.time()
        while time.time() - start_time < duration:
            ret, frame = cap.read()
            if not ret:
                break
                
            # Display countdown
            remaining = int(duration - (time.time() - start_time))
            cv2.putText(frame, f"Recording: {remaining}s", (50, 50), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                        
            # Write frame to video file
            out.write(frame)
            
            # Display frame
            cv2.imshow('Recording Video', frame)
            
            # Press 'q' to stop recording early
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
        cap.release()
        out.release()
        cv2.destroyAllWindows()
        
        print(f"Video saved to {output_path}")
        return True