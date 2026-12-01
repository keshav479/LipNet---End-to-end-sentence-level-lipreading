import cv2
import time
import os
import numpy as np
import traceback
from face_detector import FaceDetector
from lip_reader import LipReader

def main():
    print("Starting lip reading application with LipNet...")
    print("Press 'q' to quit")
    
    # Initialize face detector
    try:
        face_detector = FaceDetector()
        print("Face detector initialized")
    except Exception as e:
        print(f"Error initializing face detector: {e}")
        print("Using basic face detection")
        try:
            # Try OpenCV only
            face_detector = FaceDetector(use_dlib=False)
            print("Using OpenCV for face detection")
        except Exception as e:
            print(f"Could not initialize face detection: {e}")
            return
    
    # Initialize lip reader
    model_path = "models/overlapped-weights368.h5"
    try:
        lip_reader = LipReader(model_path)
        print("Lip reader initialized")
    except Exception as e:
        print(f"Error initializing lip reader: {e}")
        traceback.print_exc()
        return
    
    # Initialize webcam
    try:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            raise Exception("Could not open webcam")
    except Exception as e:
        print(f"Error opening webcam: {e}")
        return
    
    current_text = ""
    frame_count = 0
    
    try:
        while True:
            # Read frame
            ret, frame = cap.read()
            if not ret:
                print("Failed to capture frame - trying to reconnect...")
                cap.release()
                time.sleep(1)
                cap = cv2.VideoCapture(0)
                continue
                
            frame_count += 1
            # Process only every other frame to reduce CPU usage
            if frame_count % 2 != 0:
                continue
                
            # Detect face and extract lips
            try:
                results = face_detector.extract_lips(frame)
                
                if results:
                    # Use the first detected face
                    result = results[0]
                    lip_frame = result["lip_frame"]
                    display_frame = result["display_frame"]
                    
                    # Add frame to lip reader sequence and get speaking status
                    is_speaking = False
                    motion_score = 0
                    if lip_frame is not None and lip_frame.size > 0:
                        is_speaking, motion_score = lip_reader.add_to_sequence(lip_frame)
                    
                    # Update text periodically
                    predicted_text = lip_reader.predict()
                    if predicted_text:
                        current_text = predicted_text
                    
                    # Display the frame with subtitles
                    cv2.putText(display_frame, f"Prediction: {current_text}", 
                              (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    
                    # Show buffer info
                    buffer_info = f"Frames: {len(lip_reader.frame_buffer)}/{lip_reader.max_buffer_size}"
                    cv2.putText(display_frame, buffer_info, 
                              (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                    
                    # Show speaking status
                    speaking_status = "Speaking" if is_speaking else "Silent"
                    status_color = (0, 255, 0) if is_speaking else (0, 0, 255)
                    cv2.putText(display_frame, f"Status: {speaking_status} ({motion_score:.1f})", 
                              (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, status_color, 1)
                    
                    # Show mode 
                    mode_text = "Demo Mode" if lip_reader.use_demo_mode else "Real Prediction Mode"
                    cv2.putText(display_frame, mode_text,
                              (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
                    
                    # Show motion threshold
                    cv2.putText(display_frame, f"Motion Threshold: {lip_reader.motion_threshold}",
                              (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 165, 0), 1)
                    
                    cv2.imshow('Lip Reading', display_frame)
                    
                    # Also show the extracted lip region
                    if lip_frame is not None and lip_frame.size > 0:
                        try:
                            lip_frame_resized = cv2.resize(lip_frame, (200, 100))
                            cv2.imshow('Lips', lip_frame_resized)
                        except Exception as e:
                            print(f"Error displaying lip frame: {e}")
                else:
                    # If no face detected
                    cv2.putText(frame, "No face detected", 
                              (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    cv2.imshow('Lip Reading', frame)
            except Exception as e:
                print(f"Error in processing frame: {e}")
                cv2.putText(frame, "Error processing", 
                          (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                cv2.imshow('Lip Reading', frame)
            
            # Check for keyboard input
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            # Adjust motion threshold with + and - keys
            elif key == ord('+') or key == ord('='):
                lip_reader.motion_threshold += 50
                print(f"Increased motion threshold to {lip_reader.motion_threshold}")
            elif key == ord('-') or key == ord('_'):
                lip_reader.motion_threshold = max(50, lip_reader.motion_threshold - 50)
                print(f"Decreased motion threshold to {lip_reader.motion_threshold}")
    except Exception as e:
        print(f"Unexpected error: {e}")
        traceback.print_exc()
    finally:
        # Release resources
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()