# video_app.py - A separate application that keeps your main project safe

import os
import tkinter as tk
from tkinter import messagebox, filedialog
from video_prediction import VideoLipReader

class LipReadingApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Lip Reading from Video")
        self.root.geometry("600x400")
        
        # Initialize the lip reader
        face_detector_model = "models/shape_predictor_68_face_landmarks.dat"
        lip_reader_model = "models/overlapped-weights368.h5"
        # lip_reader_model = "models/unseen-weights178.h5"
        self.lip_reader = VideoLipReader(face_detector_model, lip_reader_model)
        
        # Create the UI
        self.create_widgets()
        
    def create_widgets(self):
        # Title
        title_label = tk.Label(self.root, text="Lip Reading from Video", font=("Arial", 16))
        title_label.pack(pady=20)
        
        # Record video button
        record_btn = tk.Button(self.root, text="Record New Video (5s)", command=self.record_video)
        record_btn.pack(pady=10)
        
        # Upload video button
        upload_btn = tk.Button(self.root, text="Upload Existing Video", command=self.upload_video)
        upload_btn.pack(pady=10)
        
        # Results frame
        results_frame = tk.LabelFrame(self.root, text="Prediction Results")
        results_frame.pack(pady=20, padx=20, fill="both", expand=True)
        
        # Results text
        self.results_text = tk.Text(results_frame, height=8, width=50)
        self.results_text.pack(padx=10, pady=10, fill="both", expand=True)
        
    def record_video(self):
        # Create videos directory if it doesn't exist
        os.makedirs("videos", exist_ok=True)
        
        # Generate a filename based on timestamp
        import time
        filename = f"videos/recording_{int(time.time())}.avi"
        
        # Record the video
        if self.lip_reader.record_video(filename):
            self.process_video(filename)
        
    def upload_video(self):
        filename = filedialog.askopenfilename(
            title="Select a video file",
            filetypes=(("Video files", "*.mp4 *.avi *.mov"), ("All files", "*.*"))
        )
        
        if filename:
            self.process_video(filename)
            
    def process_video(self, video_path):
        self.results_text.delete(1.0, tk.END)
        self.results_text.insert(tk.END, f"Processing video: {video_path}\n")
        self.root.update()
        
        # Process the video and get predictions
        try:
            predictions = self.lip_reader.process_video(video_path)
            
            if predictions:
                self.results_text.insert(tk.END, "\nPredicted speech segments:\n")
                for i, pred in enumerate(predictions):
                    self.results_text.insert(tk.END, f"{i+1}. {pred}\n")
            else:
                self.results_text.insert(tk.END, "\nNo speech detected in the video.")
        except Exception as e:
            self.results_text.insert(tk.END, f"\nError processing video: {str(e)}")

# Run the application
if __name__ == "__main__":
    root = tk.Tk()
    app = LipReadingApp(root)
    root.mainloop()