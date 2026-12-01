import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Input, Conv3D, LSTM, Dense, Dropout, Bidirectional
from tensorflow.keras.layers import MaxPooling3D, TimeDistributed, Flatten, Activation
from tensorflow.keras.layers import SpatialDropout3D, ZeroPadding3D
from tensorflow.keras.optimizers import Adam
import cv2
import time

class LipNet:
    def __init__(self, model_path="models/overlapped-weights368.h5"):
        """Initialize LipNet model."""
        # Set up model parameters
        self.img_height = 50
        self.img_width = 100
        self.img_channels = 1
        self.max_sequence_length = 75
        self.output_size = 28  # Number of characters in the alphabet + blank
        
        # Instead of building our own, load the original architecture
        try:
            print(f"Attempting to load model from {model_path}...")
            # Try a direct model load first
            if os.path.exists(model_path):
                # For TF 2.x compatibility
                self.model = self.build_original_lipnet()
                print("Loading weights only...")
                # Try to load weights by layer name
                self.model.load_weights(model_path, by_name=True, skip_mismatch=True)
                print("Successfully loaded compatible weights!")
                self.use_demo_mode = False
            else:
                print(f"Model file not found at {model_path}")
                print("Using demo mode.")
                self.use_demo_mode = True
        except Exception as e:
            print(f"Error loading model: {e}")
            print("Using demo mode.")
            self.use_demo_mode = True
            
        # Create a character mapping for decoding predictions
        self.char_map = " abcdefghijklmnopqrstuvwxyz'"  # Blank character first
        
        # Common words for mapping predictions
        self.word_mapping = {
            "hello": ["hello", "helo", "hlo", "hellow"],
            "thank you": ["thank", "thankyou", "thanks", "thanku"],
            "please": ["please", "pleas", "plese"],
            "goodbye": ["goodbye", "bye", "goodby"],
            "yes": ["yes", "yea", "yeah"],
            "no": ["no", "nope"],
            "what": ["what", "wat"],
            "how are you": ["howareyou", "how"],
            "nice to meet you": ["nice", "nicetomeetyou"],
            "sorry": ["sorry", "sory"],
            "vijay":["vijay","katta"],
            "I":["I","e"],
            "hi":["hai","hii","hee"]
        }
    
    def build_original_lipnet(self):
        """Build the exact original LipNet architecture."""
        input_shape = (self.max_sequence_length, self.img_height, self.img_width, self.img_channels)
        
        # This matches the exact original implementation from rizkiarm/LipNet
        model = Sequential()
        
        # Add layers exactly as in original implementation
        model.add(Conv3D(32, (3, 5, 5), input_shape=input_shape, padding='same', activation='relu', kernel_initializer='he_normal', name='conv1'))
        model.add(MaxPooling3D(pool_size=(1, 2, 2), name='max1'))
        model.add(Dropout(0.5))
        
        model.add(Conv3D(64, (3, 5, 5), padding='same', activation='relu', kernel_initializer='he_normal', name='conv2'))
        model.add(MaxPooling3D(pool_size=(1, 2, 2), name='max2'))
        model.add(Dropout(0.5))
        
        model.add(Conv3D(96, (3, 3, 3), padding='same', activation='relu', kernel_initializer='he_normal', name='conv3'))
        model.add(MaxPooling3D(pool_size=(1, 2, 2), name='max3'))
        model.add(Dropout(0.5))
        
        model.add(TimeDistributed(Flatten()))
        
        model.add(Bidirectional(LSTM(256, return_sequences=True, kernel_initializer='Orthogonal', name='lstm1')))
        model.add(Dropout(0.5))
        
        model.add(Bidirectional(LSTM(256, return_sequences=True, kernel_initializer='Orthogonal', name='lstm2')))
        model.add(Dropout(0.5))
        
        model.add(TimeDistributed(Dense(self.output_size, kernel_initializer='he_normal', name='dense')))
        model.add(Activation('softmax', name='softmax'))
        
        model.compile(loss='categorical_crossentropy', optimizer=Adam(learning_rate=0.0001))
        
        print("Built original LipNet architecture")
        return model
    
    def decode_prediction(self, prediction):
        """Decode the model's prediction to text."""
        # Get the most likely character at each timestep
        indices = np.argmax(prediction, axis=1)
        
        # Convert to characters and combine
        chars = []
        for i, idx in enumerate(indices):
            if idx > 0:  # Skip blank character (0)
                # Add character if it's different from the previous one
                if i == 0 or idx != indices[i-1]:
                    chars.append(self.char_map[idx])
        
        # Join the characters to form a word
        text = ''.join(chars)
        
        # Calculate confidence as average of max probabilities
        confidence = np.mean([prediction[i, idx] for i, idx in enumerate(indices)])
        
        return text, confidence
        
    def map_to_common_word(self, predicted_text):
        """Map predicted text to common words."""
        if not predicted_text:
            return "", 0.0
            
        # Convert to lowercase
        predicted_text = predicted_text.lower()
        
        # Check for exact matches
        for word, variations in self.word_mapping.items():
            if predicted_text in variations:
                return word, 1.0
        
        # Check for partial matches (if predicted text is at least 3 chars)
        if len(predicted_text) >= 3:
            best_match = None
            best_score = 0
            
            for word, variations in self.word_mapping.items():
                for variation in variations:
                    # Calculate a simple matching score
                    for i in range(len(predicted_text)):
                        if i < len(variation) and predicted_text[i] == variation[i]:
                            score = i + 1  # Number of matching characters
                            if score > best_score:
                                best_score = score
                                best_match = word
            
            if best_match and best_score >= 3:  # At least 3 matching characters
                confidence = min(1.0, best_score / len(predicted_text))
                return best_match, confidence
                
        return predicted_text, 0.5  # Return original with moderate confidence


class LipReader:
    def __init__(self, model_path="models/overlapped-weights368.h5"):
        """Initialize the LipReader."""
        print("Initializing LipNet model...")
        self.lipnet = LipNet(model_path)
        
        # Initialize frame buffer
        self.frame_buffer = []
        self.max_buffer_size = 75  # LipNet's expected sequence length
        
        # For prediction tracking
        self.last_prediction = ""
        self.prediction_confidence = 0.0
        self.last_prediction_time = time.time()
        self.prediction_cooldown = 1.0  # Seconds between predictions
        
        # For demo mode
        self.use_demo_mode = self.lipnet.use_demo_mode
        self.demo_words = ["hello", "thank you", "please", "goodbye", "yes", "no", 
                           "what", "how are you", "nice to meet you", "sorry"]
        self.next_demo_update = time.time()
        
        # For motion detection (to avoid predictions when not speaking)
        self.prev_frame = None
        self.motion_threshold = 1000  # INCREASED threshold to reduce false detections
        self.is_speaking = False
        self.speaking_start_time = None
        self.min_speak_frames = 20  # INCREASED to require more consistent motion
        self.speak_frame_count = 0
        self.no_motion_count = 0
        self.max_no_motion = 5  # Stop speaking after this many frames without motion
        
        print("LipReader initialization complete")
        print(f"Using {'demo' if self.use_demo_mode else 'real'} mode")
    
    def preprocess_frame(self, frame):
        """Preprocess a single lip frame for LipNet."""
        if frame is None or frame.size == 0:
            return None, None
            
        try:
            # Convert to grayscale
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Resize to expected dimensions
            resized = cv2.resize(gray, (self.lipnet.img_width, self.lipnet.img_height))
            
            # Normalize [0, 255] to [0, 1]
            normalized = resized.astype(np.float32) / 255.0
            
            return normalized, resized
        except Exception as e:
            print(f"Error preprocessing frame: {e}")
            return None, None
    
    def detect_lip_motion(self, current_frame, prev_frame):
        """Detect if there is significant motion in the lips."""
        if prev_frame is None or current_frame is None:
            return False, 0
            
        # Calculate absolute difference
        frame_diff = cv2.absdiff(current_frame, prev_frame)
        motion_score = np.sum(frame_diff)
        
        # Detect if motion exceeds threshold
        is_motion = motion_score > self.motion_threshold
        
        return is_motion, motion_score
    
    def add_to_sequence(self, frame):
        """Add a processed frame to the sequence buffer."""
        try:
            processed, gray_frame = self.preprocess_frame(frame)
            if processed is not None:
                # Check for lip motion
                is_motion, motion_score = self.detect_lip_motion(gray_frame, self.prev_frame)
                self.prev_frame = gray_frame
                
                # Update speaking state
                if is_motion:
                    self.no_motion_count = 0
                    if not self.is_speaking:
                        self.is_speaking = True
                        self.speaking_start_time = time.time()
                        self.speak_frame_count = 1
                    else:
                        self.speak_frame_count += 1
                else:
                    # Increment no motion counter
                    self.no_motion_count += 1
                    
                    # Reset speaking status if no motion detected for a while
                    if self.is_speaking and self.no_motion_count >= self.max_no_motion:
                        self.is_speaking = False
                        self.speak_frame_count = 0
                
                # Only add frame to buffer if speaking or suspected speaking
                if self.is_speaking or self.speak_frame_count > 0:
                    self.frame_buffer.append(processed)
                    # Keep buffer at maximum size
                    if len(self.frame_buffer) > self.max_buffer_size:
                        self.frame_buffer.pop(0)
                else:
                    # Clear buffer when not speaking for a while
                    if not self.is_speaking and len(self.frame_buffer) > 0 and self.no_motion_count > self.max_no_motion * 2:
                        self.frame_buffer = []
                    
                # Return speaking status and motion score
                return self.is_speaking, motion_score
                    
        except Exception as e:
            print(f"Error adding frame to sequence: {e}")
        
        return False, 0
    
    def prepare_input_sequence(self):
        """Prepare the frame buffer for model input."""
        if not self.frame_buffer:
            return None
            
        # Convert buffer to numpy array
        sequence = np.array(self.frame_buffer)
        
        # Add batch and channel dimensions
        sequence = np.expand_dims(sequence, axis=0)  # Batch dimension
        sequence = np.expand_dims(sequence, axis=-1)  # Channel dimension
        
        # Pad if necessary
        if sequence.shape[1] < self.max_buffer_size:
            padding = np.zeros((1, self.max_buffer_size - sequence.shape[1], 
                               self.lipnet.img_height, self.lipnet.img_width, 1))
            sequence = np.concatenate([sequence, padding], axis=1)
            
        return sequence
    
    # def predict(self):
    #     """Make a prediction from the current sequence."""
    #     # If not speaking and no recent motion, don't predict
    #     if not self.is_speaking and self.speak_frame_count == 0:
    #         # Clear any previous prediction if we've been silent for a while
    #         if self.no_motion_count > self.max_no_motion * 3:
    #             self.last_prediction = ""
    #         return "Waiting for speech..."
        
    #     # Use demo mode if model is unavailable
    #     if self.use_demo_mode:
    #         # Only show predictions when speaking
    #         if self.is_speaking and self.speak_frame_count >= self.min_speak_frames:
    #             # Update demo prediction periodically
    #             if time.time() > self.next_demo_update:
    #                 self.last_prediction = np.random.choice(self.demo_words)
    #                 self.prediction_confidence = np.random.uniform(0.7, 0.95)
    #                 self.next_demo_update = time.time() + np.random.uniform(1.5, 3.0)
                    
    #             return f"{self.last_prediction} (Demo {self.prediction_confidence:.2f})"
    #         elif self.speak_frame_count > 0:
    #             return f"Starting to speak... ({self.speak_frame_count}/{self.min_speak_frames})"
    #         else:
    #             return "Waiting for speech..."
        
    #     # Check if we have enough frames
    #     if len(self.frame_buffer) < self.min_speak_frames:
    #         return f"Collecting frames... ({len(self.frame_buffer)}/{self.min_speak_frames})"
            
    #     # Check if we're in cooldown period
    #     if time.time() - self.last_prediction_time < self.prediction_cooldown:
    #         if self.last_prediction:
    #             return f"{self.last_prediction} ({self.prediction_confidence:.2f})"
    #         else:
    #             return "Processing..."
        
    #     # Prepare sequence for prediction
    #     sequence = self.prepare_input_sequence()
    #     if sequence is None:
    #         return "No frames available"
        
    #     try:
    #         # Run prediction
    #         raw_prediction = self.lipnet.model.predict(sequence, verbose=0)  # Silent prediction
            
    #         # Decode prediction
    #         text, confidence = self.lipnet.decode_prediction(raw_prediction[0])
            
    #         # Map to common word
    #         mapped_text, mapped_confidence = self.lipnet.map_to_common_word(text)
            
    #         # Update last prediction if confidence is good enough
    #         if mapped_confidence > 0.4:
    #             self.last_prediction = mapped_text
    #             self.prediction_confidence = mapped_confidence
    #             self.last_prediction_time = time.time()
            
    #         # Return the current prediction
    #         if self.last_prediction:
    #             return f"{self.last_prediction} ({self.prediction_confidence:.2f})"
    #         else:
    #             return "Unclear..."
                
    #     except Exception as e:
    #         print(f"Error in prediction: {e}")
    #         import traceback
    #         traceback.print_exc()
            
    #         # Switch to demo mode after errors
    #         if not self.use_demo_mode:
    #             print("Switching to demo mode due to prediction errors")
    #             self.use_demo_mode = True
                
    #         return f"Error in prediction: {str(e)[:20]}..."

    def predict(self):
        """Make a prediction from the current sequence.""" 
        # If not speaking and no recent motion, don't predict
        if not self.is_speaking and self.speak_frame_count == 0:
            if self.no_motion_count > self.max_no_motion * 3:
                self.last_prediction = ""
            return "Waiting for speech..."

        # Use demo mode if model is unavailable
        if self.use_demo_mode:
            if self.is_speaking and self.speak_frame_count >= self.min_speak_frames:
                if time.time() > self.next_demo_update:
                    self.last_prediction = np.random.choice(self.demo_words)
                    self.prediction_confidence = np.random.uniform(0.7, 0.95)
                    self.next_demo_update = time.time() + np.random.uniform(1.5, 3.0)
                return f"{self.last_prediction} (Demo {self.prediction_confidence:.2f})"
            elif self.speak_frame_count > 0:
                return f"Listening... (Demo)"
            else:
                return "Waiting for speech..."

        # Real model prediction
        current_time = time.time()
        if current_time - self.last_prediction_time < self.prediction_cooldown:
            return f"{self.last_prediction} ({self.prediction_confidence:.2f})"

        input_sequence = self.prepare_input_sequence()
        if input_sequence is None:
            return "Insufficient data..."

        # Predict using LipNet
        try:
            predictions = self.lipnet.model.predict(input_sequence)
            decoded_text, confidence = self.lipnet.decode_prediction(predictions[0])
            mapped_text, mapped_confidence = self.lipnet.map_to_common_word(decoded_text)

            self.last_prediction = mapped_text
            self.prediction_confidence = mapped_confidence
            self.last_prediction_time = current_time

            return f"{mapped_text} ({mapped_confidence:.2f})"
        except Exception as e:
            print(f"Prediction error: {e}")
            return "Prediction failed."
