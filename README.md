# LipNet: End-to-End Sentence-Level Lipreading

Reads lips: given a silent video of a person speaking, it predicts the sentence as text, using only the movement of the mouth. No audio is used.

## What it does

The repository has two parts:

| Part | Purpose | Status |
|---|---|---|
| `LipNet-mainLatest/` | TensorFlow notebook and Streamlit app (LipReadX) that transcribe GRID corpus videos | Sample predictions below |
| `lipreading-realtime/` | Lipreading from a live webcam, or from a recorded or uploaded video | Experimental prototype |

## How it works

### Sentence lipreading (notebook and Streamlit app)

    video -> mouth crop -> 3D convolutions -> bidirectional LSTMs -> per-frame characters -> CTC decoding -> sentence

1. **Crop the mouth.** Each frame is converted to grayscale and cropped to a fixed 46 x 140 pixel region. This suits GRID videos, where the speaker's position is consistent.
2. **Normalize.** The clip's mean is subtracted and the result is divided by its standard deviation. A clip is 75 frames.
3. **Extract visual features.** Three Conv3D layers (128, 256, and 75 filters) look across space *and* time, so they capture lip motion as well as shape. Max pooling shrinks each frame but keeps all 75 time steps.
4. **Model the sequence.** Two bidirectional LSTM layers (128 units per direction, 50% dropout) use context from earlier and later frames.
5. **Predict characters.** A softmax layer scores 41 classes for every frame: letters, the digits 1-9, punctuation, space, an unknown token, and the CTC blank.
6. **Decode.** CTC (Connectionist Temporal Classification) collapses repeated characters and removes blanks to form the sentence. During training, CTC loss avoids the need to label which frame belongs to which letter.

The model has 8,471,924 parameters. The notebook's training setup uses Adam with a learning rate of 0.0001, constant for the first 30 epochs and then decaying exponentially.

The Streamlit app lets you pick a video and shows the video, the mouth region the model sees, the predicted tokens, and the decoded text.

### Realtime and recorded video

1. **Find the face.** dlib detects the face and 68 facial landmarks; points 48-67 outline the mouth.
2. **Extract the lips.** The mouth region is cropped with a margin, converted to grayscale, resized to 100 x 50, and scaled to 0-1.
3. **Detect speech (webcam).** Differences between consecutive lip frames indicate whether the person is speaking. The motion threshold can be changed with `+` and `-`.
4. **Predict.** Up to 75 frames are buffered and passed to a Conv3D and bidirectional LSTM network.
5. **Decode.** Repeated characters and blanks are removed, then the text is matched against a small list of common words.

`app.py` shows predictions over the webcam feed. `video_app.py` is a Tkinter interface that records a 5-second clip or opens an existing video.

**Current limitations:** weights are loaded by layer name and mismatched layers are skipped, so the realtime network is only partially initialized from the weights file. If the weights file is missing, the app enters a demo mode that shows random words, labelled "Demo". The recorded-video interface does not yet detect pauses in speech.

## Sample results

Saved notebook outputs, using weights loaded from a checkpoint:

| Actual sentence | Predicted sentence |
|---|---|
| lay red by e nine again | lay red by nine again |
| place green in k one again | place green in k one again |
| bin red at s nine again | bin red at s nine again |

## Project structure

    LipNet-mainLatest/
      LipNetBestModel.ipynb          data pipeline, model, training setup, predictions
      app/
        streamlitapp.py              web interface
        modelutil.py                 model definition and weight loading
        utils.py                     video and alignment loading
    lipreading-realtime/
      app.py                         live webcam app
      video_app.py                   record/upload interface
      face_detector.py               face and lip detection
      lip_reader.py                  realtime model, speech detection, decoding
      video_prediction.py            video file pipeline
      video_lip_reader_adapter.py    connects the video pipeline to the model
      utils/preprocessing.py         lip frame preprocessing

## Running

Datasets and model weights are not included because of their size.

### Streamlit app

Requires `ffmpeg`, TensorFlow, Streamlit, OpenCV, NumPy, and imageio, plus these files:

- `LipNet-mainLatest/data/s1/*.mpg`
- `LipNet-mainLatest/data/alignments/s1/*.align`
- `LipNet-mainLatest/models/checkpoint*`

Run:

    cd LipNet-mainLatest/app
    streamlit run streamlitapp.py

### Realtime app

Requires these files in `lipreading-realtime/models/`:

- `shape_predictor_68_face_landmarks.dat`
- `overlapped-weights368.h5`

Run (TensorFlow is needed in addition to `requirements.txt`):

    cd lipreading-realtime
    pip install -r requirements.txt tensorflow
    python app.py          # live webcam, press q to quit
    python video_app.py    # record or upload a video

## Acknowledgements

Based on [LipNet: End-to-End Sentence-level Lipreading](https://arxiv.org/abs/1611.01599) (Assael et al., 2016). Data: GRID audiovisual sentence corpus. The realtime model is adapted from [rizkiarm/LipNet](https://github.com/rizkiarm/LipNet), as noted in its source code.
