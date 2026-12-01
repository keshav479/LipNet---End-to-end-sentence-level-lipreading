# LipNet: End-to-End Sentence-Level Lipreading

Predicts spoken sentences from silent video of a speaker's mouth, based on the LipNet approach and GRID corpus data.

## Contents

- `LipNet-mainLatest/LipNetBestModel.ipynb`: data pipeline, model, training setup, and predictions (TensorFlow)
- `LipNet-mainLatest/app/`: Streamlit demo
- `lipreading-realtime/`: live-webcam and recorded-video lipreading

## Model (notebook)

- Input: 75 grayscale mouth-region frames, 46 x 140 pixels
- Three Conv3D blocks, bidirectional LSTMs, and a 41-way output per frame
- CTC loss with greedy CTC decoding for the predictions below
- 8,471,924 parameters

## Sample results

Saved notebook outputs, using weights loaded from a checkpoint:

| Actual sentence | Predicted sentence |
|---|---|
| lay red by e nine again | lay red by nine again |
| place green in k one again | place green in k one again |
| bin red at s nine again | bin red at s nine again |

These are individual examples, not a benchmark. The training run saved in the notebook was interrupted, and it does not establish that these clips were unseen by the checkpoint.

## Running

Datasets and model weights are not included because of their size. The Streamlit app expects:

- `LipNet-mainLatest/data/s1/*.mpg`
- `LipNet-mainLatest/data/alignments/s1/*.align`
- `LipNet-mainLatest/models/checkpoint*`

It also needs `ffmpeg`, TensorFlow, Streamlit, OpenCV, and imageio. Run it from its folder:

    cd LipNet-mainLatest/app
    streamlit run streamlitapp.py

Dependencies for the realtime code are listed in `lipreading-realtime/requirements.txt`; its model files are also not included.

## Acknowledgements

Based on [LipNet: End-to-End Sentence-level Lipreading](https://arxiv.org/abs/1611.01599) (Assael et al., 2016). Data: GRID audiovisual sentence corpus.
