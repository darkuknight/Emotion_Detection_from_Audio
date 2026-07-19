# Emotion Radar

A starter project for RAVDESS emotion recognition with Librosa, scikit-learn, and Streamlit.

## Setup

1. Create and activate a virtual environment if you want to keep dependencies isolated.
2. Install the project dependencies:

```bash
py -3 -m pip install -r requirements.txt
```

3. Download the RAVDESS dataset and extract it somewhere on your machine. A common layout is a folder that contains many `.wav` files under a single root directory.


4. Train a model with the extracted dataset root:

```bash
python train.py --data-dir data --output models/emotion_model.pkl
```

The `--data-dir` value should point to the folder that contains the extracted RAVDESS `.wav` files. Replace `path/to/RAVDESS` with the real local path on your computer.

5. Launch the app:

```bash
streamlit run app.py
```

## Notes

- The shared audio feature logic lives in `src/audio_features.py`.
- The model file is saved to `models/emotion_model.pkl`.
- The app can use browser recording if `streamlit-audiorecorder` is installed.
- The session trend is stored in `st.session_state`.
