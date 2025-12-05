
# Emotion Detection Project

Minimal instructions to set up and run the project.

Setup
-----

1. Create and activate a virtual environment (Windows example):

```bash
python -m venv .venv
.venv\Scripts\activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Place the FER-2013 CSV in `data/raw/` (file: `fer2013_new.csv`) or update `src/config/config.yaml` `data.fer_csv_path` to point to your dataset file.

Running
-------

- Train model:

```bash
python -m src.models.train
```

- Run realtime demo (uses `src/config/config.yaml` model path by default):

```bash
python -m src.app.realtime_emotion
```

You can override the model or camera index:

```bash
python -m src.app.realtime_emotion --model models/best_model.h5 --camera 0
```

Notes
-----
- `requirements.txt` contains minimal pinned dependencies — adjust versions if needed for your environment (GPU vs CPU TensorFlow).
- The code expects to be run from the project root (`emotion_detection_project`).
- If you experience errors loading the Haar cascade or model file, ensure OpenCV and TensorFlow are installed and the paths are correct.
