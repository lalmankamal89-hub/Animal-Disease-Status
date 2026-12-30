# Animal Disease Image Assistant — repaired Streamlit project

## What was fixed
- TensorFlow is imported only when model files exist, so the app can start and show setup instructions before training.
- Added model/label consistency checks and clearer error messages.
- Added a Python 3.11 runtime declaration and pinned compatible TensorFlow CPU / NumPy versions.
- Improved image orientation handling and upload validation.
- Kept the Gemini API optional. The app does not prescribe medicines or doses.

## Important limitation
This is an **image classifier**, not a disease forecasting system. It cannot predict future outbreaks. Its output is not a veterinary diagnosis. The ZIP does not contain a trained model or labeled image dataset, so predictions will remain disabled until you add data and train it.

## Run locally (Windows)
1. Install Python 3.11 (64-bit).
2. Extract this ZIP.
3. Open Command Prompt in the extracted project folder.
4. Run:

```bat
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

5. Put labeled images into the folders described below.
6. Train:

```bat
python train_model.py
```

7. Start the app:

```bat
streamlit run app.py
```

## Dataset folder layout
Create the same class folders in both train and validation:

```text
dataset/
  train/
    Healthy/
      image1.jpg
    Suspected_Skin_Condition/
      image2.jpg
    Suspected_Eye_Condition/
      image3.jpg
  validation/
    Healthy/
    Suspected_Skin_Condition/
    Suspected_Eye_Condition/
```

Use your veterinarian-verified labels, not guesses. Each class must contain images in both folders. Keep photos of the same animal or same photo session in only one split to reduce data leakage. The example folder names above are placeholders, not a recommended disease taxonomy.

## Deploy to Streamlit Community Cloud
1. Upload the project files to a GitHub repository.
2. Add your dataset and trained model files only if you have permission and the repository size is suitable. Large model files may need Git LFS or another supported hosting approach.
3. In Streamlit Community Cloud, select the repository and set the main file path to `app.py`.
4. The deployment installs packages from `requirements.txt`. TensorFlow is large, so the first build may take several minutes and can fail if available memory/storage is insufficient.
5. Optional Gemini key: add this to Streamlit Secrets:

```toml
GEMINI_API_KEY = "your-key"
```

The app also accepts the key in its sidebar for local testing. Do not publish your key in GitHub.

## Common errors
- **Model not found:** run `python train_model.py` and confirm both files exist in `models/`.
- **No module named tensorflow:** activate the correct Python 3.11 environment and reinstall requirements.
- **Model output / label mismatch:** regenerate both the model and `class_names.json` using the same training run.
- **Out of memory:** reduce `BATCH_SIZE` in `train_model.py` (for example, 8) and train on a machine with adequate memory.

## Safety
Do not use this prototype to make treatment decisions. Do not start, stop, or change medicines based on the app. A licensed veterinarian must examine the animal and decide whether tests or treatment are needed. Breathing difficulty, collapse, seizures, severe bleeding, inability to urinate, or rapid deterioration require urgent veterinary care.
