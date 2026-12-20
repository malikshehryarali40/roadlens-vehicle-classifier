# RoadLens: Vehicle Type Classifier

RoadLens is a Streamlit demo by **Shehryar Ali**. Upload one photo with a prominent vehicle to classify it as a **bus, car, motorcycle, or truck**. The app shows a preview, the predicted label, and all four model scores.

## Files required for deployment

Upload these four files directly to the root of your GitHub repository:

| File | Purpose |
| --- | --- |
| `app.py` | Streamlit interface, styling, image preprocessing and CNN inference |
| `requirements.txt` | Python packages; selects the CPU PyTorch wheel on Linux |
| `README.md` | Project and deployment instructions |
| `vehicle_cnn.pt` | **Required:** trained weights and metadata from the Colab assignment |

The dataset ZIP and Colab notebook are not needed to run the app. No API keys, secrets, database, GPU or external stylesheet are required.

## Run locally

Use Python **3.12**, then from the project folder:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Create a GitHub repository and upload the four files above to its root. Commit them to `main`.
2. Go to [Streamlit Community Cloud](https://share.streamlit.io/) and choose **Create app**.
3. Select your repository, branch `main`, and main file path `app.py`.
4. Under **Advanced settings**, choose Python **3.12**. Leave Secrets empty, then deploy.
5. Once the app opens, upload a clear JPEG, PNG, or WebP photo. The app supports up to 10 MB and 16 megapixels per still image.

If the app reports missing weights, verify that the name is exactly `vehicle_cnn.pt` and that the file is next to `app.py` in GitHub. Do not upload a ZIP to GitHub in place of the four files.

## Training and evaluation

The bundled checkpoint was trained from scratch for **25 epochs** using four convolutional layers, max-pooling and a dense classifier. The [Vehicle Type Recognition teaching mirror](https://github.com/michelpf/dataset-vehicle-type-recognition) provides 400 original images. The training notebook removes near-duplicates before splitting.

| Split | Images | Final accuracy |
| --- | ---: | ---: |
| Train | 270 | 99.63% |
| Validation | 58 | 74.14% |
| Held-out test | 58 | 65.52% (38 correct) |

Scores are uncalibrated. A high model score does not guarantee a correct label, and the held-out score is not a measure of performance on new traffic-camera video. The app predicts one label per photo, cannot detect or count multiple vehicles, and does not have a bicycle class. Inference uses a fixed bundled checkpoint; the app does not write uploads to disk.
