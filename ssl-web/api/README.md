# SignSpeak inference API

The web demo needs this Python API to load the trained Logistic Regression, SVM, and ANN artifacts from `models/` (`logreg.joblib`, `svm.joblib`, `ann_landmark_mlp.keras`, `ann_scaler.pkl`, and `ann_classes.json`).

From the repo root, install the API dependencies and start it:

```powershell
py -m pip install -r ssl-web/api/requirements.txt
py -m uvicorn main:app --app-dir ssl-web/api --reload
```

In a second terminal, start the Vue app:

```powershell
cd ssl-web/web
npm run dev
```

Allow camera access, start the camera, then select **Capture sign** and perform one word for about two seconds. The browser sends the captured landmarks to `/predict`; the API applies the same 16-frame, 35-point normalization used for training and returns the Logistic Regression prediction and class probabilities.

The API defaults to `http://localhost:8000`. Set `VITE_API_URL` in the web app environment if it runs elsewhere. Camera access requires localhost or HTTPS. The ANN notebook creates its three artifacts in `models/`; install them there before starting the API. The `/health` response reports availability per model.
