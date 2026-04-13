# Tor Traffic Classification Project Files

This folder contains all files required to train, test, and run your Tor traffic classification model in VS Code on Windows.

## Files included

- `train_model.py` - trains the model on `Scenario-A-merged_5s.csv` and `Scenario-B-merged_5s.csv`
- `test_model.py` - tests the saved model on `Scenario-B-merged_5s.csv`
- `predict_model.py` - predicts labels for a new CSV file named `new_samples.csv`
- `requirements.txt` - required Python packages
- `run_train.bat` - one-click Windows file to train
- `run_test.bat` - one-click Windows file to test
- `run_predict.bat` - one-click Windows file to predict
- `artifacts/` - folder where trained files are stored

## Expected dataset names

Keep these files in the same folder as the scripts:

- `Scenario-A-merged_5s.csv`
- `Scenario-B-merged_5s.csv`

Both files must contain the `label` column.

## Selected 26 features used

1. Source Port
2. Destination Port
3. Protocol
4. Flow Duration
5. Flow Bytes/s
6. Flow Packets/s
7. Flow IAT Mean
8. Flow IAT Std
9. Flow IAT Max
10. Flow IAT Min
11. Fwd IAT Mean
12. Fwd IAT Std
13. Fwd IAT Max
14. Fwd IAT Min
15. Bwd IAT Mean
16. Bwd IAT Std
17. Bwd IAT Max
18. Bwd IAT Min
19. Active Mean
20. Active Std
21. Active Max
22. Active Min
23. Idle Mean
24. Idle Std
25. Idle Max
26. Idle Min

## How to run in VS Code

### Step 1: Open the folder
- Open VS Code
- Click `File > Open Folder`
- Select the project folder

### Step 2: Open terminal
- Click `Terminal > New Terminal`

### Step 3: Install packages
Run:

```bash
pip install -r requirements.txt
```

If `pip` does not work, run:

```bash
python -m pip install -r requirements.txt
```

### Step 4: Train the model
Run:

```bash
python train_model.py
```

This creates these files in the `artifacts` folder:
- `trained_combined_model.joblib`
- `label_encoder_combined.joblib`
- `scaler.joblib`
- `selected_features.joblib`
- `model_metadata_combined.json`
- `metrics_combined.json`

### Step 5: Test the model
Run:

```bash
python test_model.py
```

This creates:
- `test_results.json`
- `test_predictions.csv`

### Step 6: Predict on new data
Put a CSV named `new_samples.csv` in the same folder, then run:

```bash
python predict_model.py
```

This creates:
- `predictions_unseen.csv`

## Quick run using batch files

You can also double-click:
- `run_train.bat`
- `run_test.bat`
- `run_predict.bat`

## Important note

The scripts use the exact 26 selected numerical features and the target column `label`.
If your new CSV file has a different structure, the prediction script will show which columns are missing.
