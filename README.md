
# Student Health Risk Prediction


## Project Aim

This project predicts student health condition using health and lifestyle-related indicators. Four machine learning and computational intelligence models were developed and compared.

## Models Used

1. Logistic Regression
2. Random Forest
3. Support Vector Machine
4. MLP Neural Network

## Best Model

The best validation result was achieved by the **Tuned Random Forest** model.

| Model Family | Best Variant | Balanced Accuracy |
|---|---|---:|
| Random Forest | Tuned Random Forest | 0.945314 |
| MLP Neural Network | Tuned MLP Neural Network | 0.945256 |
| Logistic Regression | Class-Weighted Logistic Regression | 0.898900 |
| SVM | Class-Weighted Linear SVM | 0.881395 |

## How to Run

This is the Streamlit demo app. Use the project virtual environment, not system Python.

### Windows (PowerShell)

First time only:

```powershell
cd "F:\ICBT\Computational Intelligence\Student Health Risk Prediction"
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

Every time after that:

```powershell
cd "F:\ICBT\Computational Intelligence\Student Health Risk Prediction"
.\venv\Scripts\python.exe -m streamlit run app/app.py
```

Then open:

```text
http://localhost:8501
```

Stop the app with `Ctrl + C`.

You can also double-click `run.bat`.

Do **not** run:

```powershell
python -m streamlit run app/app.py
```

That uses system Python and causes `No module named streamlit`.

Do **not** use `.\venv\Scripts\Activate.ps1` if PowerShell blocks it. The `venv\Scripts\python.exe` command is enough.

### macOS / Linux

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app/app.py
```

### Required model files

The app needs these files:

```text
models/final_tuned_random_forest.pkl
models/final_label_encoder.pkl
```

If they are missing, run `notebooks/09_final_model_submission.ipynb` first.

## Project Structure

```text
app/
data/
models/
notebooks/
outputs/
report/
src/
requirements.txt
README.md
run.bat
```
