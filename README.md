# 🏥 Medical Insurance Cost Prediction

A complete ML project to predict medical insurance charges using regression models.

## 📁 Project Structure

```
├── Medical_Insurance_Cost_Prediction.ipynb   # Full analysis notebook
├── app.py                                    # Streamlit web app
├── insurance.csv                             # Dataset (1338 records)
├── requirements.txt                          # Python dependencies
├── best_model.pkl                            # Saved best model (after running notebook)
├── scaler.pkl                                # Saved feature scaler
└── model_info.json                           # Model metadata & results
```

## 🚀 Quick Start

### Step 1: Install dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Run the Jupyter notebook to train models
```bash
jupyter notebook Medical_Insurance_Cost_Prediction.ipynb
```
> Run all cells. This will generate `best_model.pkl`, `scaler.pkl`, and `model_info.json`

### Step 3: Launch the Streamlit app locally
```bash
streamlit run app.py
```

---

## ☁️ Deploy to Streamlit Cloud

1. **Push your project to GitHub**
   ```bash
   git init
   git add .
   git commit -m "Initial commit: Medical Insurance Cost Predictor"
   git remote add origin https://github.com/YOUR_USERNAME/medical-insurance-predictor.git
   git push -u origin main
   ```

2. **Go to [streamlit.io/cloud](https://streamlit.io/cloud)**

3. **Click "New app"**
   - Repository: `YOUR_USERNAME/medical-insurance-predictor`
   - Branch: `main`
   - Main file: `app.py`

4. **Click "Deploy!"**

> ⚠️ **Important**: Make sure `best_model.pkl`, `scaler.pkl`, `model_info.json`, and `insurance.csv`
> are all committed to your GitHub repo before deploying.

---

## 📊 Models Trained
- Linear Regression, Ridge, Lasso
- Decision Tree
- Random Forest
- Gradient Boosting (tuned with RandomizedSearchCV)
- AdaBoost, Extra Trees, Bagging
- SVR, KNN
- Stacking Ensemble

## 🎯 Key Finding
**Smoker status** is the strongest predictor — smokers pay 3–4× more on average.
