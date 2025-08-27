
# Disease Predictor  

A machine learning project for **heart disease prediction** using the **UCI Heart Disease dataset**.  

This project demonstrates **data preprocessing, model training, evaluation, and predictions** using **Logistic Regression** and **Random Forest** classifiers.  
## 📌 Features  

- **Dataset download & preprocessing**  
  - Handles missing values (numeric filled with mean, categorical filled with "unknown").  
  - Encodes categorical features with **One-Hot Encoding**.  
  - Normalizes data using **StandardScaler**.  

- **Model training**  
  - Logistic Regression for baseline performance.  
  - Random Forest Classifier for improved accuracy.  

- **Evaluation**  
  - Accuracy score and classification report.  
  - Confusion matrix visualization.  
  - Feature importance ranking for interpretability.  

- **Deployment-ready files**  
  - Saves trained Random Forest model (`heart_disease_model_rf.pkl`).  
  - Saves fitted scaler (`heart_scaler.pkl`).  
  - Creates a user input template (`heart_user_template.csv`).  

- **Prediction pipeline**  
  - Load user data (`heart_dataset.csv`).  
  - Preprocess data to match training format.  
  - Run predictions for heart disease classification.  

## 📂 Project Structure  

```bash
├── disease_predictor.py        # Main project script (training + prediction)
├── heart_disease_model_rf.pkl  # Trained Random Forest model (generated after training)
├── heart_scaler.pkl            # Scaler for input normalization
├── heart_user_template.csv     # Sample user input file
├── README.md                   # Project documentation
└── data/                       # Dataset folder (if needed)
```
## ⚙️ Installation  

1. Clone this repository:  

```bash
git clone https://github.com/yourusername/Disease-Predictor.git
cd Disease-Predictor
```

2. (Optional) Create a virtual environment:

```bash
python -m venv venv
source venv/bin/activate   # On Linux/Mac
venv\Scripts\activate      # On Windows
```

3. Install the dependencies:

```bash
pip install -r requirements.txt
```


(If requirements.txt doesn’t exist, install manually:)

```bash
pip install pandas numpy scikit-learn seaborn matplotlib joblib
```
## 🚀 Usage

1. Train the Model

Run the script to preprocess data, train models, evaluate results, and save the best model:

```bash
python disease_predictor.py
```

This will generate:

- heart_disease_model_rf.pkl (trained Random Forest model)
- heart_scaler.pkl (scaler for normalization)
- heart_user_template.csv (sample file for user predictions)

2. Make Predictions on User Data

Prepare a CSV file heart_dataset.csv (following the format in heart_user_template.csv).
- Run the script again — it will automatically:
- Load heart_dataset.csv
- Preprocess & scale inputs
- Apply the saved model
- Add predictions as a new column: Heart Disease Prediction

Example output:

```bash
| age | sex | cp | trestbps | chol | ... | Heart Disease Prediction |
|-----|-----|----|----------|------|-----|--------------------------|
| 63  | 1   | 3  | 145      | 233  | ... | 1                        |
| 37  | 1   | 2  | 130      | 250  | ... | 0                        |
```



# 📊 Results  

**Logistic Regression Accuracy**: ~75–85%  
**Random Forest Accuracy**: ~80–90%  
**Top features identified by Random Forest**:  
  - Age  
  - Cholesterol  
  - Maximum Heart Rate Achieved  
  - Chest Pain Type  

*(Note: Exact results may vary depending on train-test split)*  

---

# 📈 Visualization  

**Confusion Matrix (Logistic Regression)**  
  - Shows the number of correct and incorrect predictions.  
  - Heatmap representation for better readability.  

  ```python
  from sklearn.metrics import confusion_matrix
  import seaborn as sns
  import matplotlib.pyplot as plt

  cm = confusion_matrix(y_test, y_pred_lr)
  sns.heatmap(cm, annot=True, fmt='d', cmap='Greens')
  plt.title('Confusion Matrix (Logistic Regression)')
  plt.xlabel('Predicted')
  plt.ylabel('True')
  plt.show()
```
**Feature Importance (Random Forest)**

- Highlights the most important features contributing to heart disease prediction.
- Displays the top 10 features in a horizontal bar chart.

```bash
import pandas as pd
import matplotlib.pyplot as plt

feature_imp = pd.Series(rf.feature_importances_, index=X.columns)
feature_imp.nlargest(10).plot(kind='barh')
plt.title("Top 10 Most Important Features")
plt.show()
```

# 🙌 Acknowledgments  

- [UCI Heart Disease Dataset](https://archive.ics.uci.edu/ml/datasets/heart+Disease)  
- [Kaggle Dataset: Heart Disease Data](https://www.kaggle.com/datasets/redwankarimsony/heart-disease-data)  
- [Scikit-learn](https://scikit-learn.org/stable/) — for model training & evaluation  
- [Pandas](https://pandas.pydata.org/) — for data preprocessing  
- [Matplotlib](https://matplotlib.org/) — for data visualization  
- [Seaborn](https://seaborn.pydata.org/) — for advanced visualization & heatmaps  

## ✍️ Authors

**Muhammadu Fawas Mohammed Mirzan**

📧 Email: mirzanfawas@example.com

💼 GitHub: [@mhdmirzan](https://github.com/mhdmirzan)

💡 Role: Developer, Data Science & Machine Learning Enthusiast