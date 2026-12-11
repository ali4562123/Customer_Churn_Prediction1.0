# Customer Churn Prediction 1.0

A Machine Learning project that analyzes customer behavior and predicts whether a customer is likely to leave a telecommunications company.

Built with **Python, Scikit-learn, Pandas, and Streamlit**.

---

## Project Overview

Customer churn is one of the major challenges faced by telecommunications companies. Understanding customer behavior and identifying customers who are likely to leave can help businesses improve customer retention.

This project uses Machine Learning classification models to predict customer churn based on customer-related features and provides an interactive dashboard for exploring data and generating predictions.

## Project Objectives

- Analyze customer data and identify patterns related to churn.
- Clean and preprocess the dataset.
- Perform Exploratory Data Analysis (EDA).
- Train and evaluate Machine Learning classification models.
- Predict customer churn using a trained model.
- Build an interactive dashboard using Streamlit.

## Dataset

The project uses the **Telco Customer Churn Dataset**, containing customer information such as:

- Demographic information.
- Customer account information.
- Services subscribed to.
- Monthly and total charges.
- Customer tenure.
- Churn status.

The target variable is `Churn`, which indicates whether a customer has left the company.

### Dataset Files

- `Telco_data_before.csv`: Original dataset.
- `Telco_data_after.csv`: Cleaned and processed dataset.

## Data Processing & EDA

The data preparation workflow includes:

- Data inspection and understanding.
- Handling missing values.
- Data cleaning and preprocessing.
- Exploratory Data Analysis.
- Understanding customer characteristics and churn patterns.

## Machine Learning

Several classification algorithms were explored during the project, including:

- Logistic Regression
- Decision Tree
- Random Forest

### Model Evaluation

The models are evaluated using classification metrics, including:

- Accuracy
- Precision
- Recall
- F1-Score

The trained model is saved as:

`churn_model.pkl`

## Streamlit Dashboard

The project includes an interactive dashboard built with Streamlit.

### Dashboard Sections

1. **Overview:** General project and dataset overview.
2. **Model Performance:** Model evaluation and performance metrics.
3. **Customer Prediction:** Enter customer information and generate churn predictions.
4. **Dataset Explorer:** Explore and inspect the uploaded dataset.

### Prediction Results

The dashboard displays:

- Churn Probability.
- Retention Probability.
- Final Prediction: Likely to Leave or Likely to Stay.

## Project Structure

```text
Customer_Churn_Prediction1.0/
│
├── app.py
├── churn_model.pkl
├── requirements.txt
│
├── Customer_Churn_ML.ipynb
├── Task_Data_Cleaning.ipynb
│
├── Telco_data_before.csv
├── Telco_data_after.csv
│
└── .gitignore
```

## Installation & Usage

### 1. Clone the Repository

```bash
git clone https://github.com/ali4562123/Customer_Churn_Prediction1.0.git
```

### 2. Navigate to the Project Directory

```bash
cd Customer_Churn_Prediction1.0
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Linux:

```bash
source .venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Streamlit Application

```bash
streamlit run app.py
```

The dashboard will open in your browser.

---

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Joblib
- Jupyter Notebook
- Git & GitHub

---

## Author

**Ali Mohamed**

GitHub: [@ali4562123](https://github.com/ali4562123)

---

*Customer Churn Prediction — Machine Learning & Interactive Data Dashboard.*
## Dashboard Preview

![Customer Churn Prediction Dashboard](screenshots/dashboard.png)
