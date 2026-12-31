# VOYAGE — Titanic Intelligence

### An Interactive Passenger Analytics & Survival Prediction Platform

VOYAGE is an interactive data analytics and machine learning application that explores the Titanic passenger dataset and predicts passenger survival using a Random Forest classification model.

The platform combines data exploration, statistical analysis, interactive visualizations, and machine learning predictions in one web application.

## Project Overview

The Titanic dataset contains information about passengers, including age, gender, passenger class, fare, family members, and survival status.

This project uses Python and machine learning techniques to explore passenger patterns and identify factors associated with survival.

## Key Features

- **Passenger Explorer:** Search, filter, and explore passenger records.
- **Data Insights:** Interactive visualizations of passenger demographics and survival patterns.
- **Model Intelligence:** Model evaluation, performance metrics, confusion matrix, and feature importance.
- **Prediction Studio:** Enter passenger details and generate survival predictions.
- **Interactive Dashboard:** Explore the dataset through a Streamlit web interface.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine learning |
| Plotly | Interactive charts |
| Streamlit | Web application |
| Joblib | Saving and loading the trained model |

## Machine Learning Model

**Algorithm:** Random Forest Classifier

**Target Variable:** `Survived`

**Selected Features:**
- Pclass
- Sex
- Age
- SibSp
- Parch
- Fare
- Embarked

The dataset is divided into training and testing sets. Missing values are handled through preprocessing pipelines, and categorical features are encoded before model training.

## Project Structure

```text
Titanic_Project/
│
├── train.csv
├── first_step.py
├── data_understanding.py
├── data_cleaning.py
├── eda_analysis.py
├── feature_selection.py
├── model_development.py
├── model_evaluation.py
├── app.py
├── titanic_model.pkl
├── confusion_matrix.png
├── age_distribution.png
├── fare_distribution.png
├── survival_by_gender.png
├── survival_by_class.png
├── survival_by_embarked.png
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Setup

1. Clone the repository:

```bash
git clone https://github.com/YOUR-USERNAME/VOYAGE-Titanic-Intelligence.git
```

2. Open the project directory:

```bash
cd VOYAGE-Titanic-Intelligence
```

3. Install the required dependencies:

```bash
pip install -r requirements.txt
```

4. Run the Streamlit application:

```bash
streamlit run app.py
```

## Application Deployment

The application is deployed using Streamlit Community Cloud.

**Live Application:** https://voyage-titanic-intelligence-jfb3db6zwvjr4bsmrvzbnc.streamlit.app

**GitHub Repository:** https://github.com/naghmaabid/VOYAGE-Titanic-Intelligence.git

## Project Screenshots

Screenshots of the application can be added here to demonstrate its interface and functionality.

## Project Objectives

- Understand and explore a real-world dataset.
- Perform data cleaning and preprocessing.
- Discover patterns through exploratory data analysis.
- Develop a machine learning classification model.
- Evaluate model performance using classification metrics.
- Build and deploy an interactive web application.

## Conclusion

VOYAGE demonstrates how data analytics and machine learning can be combined to explore historical passenger data and develop an interactive survival prediction platform.

---

**Project:** Titanic Survival Prediction and Exploratory Data Analytics Using Python and Streamlit

**Application:** VOYAGE — Titanic Intelligence