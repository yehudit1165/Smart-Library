# Smart Library – AI-Based Library Management System

## Project Overview

Smart Library is an AI-based library management system designed to help library managers understand borrowing patterns, predict future book demand, and make better inventory decisions.

The project uses Machine Learning models trained on library data to predict the expected demand and popularity of books.

## Project Features

### 1. Data Analysis
- Explore the library dataset.
- Analyze book distribution by genre.
- Analyze book popularity levels.
- Examine borrowing trends over time.

### 2. Demand Prediction
- Select an existing book and predict its demand for the next month.
- Enter details of a new book and receive a demand prediction.
- Predict the popularity level of each book.

### 3. Library Recommendations
The system provides recommendations to help library managers:
- Identify the most popular books.
- Find books that may need additional copies.
- Identify books with potentially declining demand.
- Compare average predicted demand across genres.

## Machine Learning Models

Two Machine Learning tasks were developed:

**Regression**
- Predicts the expected number of borrows for the next month.
- Evaluated using MAE, MSE, RMSE and R².

**Classification**
- Predicts the popularity level of a book.
- Models evaluated include Logistic Regression, KNN, SVM and Random Forest.
- SVM was selected as the final classification model based on test performance.

## Project Structure

```text
Smart-Library/
│
├── data/
│   ├── library_data.csv
│   ├── regression_model.pkl
│   └── classification_model.pkl
│
├── notebooks/
│   └── Jupyter notebooks
│
├── app/
│   └── app.py
│
├── requirements.txt
└── README.md
```

## Installation

Install the required libraries:

```bash
pip install -r requirements.txt
```

## Running the Application

From the main project folder, run:

```bash
python -m streamlit run app/app.py
```

The application will open in a web browser.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Streamlit
- Joblib
- Jupyter Notebook

## AI Usage Disclosure

AI tools were used as assistance during the development of this project, including explanations, debugging assistance and code guidance. The project models were trained and evaluated using the project dataset.

## Conclusion

Smart Library demonstrates how Machine Learning can support library management through demand prediction, popularity classification, data visualization and data-driven recommendations.