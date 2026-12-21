
import streamlit as st
import pandas as pd
import joblib
import numpy as np
import matplotlib.pyplot as plt

# ==============================
# Page Configuration
# ==============================

st.set_page_config(
    page_title="Smart Library",
    page_icon="📚",
    layout="wide"
)

# ==============================
# Load Data and Models
# ==============================

data = pd.read_csv("data/library_data.csv")

regression_model = joblib.load("data/regression_model.pkl")
classification_model = joblib.load("data/classification_model.pkl")

# ==============================
# Main Title
# ==============================

st.title("Smart Library")
st.subheader("AI-Based Library Management System")

st.write(
    "Welcome to the Smart Library system! "
    "Use this dashboard to explore library data, "
    "predict book demand and receive recommendations."
)

# ==============================
# Library Dashboard
# ==============================

st.divider()
st.header("Library Dashboard")

# General Statistics

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Total Books", len(data))

with col2:
    st.metric("Number of Genres", data["genre"].nunique())

with col3:
    st.metric(
        "Average Monthly Borrows",
        round(data["previous_month_borrows"].mean(), 2)
    )

# Books Distribution by Genre

st.subheader("Books Distribution by Genre")

genre_counts = data["genre"].value_counts()

fig1, ax1 = plt.subplots(figsize=(7, 3))
genre_counts.plot(kind="bar", ax=ax1)

ax1.set_xlabel("Genre")
ax1.set_ylabel("Number of Books")

plt.xticks(rotation=45)
plt.tight_layout()

st.pyplot(fig1, use_container_width=False)
plt.close(fig1)

# Books Distribution by Popularity

st.subheader("Books Distribution by Popularity")

popularity_counts = data["popularity_level"].value_counts()

fig2, ax2 = plt.subplots(figsize=(7, 3))
popularity_counts.plot(kind="bar", ax=ax2)

ax2.set_xlabel("Popularity Level")
ax2.set_ylabel("Number of Books")

plt.tight_layout()

st.pyplot(fig2, use_container_width=False)
plt.close(fig2)

# Borrowing Trends by Month

st.subheader("Borrowing Trends by Month")

monthly_borrows = data.groupby("month")[
    "previous_month_borrows"
].sum()

fig3, ax3 = plt.subplots(figsize=(7, 3))
monthly_borrows.plot(kind="line", marker="o", ax=ax3)

ax3.set_xlabel("Month")
ax3.set_ylabel("Total Borrows")

plt.tight_layout()

st.pyplot(fig3, use_container_width=False)
plt.close(fig3)

# Key EDA Insights

st.subheader("Key EDA Insights")

col1, col2, col3 = st.columns(3)

with col1:
    most_common_genre = data["genre"].value_counts().idxmax()
    st.write("**Most Common Genre:**")
    st.write(most_common_genre)

with col2:
    most_common_popularity = data["popularity_level"].value_counts().idxmax()
    st.write("**Most Common Popularity Level:**")
    st.write(most_common_popularity)

with col3:
    busiest_month = monthly_borrows.idxmax()
    st.write("**Month with Most Borrows:**")
    st.write(busiest_month)

# ==============================
# Book Demand Prediction
# ==============================

st.divider()
st.header("Book Demand Prediction")

st.write(
    "Select an existing book or enter details "
    "for a new book to predict its demand and popularity."
)

prediction_mode = st.radio(
    "Choose prediction type:",
    ["Existing Book", "New Book"]
)

# Existing Book Prediction

if prediction_mode == "Existing Book":

    book_id = st.selectbox(
        "Select a Book",
        data["book_id"].unique()
    )

    selected_book = data[
        data["book_id"] == book_id
    ].iloc[0]

    book_features = pd.DataFrame([
        selected_book.drop([
            "book_id",
            "expected_demand_next_month",
            "popularity_level"
        ])
    ])

# New Book Prediction

else:

    st.subheader("Enter New Book Details")

    st.write(
        "Enter the book information below. "
        "Default numeric values are based on the dataset averages."
    )

    new_book = {}

    feature_columns = data.drop(
        columns=[
            "book_id",
            "expected_demand_next_month",
            "popularity_level"
        ]
    )

    for column in feature_columns.columns:

        if pd.api.types.is_numeric_dtype(data[column]):

            default_value = float(data[column].median())

            new_book[column] = st.number_input(
                column,
                value=default_value,
                step=1.0,
                key=f"new_{column}"
            )

        else:

            options = data[column].dropna().unique().tolist()

            new_book[column] = st.selectbox(
                column,
                options,
                key=f"new_{column}"
            )

    book_features = pd.DataFrame([new_book])

# Feature Engineering

book_features["avg_monthly_borrows"] = (
    book_features["borrows_last_3_months"] / 3
)

book_features["borrows_per_copy"] = (
    book_features["previous_month_borrows"] /
    book_features["available_copies"].replace(0, np.nan)
)

# Make Predictions

predicted_demand = regression_model.predict(
    book_features
)[0]

predicted_popularity = classification_model.predict(
    book_features
)[0]

# Display Prediction Results

st.subheader("Prediction Results")

col1, col2 = st.columns(2)

with col1:
    st.metric(
        "Predicted Demand Next Month",
        round(predicted_demand, 2)
    )

with col2:
    st.metric(
        "Predicted Popularity",
        predicted_popularity
    )

st.caption("Demand Prediction Model: Regression")
st.caption("Popularity Prediction Model: Support Vector Machine (SVM)")

# ==============================
# Library Recommendations
# ==============================

st.divider()
st.header("Recommendations for Library Manager")

# Prepare Features for All Books

all_books_features = data.drop(
    columns=[
        "book_id",
        "expected_demand_next_month",
        "popularity_level"
    ]
).copy()

# Feature Engineering

all_books_features["avg_monthly_borrows"] = (
    all_books_features["borrows_last_3_months"] / 3
)

all_books_features["borrows_per_copy"] = (
    all_books_features["previous_month_borrows"] /
    all_books_features["available_copies"].replace(0, np.nan)
)

# Predict Demand and Popularity for All Books

data["predicted_demand"] = regression_model.predict(
    all_books_features
)

data["predicted_popularity"] = classification_model.predict(
    all_books_features
)

# 1. Most Popular Books

st.subheader("Most Popular Books")

popular_books = data[
    data["predicted_popularity"] == "High"
].sort_values(
    by="predicted_demand",
    ascending=False
).head(10)

st.dataframe(
    popular_books[
        ["book_id", "genre", "predicted_demand", "predicted_popularity"]
    ],
    use_container_width=True
)

# 2. Books Recommended for More Copies

st.subheader("Books Recommended for More Copies")

books_to_increase = data[
    (data["predicted_demand"] > data["available_copies"]) &
    (data["predicted_popularity"] == "High")
].sort_values(
    by="predicted_demand",
    ascending=False
).head(10)

st.dataframe(
    books_to_increase[
        ["book_id", "genre", "available_copies", "predicted_demand"]
    ],
    use_container_width=True
)

# 3. Books with Declining Demand

st.subheader("Books with Declining Demand")

declining_books = data[
    data["previous_month_borrows"] <
    data["borrows_last_3_months"] / 3
].sort_values(
    by="previous_month_borrows"
).head(10)

st.dataframe(
    declining_books[
        ["book_id", "genre", "previous_month_borrows", "predicted_demand"]
    ],
    use_container_width=True
)

# 4. Genres with High Demand

st.subheader("Genres with High Demand")

genre_demand = data.groupby("genre")[
    "predicted_demand"
].mean().sort_values(
    ascending=False
)

st.bar_chart(genre_demand)

# ==============================
# AI Usage Disclosure
# ==============================

st.divider()

st.caption(
    "AI tools were used as assistance during the development "
    "and documentation of this project."
)
