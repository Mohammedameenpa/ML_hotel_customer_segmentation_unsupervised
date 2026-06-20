# ML_hotel_customer_segmentation_unsupervised
# Hotel Booking Customer Segmentation using Unsupervised Machine Learning

## Project Overview

This project performs customer segmentation on hotel booking data using Unsupervised Machine Learning techniques. The objective is to identify meaningful customer groups based on booking behavior and customer characteristics to support data-driven business decisions, targeted marketing campaigns, and personalized customer experiences.

The project implements an end-to-end machine learning pipeline consisting of:

* Data Cleaning and Preprocessing
* Feature Engineering
* Dimensionality Reduction using Principal Component Analysis (PCA)
* Customer Segmentation using Multiple Clustering Algorithms
* Cluster Evaluation and Comparison
* Cluster Profiling and Business Insights
* Automated Pipeline and Model Persistence

---

## Problem Statement

Hotels receive bookings from customers with different preferences, booking patterns, and spending behaviors. Understanding these customer groups can help businesses:

* Design personalized marketing campaigns
* Improve customer retention strategies
* Optimize pricing and promotional offers
* Enhance resource planning and revenue management

This project aims to segment hotel customers into meaningful groups using unsupervised learning techniques.

---

## Dataset Information

The dataset contains hotel booking information, including:

* Hotel Type
* Lead Time
* Arrival Date Information
* Number of Adults, Children, and Babies
* Meal Preferences
* Market Segment
* Distribution Channel
* Booking Changes
* Deposit Type
* Customer Type
* Average Daily Rate (ADR)
* Reservation Status
* And several other booking-related attributes

---

## Project Structure

```text
project/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   └── project_analysis.ipynb
│
├── src/
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── clustering.py
│   ├── evaluation.py
│   └── pipeline.py
│
├── outputs/
│   ├── models/
│   ├── clusters/
│   └── reports/
│
├── requirements.txt
├── README.md
└── main.py
```

---

## Machine Learning Workflow

```text
Raw Data
    ↓
Data Cleaning
    ↓
Missing Value Handling
    ↓
Feature Engineering
    ↓
Data Preprocessing
    ↓
Principal Component Analysis (PCA)
    ↓
Clustering Algorithms
    ↓
Model Evaluation
    ↓
Cluster Profiling
    ↓
Business Insights
```

---

## Feature Engineering

The following features were created to enhance customer segmentation:

* `total_stay`
* `total_guests`
* `estimated_revenue`
* `arrival_season`
* `lead_time_category`

---

## Data Preprocessing

The preprocessing pipeline includes:

### Numerical Features

* Missing Value Imputation
* Robust Scaling

### Categorical Features

* Missing Value Imputation
* One-Hot Encoding

---

## Principal Component Analysis (PCA)

One-Hot Encoding significantly increased the dimensionality of the dataset. PCA was applied to:

* Reduce dimensionality
* Preserve 95% of the variance
* Improve computational efficiency
* Enable cluster visualization

---

## Clustering Algorithms Evaluated

The following clustering algorithms were implemented and compared:

1. K-Means Clustering
2. MiniBatch K-Means
3. Agglomerative Hierarchical Clustering
4. DBSCAN

---

## Evaluation Metrics

The clustering algorithms were evaluated using:

* Silhouette Score
* Calinski-Harabasz Index
* Davies-Bouldin Index

The final clustering model was selected based on cluster compactness, separation, scalability, and practical deployment considerations.

---

## Outputs Generated

### Models

* `preprocessor.pkl`
* `pca.pkl`
* `best_cluster_model.pkl`

### Cluster Files

* `hotel_clusters.csv`
* `cluster_summary.csv`

### Reports

* `evaluation_metrics.csv`
* `cluster_profile.csv`

---

## Technologies Used

* Python
* Pandas
* NumPy
* Scikit-Learn
* SciPy
* Matplotlib
* Seaborn
* Joblib
* Jupyter Notebook
* Git & GitHub

---

## Installation

Clone the repository:

```bash
git clone https://github.com/Mohammedameenpa/<repository-name>.git
```

Navigate to the project directory:

```bash
cd <repository-name>
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Running the Project

Execute the complete machine learning pipeline:

```bash
python main.py
```

---

## Future Improvements

* Hyperparameter optimization for clustering algorithms
* Interactive dashboard for customer segmentation insights
* Automated cluster reporting
* Real-time customer assignment pipeline
* Deployment using Streamlit or Flask

---

## Author

**Mohammed Ameen**

Data Scientist Intern | Machine Learning Enthusiast

GitHub: https://github.com/Mohammedameenpa

LinkedIn: Add your LinkedIn profile URL here.
