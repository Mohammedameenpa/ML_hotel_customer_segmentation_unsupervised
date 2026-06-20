# Hotel Booking Customer Segmentation using Unsupervised Machine Learning

## Project Overview

This project performs customer segmentation on hotel booking data using Unsupervised Machine Learning techniques. The objective is to identify meaningful customer groups based on booking behavior and customer characteristics to support business decision-making and targeted marketing strategies.

The project implements a complete machine learning pipeline including:

* Data Cleaning
* Missing Value Handling
* Feature Engineering
* Data Preprocessing
* Dimensionality Reduction using PCA
* Customer Segmentation using Clustering Algorithms
* Cluster Evaluation and Interpretation
* Model and Report Generation

---

## Project Structure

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

---

## Technologies Used

* Python
* Pandas
* NumPy
* Scikit-Learn
* Matplotlib
* Seaborn
* Joblib
* Jupyter Notebook

---

## Machine Learning Workflow

Raw Data
↓
Data Cleaning
↓
Missing Value Handling
↓
Feature Engineering
↓
Preprocessing
↓
Principal Component Analysis (PCA)
↓
Clustering Algorithms
↓
Model Evaluation
↓
Customer Segmentation
↓
Business Insights

---

## Clustering Algorithms Evaluated

* K-Means Clustering
* MiniBatch K-Means
* Agglomerative Hierarchical Clustering
* DBSCAN

The final model was selected using:

* Silhouette Score
* Calinski-Harabasz Index
* Davies-Bouldin Index

---

## Outputs Generated

### Models

* preprocessor.pkl
* pca.pkl
* best_cluster_model.pkl

### Cluster Files

* hotel_clusters.csv
* cluster_summary.csv

### Reports

* evaluation_metrics.csv
* cluster_profile.csv

---

## Installation

Clone the repository:

git clone https://github.com/your-username/Hotel-Customer-Segmentation.git

Move into the project directory:

cd Hotel-Customer-Segmentation

Install dependencies:

pip install -r requirements.txt

---

## Running the Project

Execute the complete pipeline:

python main.py

---

## Author

Mohammed Ameen

Data Scientist Intern | Machine Learning Enthusiast

GitHub:
https://github.com/Mohammedameenpa

LinkedIn:
Add your LinkedIn profile link here.


