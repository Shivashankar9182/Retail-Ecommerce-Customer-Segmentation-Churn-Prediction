# Customer Segmentation & Churn Prediction

Axlero DA Internship, Project 1 (Retail & E-commerce).

Segments customers using RFM + K-Means and predicts churn in the next 30 days.

## Success metrics
- Under 5% of rows dropped during cleaning
- Churn model ROC-AUC >= 0.75
- At least 4 customer segments with marketing recommendations

## Setup
    python -m venv .venv
    pip install -r requirements.txt
    copy .env.example to .env and fill in your credentials

## Project structure
- data/ : raw (immutable), interim (cleaned), processed (modeling-ready)
- notebooks/ : numbered notebooks (1.0-eda, 2.0-..., 3.0-...)
- src/ : reusable code
- reports/ : final report and figures/
- models/ : saved models