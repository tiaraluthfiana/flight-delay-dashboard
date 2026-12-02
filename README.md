# ✈️ Flight Delay Dashboard

An interactive **Streamlit** dashboard for exploring flight delay patterns and predicting whether a flight will be delayed by more than 15 minutes, using a **Logistic Regression** model.

## Overview

Flight delays are costly for airlines and passengers alike. This project analyzes a sample of 10,000 flights (`flights_sample_10000.csv`), visualizes when and where delays happen, and provides a simple ML model that estimates delay risk from basic flight information.

A flight is labeled **delayed** if it is more than **15 minutes** late.

## Features

- **Delay analytics** – delay rate by hour of day, day of week, airline, origin, and destination
- **Interactive filters** – slice the data to explore specific airlines, routes, or time periods
- **Delay prediction** – enter flight details and get a predicted delay outcome

## Key Findings

- 9,730 flights were used for analysis after cleaning.
- Overall, **25.3%** of flights departing between 6–9 PM are delayed, compared with only **10.8%** of flights departing before noon, so delays build up through the day.

## Model

| Item | Detail |
|---|---|
| Algorithm | Logistic Regression (class-weighted to handle imbalance) |
| Target | Delayed (> 15 min) vs. on time |
| Features | Departure hour, distance, airline, origin, destination, day of week |

**Test-set results (class-weighted):**

| Metric | Score |
|---|---|
| Recall | 69.46% |
| Precision | 29.71% |
| ROC-AUC | 0.7345 |

> The model is tuned for **recall**: it catches roughly 7 in 10 delayed flights, at the cost of more false alarms (lower precision). This is a reasonable trade-off when missing a delay is costlier than a false warning.

## Tech Stack

- Python
- Streamlit
- Pandas, NumPy
- Scikit-learn
- Plotly / Matplotlib (visualization)

## Project Structure

```
flight-delay-dashboard/
├── flight_dashboard/
│   ├── app.py                    # Streamlit app entry point
│   ├── flights_sample_10000.csv  # Dataset
│   └── requirements.txt          # Python dependencies
├── .gitignore
└── README.md
```

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/tiaraluthfiana/flight-delay-dashboard.git
cd flight-delay-dashboard/flight_dashboard
```

### 2. (Optional) Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the app

```bash
streamlit run app.py
```

The dashboard will open at `http://localhost:8501`.

## Limitations & Future Work

- The model uses a small set of features; adding weather, aircraft, and holiday data would likely improve precision.
- Try other models (e.g., Random Forest, Gradient Boosting) and compare against the Logistic Regression baseline.
- Deploy the dashboard publicly (e.g., Streamlit Community Cloud).

## Author

**Tiara Luthfiana Puspa Marizka**
Informatics graduate, Telkom University Surabaya

[GitHub](https://github.com/tiaraluthfiana)
