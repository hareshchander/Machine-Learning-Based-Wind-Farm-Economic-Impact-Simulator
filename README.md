# AI-Based Wind Farm Economic Impact Simulator

An AI-powered decision-support tool developed with Streamlit to estimate the socio-economic impacts of wind farm projects on local communities.

## Overview
This application uses Machine Learning (Random Forest Regressors) to predict how different wind farm configurations (capacity, location, etc.) affect:
- **Local Employment (%)**
- **Tourism Gain/Loss (%)**
- **Fisheries Disruption Score**
- **Net Economic Benefit ($M)**

## Features
- **Interactive Sidebar:** Configure project parameters like capacity, location type, and distance from shore.
- **Machine Learning Insights:** Real-time predictions based on a synthetic dataset designed with realistic economic relationships.
- **Visualizations:** Interactive Plotly charts for impact analysis, scenario comparisons, and sensitivity analysis.
- **Policy Recommendations:** Automated insights to guide decision-making based on predicted impacts.
- **Export Functionality:** Download simulation results as a CSV.

## Deployment
This project is designed to be easily deployed on **Streamlit Community Cloud**.

### Local Installation
1. Clone the repository.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the application:
   ```bash
   streamlit run app.py
   ```

## Tech Stack
- **Frontend:** Streamlit
- **Machine Learning:** Scikit-learn (Random Forest)
- **Data Handling:** Pandas, NumPy
- **Visualizations:** Plotly
