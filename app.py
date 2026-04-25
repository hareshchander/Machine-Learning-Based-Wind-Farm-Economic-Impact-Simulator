import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
import io

# Set page configuration
st.set_page_config(
    page_title="AI Wind Farm Economic Impact Simulator",
    page_icon="🌬️",
    layout="wide"
)

# --- Data Generation Function ---
@st.cache_data
def generate_synthetic_data(n_samples=1000):
    """Generates a synthetic dataset with realistic relationships for wind farm impacts."""
    np.random.seed(42)
    
    # Inputs
    capacity = np.random.uniform(10, 1000, n_samples)  # MW
    is_coastal = np.random.choice([0, 1], n_samples)   # 0: Inland, 1: Coastal
    distance = np.random.uniform(0, 50, n_samples)    # km
    population = np.random.uniform(1000, 500000, n_samples)
    tourism_index = np.random.uniform(0, 100, n_samples)
    fisheries_index = np.random.uniform(0, 100, n_samples)
    
    # Target 1: Employment Impact (%)
    # Larger capacity and larger population base lead to more local jobs
    employment_impact = (capacity * 0.02) + (population / 50000) + np.random.normal(0, 1, n_samples)
    employment_impact = np.clip(employment_impact, 0, 15) # Max 15% increase
    
    # Target 2: Tourism Impact (%)
    # Very close coastal farms might hurt tourism (-), but inland or far offshore might help (+ eco-tourism)
    tourism_impact = np.where(
        is_coastal == 1,
        -5 + (distance * 0.3) - (tourism_index * 0.05),
        2 + (capacity * 0.005)
    ) + np.random.normal(0, 1, n_samples)
    tourism_impact = np.clip(tourism_impact, -10, 10)
    
    # Target 3: Fisheries Disruption (0-100)
    # Only coastal farms. Higher impact if close and high dependency.
    fisheries_impact = np.where(
        is_coastal == 1,
        (fisheries_index * 0.8) * (1 - (distance / 60)),
        0
    ) + np.random.normal(0, 2, n_samples)
    fisheries_impact = np.clip(fisheries_impact, 0, 100)
    
    # Target 4: Net Economic Benefit (USD Millions)
    # Function of capacity, employment gain, and balanced against disruptions
    net_benefit = (capacity * 0.5) + (employment_impact * 2) - (fisheries_impact * 0.1) + (tourism_impact * 0.5)
    net_benefit = np.clip(net_benefit, 0, None)
    
    df = pd.DataFrame({
        'capacity': capacity,
        'is_coastal': is_coastal,
        'distance': distance,
        'population': population,
        'tourism_index': tourism_index,
        'fisheries_index': fisheries_index,
        'employment_impact': employment_impact,
        'tourism_impact': tourism_impact,
        'fisheries_impact': fisheries_impact,
        'net_benefit': net_benefit
    })
    return df

# --- Model Training Function ---
@st.cache_resource
def train_models(df):
    """Trains Random Forest models for each impact metric."""
    X = df[['capacity', 'is_coastal', 'distance', 'population', 'tourism_index', 'fisheries_index']]
    
    targets = ['employment_impact', 'tourism_impact', 'fisheries_impact', 'net_benefit']
    models = {}
    
    for target in targets:
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X, df[target])
        models[target] = model
        
    return models

# --- UI Components ---

def main():
    st.title("AI-Based Wind Farm Economic Impact Simulator")
    st.markdown("""
    This AI-powered decision-support tool estimates the socio-economic impacts of a wind farm project.
    By analyzing factors like capacity, location, and existing local industry, the system provides data-driven insights 
    for planners, policymakers, and communities.
    """)

    # 1. Prepare Data and Models
    data = generate_synthetic_data()
    models = train_models(data)

    # 2. Sidebar Controls
    st.sidebar.header("Project Configuration")
    
    capacity_input = st.sidebar.slider("Wind Farm Capacity (MW)", 10, 1000, 250)
    location_input = st.sidebar.selectbox("Location Type", ["Inland", "Coastal"])
    is_coastal_val = 1 if location_input == "Coastal" else 0
    
    distance_input = st.sidebar.slider("Distance from Shore/Center (km)", 0, 50, 15)
    population_input = st.sidebar.slider("Local Population", 1000, 500000, 50000, step=1000)
    tourism_idx_input = st.sidebar.slider("Tourism Index (0-100)", 0, 100, 50)
    fisheries_idx_input = st.sidebar.slider("Fisheries Dependency Index (0-100)", 0, 100, 30)

    # 3. Prediction Logic
    input_data = pd.DataFrame([[
        capacity_input, is_coastal_val, distance_input, population_input, tourism_idx_input, fisheries_idx_input
    ]], columns=['capacity', 'is_coastal', 'distance', 'population', 'tourism_index', 'fisheries_index'])
    
    pred_employment = models['employment_impact'].predict(input_data)[0]
    pred_tourism = models['tourism_impact'].predict(input_data)[0]
    pred_fisheries = models['fisheries_impact'].predict(input_data)[0]
    pred_benefit = models['net_benefit'].predict(input_data)[0]

    # 4. Main Dashboard Layout
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Employment Impact", f"+{pred_employment:.2f}%")
    with col2:
        st.metric("Tourism Change", f"{pred_tourism:+.2f}%")
    with col3:
        st.metric("Fisheries Disruption", f"{pred_fisheries:.1f}/100")
    with col4:
        st.metric("Net Economic Benefit", f"${pred_benefit:.2f}M")

    # 5. Policy Insights
    st.subheader("Policy Insights & Recommendations")
    
    insights = []
    if pred_employment > 5:
        insights.append("✅ **Strong Job Creation:** This project is likely to significantly boost local employment. Recommend local vocational training programs.")
    if pred_fisheries > 40:
        insights.append("⚠️ **High Fisheries Disruption:** Potential conflict with local fishing industry. Consider seasonal construction windows and compensation schemes.")
    if pred_tourism < -2:
        insights.append("📉 **Tourism Sensitivity:** Visual or environmental impact may affect tourism. Recommend 'Green Tourism' integration or enhanced landscape planning.")
    if pred_benefit > 100:
        insights.append("💰 **High Value Project:** Significant net economic benefit detected. Suggest community-shared revenue models.")
    
    if insights:
        for insight in insights:
            st.info(insight)
    else:
        st.success("Project impacts appear balanced within standard operating parameters.")

    # 6. Visualizations
    st.divider()
    t1, t2 = st.tabs(["Impact Analysis", "Sensitivity & Comparison"])
    
    with t1:
        # Comparison Bar Chart
        impact_metrics = ['Employment Impact (%)', 'Tourism Impact (%)']
        impact_values = [pred_employment, pred_tourism]
        
        fig_impact = go.Figure(data=[
            go.Bar(x=impact_metrics, y=impact_values, marker_color=['#2ca02c', '#d62728'])
        ])
        fig_impact.update_layout(title="Predicted Employment vs Tourism Impact", yaxis_title="Percentage Change")
        st.plotly_chart(fig_impact, use_container_width=True)

    with t2:
        # Before vs After Comparison
        # Simulate "Before" (0 capacity, 0 impacts) vs "After" (Current inputs)
        comp_df = pd.DataFrame({
            'Scenario': ['Before (Baseline)', 'After Project'],
            'Net Benefit (Relative)': [0, pred_benefit],
            'Employment Rate (Rel)': [0, pred_employment],
            'Fisheries Stress': [0, pred_fisheries]
        })
        
        fig_comp = px.bar(comp_df, x='Scenario', y=['Net Benefit (Relative)', 'Employment Rate (Rel)', 'Fisheries Stress'],
                          barmode='group', title="Before vs After Wind Farm Scenario")
        st.plotly_chart(fig_comp, use_container_width=True)

    # 7. Sensitivity Analysis (Optional Feature)
    st.subheader("Capacity Sensitivity Analysis")
    cap_range = np.linspace(10, 1000, 20)
    sensitivity_preds = []
    
    for c in cap_range:
        sens_input = input_data.copy()
        sens_input['capacity'] = c
        sensitivity_preds.append(models['net_benefit'].predict(sens_input)[0])
    
    fig_sens = px.line(x=cap_range, y=sensitivity_preds, 
                       labels={'x': 'Capacity (MW)', 'y': 'Net Benefit ($M)'},
                       title="Impact of Capacity on Net Economic Benefit")
    st.plotly_chart(fig_sens, use_container_width=True)

    # 8. Export Results
    st.divider()
    results_df = pd.DataFrame({
        "Parameter": ["Capacity (MW)", "Location", "Distance (km)", "Population", "Tourism Index", "Fisheries Index", 
                      "Employment Impact (%)", "Tourism Impact (%)", "Fisheries Disruption Score", "Net Benefit ($M)"],
        "Value": [capacity_input, location_input, distance_input, population_input, tourism_idx_input, fisheries_idx_input,
                  round(pred_employment, 2), round(pred_tourism, 2), round(pred_fisheries, 2), round(pred_benefit, 2)]
    })
    
    csv = results_df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Export Prediction Results (CSV)",
        data=csv,
        file_name="wind_farm_impact_results.csv",
        mime="text/csv"
    )

if __name__ == "__main__":
    main()
