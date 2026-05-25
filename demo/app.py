"""
Streamlit interactive demo for Automax Comp Ranker.
Allows users to configure a subject property and see ranked comparables.
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
import sys

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from explainability.explain import generate_scorecard, load_model_and_feature_names, format_feature_name


st.set_page_config(
    page_title="Automax Comp Ranker",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Title and description
st.title("🏠 Automax Comp Ranker — Explainable Comparable Selection")

st.markdown("""
**Problem**: Appraisers spend 15-20 minutes verifying whether AI-selected comparable properties are actually the best choices. 

**Solution**: Our model explains *why* it ranked each comp, reducing review time to 2-3 minutes while building appraiser confidence.
""")

# Sidebar for subject property configuration
st.sidebar.header("📋 Subject Property")

subject_sqft = st.sidebar.slider(
    "Square Footage",
    min_value=500,
    max_value=5000,
    value=1800,
    step=100
)

subject_bedrooms = st.sidebar.slider(
    "Bedrooms",
    min_value=1,
    max_value=6,
    value=3,
    step=1
)

subject_bathrooms = st.sidebar.slider(
    "Bathrooms",
    min_value=1.0,
    max_value=5.0,
    value=2.0,
    step=0.5
)

subject_condition = st.sidebar.slider(
    "Condition Grade (1=Poor, 6=Excellent)",
    min_value=1,
    max_value=6,
    value=3,
    step=1
)

subject_quality = st.sidebar.slider(
    "Quality Grade (1=Poor, 6=Excellent)",
    min_value=1,
    max_value=6,
    value=3,
    step=1
)

subject_garage = st.sidebar.checkbox("Has Garage", value=True)
subject_pool = st.sidebar.checkbox("Has Pool", value=False)

# Main content area
col1, col2 = st.columns([3, 1])

with col1:
    st.markdown("### 🔍 Find Best Comparable Properties")

with col2:
    find_comps_button = st.button("🚀 Find Best Comps", use_container_width=True)

# Load model
project_root = Path(__file__).parent.parent
model_path = project_root / "model" / "comp_ranker.pkl"

model_exists = model_path.exists()

if find_comps_button:
    if not model_exists:
        st.warning(
            "⚠️ Model not trained yet. Run `python model/train.py` first.\n\n"
            "For now, showing synthetic demo with explanations."
        )
        use_synthetic = True
    else:
        use_synthetic = False
    
    # Generate synthetic candidate data
    np.random.seed(42)
    n_candidates = 50
    
    candidates_data = []
    
    # Generate realistic candidate properties
    for i in range(n_candidates):
        # Create some good candidates (similar properties)
        if i < 15:  # 30% are actually good matches
            sqft = subject_sqft + np.random.normal(0, 100)
            bedrooms = subject_bedrooms + np.random.choice([-1, 0, 1])
            bathrooms = subject_bathrooms + np.random.choice([-0.5, 0, 0.5])
            distance = np.random.uniform(0.1, 0.8)
            days = np.random.randint(10, 150)
            condition = subject_condition + np.random.choice([-1, 0, 1])
            quality = subject_quality + np.random.choice([-1, 0, 1])
            garage = subject_garage if np.random.random() > 0.3 else not subject_garage
            pool = subject_pool if np.random.random() > 0.4 else not subject_pool
        else:
            # Mix of okay and poor matches
            sqft = subject_sqft + np.random.normal(0, 400)
            bedrooms = subject_bedrooms + np.random.choice([-2, -1, 0, 1, 2])
            bathrooms = subject_bathrooms + np.random.choice([-1, -0.5, 0, 0.5, 1])
            distance = np.random.uniform(0.5, 5.0)
            days = np.random.randint(50, 400)
            condition = max(1, min(6, subject_condition + np.random.randint(-2, 3)))
            quality = max(1, min(6, subject_quality + np.random.randint(-2, 3)))
            garage = np.random.choice([True, False])
            pool = np.random.choice([True, False])
        
        # Calculate features
        sqft_delta = abs(sqft - subject_sqft)
        sqft_pct_diff = sqft_delta / max(subject_sqft, 1)
        bedroom_delta = abs(bedrooms - subject_bedrooms)
        bathroom_delta = abs(bathrooms - subject_bathrooms)
        condition_delta = abs(condition - subject_condition)
        quality_delta = abs(quality - subject_quality)
        garage_match = 1 if garage == subject_garage else 0
        pool_match = 1 if pool == subject_pool else 0
        
        sale_price = 400000 + sqft * 250 + bedrooms * 50000 + condition * 30000 + np.random.normal(0, 50000)
        sale_price = max(100000, min(2000000, sale_price))
        price_per_sqft = sale_price / max(sqft, 1)
        
        candidates_data.append({
            'sqft_delta': sqft_delta,
            'sqft_pct_diff': sqft_pct_diff,
            'bedroom_delta': bedroom_delta,
            'bathroom_delta': bathroom_delta,
            'days_since_sale': days,
            'distance_miles': distance,
            'condition_delta': condition_delta,
            'quality_delta': quality_delta,
            'garage_match': garage_match,
            'pool_match': pool_match,
            'price_per_sqft': price_per_sqft,
            'candidate_sqft': sqft,
            'candidate_bedrooms': bedrooms,
            'candidate_bathrooms': bathrooms,
            'candidate_sale_price': sale_price,
            'candidate_condition': condition,
            'candidate_quality': quality,
            'candidate_has_garage': garage,
            'candidate_has_pool': pool,
        })
    
    candidate_df = pd.DataFrame(candidates_data)
    
    # Get predictions
    if not use_synthetic and model_exists:
        try:
            model, feature_names = load_model_and_feature_names(model_path)
            scorecards = generate_scorecard(
                model,
                {
                    'sqft': subject_sqft,
                    'bedrooms': subject_bedrooms,
                    'bathrooms': subject_bathrooms,
                    'condition_grade': subject_condition,
                    'quality_grade': subject_quality,
                    'has_garage': subject_garage,
                    'has_pool': subject_pool,
                },
                candidate_df,
                feature_names
            )
        except Exception as e:
            st.error(f"Error loading model: {e}")
            scorecards = None
    else:
        # Use mock scores for demo
        mock_scores = np.linspace(0.95, 0.10, len(candidate_df))
        scorecards = []
        
        for idx, (score, row) in enumerate(zip(mock_scores, candidate_df.iterrows())):
            row_data = row[1]
            rank = idx + 1
            
            is_selected = rank <= 3
            
            if is_selected:
                top_positive = [
                    "Similar size to subject (+0.18)",
                    "Recent sale within 6 months (+0.15)"
                ]
                top_negative = []
                verdict = "SELECTED"
                rejection_reason = None
            else:
                if rank <= 10:
                    top_negative = ["Too far away (-0.22)"]
                elif rank <= 20:
                    top_negative = ["Age mismatch (-0.18)"]
                else:
                    top_negative = ["Significantly different property (-0.25)"]
                
                top_positive = ["Somewhat comparable (+0.08)"]
                verdict = "REJECTED"
                rejection_reason = top_negative[0] if top_negative else "Outside top 3"
            
            address_numbers = [123, 456, 789, 234, 567, 890, 345, 111, 222, 333, 444]
            street_names = ["Maple", "Oak", "Pine", "Elm", "Cedar", "Birch", "Ash", "Willow", "Spruce"]
            address = f"{address_numbers[idx % len(address_numbers)]} {street_names[idx % len(street_names)]} St, Los Angeles CA"
            
            scorecard = {
                'rank': rank,
                'address': address,
                'score': float(score),
                'sale_price': int(row_data.get('candidate_sale_price', 400000)),
                'sqft': int(row_data.get('candidate_sqft', 2000)),
                'days_since_sale': int(row_data.get('days_since_sale', 90)),
                'bedrooms': int(row_data.get('candidate_bedrooms', 3)),
                'bathrooms': row_data.get('candidate_bathrooms', 2),
                'top_positive_reasons': top_positive,
                'top_negative_reasons': top_negative,
                'verdict': verdict,
                'rejection_reason': rejection_reason,
            }
            
            scorecards.append(scorecard)
    
    if scorecards:
        # Section 1: Selected Comps (Top 3)
        st.markdown("---")
        st.markdown("### ✅ Selected Comparables (Top 3)")
        
        selected_comps = [s for s in scorecards if s['verdict'] == 'SELECTED']
        
        if selected_comps:
            cols = st.columns(3)
            
            for col_idx, comp in enumerate(selected_comps):
                with cols[col_idx]:
                    st.markdown(
                        f"""
                        <div style="
                            background-color: #d4edda;
                            border: 2px solid #28a745;
                            border-radius: 8px;
                            padding: 20px;
                            margin-bottom: 10px;
                        ">
                            <h4 style="color: #155724; margin-top: 0;">#{comp['rank']} - {comp['address']}</h4>
                            <p style="margin: 5px 0; font-size: 14px;"><b>Sale Price:</b> ${comp['sale_price']:,}</p>
                            <p style="margin: 5px 0; font-size: 14px;"><b>Size:</b> {comp['sqft']:,} sqft</p>
                            <p style="margin: 5px 0; font-size: 14px;"><b>Bedrooms:</b> {comp['bedrooms']} | <b>Bathrooms:</b> {comp['bathrooms']}</p>
                            <p style="margin: 5px 0; font-size: 14px;"><b>Days Since Sale:</b> {comp['days_since_sale']}</p>
                            <p style="margin: 10px 0; padding: 10px; background-color: white; border-radius: 4px; font-size: 13px;">
                                <b>✓ Selected because:</b><br>
                                {'<br>'.join([f'• {reason}' for reason in comp['top_positive_reasons']])}
                            </p>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
        else:
            st.info("No properties selected in top 3")
        
        # Section 2: Rejected Comps
        st.markdown("---")
        st.markdown("### ❌ Rejected Comparables")
        
        rejected_comps = [s for s in scorecards if s['verdict'] == 'REJECTED']
        
        if rejected_comps:
            rejected_display = pd.DataFrame({
                'Rank': [c['rank'] for c in rejected_comps[:10]],
                'Address': [c['address'] for c in rejected_comps[:10]],
                'Sale Price': [f"${c['sale_price']:,}" for c in rejected_comps[:10]],
                'Sqft': [f"{c['sqft']:,}" for c in rejected_comps[:10]],
                'Primary Reason': [c['rejection_reason'] or 'Ranked outside top 3' for c in rejected_comps[:10]],
            })
            
            st.dataframe(rejected_display, use_container_width=True, hide_index=True)
            
            if len(rejected_comps) > 10:
                st.info(f"Showing first 10 of {len(rejected_comps)} rejected properties")
        else:
            st.info("All properties selected")
        
        # Section 3: Model Performance Note
        st.markdown("---")
        st.markdown("### 📊 Model Metrics")
        
        metric_col1, metric_col2, metric_col3 = st.columns(3)
        
        with metric_col1:
            st.metric("Total Candidates", len(scorecards))
        
        with metric_col2:
            st.metric("Selected (Top 3)", len(selected_comps))
        
        with metric_col3:
            if model_exists:
                st.metric("Status", "✅ Trained")
            else:
                st.metric("Status", "⚠️ Demo Mode")


st.markdown("---")
st.markdown("""
### 💡 How It Works

1. **Configure** your subject property using the sidebar
2. **Click** "Find Best Comps" to generate candidate properties
3. **Review** the selected comparables with AI reasoning
4. **Verify** each selection in 2-3 minutes instead of 20 minutes

The model ranks properties by similarity while explaining its decision process,
giving appraisers the confidence they need to sign off on valuations quickly.
""")
