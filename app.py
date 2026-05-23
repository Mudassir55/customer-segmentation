import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

# ==================== PAGE CONFIG ====================
st.set_page_config(
    page_title="SegmentAI | Customer Intelligence",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==================== CUSTOM CSS ====================
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    .main-header {
        font-size: 2.4rem;
        font-weight: 700;
        color: #4c1d95;
        margin-bottom: 0.3rem;
        letter-spacing: -0.5px;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #64748b;
        margin-bottom: 1.5rem;
        font-weight: 400;
    }

    .segment-card {
        background: white;
        border-radius: 12px;
        padding: 1.5rem;
        border: 1px solid #e2e8f0;
        box-shadow: 0 4px 6px -1px rgba(0,0,0,0.05);
        margin-bottom: 1rem;
        transition: transform 0.2s;
    }
    .segment-card:hover { transform: translateY(-2px); }

    .strategy-box {
        background: linear-gradient(135deg, #f3e8ff 0%, #e9d5ff 100%);
        border-left: 4px solid #7c3aed;
        padding: 1rem;
        border-radius: 8px;
        margin-top: 0.5rem;
    }

    .metric-gradient-1 { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); }
    .metric-gradient-2 { background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%); }
    .metric-gradient-3 { background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%); }
    .metric-gradient-4 { background: linear-gradient(135deg, #43e97b 0%, #38f9d7 100%); }
    .metric-gradient-5 { background: linear-gradient(135deg, #fa709a 0%, #fee140 100%); }

    .metric-box {
        padding: 1.2rem;
        border-radius: 12px;
        color: white;
        text-align: center;
    }
    .metric-box h3 { margin: 0; font-size: 1.8rem; font-weight: 700; }
    .metric-box p { margin: 0; font-size: 0.9rem; opacity: 0.95; }

    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] {
        background-color: #f3f4f6;
        border-radius: 8px 8px 0 0;
        padding: 10px 20px;
        font-weight: 500;
    }
    .stTabs [aria-selected="true"] {
        background-color: #4c1d95 !important;
        color: white !important;
    }

    .sidebar-title {
        font-size: 1.1rem;
        font-weight: 600;
        color: #4c1d95;
        margin-bottom: 1rem;
        padding-bottom: 0.5rem;
        border-bottom: 2px solid #e9d5ff;
    }
</style>
""", unsafe_allow_html=True)

# ==================== LOAD ASSETS ====================
@st.cache_data
def load_data():
    if os.path.exists("models/customers_with_clusters.csv"):
        return pd.read_csv("models/customers_with_clusters.csv")
    return None

@st.cache_resource
def load_model():
    if not os.path.exists("models/kmeans_model.pkl"):
        return None, None, None
    model = joblib.load("models/kmeans_model.pkl")
    scaler = joblib.load("models/scaler.pkl")
    le = joblib.load("models/label_encoder.pkl")
    return model, scaler, le

df = load_data()
model, scaler, le = load_model()

# ==================== HEADER ====================
c1, c2 = st.columns([6, 1])
with c1:
    st.markdown('<p class="main-header">🎯 SegmentAI Pro</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Unsupervised Customer Segmentation & Marketing Intelligence</p>', unsafe_allow_html=True)
with c2:
    st.image("https://cdn-icons-png.flaticon.com/512/2922/2922506.png", width=75)

# ==================== SIDEBAR ====================
with st.sidebar:
    st.markdown('<p class="sidebar-title">⚙️ Control Panel</p>', unsafe_allow_html=True)

    if df is None or model is None:
        st.error("❌ Model not found. Run `python segmentation.py` first.")
    else:
        st.success("✅ Model Ready")
        st.info(f"🤖 Algorithm: **K-Means (k={model.n_clusters})**")

    st.markdown("---")
    st.markdown("### 📊 Dashboard")
    st.markdown("""
    - **Overview** — Segment summary & KPIs
    - **EDA** — Exploratory data analysis
    - **Clustering** — Algorithm results & visuals
    - **Intelligence** — Marketing strategies per segment
    - **Profiler** — Predict segment for new customers
    """)

    st.markdown("---")
    st.markdown("### 💡 Insights")
    st.markdown("""
    <div style="font-size: 0.85rem; color: #64748b;">
    • Income & Spending Score are primary drivers<br>
    • 5 distinct behavioral segments detected<br>
    • Champions cluster deserves VIP treatment
    </div>
    """, unsafe_allow_html=True)

if df is None or model is None:
    st.stop()

# ==================== MARKETING STRATEGIES ====================
STRATEGIES = {
    0: {
        "name": "💰 Budget Conscious",
        "desc": "Low Income, Low Spending",
        "strategies": [
            "Push budget-friendly product bundles and discount coupons",
            "Use SMS/email campaigns highlighting savings & value deals",
            "Focus on essential goods; avoid luxury positioning",
            "Seasonal sale alerts to drive foot traffic"
        ],
        "color": "#64748b"
    },
    1: {
        "name": "⚡ Impulsive Spenders",
        "desc": "Low Income, High Spending",
        "strategies": [
            "Offer loyalty points & cashback to retain them",
            "Promote EMI and installment-based purchase options",
            "Flash sales & limited-time offers create urgency",
            "Cross-sell affordable accessories at checkout"
        ],
        "color": "#f59e0b"
    },
    2: {
        "name": "👨‍👩‍👧 Standard Families",
        "desc": "Middle Income, Moderate Spending",
        "strategies": [
            "Family-oriented bundles (kids + parents combos)",
            "Seasonal & holiday-themed promotional campaigns",
            "Email newsletters with moderate-frequency offers",
            "Referral rewards for bringing family/friends"
        ],
        "color": "#3b82f6"
    },
    3: {
        "name": "🎯 Potential Loyalists",
        "desc": "High Income, Low Spending",
        "strategies": [
            "Personalized luxury product showcases & private events",
            "Dedicated relationship manager / concierge approach",
            "Early access to premium collections & limited editions",
            "In-store personalized styling consultations"
        ],
        "color": "#8b5cf6"
    },
    4: {
        "name": "👑 Champions",
        "desc": "High Income, High Spending",
        "strategies": [
            "VIP membership with exclusive lounge & priority checkout",
            "First access to new arrivals & invite-only sales",
            "Premium loyalty tiers with experiential rewards",
            "Surprise & delight gifts to maintain emotional connection"
        ],
        "color": "#10b981"
    }
}

# Recalculate profiles for dynamic display
profile = df.groupby("Cluster")[["Age", "Annual_Income_k", "Spending_Score_1-100"]].mean().round(1)
profile["Count"] = df["Cluster"].value_counts().sort_index()
profile["Percentage"] = (profile["Count"] / len(df) * 100).round(1)

# ==================== TABS ====================
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Overview", "🔍 EDA", "🔗 Clustering", "🧠 Intelligence", "👤 Profiler"
])

# ==================== TAB 1: OVERVIEW ====================
with tab1:
    st.markdown("### Segment Distribution")

    cols = st.columns(5)
    gradients = ["metric-gradient-1", "metric-gradient-2", "metric-gradient-3", "metric-gradient-4", "metric-gradient-5"]

    for i in range(5):
        if i in profile.index:
            with cols[i]:
                st.markdown(f"""
                <div class="metric-box {gradients[i]}">
                    <h3>{STRATEGIES[i]['name'].split()[0]}</h3>
                    <p>{profile.loc[i, 'Count']} Customers ({profile.loc[i, 'Percentage']}%)</p>
                    <p style="font-size:0.8rem; opacity:0.9;">Avg Age: {profile.loc[i, 'Age']:.0f}</p>
                </div>
                """, unsafe_allow_html=True)

    st.markdown("---")

    c1, c2 = st.columns([2, 3])
    with c1:
        fig_pie = px.pie(
            values=profile["Count"], names=[STRATEGIES[i]["name"] for i in profile.index],
            title="Cluster Size Distribution", hole=0.45,
            color_discrete_sequence=px.colors.sequential.Purples_r
        )
        fig_pie.update_traces(textinfo="percent+label", pull=[0.02]*len(profile))
        fig_pie.update_layout(height=400, template="plotly_white")
        st.plotly_chart(fig_pie, use_container_width=True)

    with c2:
        radar_data = profile.reset_index().melt(
            id_vars=["Cluster"], 
            value_vars=["Age", "Annual_Income_k", "Spending_Score_1-100"],
            var_name="Feature", value_name="Value"
        )
        fig_radar = px.line_polar(
            radar_data, r="Value", theta="Feature", color="Cluster",
            line_close=True, title="Cluster Profile Radar",
            color_discrete_sequence=px.colors.qualitative.Bold
        )
        fig_radar.update_layout(height=400, template="plotly_white")
        st.plotly_chart(fig_radar, use_container_width=True)

# ==================== TAB 2: EDA ====================
with tab2:
    st.markdown("### Exploratory Data Analysis")

    c1, c2 = st.columns(2)
    with c1:
        fig_age = px.histogram(
            df, x="Age", color="Gender", nbins=25,
            title="Age Distribution by Gender", template="plotly_white",
            color_discrete_map={"Male": "#4c1d95", "Female": "#c026d3"}
        )
        fig_age.update_layout(height=350)
        st.plotly_chart(fig_age, use_container_width=True)

    with c2:
        fig_income = px.box(
            df, x="Gender", y="Annual_Income_k", color="Gender",
            title="Annual Income by Gender", template="plotly_white",
            color_discrete_map={"Male": "#4c1d95", "Female": "#c026d3"}
        )
        fig_income.update_layout(height=350, showlegend=False)
        st.plotly_chart(fig_income, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        fig_scatter = px.scatter(
            df, x="Annual_Income_k", y="Spending_Score_1-100",
            color="Gender", size="Age", opacity=0.7,
            title="Income vs Spending Score", template="plotly_white",
            color_discrete_map={"Male": "#4c1d95", "Female": "#c026d3"}
        )
        fig_scatter.update_layout(height=400)
        st.plotly_chart(fig_scatter, use_container_width=True)

    with c4:
        fig_corr = px.imshow(
            df[["Age", "Annual_Income_k", "Spending_Score_1-100"]].corr(),
            text_auto=True, aspect="auto", title="Correlation Matrix",
            color_continuous_scale="PuOr", template="plotly_white"
        )
        fig_corr.update_layout(height=400)
        st.plotly_chart(fig_corr, use_container_width=True)

# ==================== TAB 3: CLUSTERING ====================
with tab3:
    st.markdown("### K-Means Clustering Results")

    c1, c2 = st.columns(2)
    with c1:
        if os.path.exists("outputs/elbow_curve.png"):
            st.image("outputs/elbow_curve.png", use_container_width=True, caption="Elbow Method")
        else:
            st.info("Run segmentation.py to generate Elbow Curve")

    with c2:
        if os.path.exists("outputs/silhouette_plot.png"):
            st.image("outputs/silhouette_plot.png", use_container_width=True, caption="Silhouette Analysis")
        else:
            st.info("Run segmentation.py to generate Silhouette Plot")

    st.markdown("#### Dimensionality Reduction Visuals")
    c3, c4 = st.columns(2)
    with c3:
        fig_pca = px.scatter(
            df, x="PCA1", y="PCA2", color=df["Cluster"].astype(str),
            title="PCA Projection", template="plotly_white",
            color_discrete_sequence=px.colors.qualitative.Bold,
            opacity=0.8
        )
        fig_pca.update_traces(marker=dict(size=10, line=dict(width=1, color="black")))
        fig_pca.update_layout(height=450)
        st.plotly_chart(fig_pca, use_container_width=True)

    with c4:
        fig_tsne = px.scatter(
            df, x="tSNE1", y="tSNE2", color=df["Cluster"].astype(str),
            title="t-SNE Projection", template="plotly_white",
            color_discrete_sequence=px.colors.qualitative.Bold,
            opacity=0.8
        )
        fig_tsne.update_traces(marker=dict(size=10, line=dict(width=1, color="black")))
        fig_tsne.update_layout(height=450)
        st.plotly_chart(fig_tsne, use_container_width=True)

    if os.path.exists("outputs/silhouette_detail.png"):
        st.image("outputs/silhouette_detail.png", use_container_width=True, caption="Detailed Silhouette Plot")

# ==================== TAB 4: INTELLIGENCE ====================
with tab4:
    st.markdown("### 🎯 Segment Intelligence & Marketing Playbook")

    for i in range(5):
        if i not in profile.index:
            continue

        seg = STRATEGIES[i]
        p = profile.loc[i]

        with st.container():
            st.markdown(f"""
            <div class="segment-card">
                <h4 style="color: {seg['color']}; margin-bottom: 0.2rem;">
                    Cluster {i}: {seg['name']}
                </h4>
                <p style="color: #64748b; margin:0; font-size: 0.9rem;">
                    {seg['desc']} | Avg Age: <b>{p['Age']:.0f}</b> | 
                    Income: <b>${p['Annual_Income_k']:.0f}k</b> | 
                    Spending: <b>{p['Spending_Score_1-100']:.0f}/100</b>
                </p>
                <div class="strategy-box">
                    <p style="margin:0; font-weight: 600; color: #5b21b6;">📋 Recommended Strategies:</p>
                    <ul style="margin: 0.3rem 0 0 1.2rem; color: #4c1d95;">
                        {''.join([f'<li>{s}</li>' for s in seg['strategies']])}
                    </ul>
                </div>
            </div>
            """, unsafe_allow_html=True)

# ==================== TAB 5: PROFILER ====================
with tab5:
    st.markdown("### 👤 Customer Segment Predictor")
    st.markdown("Enter customer details to predict which segment they belong to.")

    col_in1, col_in2 = st.columns(2)
    with col_in1:
        pred_gender = st.selectbox("Gender", ["Female", "Male"])
        pred_age = st.slider("Age", 18, 80, 30)
    with col_in2:
        pred_income = st.slider("Annual Income (k$)", 10, 150, 60)
        pred_spending = st.slider("Spending Score (1-100)", 1, 100, 50)

    if st.button("🔮 Predict Segment", type="primary", use_container_width=True):
        gender_enc = 1 if pred_gender == "Male" else 0
        input_arr = np.array([[gender_enc, pred_age, pred_income, pred_spending]])
        input_scaled = scaler.transform(input_arr)
        cluster_pred = model.predict(input_scaled)[0]
        seg = STRATEGIES[cluster_pred]

        c_result, c_detail = st.columns([1, 2])
        with c_result:
            st.markdown(f"""
            <div style="background: {seg['color']}15; border: 2px solid {seg['color']}; 
                        border-radius: 16px; padding: 2rem; text-align: center;">
                <h1 style="color: {seg['color']}; margin: 0; font-size: 3rem;">{cluster_pred}</h1>
                <p style="color: {seg['color']}; font-weight: 600; font-size: 1.2rem; margin: 0;">
                    {seg['name']}
                </p>
            </div>
            """, unsafe_allow_html=True)

        with c_detail:
            st.markdown(f"**Profile:** {seg['desc']}")
            st.markdown("**Recommended Actions:**")
            for s in seg['strategies']:
                st.markdown(f"- {s}")

    st.markdown("---")
    st.markdown("### 📁 Batch Segmentation")
    uploaded = st.file_uploader("Upload CSV with columns: Gender, Age, Annual_Income_k, Spending_Score_1-100", type=["csv"])

    if uploaded:
        batch = pd.read_csv(uploaded)
        if "CustomerID" in batch.columns:
            batch = batch.drop("CustomerID", axis=1)

        # Encode gender
        batch["Gender_Encoded"] = batch["Gender"].apply(lambda x: 1 if x == "Male" else 0)
        batch_features = batch[["Gender_Encoded", "Age", "Annual_Income_k", "Spending_Score_1-100"]].values
        batch_scaled = scaler.transform(batch_features)
        batch["Cluster"] = model.predict(batch_scaled)
        batch["Segment"] = batch["Cluster"].map(lambda x: STRATEGIES[x]["name"])

        st.dataframe(batch[["Gender", "Age", "Annual_Income_k", "Spending_Score_1-100", "Cluster", "Segment"]], 
                    use_container_width=True)

        csv_out = batch.to_csv(index=False).encode("utf-8")
        st.download_button("⬇️ Download Segmented Data", csv_out, "segmented_customers.csv", "text/csv")

# ==================== FOOTER ====================
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #94a3b8; font-size: 0.85rem; padding: 1rem 0;">
    <p>SegmentAI Pro v1.0 | Unsupervised Learning Dashboard | © 2026</p>
</div>
""", unsafe_allow_html=True)
