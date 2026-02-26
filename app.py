import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.express as px
from sklearn.neighbors import NearestNeighbors

# ------------------------
# Page Config
# ------------------------
st.set_page_config(
    page_title="AI Music Intelligence System",
    layout="wide",
    page_icon="🎵"
)

# ------------------------
# Custom Styling (Modern AI Dashboard)
# ------------------------
st.markdown("""
<style>

/* Main Background */
.stApp {
    background: linear-gradient(to right, #141E30, #243B55);
    color: white;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(to bottom, #1f4037, #99f2c8);
}

/* Buttons */
.stButton>button {
    background-color: #FF4B4B;
    color: white;
    border-radius: 12px;
    height: 3em;
    width: 100%;
    font-weight: bold;
}

/* Metric cards */
[data-testid="metric-container"] {
    background-color: rgba(255,255,255,0.1);
    border-radius: 12px;
    padding: 15px;
}

/* Dataframe */
[data-testid="stDataFrame"] {
    background-color: rgba(255,255,255,0.05);
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)

st.title("🎵 AI Music Clustering & Recommendation System")
st.markdown("### 🚀 Built using KMeans + PCA + Cosine Similarity")

# ------------------------
# Load Data
# ------------------------
@st.cache_data
def load_data():
    return pd.read_csv("Clustered_Amazon_songs.csv")

df = load_data()
df.columns = df.columns.str.strip()

features = [
    'danceability','energy','loudness','speechiness',
    'acousticness','instrumentalness','liveness',
    'valence','tempo','duration_ms'
]

 

# ------------------------
# Sidebar Controls
# ------------------------
st.sidebar.header("🎛 Controls")

selected_cluster = st.sidebar.selectbox(
    "Filter by Cluster",
    options=["All"] + sorted(df["cluster"].unique().tolist())
)

if selected_cluster != "All":
    filtered_df = df[df["cluster"] == selected_cluster]
else:
    filtered_df = df

# ------------------------
# Cluster Distribution (%)
# ------------------------
st.subheader("📊 Cluster Distribution (%)")

cluster_counts = df["cluster"].value_counts(normalize=True) * 100
cluster_counts = cluster_counts.reset_index()
cluster_counts.columns = ["Cluster", "Percentage"]

fig = px.bar(
    cluster_counts,
    x="Cluster",
    y="Percentage",
    color="Cluster",
    text=cluster_counts["Percentage"].round(2),
    color_continuous_scale="Turbo"
)

fig.update_traces(texttemplate='%{text:.2f}%', textposition='outside')

fig.update_layout(
    yaxis_title="Percentage (%)",
    paper_bgcolor="rgba(0,0,0,0)"
)

st.plotly_chart(fig, use_container_width=True)

# ------------------------
# Feature Comparison
# ------------------------
st.subheader("🎚 Average Feature Values per Cluster")

cluster_means = df.groupby("cluster")[features].mean().reset_index()

feature_fig = px.line(
    cluster_means.melt(id_vars="cluster"),
    x="variable",
    y="value",
    color="cluster",
    markers=True,
    color_discrete_sequence=px.colors.qualitative.Bold
)

feature_fig.update_layout(paper_bgcolor="rgba(0,0,0,0)")

st.plotly_chart(feature_fig, use_container_width=True)

# ------------------------
# Recommendation System
# ------------------------
st.subheader("🎧 Song Recommendation Engine")

scaler = pickle.load(open("scaler.pkl", "rb"))
X_scaled = scaler.transform(df[features])

model = NearestNeighbors(n_neighbors=6, metric="cosine")
model.fit(X_scaled)

song_name = st.selectbox("Select a Song", df["name_song"])

if st.button("✨ Recommend Similar Songs"):
    song_index = df[df["name_song"] == song_name].index[0]
    distances, indices = model.kneighbors([X_scaled[song_index]])
    
    recommendations = df.iloc[indices[0][1:]][["name_song", "cluster"]]
    
    st.success("Top 5 Similar Songs 🎶")
    st.dataframe(recommendations)

# ------------------------
# Colorful Radar Chart
# ------------------------
st.subheader("🎼 Selected Song Audio Profile")

if song_name:
    song_row = df[df["name_song"] == song_name].iloc[0]

    normalized_df = df[features].copy()
    normalized_df = (normalized_df - normalized_df.min()) / (normalized_df.max() - normalized_df.min())
    song_data = normalized_df.loc[song_row.name]

    radar_fig = px.line_polar(
        r=song_data.values,
        theta=features,
        line_close=True,
    )

    radar_fig.update_traces(
        fill='toself',
        line=dict(color='#00C2FF', width=3),
        fillcolor='rgba(0, 194, 255, 0.4)'
    )

    radar_fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 1]
            )
        ),
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)"
    )

    st.plotly_chart(radar_fig, use_container_width=True)