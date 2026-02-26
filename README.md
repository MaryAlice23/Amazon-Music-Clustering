# 🎵 Amazon Music Clustering & Recommendation System

## 📌 Project Overview
The **Amazon Music Clustering Project** applies Unsupervised Machine Learning techniques to automatically group songs based on intrinsic audio features such as energy, danceability, valence, tempo, acousticness, and more.

Instead of relying on subjective genre labels, this project uses data-driven clustering algorithms to uncover hidden musical patterns and enable intelligent music recommendation.

---

## 🚀 Key Features

✔ Automated Music Classification using Unsupervised Learning  
✔ K-Means, DBSCAN & Hierarchical Clustering  
✔ PCA & t-SNE for Cluster Visualization  
✔ Silhouette Score & Davies-Bouldin Index Evaluation  
✔ Streamlit Interactive Dashboard  
✔ Similar Song Recommendation Engine  
✔ Cluster Personality Auto-Labeling  

---

## 📊 Dataset :
- ~95,000 Amazon Music tracks  
- Audio Features Used:
  - Danceability
  - Energy
  - Loudness
  - Speechiness
  - Acousticness
  - Instrumentalness
  - Liveness
  - Valence
  - Tempo
  - Duration (ms)

 Dataset :[LINK](https://drive.google.com/file/d/1eGiI_gYzwa1mP2VGdMiQB2GM5K64_chs/view)
---

## 🏗 System Architecture

1. Data Ingestion (CSV)
2. Data Cleaning & Preprocessing
3. Feature Scaling (StandardScaler)
4. Clustering Algorithms
5. Cluster Evaluation
6. PCA / t-SNE Visualization
7. Dashboard Deployment (Streamlit)

---

## 🤖 Machine Learning Algorithms Used

### 🔹 K-Means Clustering
- Used for well-separated clusters
- Optimal k selected using:
  - Elbow Method
  - Silhouette Score

### 🔹 DBSCAN
- Detects arbitrary-shaped clusters
- Identifies outliers/noise

### 🔹 Hierarchical Clustering
- Dendrogram visualization
- Nested cluster relationships

---

## 📈 Evaluation Metrics

- Silhouette Score
- Davies-Bouldin Index
- Cluster Size Distribution
- Feature Profiling Per Cluster

---

## 📊 Visualizations

- PCA 2D & 3D Scatter Plots
- t-SNE Visualizations
- Cluster Feature Heatmaps
- Correlation Matrix
- Elbow Method Graph

---

## 🎯 Applications

- 🎵 Personalized Playlist Generation  
- 🔍 Similar Song Recommendation  
- 📊 Music Trend Analysis  
- 🎤 Artist Benchmarking  
- 📈 Market Segmentation  

---

## 🖥 Dashboard

An interactive Streamlit dashboard allows:
- Cluster exploration
- Track search
- Similarity-based recommendations
- Feature visualization per cluster

Run the dashboard using:

```bash
streamlit run app.py
