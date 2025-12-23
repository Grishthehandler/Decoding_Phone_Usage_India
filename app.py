import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA

# ===================
# page config 
# ===================

st.set_page_config(
    page_title= "Decoding Phone Usage Patterns in India",
    layout= "wide"
)

# ===================
# Load Data
# ===================

@st.cache_data
def load_data():
    return pd.read_csv("data/clustered_phone_usage.csv")

streamlit_data = load_data()

# =====================
# Sidebar Navigation
# ======================

st.sidebar.title("Navigation")
section = st.sidebar.radio(
    "Go to",
    ['EDA', 'Classification', 'Clustering']
)

# ========================
# EDA SECTION
# ========================

if section == 'EDA':
    
    st.header('Exploratory Data Analysis (EDA)')

    st.write("""
    In this section, we slowly explore how people actually use their mobile phones.
    Before jumping into models, we first observe patterns, overlaps, and trends
    directly from the data just like understanding behavior in real life.
    """)

    # -------------------------
    # Question 1
    # -------------------------
    st.subheader('1️ How is the primary use of phones distributed?')

    st.write("""
    We begin by checking how users are distributed across different primary
    usage categories such as education, gaming, entertainment, social media, and work.
    """)

    primary_counts = streamlit_data['primary_use'].value_counts()
    st.bar_chart(primary_counts)

    st.write("""
    **What we observe:**  
    The categories are fairly balanced, with no single group dominating the dataset.

    **Why this matters:**  
    This indicates that the dataset does not suffer from severe class imbalance,
    making it suitable for further analysis.
    """)

    # -------------------------
    # Question 2
    # -------------------------
    st.subheader('2️ How does screen-on time vary across primary use categories?')

    st.write("""
    Next, we compare how much time users spend on their phones depending on
    their declared primary usage category.
    """)

    fig, ax = plt.subplots()
    sns.boxplot(data=streamlit_data, x='primary_use', y='screen_time', ax=ax)
    ax.set_xlabel('Primary Use')
    ax.set_ylabel("Screen Time (hrs/day)")
    st.pyplot(fig)

    st.write("""
    **What we observe:**  
    Screen time overlaps heavily across all categories.

    **Why this matters:**  
    Screen time alone is not sufficient to clearly separate different types of users.
    """)

    # -------------------------
    # Question 3
    # -------------------------
    st.subheader('3️ How does app usage time vary across primary use categories?')

    st.write("""
    Here we look at how users spend time on social media, streaming platforms,
    and gaming apps across different primary use categories.
    """)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    sns.boxplot(data=streamlit_data, x='primary_use', y='social_media_time', ax=axes[0])
    axes[0].set_title('Social Media Time')

    sns.boxplot(data=streamlit_data, x='primary_use', y='streaming_time', ax=axes[1])
    axes[1].set_title('Streaming Time')

    sns.boxplot(data=streamlit_data, x='primary_use', y='gaming_time', ax=axes[2])
    axes[2].set_title('Gaming Time')

    for ax in axes:
        ax.set_xlabel('Primary Use')

    st.pyplot(fig)

    st.write("""
    **What we observe:**  
    Users often engage in multiple activities regardless of their primary category.

    **Why this matters:**  
    Real-world behavior overlaps, making strict classification difficult.
    """)

    # -------------------------
    # Question 4
    # -------------------------
    st.subheader('4️ How are screen time, data usage, and recharge cost related?')

    st.write("""
    We now explore whether heavier phone usage leads to higher data consumption
    and increased recharge spending.
    """)

    fig, ax = plt.subplots()
    sns.scatterplot(
        data=streamlit_data,
        x='screen_time',
        y='data_usage',
        size='monthly_recharge_cost',
        sizes=(20, 200),
        alpha=0.5,
        ax=ax
    )
    ax.set_xlabel('Screen Time (hrs/day)')
    ax.set_ylabel('Data Usage (GB/month)')
    st.pyplot(fig)

    st.write("""
    **What we observe:**  
    Higher screen time generally corresponds to higher data usage and recharge cost,
    though the relationship is not perfectly linear.

    **Why this matters:**  
    Usage intensity influences cost, but personal habits still vary.
    """)

    # -------------------------
    # Question 5
    # -------------------------
    st.subheader('5️ How does data usage vary across users and usage types?')

    st.write("""
    Here we analyze how data consumption differs among users with different
    primary usage behaviors.
    """)

    fig, ax = plt.subplots()
    sns.boxplot(data=streamlit_data, x='primary_use', y='data_usage', ax=ax)
    ax.set_xlabel('Primary Use')
    ax.set_ylabel('Data Usage (GB/month)')
    st.pyplot(fig)

    st.write("""
    **What we observe:**  
    Some users consume significantly more data regardless of their primary category.

    **Why this matters:**  
    Data usage alone cannot reliably identify user type.
    """)

    # -------------------------
    # Question 6
    # -------------------------
    st.subheader('6️ How does data usage vary across age groups?')

    st.write("""
    To understand age-based behavior, users are grouped into age ranges and
    their data usage is compared.
    """)

    bins = [0, 18, 25, 35, 45, 60, 100]
    labels = ['<18', '18-25', '26-35', '36-45', '46-60', '60+']
    streamlit_data['age_group'] = pd.cut(streamlit_data['age'], bins=bins, labels=labels)

    fig, ax = plt.subplots()
    sns.boxplot(data=streamlit_data, x='age_group', y='data_usage', ax=ax)
    ax.set_xlabel('Age Group')
    ax.set_ylabel('Data Usage (GB/month)')
    st.pyplot(fig)

    st.write("""
    **What we observe:**  
    Younger users generally consume more data compared to older users.

    **Why this matters:**  
    Age plays an important role in usage behavior.
    """)

    # -------------------------
    # Question 7
    # -------------------------
    st.subheader('7️ How does the number of installed apps vary by age group?')

    st.write("""
    We now examine how the number of installed apps changes across age groups.
    """)

    fig, ax = plt.subplots()
    sns.boxplot(data=streamlit_data, x='age_group', y='num_apps', ax=ax)
    ax.set_xlabel('Age Group')
    ax.set_ylabel('Number of Apps Installed')
    st.pyplot(fig)

    st.write("""
    **What we observe:**  
    Younger users tend to install more apps, while older users keep fewer apps.

    **Why this matters:**  
    App count reflects digital engagement and usage complexity.
    """)

    # -------------------------
    # Question 8
    # -------------------------
    st.subheader('8️ What do the distributions of key numeric features look like?')

    st.write("""
    Before modeling, we inspect the distributions of important numeric features
    to ensure the data is realistic and well-formed.
    """)

    numeric_cols = [
        'screen_time', 'data_usage', 'calls_duration',
        'num_apps', 'monthly_recharge_cost'
    ]

    fig, axes = plt.subplots(1, len(numeric_cols), figsize=(20, 4))

    for ax, col in zip(axes, numeric_cols):
        sns.histplot(streamlit_data[col], kde=True, ax=ax)
        ax.set_title(col)

    st.pyplot(fig)

    st.write("""
    **What we observe:**  
    Feature distributions are realistic and show natural variation.

    **Why this matters:**  
    This confirms that the data is clean and suitable for analysis.
    """)

    # -------------------------
    # Question 9
    # -------------------------
    st.subheader('9️ Which numeric features are strongly correlated with each other?')

    st.write("""
    Finally, we examine relationships between numeric features using a correlation heatmap.
    """)

    corr = streamlit_data[numeric_cols].corr()

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(corr, annot=True, cmap='coolwarm', fmt='.2f', ax=ax)
    st.pyplot(fig)

    st.write("""
    **What we observe:**  
    Some features like screen time and data usage are positively correlated,
    but no feature shows extremely strong dominance.

    **Why this matters:**  
    This explains why predictive models struggle — behavior is distributed across features.
    """)

    # -------------------------
    # EDA Summary
    # -------------------------
    st.subheader('EDA Summary')

    st.write("""
    Through exploratory analysis, we learned that mobile usage behavior is complex
    and overlapping. Users do not fit neatly into single categories, which explains
    the limited performance of classification models. These insights motivated the
    use of clustering to uncover natural behavior patterns.
    """)

elif section == 'Classification':
    st.header('Classification Results')

    st.write("""
    Baseline classification models were trained to predict the
    primary usage category based on device usage metrics.
    """)

    results = pd.DataFrame({
        'Model': [
            'Logistic Regression',
            'Decision Tree',
            'Random Forest'
        ],
        'Accuracy': [
            0.196,
            0.200,
            0.204
        ]
    })

    st.table(results)

    st.write("""
    **Conclusion:**  
    Model performance is close to random guessing, indicating
    strong overlap in user behavior. As a result, classification
    was not pursued further, and clustering was chosen instead.
    """)

elif section == 'Clustering':
    st.header('Clustering Analysis')

    st.subheader('Cluster Distribution')
    st.bar_chart(streamlit_data['cluster'].value_counts())

    st.subheader('Cluster Behavior Summary')
    numeric_cols = [
        'screen_time', 'data_usage', 'calls_duration', 'num_apps',
        'social_media_time', 'streaming_time', 'gaming_time',
        'ecommerce_spend', 'monthly_recharge_cost'
    ]

    cluster_summary = streamlit_data.groupby("cluster")[numeric_cols].mean()
    st.dataframe(cluster_summary)

    st.subheader('Cluster Visualization (PCA Projection)')
    
    # ======================
    # PCA is used here only for visualization, not for modeling.
    # Therefore, raw values are used for simplicity.
    # =======================
    
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(streamlit_data[numeric_cols])
    
    # PCA for visualization only
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    scatter = ax.scatter(
        X_pca[:, 0],
        X_pca[:, 1],
        c=streamlit_data['cluster'],
        cmap='tab10',
        alpha=0.6
    )
    ax.set_xlabel('PCA Component 1')
    ax.set_ylabel('PCA Component 2')
    ax.set_title('K-Means Clusters (PCA Projection)')
    st.pyplot(fig)

    st.write("""
             
             **Insights:**
             Clusters show partial overlap, which is expected for real-world
             human behaviour data. Despite this overlap, meaningful usage
             patterns are observed within each cluster.
             
             """)
    
    st.subheader('Clustering Evaluation')

    st.write("""
             
             To evaluate the queality of clustering, we use the **Silhouette Score**,
             which measures how well each user fits within its assigned cluster
             compared to other clusters.
             
             """)

    silhouette_score_value = 0.0727  #  computed value

    st.metric(
        
        label='Silhouette Score',
        value=round(silhouette_score_value, 3)
)

    st.write("""
            **Interpretation:**  
            The silhouette score is low but positive. This indicates that clusters
            overlap, which is expected for real-world human behavior data.
            Despite this overlap, clusters still capture meaningful usage tendencies.
            
            """)

    st.subheader('Cluster Personas')
    

    st.write("""
            Based on average usage patterns, each cluster can be interpreted
            as a distinct user persona.
            
            """)

    cluster_personas = {
        
        0: 'Heavy app users with moderate screen time and high app installations',
        1: 'Social-focused users with lower screen time but high social media usage',
        2: 'Entertainment-heavy users with high streaming and overall usage',
        3: 'Power users with very high screen time and balanced app usage',
        4: 'Streaming-focused users with lower screen time but high content consumption'
}

    for cluster, persona in cluster_personas.items():
        st.write(f"**Cluster {cluster}:** {persona}")

    st.subheader('Business Recommendations')

    st.write("""
            The identified user clusters can be leveraged to improve decision-making
            across multiple business areas.
            """)

    st.write("""
             **1️ Telecom & Pricing Optimization**
             Different clusters show varying usage intensity. Telecom providers can
             design flexible plans tailored to heavy, moderate, and light users.
             
             **2 Device & Battery optimization**
             High screen-time clusters may benefit from battery-efficient device
             optimizations and performance tuning.
             
             **3 Personalized App & Content Recommendations**
             Understanding dominant usage patters allows platforms to suggest relevant
             apps and content for each user group.
             
             **4 Energy Awareness & Cost Control**
             Users can be guided to manage battery drain and data consuption based on their usage profile
            
            """)
