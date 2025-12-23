# 📱 Decoding Phone Usage Patterns in India

## 📌 Project Overview
This capstone project analyzes **mobile device usage behavior in India** using user demographics and device usage statistics.  
The objective is to understand **how people actually use their mobile phones**, identify usage patterns, and present insights through an **interactive Streamlit application**.

Rather than forcing high-accuracy predictions, the project focuses on **exploratory data analysis and clustering** to uncover meaningful behavior patterns.

---

## 🎯 Problem Statement
Design a system to analyze mobile device usage and user behavior using a dataset containing user information and device statistics.  
The system preprocesses data, performs exploratory analysis, applies machine learning and clustering techniques, and presents insights through a Streamlit-based application.

---

## 🧠 Business Use Cases
- **Behavioral Insights** – Understand user behavior patterns from device usage metrics  
- **Device Optimization** – Support battery and performance optimization strategies  
- **Personalized Services** – Enable user segmentation for targeted recommendations  
- **Energy Efficiency** – Identify heavy usage patterns affecting battery and data consumption  

---

## 🗂️ Dataset Description
The dataset contains:
- User demographics (age, gender, location)
- Device details (brand, operating system)
- Usage metrics (screen time, data usage, app usage, recharge cost)
- Target label: **Primary Use**  
  (`education`, `gaming`, `entertainment`, `social media`, `work`)

---

## 🧹 Data Preparation & Cleaning
- Renamed columns to machine-readable `snake_case`
- Verified correct data types and measurement units
- Checked for and confirmed:
  - No missing values
  - No duplicate records
  - Consistent categorical values
- Created a cleaned dataset for analysis and modeling

---

## 📊 Exploratory Data Analysis (EDA)
Key questions explored:
1. Distribution of primary usage categories  
2. Screen-on time across different usage types  
3. App usage behavior (social media, streaming, gaming)  
4. Relationship between screen time, data usage, and recharge cost  
5. Usage trends across age groups  
6. Distribution and correlation of numeric features  

### Key Insight
User behavior is **complex and overlapping**.  
Users do not fit neatly into single categories, which explains why predictive classification is difficult.

---

## 🤖 Machine Learning – Classification
Baseline models evaluated:
- Logistic Regression  
- Decision Tree  
- Random Forest  

### Result
All models achieved accuracy close to random guessing (~20%).

### Conclusion
Due to weak predictive signals and overlapping behavior, classification was **not pursued further**.

---

## 🧩 Clustering Analysis
To uncover natural usage patterns, **K-Means clustering** was applied.

- Numeric features were scaled prior to clustering
- Optimal number of clusters selected using the Elbow Method
- Clustering quality evaluated using **Silhouette Score**

**Silhouette Score:** ~0.07  
This low but positive value is expected for real-world human behavior data.

---

## 👥 Cluster Personas
Interpreted cluster profiles:
- **Cluster 0:** Heavy app users with high app installations  
- **Cluster 1:** Social-focused users  
- **Cluster 2:** Entertainment-heavy users  
- **Cluster 3:** Power users with very high screen time  
- **Cluster 4:** Streaming-focused users  

---

## 💡 Business Recommendations
- Design flexible telecom pricing plans based on usage intensity  
- Optimize battery performance for high screen-time users  
- Provide personalized app and content recommendations  
- Encourage energy and cost awareness among heavy users  

---

## 🌐 Streamlit Application
An interactive Streamlit app was built to showcase:
- EDA findings
- Classification results
- Clustering analysis
- Business insights

### Application Sections
- EDA  
- Classification  
- Clustering  
- Conclusions  

---

## 🚀 Deployment
The application is deployed using **Streamlit Cloud**, with GitHub integration for automated updates.

---

## 🛠️ Technologies Used
- Python  
- Pandas, NumPy  
- Matplotlib, Seaborn  
- Scikit-learn  
- Streamlit  

---

## 🏁 Final Conclusion
This project demonstrates that **choosing the right analytical approach is more important than forcing model performance**.  
When classification failed, clustering provided meaningful behavioral insights, highlighting evidence-based decision-making in data science.

---

## 👤 Author
**Grish**  
Data Science & Machine Learning Student  
Capstone Project
