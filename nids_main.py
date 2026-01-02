import streamlit as st
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

import seaborn as sns
import matplotlib.pyplot as plt

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="AI NIDS Dashboard", layout="wide")

# Custom Title and Description
st.title("AI-Powered Network Intrusion Detection System")
st.markdown("""
### Project Overview
This system uses Machine Learning (**Random Forest Algorithm**) to analyze network traffic in real-time.

It classifies traffic into two categories:
* **Benign:** Safe, normal traffic.
* **Malicious:** Potential cyberattacks (DDoS, Port Scan, etc.).
""")



# # --- 1. DATA LOADING (REAL CIC-IDS-2017 DATASET) ---
@st.cache_data
def load_data():
    # 1. Load CSV
    df = pd.read_csv("Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv")

    # 2. FIX: Remove leading/trailing spaces from column names
    df.columns = df.columns.str.strip()

    # 3. Select required features
    df = df[
        [
            "Destination Port",
            "Flow Duration",
            "Total Fwd Packets",
            "Packet Length Mean",
            "Active Mean",
            "Label"
        ]
    ]

    # 4. Rename columns to match given code
    df.columns = [
        "Destination_Port",
        "Flow_Duration",
        "Total_Fwd_Packets",
        "Packet_Length_Mean",
        "Active_Mean",
        "Label"
    ]

    # 5. Convert Label → Binary
    df["Label"] = df["Label"].apply(lambda x: 0 if x == "BENIGN" else 1)

    # 6. Remove missing values
    df = df.dropna()

    return df

df = load_data()

# Sidebar Controls
st.sidebar.header("Control Panel")
st.sidebar.info("Adjust model parameters here.")
split_size = st.sidebar.slider("Training Data Size (%)", 50, 90, 80)
n_estimators = st.sidebar.slider("Number of Trees (Random Forest)", 10, 200, 100)

# --- 2. PREPROCESSING & SPLIT ---
X = df.drop('Label', axis=1)
y = df['Label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=(100 - split_size) / 100,
    random_state=42,
    stratify=y
)

# --- 3. MODEL TRAINING ---
st.divider()
col_train, col_metrics = st.columns([1, 2])

with col_train:
    st.subheader("1. Model Training")
    if st.button("Train Model Now"):
        with st.spinner("Training Random Forest Classifier..."):
            model = RandomForestClassifier(n_estimators=n_estimators)
            model.fit(X_train, y_train)
            st.session_state['model'] = model
            st.success("Training Complete!")

    if 'model' in st.session_state:
        st.success("Model is Ready for Testing")

# --- 4. EVALUATION METRICS ---
with col_metrics:
    st.subheader("2. Performance Metrics")

    if 'model' in st.session_state:
        model = st.session_state['model']
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)

        m1, m2, m3 = st.columns(3)
        m1.metric("Accuracy", f"{acc * 100:.2f}%")
        m2.metric("Total Samples", len(df))
        m3.metric("Detected Threats", int(np.sum(y_pred)))

        st.write("### Confusion Matrix")
        cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

        fig, ax = plt.subplots(figsize=(4, 3))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Reds', ax=ax,
                    xticklabels=["Benign", "Attack"],
                    yticklabels=["Benign", "Attack"])
        st.pyplot(fig)

        st.write("### Classification Report")
        st.text(classification_report(y_test, y_pred))

    else:
        st.warning("Please train the model first.")

# --- 5. LIVE ATTACK SIMULATOR ---
st.divider()
st.subheader("3. Live Traffic Simulator (Test the AI)")
st.write("Enter network packet details below to see if the AI flags it as an attack.")

c1, c2, c3, c4 = st.columns(4)

p_dur = c1.number_input("Flow Duration (ms)", 0, 100000, 500)
p_pkts = c2.number_input("Total Packets", 0, 500, 100)
p_len = c3.number_input("Packet Length Mean", 0, 1500, 500)
p_active = c4.number_input("Active Mean Time", 0, 1000, 50)

if st.button("Analyze Packet"):
    if 'model' in st.session_state:
        model = st.session_state['model']

        input_data = np.array([[80, p_dur, p_pkts, p_len, p_active]])
        pred = model.predict(input_data)

        if pred[0] == 1:
            st.error("🚨 ALERT: MALICIOUS TRAFFIC DETECTED!")
            st.write("**Reason:** High packet count with low duration is suspicious.")
        else:
            st.success("✅ Traffic Status: BENIGN (Safe)")
    else:
        st.error("Please train the model first")
