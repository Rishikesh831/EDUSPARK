"""
Streamlit application for EduSpark skill recommendation system.
Interactive UI for predicting micro-credentials based on student profiles.
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
from typing import Tuple

# Configure page
st.set_page_config(
    page_title="EduSpark - Skill Recommendation",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Add note for users about running locally
st.sidebar.info("💡 **Tip:** Run `python api.py` in another terminal to enable API endpoints (port 8000)")

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        font-weight: bold;
        text-align: center;
        margin-bottom: 1rem;
    }
    .prediction-box {
        background-color: #f0f2f6;
        padding: 1.5rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
    .skill-badge {
        display: inline-block;
        background-color: #1f77b4;
        color: white;
        padding: 0.5rem 1rem;
        border-radius: 0.25rem;
        margin: 0.25rem;
        font-weight: bold;
    }
    </style>
""", unsafe_allow_html=True)

# Load models
@st.cache_resource
def load_models():
    """Load pre-trained models"""
    model_dir = os.path.dirname(os.path.abspath(__file__))
    try:
        model1 = joblib.load(os.path.join(model_dir, 'model1.joblib'))
        model2 = joblib.load(os.path.join(model_dir, 'model2.joblib'))
        model3 = joblib.load(os.path.join(model_dir, 'model3.joblib'))
        return model1, model2, model3
    except FileNotFoundError:
        st.error("❌ Model files not found. Please ensure model1.joblib, model2.joblib, and model3.joblib are in the same directory.")
        return None, None, None

# Micro-credentials mapping
MICRO_CREDENTIALS = {
    "Arrays Basics": 0,
    "Git Basics": 1,
    "HTML Basics": 2,
    "OS - Processes": 3,
    "Percentages": 4,
    "SQL Basics": 5,
    "Vocabulary Basics": 6,
}

REVERSE_MICRO_CREDENTIALS = {v: k for k, v in MICRO_CREDENTIALS.items()}

def prepare_features(student_data: dict) -> np.ndarray:
    """Prepare feature vector from student data (20 features based on notebook training data)"""
    feature_order = [
        'current_skills_count', 'consistency_level', 'gpa', 'target_company_type',
        'weak_dsa', 'weak_cs_core', 'weak_dev', 'weak_sql', 'weak_git',
        'weak_aptitude', 'weak_english', 'time_dsa', 'time_cs_core', 'time_dev',
        'time_sql', 'time_git', 'time_aptitude', 'time_english',
        'learning_speed', 'knowledge'
    ]
    
    return np.array([[student_data.get(feature, 0) for feature in feature_order]])

def predict_micro_credentials(model1, model2, model3, features: np.ndarray) -> Tuple[str, str, str, dict]:
    """
    Predict micro-credentials using three-stage cascading models.
    
    Args:
        model1, model2, model3: Trained models
        features: Feature vector
    
    Returns:
        Tuple of (micro1, micro2, micro3, confidence_scores)
    """
    # Stage 1: Model 1
    pred_micro1 = model1.predict(features)[0]
    pred_micro1_proba = model1.predict_proba(features)[0]
    
    # Stage 2: Model 2 (with Model 1 prediction)
    features_with_pred1 = np.concatenate([features, [[pred_micro1]]], axis=1)
    pred_micro2 = model2.predict(features_with_pred1)[0]
    pred_micro2_proba = model2.predict_proba(features_with_pred1)[0]
    
    # Stage 3: Model 3 (with Model 1 & 2 predictions)
    features_with_pred12 = np.concatenate([features, [[pred_micro1, pred_micro2]]], axis=1)
    pred_micro3 = model3.predict(features_with_pred12)[0]
    pred_micro3_proba = model3.predict_proba(features_with_pred12)[0]
    
    # Convert to names
    micro1_name = REVERSE_MICRO_CREDENTIALS.get(int(pred_micro1), f"Skill_{int(pred_micro1)}")
    micro2_name = REVERSE_MICRO_CREDENTIALS.get(int(pred_micro2), f"Skill_{int(pred_micro2)}")
    micro3_name = REVERSE_MICRO_CREDENTIALS.get(int(pred_micro3), f"Skill_{int(pred_micro3)}")
    
    confidence = {
        "micro1": float(max(pred_micro1_proba)),
        "micro2": float(max(pred_micro2_proba)),
        "micro3": float(max(pred_micro3_proba)),
    }
    
    return micro1_name, micro2_name, micro3_name, confidence

def main():
    # Header
    st.markdown('<h1 class="main-header">🎓 EduSpark - Skill Recommendation System</h1>', unsafe_allow_html=True)
    st.write("Predict personalized micro-credentials based on student profiles")
    
    # Load models
    model1, model2, model3 = load_models()
    if not all([model1, model2, model3]):
        return
    
    # Create tabs
    tab1, tab2, tab3 = st.tabs(["📊 Single Prediction", "📈 Batch Prediction", "ℹ️ About"])
    
    # ===== TAB 1: SINGLE PREDICTION =====
    with tab1:
        st.header("Single Student Prediction")
        
        # Create columns for input
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.subheader("📚 Learning Profile")
            current_skills = st.number_input("Current Skills Count", min_value=0, max_value=20, value=4)
            consistency = st.slider("Consistency Level (0-10)", min_value=0, max_value=10, value=5)
            gpa = st.slider("GPA (0-10)", min_value=0.0, max_value=10.0, value=7.5, step=0.1)
            
            st.subheader("🏢 Career Goal")
            company_type = st.selectbox(
                "Target Company Type",
                options=["Product", "Service"],
                index=0
            )
            company_type_encoded = 0 if company_type == "Product" else 1
        
        with col2:
            st.subheader("❌ Weak Areas (Scores)")
            weak_dsa = st.number_input("DSA Weakness", min_value=0, max_value=10, value=3)
            weak_cs_core = st.number_input("CS Core Weakness", min_value=0, max_value=10, value=3)
            weak_dev = st.number_input("Development Weakness", min_value=0, max_value=10, value=3)
            weak_sql = st.number_input("SQL Weakness", min_value=0, max_value=10, value=3)
            weak_git = st.number_input("Git Weakness", min_value=0, max_value=10, value=2)
            weak_aptitude = st.number_input("Aptitude Weakness", min_value=0, max_value=10, value=3)
            weak_english = st.number_input("English Weakness", min_value=0, max_value=10, value=3)
        
        with col3:
            st.subheader("⏱️ Time Allocation")
            time_dsa = st.number_input("Hours on DSA", min_value=0, max_value=100, value=10)
            time_cs_core = st.number_input("Hours on CS Core", min_value=0, max_value=100, value=10)
            time_dev = st.number_input("Hours on Development", min_value=0, max_value=100, value=10)
            time_sql = st.number_input("Hours on SQL", min_value=0, max_value=100, value=10)
            time_git = st.number_input("Hours on Git", min_value=0, max_value=100, value=10)
            time_aptitude = st.number_input("Hours on Aptitude", min_value=0, max_value=100, value=10)
            time_english = st.number_input("Hours on English", min_value=0, max_value=100, value=10)
        
        # Additional calculations
        st.subheader("📊 Computed Metrics")
        col_left, col_right = st.columns(2)
        
        with col_left:
            learning_speed = st.number_input(
                "Learning Speed (skill_level * daily_time)",
                min_value=0.0,
                value=90.0,
                step=1.0
            )
        
        with col_right:
            knowledge = st.number_input(
                "Knowledge Score (consistency * year)",
                min_value=0.0,
                value=15.0,
                step=0.5
            )
        
        # Prediction button
        if st.button("🚀 Get Recommendations", use_container_width=True, type="primary"):
            # Prepare data
            student_data = {
                'current_skills_count': current_skills,
                'consistency_level': consistency,
                'gpa': gpa,
                'target_company_type': company_type_encoded,
                'weak_dsa': weak_dsa,
                'weak_cs_core': weak_cs_core,
                'weak_dev': weak_dev,
                'weak_sql': weak_sql,
                'weak_git': weak_git,
                'weak_aptitude': weak_aptitude,
                'weak_english': weak_english,
                'time_dsa': time_dsa,
                'time_cs_core': time_cs_core,
                'time_dev': time_dev,
                'time_sql': time_sql,
                'time_git': time_git,
                'time_aptitude': time_aptitude,
                'time_english': time_english,
                'learning_speed': learning_speed,
                'knowledge': knowledge,
            }
            
            features = prepare_features(student_data)
            
            # Get predictions
            micro1, micro2, micro3, confidence = predict_micro_credentials(model1, model2, model3, features)
            
            # Display results
            st.success("✅ Predictions Generated!")
            
            result_col1, result_col2, result_col3 = st.columns(3)
            
            with result_col1:
                st.markdown('<div class="prediction-box">', unsafe_allow_html=True)
                st.metric("Micro-Credential 1", micro1, f"Confidence: {confidence['micro1']:.1%}")
                st.markdown('</div>', unsafe_allow_html=True)
            
            with result_col2:
                st.markdown('<div class="prediction-box">', unsafe_allow_html=True)
                st.metric("Micro-Credential 2", micro2, f"Confidence: {confidence['micro2']:.1%}")
                st.markdown('</div>', unsafe_allow_html=True)
            
            with result_col3:
                st.markdown('<div class="prediction-box">', unsafe_allow_html=True)
                st.metric("Micro-Credential 3", micro3, f"Confidence: {confidence['micro3']:.1%}")
                st.markdown('</div>', unsafe_allow_html=True)
            
            # Recommended roadmap
            st.info(f"""
            **📋 Recommended Learning Path:**
            1. **Start with:** {micro1}
            2. **Then learn:** {micro2}
            3. **Finally master:** {micro3}
            """)
    
    # ===== TAB 2: BATCH PREDICTION =====
    with tab2:
        st.header("Batch Prediction")
        st.write("Upload a CSV file with student data to get predictions for multiple students.")
        
        uploaded_file = st.file_uploader("Choose a CSV file", type=['csv'])
        
        if uploaded_file is not None:
            try:
                df = pd.read_csv(uploaded_file)
                
                st.write("**Preview of uploaded data:**")
                st.dataframe(df.head())
                
                if st.button("Process Batch Predictions", use_container_width=True, type="primary"):
                    required_cols = [
                        'current_skills_count', 'consistency_level', 'gpa', 'target_company_type',
                        'weak_dsa', 'weak_cs_core', 'weak_dev', 'weak_sql', 'weak_git',
                        'weak_aptitude', 'weak_english', 'time_dsa', 'time_cs_core', 'time_dev',
                        'time_sql', 'time_git', 'time_aptitude', 'time_english',
                        'learning_speed', 'knowledge', 'task_size_encoded'
                    ]
                    
                    missing_cols = [col for col in required_cols if col not in df.columns]
                    
                    if missing_cols:
                        st.error(f"❌ Missing columns: {missing_cols}")
                    else:
                        predictions = []
                        progress_bar = st.progress(0)
                        
                        for idx, row in df.iterrows():
                            student_data = row.to_dict()
                            features = prepare_features(student_data)
                            micro1, micro2, micro3, confidence = predict_micro_credentials(model1, model2, model3, features)
                            
                            predictions.append({
                                'micro_credential_1': micro1,
                                'micro_credential_2': micro2,
                                'micro_credential_3': micro3,
                                'confidence_1': confidence['micro1'],
                                'confidence_2': confidence['micro2'],
                                'confidence_3': confidence['micro3'],
                            })
                            
                            progress_bar.progress((idx + 1) / len(df))
                        
                        results_df = pd.DataFrame(predictions)
                        
                        st.success("✅ Batch predictions complete!")
                        st.dataframe(results_df)
                        
                        # Download results
                        csv = results_df.to_csv(index=False)
                        st.download_button(
                            label="📥 Download Results as CSV",
                            data=csv,
                            file_name="eduspark_predictions.csv",
                            mime="text/csv",
                            use_container_width=True
                        )
            
            except Exception as e:
                st.error(f"❌ Error processing file: {str(e)}")
    
    # ===== TAB 3: ABOUT =====
    with tab3:
        st.header("About EduSpark")
        
        st.subheader("📖 Overview")
        st.write("""
        EduSpark is an intelligent skill recommendation system that uses machine learning to predict
        personalized micro-credentials for students. The system analyzes student profiles including
        their learning habits, weaknesses, time allocation, and career goals to recommend the most
        suitable micro-credentials to master.
        """)
        
        st.subheader("🎯 Micro-Credentials")
        st.write("The system recommends from the following micro-credentials:")
        
        cred_cols = st.columns(4)
        credentials = list(MICRO_CREDENTIALS.keys())
        for idx, cred in enumerate(credentials):
            with cred_cols[idx % 4]:
                st.markdown(f'<div class="skill-badge">{cred}</div>', unsafe_allow_html=True)
        
        st.subheader("🤖 Model Architecture")
        st.write("""
        The recommendation engine uses a three-stage cascading XGBoost model:
        
        1. **Stage 1 (Model 1):** Predicts the first micro-credential based on student features
        2. **Stage 2 (Model 2):** Uses Model 1's prediction + features to predict the second micro-credential
        3. **Stage 3 (Model 3):** Uses Model 1 & 2's predictions + features to predict the third micro-credential
        
        This cascading approach allows each subsequent model to leverage earlier predictions,
        improving overall recommendation accuracy.
        """)
        
        st.subheader("📊 Features Analyzed")
        features_info = {
            "Learning Profile": ["Current Skills Count", "Consistency Level", "GPA"],
            "Career Goals": ["Target Company Type"],
            "Weak Areas": ["DSA", "CS Core", "Development", "SQL", "Git", "Aptitude", "English"],
            "Time Allocation": ["Hours on each subject"],
            "Computed Metrics": ["Learning Speed", "Knowledge Score", "Task Size"],
        }
        
        for category, items in features_info.items():
            with st.expander(f"📌 {category}"):
                for item in items:
                    st.write(f"• {item}")
        
        st.subheader("🚀 How to Use")
        st.write("""
        1. **Single Prediction:** Fill in your profile details and click "Get Recommendations"
        2. **Batch Prediction:** Upload a CSV file with multiple student records
        3. Review your personalized learning path and start with the first micro-credential
        """)

if __name__ == "__main__":
    main()
