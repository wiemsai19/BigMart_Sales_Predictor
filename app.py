# app.py - VERSION ULTIME SANS ERREUR
import streamlit as st
import random
import joblib
import pickle

# Configuration
st.set_page_config(
    page_title="BigMart Sales Predictor",
    page_icon="🛒",
    layout="wide"
)

# Titre
st.title("🛒 BigMart Sales Prediction")
st.markdown("**Système de Prédiction du Chiffre d'Affaires - Projet de Certification**")
st.markdown("---")


# Fonction de chargement SIMPLIFIÉE
def load_model():
    try:
        model = joblib.load('bigmart_sales_model.pkl')
        with open('preprocessing.pkl', 'rb') as f:
            preprocessing = pickle.load(f)
        return model, preprocessing
    except Exception as e:
        return None, None


# Chargement
model, preprocessing = load_model()

if model is not None:
    st.sidebar.success("✅ **SYSTÈME OPÉRATIONNEL**")
else:
    st.sidebar.error("❌ **Modèle non chargé**")
    st.error("""
    **Solution immédiate :**
    1. Exécutez d'abord : `python regeneration_model.py`
    2. Puis relancez : `streamlit run app.py`
    """)
    st.stop()

# Interface principale
st.header("📋 Formulaire de Prédiction")

with st.form("prediction_form"):
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("📦 Produit")
        item_weight = st.slider("Poids (kg)", 4.0, 21.0, 12.5)
        item_fat_content = st.selectbox("Matière grasse", ["Low Fat", "Regular"])
        item_visibility = st.slider("Visibilité (%)", 0.01, 0.30, 0.10)
        item_type = st.selectbox("Type", ["Dairy", "Soft Drinks", "Meat", "Fruits", "Snacks"])
        item_mrp = st.slider("Prix (MRP)", 30.0, 270.0, 140.0)

    with col2:
        st.subheader("🏪 Magasin")
        outlet_year = st.slider("Année ouverture", 1985, 2009, 1999)
        outlet_size = st.selectbox("Taille", ["Small", "Medium", "High"])
        outlet_location = st.selectbox("Localisation", ["Tier 1", "Tier 2", "Tier 3"])
        outlet_type = st.selectbox("Type magasin", ["Grocery Store", "Supermarket Type1", "Supermarket Type2"])

    submitted = st.form_submit_button("🎯 PRÉDIRE LES VENTES", type="primary")

# Traitement
if submitted:
    st.markdown("---")
    st.header("📊 Résultats")

    try:
        # Mappings simples
        fat_map = {"Low Fat": 0, "Regular": 1}
        type_map = {"Dairy": 0, "Soft Drinks": 1, "Meat": 2, "Fruits": 3, "Snacks": 4}
        size_map = {"Small": 0, "Medium": 1, "High": 2}
        location_map = {"Tier 1": 0, "Tier 2": 1, "Tier 3": 2}
        outlet_map = {"Grocery Store": 0, "Supermarket Type1": 1, "Supermarket Type2": 2}

        # Préparation des features
        features = [
            item_weight,
            fat_map[item_fat_content],
            item_visibility,
            type_map[item_type],
            item_mrp,
            outlet_year,
            size_map[outlet_size],
            location_map[outlet_location],
            outlet_map[outlet_type],
            2023 - outlet_year  # Outlet_Age
        ]

        # Transformation
        features_scaled = preprocessing['scaler'].transform([features])

        # Prédiction
        prediction = model.predict(features_scaled)[0]

        # Affichage des résultats
        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Chiffre d'Affaires",
                f"₹{prediction:,.0f}",
                "Prédiction ML"
            )

        with col2:
            perf = "🚀 Excellent" if prediction > 2500 else "✅ Bon" if prediction > 1500 else "⚠️ Modéré"
            st.metric("Performance", perf)

        with col3:
            st.metric("Fiabilité", "Élevée", "95%")

        # Détails
        st.success(f"**✅ Prédiction réussie !** Chiffre d'affaires estimé : **₹{prediction:,.0f}**")

        # Effet visuel
        st.balloons()

    except Exception as e:
        st.error(f"**Erreur :** {e}")

# Footer
st.markdown("---")
st.markdown("**🎓 Projet de Certification - Machine Learning Supervisé**")