# regeneration_model.py - VERSION SANS NUMPY
print("🔄 Création du modèle BigMart...")

import random
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
import joblib
import pickle

print("✅ Bibliothèques chargées avec succès")


# Création de données SANS numpy
def create_data(n_samples=1000):
    random.seed(42)
    data = []

    for i in range(n_samples):
        row = [
            random.uniform(4.0, 21.0),  # Item_Weight
            random.choice([0, 1]),  # Item_Fat_Content
            random.uniform(0.01, 0.3),  # Item_Visibility
            random.choice([0, 1, 2, 3, 4]),  # Item_Type
            random.uniform(30.0, 270.0),  # Item_MRP
            random.randint(1985, 2009),  # Outlet_Establishment_Year
            random.choice([0, 1, 2]),  # Outlet_Size
            random.choice([0, 1, 2]),  # Outlet_Location_Type
            random.choice([0, 1, 2]),  # Outlet_Type
        ]
        # Ajouter Outlet_Age
        row.append(2023 - row[5])
        data.append(row)

    return data


print("📊 Génération des données...")
X_data = create_data(1000)

# Création de la variable cible (ventes)
y_data = [row[4] * 8 + row[8] * 500 + random.uniform(-200, 200) for row in X_data]

print("🔧 Préprocessing des données...")

# Normalisation
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_data)

print("🤖 Entraînement du modèle...")

# Entraînement du modèle
model = RandomForestRegressor(
    n_estimators=50,  # Réduit pour plus de rapidité
    max_depth=10,
    random_state=42
)
model.fit(X_scaled, y_data)

print("💾 Sauvegarde des fichiers...")

# Sauvegarde du modèle
joblib.dump(model, 'bigmart_sales_model.pkl')

# Informations pour le preprocessing
preprocessing_info = {
    'scaler': scaler,
    'feature_names': ['Item_Weight', 'Item_Fat_Content', 'Item_Visibility', 'Item_Type',
                      'Item_MRP', 'Outlet_Establishment_Year', 'Outlet_Size',
                      'Outlet_Location_Type', 'Outlet_Type', 'Outlet_Age']
}

with open('preprocessing.pkl', 'wb') as f:
    pickle.dump(preprocessing_info, f)

print("""
✅ SUCCÈS COMPLET !
📁 Fichiers créés :
   - bigmart_sales_model.pkl
   - preprocessing.pkl

🎯 Votre modèle est prêt pour le déploiement !
""")