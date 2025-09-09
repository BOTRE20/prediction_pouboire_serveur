import gradio as gr
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBRegressor

# 1. Charger et préparer les données
df = pd.read_csv('tips.csv')

# 2. Encodage des colonnes catégorielles
encoders = {}
for col in df.columns:
    if df[col].dtype == object:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        encoders[col] = le

# 3. Séparer les features et la cible
X = df.drop('tip', axis=1)
y = df['tip']

# 4. Split et entraînement
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=22)
model = XGBRegressor()
model.fit(X_train, y_train)

# 5. Fonction de prédiction
def predict_tip(total_bill, sex, smoker, day, time, size):
    input_data = pd.DataFrame([{
        "total_bill": total_bill,
        "sex": sex,
        "smoker": smoker,
        "day": day,
        "time": time,
        "size": size
    }])

    # Encoder les colonnes catégorielles
    for col in input_data.columns:
        if col in encoders:
            le = encoders[col]
            input_data[col] = input_data[col].apply(lambda x: le.transform([x])[0] if x in le.classes_ else -1)

    # Prédiction
    prediction = model.predict(input_data)[0]
    return f"Pourboire prédit : {prediction:.2f} $"

# 6. Interface Gradio
interface = gr.Interface(
    fn=predict_tip,
    inputs=[
        gr.Number(label="Montant total de la facture (total_bill)", value=20.5),
        gr.Dropdown(choices=["Male", "Female"], label="Sexe"),
        gr.Dropdown(choices=["Yes", "No"], label="Fumeur ?"),
        gr.Dropdown(choices=["Thur", "Fri", "Sat", "Sun"], label="Jour"),
        gr.Dropdown(choices=["Lunch", "Dinner"], label="Heure (Repas)"),
        gr.Slider(minimum=1, maximum=6, step=1, label="Taille du groupe", value=2)
    ],
    outputs="text",
    title="Prédiction du pourboire (tips)",
    description="Remplis les informations du client pour prédire le pourboire avec un modèle XGBoost."
)

# 7. Lancer l'app
interface.launch()
