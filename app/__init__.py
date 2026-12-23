import joblib

MODEL_PATH = "models/modele.pkl"

def preparer(df):
    df["taux_absence"] = df["absences"] / df["seances"]
    return df[["moyenne", "taux_absence"]]

def predire(df):
    modele = joblib.load(MODEL_PATH)
    return modele.predict(preparer(df))