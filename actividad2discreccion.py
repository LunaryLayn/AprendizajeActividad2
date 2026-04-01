import pandas as pd
import numpy as np

df = pd.read_csv("./datos.csv")

df = df.dropna(subset=["O3"])

def clasificar_o3(valor):
    if valor < 50:
        return "Bajo"
    elif valor < 100:
        return "Medio"
    else:
        return "Alto"

df["O3_clase"] = df["O3"].apply(clasificar_o3)

print("Discretización O3:")
print(df[["O3","O3_clase"]].head())

print("\nCuentas por clases:")
print(df["O3_clase"].value_counts())