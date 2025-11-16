import pandas as pd

# 1. Încarcă dataset-ul
df = pd.read_csv("aapl_features_dataset.csv")

# 2. Setări ca să vezi mai bine în terminal
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 120)
pd.set_option("display.precision", 4)

print("=== HEAD (primele 5 rânduri) ===")
print(df.head(), "\n")

print("=== INFO (tipuri de date, non-null) ===")
print(df.info(), "\n")

# 3. Statistici descriptive (pe coloane numerice)
desc = df.describe().T  # T = transpus, fiecare rând = o variabilă
print("=== DESCRIPTIVE STATISTICS ===")
print(desc, "\n")

# 4. Salvăm descriptivul într-un fișier mic, ușor de deschis în Excel
summary_file = "aapl_features_summary.csv"
desc.to_csv(summary_file)
print(f"Saved summary -> {summary_file}")
