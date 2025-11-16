import pandas as pd

# dataset
df = pd.read_csv("aapl_features_dataset.csv")

# Informații generale
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 120)
pd.set_option("display.precision", 4)

print("Cum arata datele")
print(df.head(), "\n")
desc = df.describe().T
print("=== DESCRIPTIVE STATISTICS ===")
print(desc, "\n")

# salvam in csv
summary_file = "aapl_features_summary.csv"
desc.to_csv(summary_file)
