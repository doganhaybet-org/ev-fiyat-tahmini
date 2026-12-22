import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

df = pd.read_csv("veri.csv")
X_train, X_test, y_train, y_test = train_test_split(
    df[["m2"]], df["fiyat"], test_size=0.2, random_state=42)

model = LinearRegression().fit(X_train, y_train)
tahmin = model.predict(X_test)
print(f"R2: {r2_score(y_test, tahmin):.3f}")
print(f"Ortalama hata: {mean_absolute_error(y_test, tahmin):,.0f} TL")
joblib.dump(model, "model.pkl")
