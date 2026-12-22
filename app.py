import joblib
import pandas as pd
from flask import Flask, render_template_string, request

app = Flask(__name__)
model = joblib.load("model.pkl")

SAYFA = """<!doctype html>
<html lang="tr"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Ev fiyatı tahmini</title>
<style>
body{font-family:system-ui,sans-serif;background:#163a5f;color:#fff;max-width:420px;margin:0 auto;padding:32px 20px}
form{display:flex;gap:8px}
input,button{font:inherit;padding:12px;border:2px solid #fff;border-radius:4px}
input{flex:1;min-width:0}
button{background:#ffd166;border-color:#ffd166;color:#163a5f;font-weight:700}
.plan{border:4px solid #fff;margin-top:24px;aspect-ratio:1;display:grid;place-content:center;text-align:center;
background:repeating-linear-gradient(#ffffff18 0 1px,transparent 1px 24px),repeating-linear-gradient(90deg,#ffffff18 0 1px,transparent 1px 24px)}
.plan strong{font-size:2rem}
</style></head><body>
<h1>Evin tahmini fiyatı</h1>
<form method="post">
<input type="number" name="m2" min="40" max="250" required placeholder="m² (40-250)" value="{{ m2 or '' }}">
<button>Tahmin et</button>
</form>
{% if fiyat %}<div class="plan"><span>{{ m2 }} m²</span><strong>{{ fiyat }} TL</strong></div>{% endif %}
{% if hata %}<p>{{ hata }}</p>{% endif %}
</body></html>"""


@app.route("/", methods=["GET", "POST"])
def ana():
    m2 = fiyat = hata = None
    if request.method == "POST":
        try:
            m2 = int(request.form["m2"])
            if not 40 <= m2 <= 250:
                raise ValueError
            sonuc = model.predict(pd.DataFrame({"m2": [m2]}))[0]
            fiyat = f"{sonuc:,.0f}".replace(",", ".")
        except (KeyError, ValueError):
            hata = "40 ile 250 arasında bir tam sayı girin."
    return render_template_string(SAYFA, m2=m2, fiyat=fiyat, hata=hata)
