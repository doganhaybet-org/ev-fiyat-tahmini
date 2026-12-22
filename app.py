import joblib
import pandas as pd
from flask import Flask, jsonify, render_template_string, request
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

app = Flask(__name__)
model = joblib.load("model.pkl")
df = pd.read_csv("veri.csv")
# train.py ile aynı ayrım: başarı ölçüleri modelin görmediği veriden hesaplanır
egitim, test = train_test_split(df, test_size=0.2, random_state=42)
tahminler = model.predict(test[["m2"]])
BILGI = {
    "r2": f"{r2_score(test.fiyat, tahminler):.2f}",
    "mae": float(mean_absolute_error(test.fiyat, tahminler)),
    "egim": float(model.coef_[0]), "sabit": float(model.intercept_),
    "toplam": len(df), "egitim": len(egitim), "test": len(test),
}


def tahmin_et(m2):
    return float(model.predict(pd.DataFrame({"m2": [m2]}))[0])


@app.route("/api/tahmin")
def api():
    m2 = request.args.get("m2", type=int)
    if m2 is None or not 40 <= m2 <= 250:
        return jsonify(hata="40 ile 250 arasında bir tam sayı girin."), 400
    return jsonify(m2=m2, fiyat=tahmin_et(m2))


@app.route("/")
def ana():
    tablo = [(m, tahmin_et(m)) for m in (60, 80, 100, 120, 150, 200)]
    return render_template_string(SAYFA, b=BILGI, tablo=tablo,
                                  veri=df[["m2", "fiyat"]].values.tolist())


SAYFA = """<!doctype html>
<html lang="tr"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Ev fiyatı tahmini</title>
<style>
*{box-sizing:border-box}
body{margin:0;font-family:system-ui,sans-serif;background:#eef2f6;color:#14283d;line-height:1.5}
header{background:#163a5f;color:#fff;padding:32px 20px}
main,header div{max-width:960px;margin:auto}
main{padding:20px;display:grid;gap:20px}
section{background:#fff;border:1px solid #cfd9e4;border-radius:8px;padding:20px;min-width:0}
h1,h2{margin:0 0 8px}h2{font-size:1.15rem}
.iki{display:grid;gap:20px;grid-template-columns:repeat(auto-fit,minmax(280px,1fr))}
input{font:inherit;accent-color:#d9822b}
input[type=number]{width:100px;padding:8px;border:2px solid #163a5f;border-radius:4px}
input[type=range]{width:100%;margin:16px 0}
.fiyat{font-size:2.4rem;font-weight:800}
.alan{height:240px;display:grid;place-items:center;background:#163a5f;border-radius:4px;color:#fff}
#oda{border:3px solid #fff;display:grid;place-items:center;aspect-ratio:1;transition:height .2s}
table{width:100%;border-collapse:collapse}
td,th{text-align:right;padding:8px;border-bottom:1px solid #cfd9e4}
svg{width:100%;height:auto;font-size:12px}
</style></head><body>
<header><div><h1>Evin kaç lira eder?</h1>Metrekareyi seç, makine öğrenmesi modeli fiyatı tahmin etsin.</div></header>
<main>
<div class="iki">
<section>
<h2>Tahmin</h2>
<label>Metrekare <input type="number" id="sayi" min="40" max="250" value="100"></label>
<input type="range" id="kaydir" min="40" max="250" value="100" aria-label="Metrekare">
<div class="fiyat" id="fiyat" aria-live="polite"></div>
<p id="detay"></p>
</section>
<section class="alan"><div id="oda"></div></section>
</div>
<section><h2>Veriler ve model doğrusu</h2>
<svg id="grafik" viewBox="0 0 640 320" role="img" aria-label="Metrekare ve fiyat dağılım grafiği"></svg>
Mavi noktalar veri, turuncu çizgi modelin tahmini, büyük nokta seçtiğin ev.</section>
<div class="iki">
<section><h2>Örnek büyüklükler</h2>
<table><tr><th>m²</th><th>Tahmini fiyat (TL)</th></tr>
{% for m, f in tablo %}<tr><td>{{ m }}</td><td>{{ "{:,.0f}".format(f).replace(",", ".") }}</td></tr>{% endfor %}
</table></section>
<section><h2>Model nasıl çalışıyor?</h2>
<p>Doğrusal regresyon kullanılıyor:<br><strong>fiyat = {{ "%.0f"|format(b.egim) }} × m² + {{ "%.0f"|format(b.sabit) }}</strong></p>
<p>{{ b.toplam }} kaydın {{ b.egitim }} tanesiyle eğitildi, {{ b.test }} tanesiyle sınandı.</p>
<p>R² = {{ b.r2 }} (1’e yaklaştıkça uyum artar).</p>
<p>Veriler ödev için üretilmiş örnek verilerdir, gerçek piyasa fiyatı değildir.</p></section>
</div>
</main>
<script>
const veri={{ veri|tojson }}, b={{ b|tojson }};
const $=id=>document.getElementById(id);
const tl=n=>Math.round(n).toLocaleString("tr-TR")+" TL";
const enUst=Math.max(...veri.map(d=>d[1]))*1.05;
const X=m=>60+(m-40)/210*560, Y=f=>290-f/enUst*270;
let cizim="";
for(let i=0;i<=4;i++){const f=enUst*i/4;
cizim+=`<line x1="60" x2="620" y1="${Y(f)}" y2="${Y(f)}" stroke="#dde4ec"/><text x="54" y="${Y(f)+4}" text-anchor="end">${(f/1e6).toFixed(1)} M</text>`}
for(const m of [40,100,150,200,250])cizim+=`<text x="${X(m)}" y="310" text-anchor="middle">${m} m²</text>`;
for(const [m,f] of veri)cizim+=`<circle cx="${X(m)}" cy="${Y(f)}" r="3" fill="#3d77ad"/>`;
cizim+=`<line x1="${X(40)}" y1="${Y(b.egim*40+b.sabit)}" x2="${X(250)}" y2="${Y(b.egim*250+b.sabit)}" stroke="#d9822b" stroke-width="3"/><circle id="secim" r="8" fill="#d9822b" stroke="#14283d" stroke-width="2"/>`;
$("grafik").innerHTML=cizim;
let sira=0;
async function guncelle(m){
 const no=++sira;
 try{
  const c=await (await fetch("/api/tahmin?m2="+encodeURIComponent(m))).json();
  if(no!==sira)return;
  if(c.hata){$("fiyat").textContent="";$("detay").textContent=c.hata;return}
  $("fiyat").textContent=tl(c.fiyat);
  $("detay").textContent=`Metrekare başı ${tl(c.fiyat/c.m2)}. Modelin ortalama hatasına göre yaklaşık aralık: ${tl(c.fiyat-b.mae)} ile ${tl(c.fiyat+b.mae)}.`;
  $("secim").setAttribute("cx",X(c.m2));$("secim").setAttribute("cy",Y(c.fiyat));
  $("oda").style.height=Math.sqrt(c.m2/250)*200+"px";$("oda").textContent=c.m2+" m²";
 }catch{$("detay").textContent="Sunucuya ulaşılamadı, tekrar deneyin."}
}
$("kaydir").oninput=e=>{$("sayi").value=e.target.value;guncelle(e.target.value)};
$("sayi").onchange=e=>{$("kaydir").value=e.target.value;guncelle(e.target.value)};
guncelle(100);
</script></body></html>"""
