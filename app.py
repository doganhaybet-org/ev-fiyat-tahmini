import json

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
iller = pd.read_csv("iller.csv").fillna(0).values.tolist()
with open("harita.json", encoding="utf-8") as dosya:
    harita = json.load(dosya)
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
                                  veri=df[["m2", "fiyat"]].values.tolist(), iller=iller, harita=harita)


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
#harita path{stroke:#fff;stroke-width:1;cursor:pointer}
#harita path:hover,#harita path:focus{filter:brightness(1.3);stroke:#14283d;stroke-width:2;outline:none}
#harita path.secili{fill:#d9822b!important;stroke:#14283d;stroke-width:2.5}
#secilen{font-size:1.2rem;font-weight:700}
</style></head><body>
<header><div><h1>Evin kaç lira eder?</h1>Metrekareyi seç, makine öğrenmesi modeli fiyatı tahmin etsin.</div></header>
<main>
<section><h2>Haritadan ilini seç</h2>
<svg id="harita" viewBox="0 0 {{ harita.w }} {{ harita.h }}" aria-label="Türkiye il haritası">
{% for ad, yol in harita.iller.items() %}<path d="{{ yol }}" data-il="{{ ad }}" tabindex="0" role="button" aria-label="{{ ad }}"><title></title></path>{% endfor %}
</svg>
<p id="secilen" aria-live="polite"></p>
<small>Koyu renk daha yüksek m² fiyatı demektir.</small></section>
<div class="iki">
<section>
<h2>Tahmin</h2>
<label>İl <select id="il"></select></label><br><br>
<label>Metrekare <input type="number" id="sayi" min="40" max="250" value="100"></label>
<input type="range" id="kaydir" min="40" max="250" value="100" aria-label="Metrekare">
<div class="fiyat" id="fiyat" aria-live="polite"></div>
<p id="detay"></p>
<small>İl ortalaması: TCMB konut birim fiyatı, 2026 3. çeyrek (EvEksper derlemesi, 13.11.2026). Büyüklük etkisi: örnek veriyle eğitilen model.</small>
</section>
<section class="alan"><div id="oda"></div></section>
</div>
<section><h2>Veriler ve model doğrusu</h2>
<svg id="grafik" viewBox="0 0 640 320" role="img" aria-label="Metrekare ve fiyat dağılım grafiği"></svg>
Mavi noktalar modelin örnek eğitim verisi, turuncu çizgi modelin tahmini, büyük nokta seçtiğin ev.</section>
<div class="iki">
<section><h2>Örnek büyüklükler</h2>
<table id="tablo"><tr><th>m²</th><th>Tahmini fiyat (TL)</th></tr>
{% for m, f in tablo %}<tr><td>{{ m }}</td><td>{{ "{:,.0f}".format(f).replace(",", ".") }}</td></tr>{% endfor %}
</table></section>
<section><h2>Model nasıl çalışıyor?</h2>
<p>Doğrusal regresyon kullanılıyor:<br><strong>fiyat = {{ "%.0f"|format(b.egim) }} × m² + {{ "%.0f"|format(b.sabit) }}</strong></p>
<p>{{ b.toplam }} kaydın {{ b.egitim }} tanesiyle eğitildi, {{ b.test }} tanesiyle sınandı.</p>
<p>R² = {{ b.r2 }} (1’e yaklaştıkça uyum artar).</p>
</section>
</div>
</main>
<script>
const veri={{ veri|tojson }}, b={{ b|tojson }};
const $=id=>document.getElementById(id);
const iller={{ iller|tojson }}.sort((a,c)=>a[0].localeCompare(c[0],"tr"));
for(const [ad,f] of iller)$("il").add(new Option(f?ad:ad+" (veri yok)",f));
$("il").selectedIndex=iller.findIndex(i=>i[0]==="Ankara");
// 100 m² seçildiğinde sonuç tam olarak il ortalaması × 100 olur
const oran=()=>+$("il").value*100/(b.egim*100+b.sabit);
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
  const k=oran();
  if(!k){$("fiyat").textContent="";$("detay").textContent="Bu il için henüz fiyat girilmedi."}else{
  $("fiyat").textContent=tl(c.fiyat*k);
  $("detay").textContent=`Metrekare başı ${tl(c.fiyat*k/c.m2)}. Yaklaşık aralık: ${tl((c.fiyat-b.mae)*k)} ile ${tl((c.fiyat+b.mae)*k)}.`}
  $("secim").setAttribute("cx",X(c.m2));$("secim").setAttribute("cy",Y(c.fiyat));
  $("oda").style.height=Math.sqrt(c.m2/250)*200+"px";$("oda").textContent=c.m2+" m²";
 }catch{$("detay").textContent="Sunucuya ulaşılamadı, tekrar deneyin."}
}
function tabloCiz(){const k=oran();
 $("tablo").innerHTML="<tr><th>m²</th><th>Tahmini fiyat</th></tr>"+[60,80,100,120,150,200].map(m=>`<tr><td>${m}</td><td>${k?tl((b.egim*m+b.sabit)*k):"veri yok"}</td></tr>`).join("")}
$("il").onchange=()=>{tabloCiz();guncelle($("sayi").value)};
tabloCiz();
$("kaydir").oninput=e=>{$("sayi").value=e.target.value;guncelle(e.target.value)};
$("sayi").onchange=e=>{$("kaydir").value=e.target.value;guncelle(e.target.value)};
guncelle(100);
const yollar=[...document.querySelectorAll("#harita path")];
const enYuksek=Math.max(...iller.map(i=>i[1]));
function isaretle(){
 const [ad,f]=iller[$("il").selectedIndex];
 for(const p of yollar)p.classList.toggle("secili",p.dataset.il===ad);
 $("secilen").textContent=`${ad}: ${f?tl(f)+" / m²":"veri yok"}`;
}
for(const p of yollar){
 const i=iller.findIndex(x=>x[0]===p.dataset.il), f=iller[i][1];
 p.style.fill=`hsl(210 55% ${82-55*Math.sqrt(f/enYuksek)}%)`;
 p.querySelector("title").textContent=`${p.dataset.il}: ${tl(f)} / m²`;
 const sec=()=>{$("il").selectedIndex=i;$("il").onchange()};
 p.onclick=sec;
 p.onkeydown=e=>{if(e.key==="Enter"||e.key===" "){e.preventDefault();sec()}};
}
$("il").addEventListener("change",isaretle);
const eski=$("il").onchange;
$("il").onchange=e=>{eski(e);if(!e)isaretle()};
isaretle();
</script></body></html>"""
