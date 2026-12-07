import json, re, sqlite3
from pathlib import Path
from contextlib import contextmanager
import numpy as np
import requests
import streamlit as st
from PIL import Image

ROOT=Path(__file__).parent
DB=ROOT/"data"/"restekueche.sqlite3"
MODEL=ROOT/"models"
TM_SIZE=(224,224)
API="https://www.themealdb.com/api/json/v1/1"
st.set_page_config(page_title="Resteküche",page_icon="🥬",layout="centered",initial_sidebar_state="collapsed")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@600;700&display=swap');
:root{--green:#174d3c;--orange:#f47732;--cream:#fbfaf5}
html,body,[data-testid="stAppViewContainer"],[data-testid="stMain"]{background:var(--cream)!important;color:#203d32;font-family:'DM Sans',sans-serif}
[data-testid="stHeader"],[data-testid="stToolbar"],[data-testid="stSidebar"],footer,[data-testid="stDecoration"],#MainMenu{display:none!important}
.block-container{max-width:480px!important;padding:12px 13px 96px!important}
.brand{text-align:center;color:var(--green);font:700 17px 'Playfair Display',serif;margin:3px 0 17px}
.page-title{font:700 25px 'Playfair Display',serif;color:var(--green);line-height:1.15;margin:0 0 4px}
.sub{font-size:11px;color:#7a827d;margin:0 0 15px}
.section-title{font:700 15px 'Playfair Display',serif;color:var(--green);margin:16px 0 8px}
.hero{display:flex;align-items:center;gap:12px;background:var(--green);color:white;border-radius:17px;padding:13px;margin:12px 0;min-height:94px}
.cam{font-size:23px;background:#fff2;border:1px solid #ffffff44;border-radius:50%;width:43px;height:43px;display:grid;place-items:center}
.hero strong{font:700 17px 'Playfair Display',serif;display:block}.hero small{font-size:11px;color:#e3eee7}
div[data-testid="stFileUploader"] section{background:white;border:1px dashed #c9d4cc;border-radius:14px}
div.stButton>button,div.stFormSubmitButton>button{background:var(--orange)!important;color:white!important;border:0!important;border-radius:12px!important;font-weight:700!important;min-height:36px!important;font-size:12px!important}
div.stButton>button:hover,div.stFormSubmitButton>button:hover{background:#e66a28!important;color:white!important}
.stTextInput input,[data-baseweb="select"]>div{border-radius:11px!important;background:white!important;font-size:13px!important}
div[data-testid="stVerticalBlockBorderWrapper"]{background:white;border:1px solid #edf0e9;border-radius:15px;padding:9px 10px;margin:5px 0}
[data-testid="stCaptionContainer"] p{font-size:10px;color:#818b84}
.recipe-name{font:700 14px 'Playfair Display',serif;color:var(--green)}.meta{font-size:10px;color:#7c867f}
.chip{display:inline-block;background:#eaf1eb;color:#24513e;border-radius:20px;padding:5px 9px;font-size:10px;margin:2px}
.missing{background:#fff4e8;color:#a35b22;padding:7px 9px;border-radius:9px;font-size:10px;margin:4px 0}
div[data-testid="stExpander"]{border:1px solid #edf0e9!important;border-radius:12px!important;background:white!important}
.bottom-nav{position:fixed;z-index:999999;bottom:0;left:50%;transform:translateX(-50%);width:min(100%,480px);height:68px;background:white;border-top:1px solid #e8ece6;display:grid;grid-template-columns:repeat(4,1fr);padding:7px 8px max(7px,env(safe-area-inset-bottom));box-shadow:0 -4px 16px #173e2d0b}
.bottom-nav a{text-decoration:none!important;color:#89928d!important;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:2px;font-size:9px;font-weight:600}
.bottom-nav a .ico{font-size:19px;line-height:21px}.bottom-nav a.active{color:var(--green)!important}
hr{border-color:#edf0e9!important}
@media(max-width:420px){.block-container{padding-left:11px!important;padding-right:11px!important}.page-title{font-size:23px}}
</style>
""",unsafe_allow_html=True)

@contextmanager
def db():
    DB.parent.mkdir(exist_ok=True)
    c=sqlite3.connect(DB);c.row_factory=sqlite3.Row
    try: yield c;c.commit()
    finally: c.close()

def init():
    with db() as c:
        c.executescript("""
        CREATE TABLE IF NOT EXISTS ingredients(id INTEGER PRIMARY KEY,name TEXT UNIQUE,amount TEXT,category TEXT);
        CREATE TABLE IF NOT EXISTS recipes(id INTEGER PRIMARY KEY,name TEXT UNIQUE,ingredients TEXT,minutes INTEGER,vegetarian INTEGER,instructions TEXT,source TEXT,image TEXT);
        CREATE TABLE IF NOT EXISTS favorites(recipe_id INTEGER PRIMARY KEY);
        CREATE TABLE IF NOT EXISTS staples(name TEXT PRIMARY KEY,enabled INTEGER);
        CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY,value TEXT);
        """)
        if not c.execute("SELECT 1 FROM recipes LIMIT 1").fetchone():
            rows=[
            ("Shakshuka mit Spinat",["Tomate","Paprika","Ei","Spinat","Zwiebel","Öl","Salz","Pfeffer"],18,1,"Zwiebel und Paprika in Öl anbraten. Tomaten und Spinat zugeben und kurz köcheln. Mulden formen, Eier hineingeben und zugedeckt stocken lassen. Würzen."),
            ("Gemüse-Pasta",["Nudeln","Tomate","Zucchini","Paprika","Zwiebel","Öl","Salz"],22,1,"Nudeln kochen. Gemüse klein schneiden und in Öl anbraten. Mit Nudelwasser cremig rühren und mit Nudeln mischen."),
            ("Brotauflauf gegen Reste",["Brot","Ei","Milch","Käse","Tomate","Salz","Pfeffer"],30,1,"Brot würfeln und in eine Auflaufform geben. Eier mit Milch verquirlen, darüber gießen, Käse darauf und bei 180 °C backen."),
            ("Spinat-Feta-Omelett",["Ei","Spinat","Feta","Öl","Salz"],12,1,"Spinat zusammenfallen lassen. Eier verquirlen, stocken lassen und Feta darüber bröseln."),
            ("Tomaten-Paprika-Suppe",["Tomate","Paprika","Zwiebel","Knoblauch","Öl","Salz"],20,1,"Gemüse anschwitzen, mit Wasser aufgießen, weich kochen, pürieren und abschmecken."),
            ("Schneller Gemüse-Reis",["Reis","Paprika","Erbsen","Karotte","Ei","Öl","Sojasauce"],15,1,"Reis kochen. Gemüse anbraten, Reis dazugeben, Ei unterrühren und würzen.")]
            c.executemany("INSERT INTO recipes(name,ingredients,minutes,vegetarian,instructions,source,image) VALUES(?,?,?,?,?,'Resteküche','')",[(n,json.dumps(i,ensure_ascii=False),m,v,t) for n,i,m,v,t in rows])
        for s in ["Salz","Öl","Zucker","Pfeffer","Mehl","Essig","Gewürze"]:
            c.execute("INSERT OR IGNORE INTO staples VALUES(?,?)",(s,int(s in ["Salz","Öl","Zucker"])))
init()

def ingredients():
    with db() as c:return [dict(r) for r in c.execute("SELECT * FROM ingredients ORDER BY id DESC")]
def add_ing(n,a,cat):
    with db() as c:c.execute("INSERT OR IGNORE INTO ingredients(name,amount,category) VALUES(?,?,?)",(n.strip(),a,cat))
def get_staples():
    with db() as c:return [r["name"] for r in c.execute("SELECT name FROM staples WHERE enabled=1")]
def get_recipes():
    with db() as c: rows=c.execute("SELECT r.*,f.recipe_id IS NOT NULL fav FROM recipes r LEFT JOIN favorites f ON r.id=f.recipe_id ORDER BY r.id").fetchall()
    return [{**dict(r),"ingredients":json.loads(r["ingredients"])} for r in rows]
def favorite(rid,on):
    with db() as c:
        if on:c.execute("INSERT OR IGNORE INTO favorites VALUES(?)",(rid,))
        else:c.execute("DELETE FROM favorites WHERE recipe_id=?",(rid,))
def classify(im):
    mf=MODEL/"keras_model.h5";lf=MODEL/"labels.txt"
    if not mf.exists() or not lf.exists():return None,None,"Bitte keras_model.h5 und labels.txt im Ordner models ablegen."
    try:
        import tensorflow as tf
        model=tf.keras.models.load_model(mf,compile=False)
        labels=[re.sub(r"^\d+\s+","",x.strip()) for x in lf.read_text(encoding="utf-8").splitlines() if x.strip()]
        arr=np.asarray(im.convert("RGB").resize(TM_SIZE),dtype=np.float32)/127.5-1
        pred=model.predict(np.expand_dims(arr,0),verbose=0)[0];idx=int(np.argmax(pred))
        return labels[idx],float(pred[idx]),None
    except Exception as e:return None,None,str(e)
def online_search(ing):
    try:
        meals=requests.get(API+"/filter.php",params={"i":ing},timeout=5).json().get("meals") or []
        result=[]
        for m in meals[:5]:
            ds=requests.get(API+"/lookup.php",params={"i":m["idMeal"]},timeout=5).json().get("meals") or []
            if not ds:continue
            x=ds[0];items=[(x.get(f"strIngredient{i}") or "").strip() for i in range(1,21)];items=[v for v in items if v]
            result.append((x["strMeal"],items,None,0,x.get("strInstructions",""),x.get("strSource") or "TheMealDB",x.get("strMealThumb") or ""))
        return result
    except requests.RequestException:return []
def norm(s):return str(s).strip().casefold()
def score(r,have,staple):
    missing=[x for x in r["ingredients"] if norm(x) not in have and norm(x) not in staple]
    return len(missing),missing

try:page=st.query_params.get("seite","Start")
except Exception:page="Start"
if page not in ["Start","Zutaten","Favoriten","Profil"]:page="Start"
st.markdown('<div class="brand">Resteküche</div>',unsafe_allow_html=True)

if page=="Start":
    st.markdown('<div class="page-title" style="text-align:center">Was ist noch da?</div><div class="sub" style="text-align:center">Fotografiere deine Zutaten und lasse dir passende Rezepte vorschlagen.</div>',unsafe_allow_html=True)
    st.markdown('<div class="hero"><div class="cam">📷</div><div><strong>Zutaten fotografieren</strong><small>Ein Foto pro Zutat aufnehmen</small></div></div>',unsafe_allow_html=True)
    cam=st.camera_input("Zutat fotografieren",label_visibility="collapsed")
    files=st.file_uploader("Oder Foto auswählen",type=["jpg","jpeg","png","webp"],accept_multiple_files=True,label_visibility="collapsed")
    pics=[]
    if cam is not None:pics.append(Image.open(cam))
    for f in files or []:pics.append(Image.open(f))
    if pics and st.button("Zutaten erkennen",use_container_width=True):
        st.session_state.predictions=[]
        for im in pics:
            name,conf,err=classify(im)
            if err:st.error(err);break
            st.session_state.predictions.append((name,conf))
    for i,(name,conf) in enumerate(st.session_state.get("predictions",[])):
        with st.container(border=True):
            st.markdown(f"**{name}** · {conf:.0%} Sicherheit")
            a,b=st.columns(2)
            amount=a.selectbox("Menge",["Menge offen","1 Stück","2 Stück","3 Stück","4 Stück","ca. 50 g","ca. 100 g","ca. 250 g","1 Packung"],key=f"amt{i}")
            cat=b.selectbox("Bereich",["Gemüse","Obst","Kühlregal","Vorrat","Sonstiges"],key=f"cat{i}")
            if st.button("＋ Übernehmen",key=f"take{i}"):add_ing(name,amount,cat);st.success("Zutat gespeichert.")
    st.caption("Eine Zutat pro Bild. Die Menge bitte bestätigen – das Modell kann sie nicht zuverlässig schätzen.")
    current=ingredients()
    st.markdown('<div class="section-title">Erkannte Zutaten</div>',unsafe_allow_html=True)
    st.markdown("".join(f"<span class='chip'>{x['name']} · {x['amount']}</span>" for x in current[:8]) or "Noch keine Zutaten hinzugefügt.",unsafe_allow_html=True)
    st.markdown('<div class="section-title">Rezeptvorschlag</div>',unsafe_allow_html=True)
    c1,c2=st.columns(2)
    time=c1.selectbox("Zeit",["Beliebig","Unter 20 Min.","Unter 30 Min.","Unter 45 Min."])
    veg=c2.toggle("Vegetarisch",False)
    if st.toggle("Rezepte aus dem Internet einbeziehen",False) and current:
        with st.spinner("Suche Rezepte …"):
            found=[]
            for x in current[:3]:found+=online_search(x["name"])
            with db() as c:
                for n,ings,m,v,ins,src,img in found:
                    c.execute("INSERT OR IGNORE INTO recipes(name,ingredients,minutes,vegetarian,instructions,source,image) VALUES(?,?,?,?,?,?,?)",(n,json.dumps(ings,ensure_ascii=False),m,v,ins,src,img))
    have={norm(x["name"]) for x in current};staple={norm(x) for x in get_staples()}
    limit={"Unter 20 Min.":20,"Unter 30 Min.":30,"Unter 45 Min.":45}.get(time,999)
    ranked=[]
    for r in get_recipes():
        if veg and not r["vegetarian"]:continue
        if r["minutes"] and r["minutes"]>limit:continue
        n,missing=score(r,have,staple);ranked.append((n,r,missing))
    ranked.sort(key=lambda x:(x[0],x[1]["minutes"] or 999))
    exact=[x for x in ranked if x[0]==0];shown=exact if exact else ranked
    if not exact and shown:st.markdown('<div class="missing">Keine vollständigen Treffer – Vorschläge mit möglichst wenigen zusätzlichen Zutaten.</div>',unsafe_allow_html=True)
    if not shown:st.info("Keine passenden Rezepte gefunden. Passe deine Filter an.")
    for missing,r,extra in shown[:5]:
        with st.container(border=True):
            a,b=st.columns([1.2,2])
            with a:
                if r["image"]:st.image(r["image"],use_container_width=True)
                else:st.markdown("<div style='height:78px;background:#edf2e9;border-radius:10px;display:grid;place-items:center;font-size:31px'>🍳</div>",unsafe_allow_html=True)
            with b:
                st.markdown(f"<div class='recipe-name'>{r['name']}</div><div class='meta'>◷ {r['minutes'] or '—'} Min. · passt zu {len(r['ingredients'])-missing}/{len(r['ingredients'])} Zutaten</div>",unsafe_allow_html=True)
                if extra:st.markdown("<div class='missing'>Fehlt nur: "+", ".join(extra)+"</div>",unsafe_allow_html=True)
                else:st.caption("✓ Alle Zutaten vorhanden")
                if st.button("Rezept ansehen  ›",key=f"view{r['id']}"):st.session_state.open_recipe=r["id"]
            if st.session_state.get("open_recipe")==r["id"]:
                with st.expander("Zubereitung",expanded=True):
                    st.write(r["instructions"]);st.write("**Zutaten:** "+", ".join(r["ingredients"]))
                    if r["source"].startswith("http"):st.link_button("Originalrezept öffnen",r["source"])
            if st.button("♥" if r["fav"] else "♡",key=f"heart{r['id']}"):favorite(r["id"],not bool(r["fav"]));st.rerun()

elif page=="Zutaten":
    st.markdown('<div class="page-title">Meine Zutaten</div><div class="sub">Behalte den Überblick über deine Zutaten.</div>',unsafe_allow_html=True)
    q=st.text_input("⌕ Zutat suchen",placeholder="Zutat suchen")
    cat=st.radio("Bereich",["Alle","Gemüse","Obst","Kühlregal","Vorrat"],horizontal=True,label_visibility="collapsed")
    for x in ingredients():
        if q and q.casefold() not in x["name"].casefold():continue
        if cat!="Alle" and cat!=x["category"]:continue
        with st.container(border=True):
            a,b,c=st.columns([2,1.3,.5]);a.markdown(f"**{x['name']}**");a.caption(x["category"]);b.caption(x["amount"])
            if c.button("✎",key=f"edit{x['id']}"):st.session_state.edit=x["id"]
            if c.button("▣",key=f"delete{x['id']}"):
                with db() as d:d.execute("DELETE FROM ingredients WHERE id=?",(x["id"],))
                st.rerun()
        if st.session_state.get("edit")==x["id"]:
            with st.form(f"editform{x['id']}"):
                amt=st.text_input("Menge",x["amount"]);category=st.selectbox("Bereich",["Gemüse","Obst","Kühlregal","Vorrat","Sonstiges"])
                if st.form_submit_button("Speichern"):
                    with db() as d:d.execute("UPDATE ingredients SET amount=?,category=? WHERE id=?",(amt,category,x["id"]))
                    st.session_state.pop("edit",None);st.rerun()
    with st.form("new",clear_on_submit=True):
        n=st.text_input("Zutat hinzufügen",placeholder="z. B. Karotte");amt=st.text_input("Menge", "Menge offen")
        category=st.selectbox("Bereich",["Gemüse","Obst","Kühlregal","Vorrat","Sonstiges"])
        if st.form_submit_button("＋ Zutat hinzufügen"):
            if n.strip():add_ing(n,amt,category);st.rerun()
    st.markdown('<div class="section-title">Immer vorrätig</div>',unsafe_allow_html=True)
    st.caption("Diese Zutaten gelten bei der Rezeptsuche als vorhanden.")
    for s in ["Salz","Öl","Zucker","Pfeffer","Mehl","Essig","Gewürze"]:
        on=st.toggle(s,value=s in get_staples(),key=f"staple{s}")
        with db() as d:d.execute("UPDATE staples SET enabled=? WHERE name=?",(int(on),s))

elif page=="Favoriten":
    st.markdown('<div class="page-title">Meine Favoriten</div><div class="sub">Deine liebsten Rezepte auf einen Blick.</div>',unsafe_allow_html=True)
    favs=[r for r in get_recipes() if r["fav"]]
    if not favs:st.info("Noch keine Favoriten. Speichere Rezepte mit dem Herzsymbol.")
    for r in favs:
        with st.container(border=True):
            a,b=st.columns([1.2,2])
            with a:
                if r["image"]:st.image(r["image"],use_container_width=True)
                else:st.markdown("<div style='height:82px;background:#edf2e9;border-radius:10px;display:grid;place-items:center;font-size:30px'>🍲</div>",unsafe_allow_html=True)
            with b:
                st.markdown(f"<div class='recipe-name'>{r['name']}</div><div class='meta'>◷ {r['minutes'] or '—'} Min.</div>",unsafe_allow_html=True)
                if st.button("Rezept ansehen",key=f"fview{r['id']}"):st.session_state.favopen=r["id"]
                if st.button("♥ Entfernen",key=f"fdel{r['id']}"):favorite(r["id"],False);st.rerun()
            if st.session_state.get("favopen")==r["id"]:st.write(r["instructions"]);st.write(", ".join(r["ingredients"]))

else:
    st.markdown('<div class="page-title">Profil & Einstellungen</div><div class="sub">Verwalte deine Einstellungen und Präferenzen.</div>',unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown("### 👤 Hallo!")
        st.caption("Gemeinsam retten wir Lebensmittel.")
    for title,desc in [("♧ Ernährungsweise","Vegetarische Rezeptvorschläge"),("♡ Unverträglichkeiten","Einstellungen für Unverträglichkeiten"),("▣ Immer vorrätige Zutaten","Verwalte deine Vorratszutaten im Bereich Zutaten"),("◷ Standard-Portionen","Portionen für Rezeptvorschläge"),("✧ KI-Zutaten-Erkennung","Teachable Machine – eine Zutat pro Bild"),("♙ Datenschutz & Kamera","Kamera- und Datenhinweise")]:
        with st.expander(title):st.write(desc)
    with st.container(border=True):
        st.markdown("**Dein Beitrag**");st.markdown("<div style='font-size:25px'>🌱</div>",unsafe_allow_html=True)
        st.markdown(f"**{len(ingredients())} Zutaten erfasst**");st.caption("Danke, dass du Lebensmittel rettest.")

nav=[("Start","⌂"),("Zutaten","♜"),("Favoriten","♡"),("Profil","♙")]
html=''.join(f'<a class="{"active" if page==n else ""}" href="?seite={n}"><span class="ico">{ico}</span><span>{n}</span></a>' for n,ico in nav)
st.markdown('<div class="bottom-nav">'+html+'</div>',unsafe_allow_html=True)
