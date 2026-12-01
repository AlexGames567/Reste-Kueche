import os
import io
import re
import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import requests
import streamlit as st
from PIL import Image

APP_DIR = Path(__file__).parent
MODEL_DIR = APP_DIR / "models"
DB_PATH = APP_DIR / "data" / "recipes.json"
TM_IMAGE_SIZE = (224, 224)
THEMEALDB = "https://www.themealdb.com/api/json/v1/1"

st.set_page_config(page_title="Resteküche", page_icon="🥬", layout="centered",
                   initial_sidebar_state="collapsed")

# Mobile-first styling inspired by the supplied four-screen design.
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Playfair+Display:wght@600;700&display=swap');
:root { --forest:#174d3c; --green:#1f6049; --orange:#f47732; --cream:#fbfaf5; --muted:#758078; }
html, body, [data-testid="stAppViewContainer"] { background:var(--cream); color:#193d31; font-family:'DM Sans',sans-serif; }
[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stSidebar"], footer {display:none!important;}
.block-container {max-width:560px!important; padding:1.0rem .9rem 5.2rem!important;}
h1,h2,h3 {color:var(--forest)!important; font-family:'Playfair Display',serif!important; letter-spacing:-.3px;}
h1 {font-size:1.55rem!important; text-align:center; margin:.1rem 0 .1rem!important;}
h2 {font-size:1.35rem!important;}
p, label, .stCaption {font-family:'DM Sans',sans-serif;}
.brand {text-align:center; color:var(--forest); font-family:'Playfair Display',serif; font-weight:700; font-size:1.08rem; margin:.1rem 0 .65rem;}
.tagline {text-align:center; color:#718078; font-size:.82rem; margin-bottom:1rem;}
.hero {background:linear-gradient(130deg,#174d3c,#276d51);color:white;padding:1.1rem;border-radius:20px;margin:.7rem 0 1rem;}
.hero h3 {color:white!important;margin:0 0 .25rem!important;font-size:1.15rem!important;}
.hero p {color:#e5eee8;margin:0;font-size:.82rem;}
div.stButton>button, div.stFormSubmitButton>button {border:0;border-radius:14px;background:var(--orange);color:white;font-weight:700;min-height:2.7rem;width:100%;}
div.stButton>button:hover, div.stFormSubmitButton>button:hover {background:#e76524;color:white;border:0;}
.stTextInput input,.stNumberInput input,.stSelectbox div[data-baseweb="select"],.stTextArea textarea {border-radius:13px!important;background:white!important;}
div[data-testid="stFileUploader"] section {border:1.5px dashed #b6c8bd;border-radius:16px;background:#fff;}
.ingredient {background:white;border:1px solid #edf0e9;border-radius:15px;padding:.7rem .8rem;margin:.35rem 0;}
.recipe {background:white;border:1px solid #edf0e9;border-radius:17px;padding:.8rem;margin:.5rem 0;}
.smallmuted {color:#7a867f;font-size:.78rem;}
.pill {display:inline-block;background:#eaf1eb;color:#24513e;border-radius:20px;padding:.28rem .6rem;font-size:.72rem;margin:.12rem;}
hr {border-color:#e9eee8!important;}
[data-testid="stRadio"] > div {gap:.35rem;}
[data-testid="stRadio"] label {background:white;border:1px solid #e8eee8;border-radius:12px;padding:.45rem .7rem;}
[data-testid="stRadio"] label p {font-size:.82rem;font-weight:600;}
[data-testid="stMetric"] {background:white;border-radius:14px;padding:.65rem;}
@media(max-width:480px){.block-container{padding-left:.72rem!important;padding-right:.72rem!important}.hero{padding:1rem}}
</style>
""", unsafe_allow_html=True)

def load_db():
    if DB_PATH.exists():
        return json.loads(DB_PATH.read_text(encoding="utf-8"))
    return []

def save_db(data):
    DB_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

def load_labels(path: Path):
    labels_file = path / "labels.txt"
    if not labels_file.exists():
        raise FileNotFoundError("models/labels.txt fehlt.")
    labels = []
    for line in labels_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            # Teachable Machine labels may be '0 Tomate' or just 'Tomate'.
            labels.append(re.sub(r"^\d+\s+", "", line))
    return labels

@st.cache_resource(show_spinner=False)
def load_tm_model(model_path: str):
    # TensorFlow 2.12 / Keras 2.12 loads the classic Teachable-Machine Keras H5 export.
    import tensorflow as tf
    return tf.keras.models.load_model(model_path, compile=False)

def predict_ingredient(image: Image.Image):
    model_path = MODEL_DIR / "keras_model.h5"
    if not model_path.exists():
        return None, None, "Kein Modell gefunden. Lege keras_model.h5 und labels.txt in den Ordner models/."
    try:
        labels = load_labels(MODEL_DIR)
        model = load_tm_model(str(model_path))
        img = image.convert("RGB").resize(TM_IMAGE_SIZE)
        arr = np.asarray(img, dtype=np.float32)
        # Standard preprocessing for Teachable Machine image models.
        arr = (arr / 127.5) - 1.0
        pred = model.predict(np.expand_dims(arr, axis=0), verbose=0)[0]
        idx = int(np.argmax(pred))
        label = labels[idx] if idx < len(labels) else f"Klasse {idx}"
        return label, float(pred[idx]), None
    except Exception as exc:
        return None, None, f"Modell konnte nicht geladen werden: {exc}"

def norm(s):
    return str(s).strip().casefold()

def get_ingredient_names():
    return sorted({x for r in load_db() for x in r.get("ingredients", [])})

def recipe_matches(recipe, available, staples):
    needed = {norm(x) for x in recipe.get("ingredients", [])}
    have = {norm(x) for x in available} | {norm(x) for x in staples}
    missing = needed - have
    return len(missing), missing

def search_mealdb(ingredient, timeout=5):
    """Optional live source. Returns recipe details, safely falling back if offline."""
    try:
        response = requests.get(f"{THEMEALDB}/filter.php", params={"i": ingredient}, timeout=timeout)
        response.raise_for_status()
        meals = response.json().get("meals") or []
        found = []
        for meal in meals[:8]:
            detail = requests.get(f"{THEMEALDB}/lookup.php", params={"i": meal["idMeal"]}, timeout=timeout)
            detail.raise_for_status()
            item = (detail.json().get("meals") or [None])[0]
            if not item:
                continue
            ingredients = []
            for n in range(1, 21):
                val = (item.get(f"strIngredient{n}") or "").strip()
                if val:
                    ingredients.append(val)
            found.append({
                "name": item.get("strMeal", "Rezept"),
                "ingredients": ingredients,
                "minutes": None,
                "vegetarian": False,
                "instructions": item.get("strInstructions", ""),
                "image": item.get("strMealThumb", ""),
                "source": item.get("strSource") or item.get("strYoutube") or "TheMealDB"
            })
        return found
    except requests.RequestException:
        return []

def seed_recipes():
    return [
      {"name":"Shakshuka mit Spinat","ingredients":["Tomate","Paprika","Ei","Spinat","Zwiebel","Öl","Salz","Pfeffer"],"minutes":18,"vegetarian":True,"instructions":"Zwiebel und Paprika in Öl anbraten. Tomaten und Spinat zugeben und kurz köcheln. Mulden formen, Eier hineingeben und zugedeckt stocken lassen. Würzen.","image":"","source":"Resteküche"},
      {"name":"Gemüse-Pasta","ingredients":["Nudeln","Tomate","Zucchini","Paprika","Zwiebel","Öl","Salz"],"minutes":22,"vegetarian":True,"instructions":"Nudeln kochen. Gemüse klein schneiden und in Öl anbraten. Mit etwas Nudelwasser cremig rühren und mit den Nudeln mischen.","image":"","source":"Resteküche"},
      {"name":"Brotauflauf gegen Reste","ingredients":["Brot","Ei","Milch","Käse","Tomate","Salz","Pfeffer"],"minutes":30,"vegetarian":True,"instructions":"Brot würfeln und mit Gemüse in eine Auflaufform geben. Eier mit Milch verquirlen, würzen, darüber gießen und mit Käse bestreuen. Bei 180 °C ca. 20 Minuten backen.","image":"","source":"Resteküche"},
      {"name":"Spinat-Feta-Omelett","ingredients":["Ei","Spinat","Feta","Öl","Salz"],"minutes":12,"vegetarian":True,"instructions":"Spinat kurz in einer Pfanne zusammenfallen lassen. Eier verquirlen, dazugeben und stocken lassen. Feta darüber bröseln.","image":"","source":"Resteküche"},
      {"name":"Tomaten-Paprika-Suppe","ingredients":["Tomate","Paprika","Zwiebel","Knoblauch","Öl","Salz"],"minutes":20,"vegetarian":True,"instructions":"Gemüse würfeln, in Öl anschwitzen, mit Wasser aufgießen und weich kochen. Fein pürieren und abschmecken.","image":"","source":"Resteküche"},
      {"name":"Schneller Gemüse-Reis","ingredients":["Reis","Paprika","Erbsen","Karotte","Ei","Öl","Sojasauce"],"minutes":15,"vegetarian":True,"instructions":"Reis kochen. Gemüse anbraten, Reis dazugeben und kräftig braten. Ei unterrühren und mit Sojasauce abschmecken.","image":"","source":"Resteküche"}
    ]

if not DB_PATH.exists():
    save_db(seed_recipes())

if "ingredients" not in st.session_state:
    st.session_state.ingredients = [
        {"name":"Tomate","amount":"3 Stück","category":"Gemüse"},
        {"name":"Paprika","amount":"1 Stück","category":"Gemüse"},
        {"name":"Ei","amount":"4 Stück","category":"Kühlregal"},
        {"name":"Spinat","amount":"ca. 100 g","category":"Gemüse"},
        {"name":"Feta","amount":"1 Packung","category":"Kühlregal"},
    ]
if "always" not in st.session_state:
    st.session_state.always = ["Salz", "Öl", "Zucker"]
if "favorites" not in st.session_state:
    st.session_state.favorites = set()
if "detected" not in st.session_state:
    st.session_state.detected = []

def add_ingredient(name, amount="Menge offen", category="Sonstiges"):
    name = str(name).strip()
    if name and not any(norm(x["name"]) == norm(name) for x in st.session_state.ingredients):
        st.session_state.ingredients.append({"name":name,"amount":amount,"category":category})

def header():
    st.markdown('<div class="brand">🥬 Resteküche</div>', unsafe_allow_html=True)

header()
page = st.radio("Navigation", ["Start", "Zutaten", "Favoriten", "Profil"], horizontal=True, label_visibility="collapsed")
st.markdown("---")

if page == "Start":
    st.markdown("<h1>Was ist noch da?</h1><div class='tagline'>Fotografiere deine Zutaten und lasse dir passende Rezepte vorschlagen.</div>", unsafe_allow_html=True)
    st.markdown('<div class="hero"><h3>📷 Zutaten fotografieren</h3><p>Ein Bild pro Zutat – die KI erkennt jeweils eine Klasse aus deinem trainierten Modell.</p></div>', unsafe_allow_html=True)
    camera = st.camera_input("Zutat mit der Kamera aufnehmen")
    uploads = st.file_uploader("Oder Bilder auswählen (ein Bild je Zutat)", type=["jpg","jpeg","png","webp"], accept_multiple_files=True)
    images = []
    if camera is not None:
        images.append(("Kamera", Image.open(camera)))
    for f in uploads or []:
        images.append((f.name, Image.open(f)))
    if images:
        if st.button("Bilder mit KI erkennen", use_container_width=True):
            st.session_state.detected = []
            for name, img in images:
                label, confidence, error = predict_ingredient(img)
                if error:
                    st.error(error)
                    break
                st.session_state.detected.append({"name":label,"confidence":confidence,"file":name})
    if st.session_state.detected:
        st.subheader("Erkannte Zutaten")
        for i, item in enumerate(st.session_state.detected):
            st.markdown(f"**{item['name']}** · {item['confidence']:.0%} Sicherheit · {item['file']}")
            c1,c2 = st.columns([1,1])
            with c1:
                amount = st.selectbox("Menge", ["Menge offen","1 Stück","2 Stück","3 Stück","4 Stück","5+ Stück","ca. 50 g","ca. 100 g","ca. 250 g","1 Packung"], key=f"amt_{i}")
            with c2:
                category = st.selectbox("Bereich", ["Gemüse","Obst","Kühlregal","Vorrat","Sonstiges"], key=f"cat_{i}")
            if st.button(f"{item['name']} übernehmen", key=f"add_{i}"):
                add_ingredient(item["name"], amount, category)
                st.success("Zutat zur Liste hinzugefügt.")
    st.caption("Hinweis: Das Teachable-Machine-Modell erkennt nur die Zutat. Die Menge wird deshalb nicht zuverlässig aus dem Bild abgeleitet – bitte hier bestätigen.")
    st.subheader("Deine Zutaten")
    if st.session_state.ingredients:
        st.write(" · ".join(f"{x['name']} ({x['amount']})" for x in st.session_state.ingredients))
    else:
        st.info("Füge zuerst Zutaten hinzu.")
    st.subheader("Rezeptvorschläge")
    available = [x["name"] for x in st.session_state.ingredients]
    recipes = load_db()
    # Optional online search based on each available ingredient.
    if st.toggle("Auch Rezepte aus dem Internet suchen", value=False):
        with st.spinner("Suche bei TheMealDB …"):
            online = []
            for ing in available[:3]:
                online.extend(search_mealdb(ing))
            known = {norm(r["name"]) for r in recipes}
            recipes += [r for r in online if norm(r["name"]) not in known]
    max_time = st.select_slider("Wie viel Zeit hast du?", options=["Beliebig","15 Min.","20 Min.","30 Min.","45 Min."], value="Beliebig")
    vegetarian = st.toggle("Vegetarisch", value=False)
    minimal = st.toggle("Wenig Abwasch", value=False)
    time_limit = int(max_time.split()[0]) if max_time != "Beliebig" else 999
    scored = []
    for r in recipes:
        missing_count, missing = recipe_matches(r, available, st.session_state.always)
        if vegetarian and not r.get("vegetarian", False):
            continue
        if r.get("minutes") and r["minutes"] > time_limit:
            continue
        if minimal and len(r.get("ingredients", [])) > 8:
            continue
        scored.append((missing_count, r, missing))
    scored.sort(key=lambda x:(x[0], x[1].get("minutes") or 999))
    exact = [x for x in scored if x[0] == 0]
    shown = exact if exact else scored
    if not shown:
        st.info("Keine passenden Rezepte gefunden. Passe deine Filter an oder ergänze Zutaten.")
    else:
        if not exact:
            st.info("Noch kein vollständiger Treffer – hier sind Rezepte mit möglichst wenigen zusätzlichen Zutaten.")
        for missing_count, r, missing in shown[:6]:
            st.markdown('<div class="recipe">', unsafe_allow_html=True)
            title_col, heart_col = st.columns([5, 1])
            title_col.markdown(f"**{r['name']}**")
            is_fav = r["name"] in st.session_state.favorites
            if heart_col.button("❤️" if is_fav else "♡", key=f"fav_{r['name']}"):
                if is_fav: st.session_state.favorites.discard(r["name"])
                else: st.session_state.favorites.add(r["name"])
                st.rerun()
            st.caption(f"⏱ {str(r.get('minutes') or '—')} Min. · {len(r.get('ingredients', []))} Zutaten · {r.get('source','Rezeptdatenbank')}")
            if missing_count:
                st.markdown("**Fehlt noch:** " + ", ".join(sorted(missing)))
            else:
                st.markdown("✅ Alles vorhanden")
            with st.expander("Rezept ansehen"):
                st.write(r.get("instructions","Keine Anleitung hinterlegt."))
                st.write("**Zutaten:** " + ", ".join(r.get("ingredients", [])))
                if r.get("source","").startswith("http"):
                    st.link_button("Originalrezept öffnen", r["source"])
            st.markdown('</div>', unsafe_allow_html=True)

elif page == "Zutaten":
    st.title("Meine Zutaten")
    st.caption("Behalte den Überblick über deine Zutaten.")
    query = st.text_input("🔎 Zutat suchen", placeholder="z. B. Tomate")
    category = st.radio("Bereich", ["Alle","Gemüse","Obst","Kühlregal","Vorrat","Sonstiges"], horizontal=True)
    for idx, item in enumerate(list(st.session_state.ingredients)):
        if query and query.casefold() not in item["name"].casefold(): continue
        if category != "Alle" and item.get("category") != category: continue
        with st.container(border=True):
            c1,c2,c3 = st.columns([2.2,1.3,.5])
            c1.markdown(f"**{item['name']}**")
            c1.caption(item.get("category",""))
            c2.caption(item["amount"])
            if c3.button("🗑", key=f"del_{idx}"):
                st.session_state.ingredients.pop(idx); st.rerun()
    st.subheader("Zutat hinzufügen")
    with st.form("add_form", clear_on_submit=True):
        name = st.text_input("Zutat")
        amount = st.text_input("Menge", value="Menge offen")
        cat = st.selectbox("Bereich", ["Gemüse","Obst","Kühlregal","Vorrat","Sonstiges"])
        if st.form_submit_button("＋ Zutat hinzufügen"):
            if name.strip():
                add_ingredient(name, amount, cat); st.success("Hinzugefügt."); st.rerun()
            else: st.warning("Bitte einen Namen eingeben.")
    st.divider()
    st.subheader("Immer vorrätig")
    st.caption("Diese Zutaten gelten bei der Rezeptsuche als vorhanden.")
    staples = ["Salz","Öl","Zucker","Pfeffer","Mehl","Essig","Gewürze"]
    for staple in staples:
        checked = staple in st.session_state.always
        if st.checkbox(staple, value=checked, key=f"staple_{staple}"):
            if staple not in st.session_state.always: st.session_state.always.append(staple)
        elif staple in st.session_state.always:
            st.session_state.always.remove(staple)

elif page == "Favoriten":
    st.title("Meine Favoriten")
    st.caption("Deine liebsten Rezepte auf einen Blick.")
    recipes = load_db()
    favorites = [r for r in recipes if r["name"] in st.session_state.favorites]
    if not favorites:
        st.info("Noch keine Favoriten. Speichere Rezepte über das Herz in der Rezeptliste.")
    for r in favorites:
        with st.container(border=True):
            st.markdown(f"**❤️ {r['name']}**")
            st.caption(f"⏱ {r.get('minutes','—')} Min.")
            with st.expander("Rezept ansehen"):
                st.write(r.get("instructions",""))
                st.write(", ".join(r.get("ingredients",[])))

else:
    st.title("Profil & Einstellungen")
    st.caption("Verwalte deine Einstellungen und Präferenzen.")
    st.markdown("### 🥬 Hallo!")
    st.write("Gemeinsam retten wir Lebensmittel.")
    st.markdown("### KI-Zutaten-Erkennung")
    st.write("Modelltyp: Teachable Machine – Bildklassifikation, eine Zutat pro Bild.")
    st.write("Modellstatus: " + ("bereit" if (MODEL_DIR / "keras_model.h5").exists() and (MODEL_DIR / "labels.txt").exists() else "Modell-Dateien fehlen"))
    st.markdown("### Daten & Datenschutz")
    st.write("Deine Zutatenliste und die lokale Rezeptdatenbank liegen in dieser App-Instanz. Für die optionale Online-Suche werden Zutatenbegriffe an TheMealDB übermittelt.")
    st.markdown("### Dein Beitrag")
    total = len(st.session_state.ingredients)
    st.metric("Zutaten aktuell erfasst", total)
    st.success("Jede verwendete Restzutat hilft, Lebensmittelverschwendung zu vermeiden. 🌱")

st.markdown("<div style='text-align:center;color:#8b978f;font-size:.7rem;padding-top:1rem'>Resteküche · Weniger wegwerfen, lecker kochen 🌱</div>", unsafe_allow_html=True)
