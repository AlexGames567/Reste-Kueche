import json
import re
import sqlite3
from pathlib import Path
from contextlib import contextmanager

import numpy as np
import requests
import streamlit as st
from PIL import Image


# ============================================================
# GRUNDEINSTELLUNGEN
# ============================================================

ROOT = Path(__file__).parent
DB = ROOT / "data" / "restekueche.sqlite3"
MODEL = ROOT / "models"

TM_SIZE = (224, 224)
API = "https://www.themealdb.com/api/json/v1/1"

DEFAULT_MODEL = "keras"

RECIPE_IMAGES = {
    "Shakshuka mit Spinat": "https://images.unsplash.com/photo-1590412200988-a436970781fa?auto=format&fit=crop&w=800&q=80",
    "Gemüse-Pasta": "https://images.unsplash.com/photo-1621996346565-e3dbc646d9a9?auto=format&fit=crop&w=800&q=80",
    "Brotauflauf gegen Reste": "https://images.unsplash.com/photo-1509440159596-0249088772ff?auto=format&fit=crop&w=800&q=80",
    "Spinat-Feta-Omelett": "https://images.unsplash.com/photo-1510693206972-df098062cb71?auto=format&fit=crop&w=800&q=80",
    "Tomaten-Paprika-Suppe": "https://images.unsplash.com/photo-1547592166-23ac45744acd?auto=format&fit=crop&w=800&q=80",
    "Schneller Gemüse-Reis": "https://images.unsplash.com/photo-1603133872878-684f208fb84b?auto=format&fit=crop&w=800&q=80",
}

DEFAULT_RECIPE_IMG = (
    "https://images.unsplash.com/photo-1546069901-ba9599a7e63c"
    "?auto=format&fit=crop&w=800&q=80"
)


# ============================================================
# STREAMLIT-SEITENEINSTELLUNGEN
# ============================================================

st.set_page_config(
    page_title="Resteküche",
    page_icon="🥬",
    layout="centered",
    initial_sidebar_state="collapsed",
)


# ============================================================
# DESIGN
# ============================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@600;700&display=swap');

:root {
    --green: #174d3c;
    --orange: #f47732;
    --cream: #fbfaf5;
    --ink: #203d32;
    --muted: #5f6b64;
}

html, body,
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
[data-testid="stMarkdownContainer"],
p, span, label, div {
    color: var(--ink);
    font-family: 'DM Sans', sans-serif;
}

html, body,
[data-testid="stAppViewContainer"],
[data-testid="stMain"] {
    background: var(--cream) !important;
}

[data-testid="stHeader"],
[data-testid="stToolbar"],
[data-testid="stSidebar"],
footer,
[data-testid="stDecoration"],
#MainMenu {
    display: none !important;
}

.block-container {
    max-width: 480px !important;
    padding: 12px 13px 96px !important;
}

.brand {
    text-align: center;
    color: var(--green) !important;
    font: 700 17px 'Playfair Display', serif;
    margin: 3px 0 17px;
}

.page-title {
    font: 700 25px 'Playfair Display', serif;
    color: var(--green) !important;
    line-height: 1.15;
    margin: 0 0 4px;
}

.sub {
    font-size: 12px;
    color: var(--muted) !important;
    margin: 0 0 15px;
}

.section-title {
    font: 700 15px 'Playfair Display', serif;
    color: var(--green) !important;
    margin: 16px 0 8px;
}

.hero {
    display: flex;
    align-items: center;
    gap: 12px;
    background: var(--green);
    color: #ffffff !important;
    border-radius: 17px;
    padding: 13px;
    margin: 12px 0;
    min-height: 94px;
}

.hero * {
    color: #ffffff !important;
}

.cam {
    font-size: 23px;
    background: rgba(255,255,255,0.14);
    border: 1px solid rgba(255,255,255,0.28);
    border-radius: 50%;
    width: 43px;
    height: 43px;
    min-width: 43px;
    display: grid;
    place-items: center;
}

.hero strong {
    font: 700 17px 'Playfair Display', serif;
    display: block;
}

.hero small {
    font-size: 11px;
    color: #e3eee7 !important;
}

div[data-testid="stFileUploader"] section {
    background: #ffffff !important;
    border: 1px dashed #c9d4cc !important;
    border-radius: 14px;
}

div[data-testid="stFileUploader"] section * {
    color: var(--ink) !important;
}

div.stButton > button,
div.stFormSubmitButton > button {
    background: var(--orange) !important;
    color: #ffffff !important;
    border: 0 !important;
    border-radius: 12px !important;
    font-weight: 700 !important;
    min-height: 38px !important;
    font-size: 12px !important;
    width: 100% !important;
    white-space: nowrap !important;
}

div.stButton > button *,
div.stFormSubmitButton > button * {
    color: #ffffff !important;
}

div.stButton > button:hover,
div.stFormSubmitButton > button:hover {
    background: #e66a28 !important;
    color: #ffffff !important;
}

.stTextInput input,
.stTextInput input::placeholder,
[data-baseweb="select"] > div,
[data-baseweb="select"] span {
    color: var(--ink) !important;
}

.stTextInput input,
[data-baseweb="select"] > div {
    border-radius: 11px !important;
    background: #ffffff !important;
    font-size: 13px !important;
    border-color: #dce3dc !important;
}

[data-baseweb="popover"] div,
[data-baseweb="menu"] li {
    background: #ffffff !important;
    color: var(--ink) !important;
}

div[data-testid="stVerticalBlockBorderWrapper"] {
    background: #ffffff !important;
    border: 1px solid #e6ebe3 !important;
    border-radius: 15px;
    padding: 10px 11px;
    margin: 6px 0;
}

div[data-testid="stVerticalBlockBorderWrapper"] * {
    color: var(--ink);
}

[data-testid="stCaptionContainer"] p {
    font-size: 11px;
    color: var(--muted) !important;
}

/* Nur die bereits vorhandenen beiden Spalten im Rezeptvorschlag angleichen.
   Es werden keine zusätzlichen Container oder Rahmen erzeugt. */
div[data-testid="stHorizontalBlock"]:has([data-testid="stSelectbox"]):has([data-testid="stToggle"]) {
    align-items: stretch !important;
}
div[data-testid="stHorizontalBlock"]:has([data-testid="stSelectbox"]):has([data-testid="stToggle"]) > div[data-testid="column"] {
    display: flex !important;
    align-self: stretch !important;
}
div[data-testid="stHorizontalBlock"]:has([data-testid="stSelectbox"]):has([data-testid="stToggle"]) > div[data-testid="column"] > div {
    display: flex !important;
    flex: 1 1 auto !important;
    flex-direction: column !important;
    min-height: 100% !important;
}

/* Streamlit-Toggle: kontrastreicher AUS-Zustand (BaseWeb/Streamlit-DOM) */
[data-testid="stToggle"] [role="switch"],
[data-testid="stToggle"] button[role="switch"],
[data-testid="stToggle"] [data-baseweb="switch"] {
    min-width: 46px !important;
    width: 46px !important;
    height: 26px !important;
    background: #46524a !important;
    background-color: #46524a !important;
    border: 2px solid #26332b !important;
    opacity: 1 !important;
    box-shadow: inset 0 0 0 1px rgba(0,0,0,.25) !important;
}
[data-testid="stToggle"] [role="switch"][aria-checked="false"],
[data-testid="stToggle"] button[role="switch"][aria-checked="false"] {
    background: #46524a !important;
    background-color: #46524a !important;
    border: 2px solid #26332b !important;
    opacity: 1 !important;
}
[data-testid="stToggle"] [role="switch"][aria-checked="true"],
[data-testid="stToggle"] button[role="switch"][aria-checked="true"] {
    background: #174d3c !important;
    background-color: #174d3c !important;
    border: 2px solid #174d3c !important;
}
[data-testid="stToggle"] [role="switch"] > div,
[data-testid="stToggle"] button[role="switch"] > div {
    background: #ffffff !important;
    border: 1px solid #d5ddd7 !important;
    box-shadow: 0 1px 4px rgba(0,0,0,.45) !important;
}
[data-testid="stToggle"] label,
[data-testid="stToggle"] label p {
    color: #203d32 !important;
    font-weight: 600 !important;
}


.recipe-name {
    font: 700 15px 'Playfair Display', serif;
    color: var(--green) !important;
    line-height: 1.25;
}

.meta {
    font-size: 11px;
    color: var(--muted) !important;
    margin-top: 2px;
}

.chip {
    display: inline-block;
    background: #eaf1eb;
    color: #1d4736 !important;
    border-radius: 20px;
    padding: 5px 10px;
    font-size: 11px;
    font-weight: 500;
    margin: 3px 3px 3px 0;
}

.missing {
    background: #fff4e8;
    color: #8f4b14 !important;
    padding: 7px 10px;
    border-radius: 9px;
    font-size: 11px;
    margin: 6px 0 18px;
}

div[data-testid="stExpander"] {
    border: 1px solid #e6ebe3 !important;
    border-radius: 12px !important;
    background: #ffffff !important;
    margin: 6px 0 !important;
}

div[data-testid="stExpander"] summary,
div[data-testid="stExpander"] summary *,
div[data-testid="stExpander"] div {
    color: var(--ink) !important;
}

.bottom-nav {
    position: fixed;
    z-index: 999999;
    bottom: 0;
    left: 50%;
    transform: translateX(-50%);
    width: min(100%, 480px);
    height: 68px;
    background: #ffffff;
    border-top: 1px solid #e8ece6;
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    padding: 7px 8px max(7px, env(safe-area-inset-bottom));
    box-shadow: 0 -4px 16px rgba(23,62,45,0.06);
}

.bottom-nav a {
    text-decoration: none !important;
    color: #6c7670 !important;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 2px;
    font-size: 10px;
    font-weight: 600;
}

.bottom-nav a .ico {
    font-size: 18px;
    line-height: 20px;
    color: inherit !important;
}

.bottom-nav a span {
    color: inherit !important;
}

.bottom-nav a.active {
    color: var(--green) !important;
    font-weight: 700;
}

hr {
    border-color: #edf0e9 !important;
}

@media(max-width:420px) {
    .block-container {
        padding-left: 11px !important;
        padding-right: 11px !important;
    }

    .page-title {
        font-size: 23px;
    }
}
</style>
""", unsafe_allow_html=True)


# ============================================================
# DATENBANK
# ============================================================

@contextmanager
def db():
    DB.parent.mkdir(exist_ok=True)

    connection = sqlite3.connect(DB)
    connection.row_factory = sqlite3.Row

    try:
        yield connection
        connection.commit()
    finally:
        connection.close()


def init():
    with db() as c:
        c.executescript("""
        CREATE TABLE IF NOT EXISTS ingredients(
            id INTEGER PRIMARY KEY,
            name TEXT UNIQUE,
            amount TEXT,
            category TEXT
        );

        CREATE TABLE IF NOT EXISTS recipes(
            id INTEGER PRIMARY KEY,
            name TEXT UNIQUE,
            ingredients TEXT,
            minutes INTEGER,
            vegetarian INTEGER,
            instructions TEXT,
            source TEXT,
            image TEXT
        );

        CREATE TABLE IF NOT EXISTS favorites(
            recipe_id INTEGER PRIMARY KEY
        );

        CREATE TABLE IF NOT EXISTS staples(
            name TEXT PRIMARY KEY,
            enabled INTEGER
        );

        CREATE TABLE IF NOT EXISTS settings(
            key TEXT PRIMARY KEY,
            value TEXT
        );
        """)

        if not c.execute("SELECT 1 FROM recipes LIMIT 1").fetchone():
            rows = [
                (
                    "Shakshuka mit Spinat",
                    ["Tomate", "Paprika", "Ei", "Spinat", "Zwiebel",
                     "Öl", "Salz", "Pfeffer"],
                    18,
                    1,
                    "Zwiebel und Paprika in Öl anbraten. Tomaten und "
                    "Spinat zugeben und kurz köcheln. Mulden formen, "
                    "Eier hineingeben und zugedeckt stocken lassen. Würzen."
                ),
                (
                    "Gemüse-Pasta",
                    ["Nudeln", "Tomate", "Zucchini", "Paprika",
                     "Zwiebel", "Öl", "Salz"],
                    22,
                    1,
                    "Nudeln kochen. Gemüse klein schneiden und in Öl "
                    "anbraten. Mit Nudelwasser cremig rühren und "
                    "mit Nudeln mischen."
                ),
                (
                    "Brotauflauf gegen Reste",
                    ["Brot", "Ei", "Milch", "Käse", "Tomate",
                     "Salz", "Pfeffer"],
                    30,
                    1,
                    "Brot würfeln und in eine Auflaufform geben. "
                    "Eier mit Milch verquirlen, darüber gießen, "
                    "Käse darauf und bei 180 °C backen."
                ),
                (
                    "Spinat-Feta-Omelett",
                    ["Ei", "Spinat", "Feta", "Öl", "Salz"],
                    12,
                    1,
                    "Spinat zusammenfallen lassen. Eier verquirlen, "
                    "stocken lassen und Feta darüber bröseln."
                ),
                (
                    "Tomaten-Paprika-Suppe",
                    ["Tomate", "Paprika", "Zwiebel", "Knoblauch",
                     "Öl", "Salz"],
                    20,
                    1,
                    "Gemüse anschwitzen, mit Wasser aufgießen, "
                    "weich kochen, pürieren und abschmecken."
                ),
                (
                    "Schneller Gemüse-Reis",
                    ["Reis", "Paprika", "Erbsen", "Karotte",
                     "Ei", "Öl", "Sojasauce"],
                    15,
                    1,
                    "Reis kochen. Gemüse anbraten, Reis dazugeben, "
                    "Ei unterrühren und würzen."
                ),
            ]

            c.executemany(
                """
                INSERT INTO recipes(
                    name, ingredients, minutes, vegetarian,
                    instructions, source, image
                )
                VALUES(?,?,?,?,?,'Resteküche',?)
                """,
                [
                    (
                        name,
                        json.dumps(ings, ensure_ascii=False),
                        minutes,
                        vegetarian,
                        instructions,
                        RECIPE_IMAGES.get(name, DEFAULT_RECIPE_IMG),
                    )
                    for name, ings, minutes, vegetarian, instructions in rows
                ],
            )

        for name, image in RECIPE_IMAGES.items():
            c.execute(
                """
                UPDATE recipes SET image=?
                WHERE name=? AND (image IS NULL OR image='')
                """,
                (image, name),
            )

        for staple in [
            "Salz", "Öl", "Zucker", "Pfeffer",
            "Mehl", "Essig", "Gewürze"
        ]:
            c.execute(
                "INSERT OR IGNORE INTO staples VALUES(?,?)",
                (staple, int(staple in ["Salz", "Öl", "Zucker"])),
            )


init()


# ============================================================
# PROFIL-EINSTELLUNGEN SPEICHERN UND LADEN
# ============================================================

def get_setting(key, default=""):
    with db() as c:
        row = c.execute(
            "SELECT value FROM settings WHERE key=?",
            (key,),
        ).fetchone()

    if row is None:
        return default

    return row["value"]


def set_setting(key, value):
    with db() as c:
        c.execute(
            """
            INSERT INTO settings(key, value)
            VALUES(?, ?)
            ON CONFLICT(key)
            DO UPDATE SET value=excluded.value
            """,
            (key, str(value)),
        )


def get_json_setting(key, default):
    """Lädt eine Profileinstellung, die als JSON gespeichert wurde."""
    try:
        return json.loads(get_setting(key, json.dumps(default, ensure_ascii=False)))
    except (TypeError, ValueError):
        return default


# ============================================================
# ZUTATEN
# ============================================================

def ingredients():
    with db() as c:
        rows = c.execute(
            "SELECT * FROM ingredients ORDER BY id DESC"
        ).fetchall()

    return [dict(row) for row in rows]


def add_ing(name, amount, category):
    with db() as c:
        c.execute(
            """
            INSERT OR IGNORE INTO ingredients(name, amount, category)
            VALUES(?,?,?)
            """,
            (name.strip(), amount, category),
        )


# ============================================================
# VORRATSZUTATEN
# ============================================================

def get_staples():
    with db() as c:
        rows = c.execute(
            "SELECT name FROM staples WHERE enabled=1"
        ).fetchall()

    return [row["name"] for row in rows]


# ============================================================
# REZEPTE
# ============================================================

def get_recipes():
    with db() as c:
        rows = c.execute("""
            SELECT
                r.*,
                f.recipe_id IS NOT NULL fav
            FROM recipes r
            LEFT JOIN favorites f ON r.id=f.recipe_id
            ORDER BY r.id
        """).fetchall()

    result = []

    for row in rows:
        item = dict(row)
        item["ingredients"] = json.loads(item["ingredients"])
        item["image"] = item["image"] or DEFAULT_RECIPE_IMG
        result.append(item)

    return result


def favorite(recipe_id, enabled):
    with db() as c:
        if enabled:
            c.execute(
                "INSERT OR IGNORE INTO favorites VALUES(?)",
                (recipe_id,),
            )
        else:
            c.execute(
                "DELETE FROM favorites WHERE recipe_id=?",
                (recipe_id,),
            )


# ============================================================
# KI-MODELL: LABELS
# ============================================================

def read_labels():
    """
    Liest ausschließlich die Klassen des Teachable-Machine/Keras-Modells
    aus models/labels.txt.
    """

    label_file = MODEL / "labels.txt"

    if not label_file.exists():
        return []

    return [
        re.sub(r"^\\d+\\s+", "", line.strip())
        for line in label_file.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]


# OpenCLIP besitzt keine fest eingebauten Klassen. Es vergleicht ein Bild
# mit Textbeschreibungen. Deshalb erhält OpenCLIP hier eine eigene,
# von labels.txt unabhängige Zutaten-Auswahlliste.
OPENCLIP_DEFAULT_LABELS = [
    # Obst
    "Apfel", "Banane", "Birne", "Orange", "Mandarine", "Clementine",
    "Zitrone", "Limette", "Grapefruit", "Pfirsich", "Nektarine",
    "Aprikose", "Pflaume", "Kirsche", "Erdbeere", "Himbeere",
    "Blaubeere", "Brombeere", "Johannisbeere", "Weintrauben",
    "Wassermelone", "Honigmelone", "Ananas", "Mango", "Papaya",
    "Kiwi", "Granatapfel", "Avocado", "Feige", "Dattel",

    # Gemüse
    "Tomate", "Cherrytomate", "Kartoffel", "Süßkartoffel", "Karotte",
    "Pastinake", "Petersilienwurzel", "Rote Bete", "Radieschen",
    "Rettich", "Zwiebel", "Rote Zwiebel", "Frühlingszwiebel",
    "Schalotte", "Knoblauch", "Lauch", "Porree", "Paprika",
    "Chili", "Gurke", "Zucchini", "Aubergine", "Kürbis",
    "Butternut-Kürbis", "Brokkoli", "Blumenkohl", "Romanesco",
    "Weißkohl", "Rotkohl", "Wirsing", "Rosenkohl", "Grünkohl",
    "Spinat", "Mangold", "Feldsalat", "Kopfsalat", "Rucola",
    "Eisbergsalat", "Sellerie", "Staudensellerie", "Fenchel",
    "Spargel", "Artischocke", "Erbsen", "Zuckerschoten", "Bohnen",
    "Grüne Bohnen", "Mais", "Pilze", "Champignons", "Austernpilze",
    "Shiitake", "Oliven",

    # Kräuter und Gewürze
    "Petersilie", "Basilikum", "Schnittlauch", "Dill", "Koriander",
    "Minze", "Rosmarin", "Thymian", "Oregano", "Salbei",
    "Ingwer", "Kurkuma", "Zimt", "Paprikapulver", "Currypulver",
    "Pfeffer", "Salz",

    # Milchprodukte und Eier
    "Ei", "Käse", "Gouda", "Mozzarella", "Parmesan", "Feta",
    "Frischkäse", "Hüttenkäse", "Camembert", "Butter", "Milch",
    "Sahne", "Schmand", "Crème fraîche", "Joghurt", "Griechischer Joghurt",
    "Quark", "Skyr",

    # Fleisch, Fisch und pflanzliche Alternativen
    "Hähnchenfleisch", "Rindfleisch", "Schweinefleisch", "Hackfleisch",
    "Speck", "Schinken", "Wurst", "Lachs", "Thunfisch", "Garnelen",
    "Fischfilet", "Tofu", "Räuchertofu", "Tempeh",

    # Brot, Getreide und Hülsenfrüchte
    "Brot", "Toastbrot", "Brötchen", "Baguette", "Wrap",
    "Nudeln", "Spaghetti", "Penne", "Reis", "Couscous", "Bulgur",
    "Quinoa", "Haferflocken", "Mehl", "Paniermehl", "Linsen",
    "Kichererbsen", "Kidneybohnen", "Weiße Bohnen",

    # Nüsse und Kerne
    "Mandeln", "Haselnüsse", "Walnüsse", "Cashewkerne", "Erdnüsse",
    "Pinienkerne", "Sonnenblumenkerne", "Kürbiskerne", "Sesam",
    "Chiasamen", "Leinsamen",

    # Vorrat, Saucen und Sonstiges
    "Tomatenmark", "Passierte Tomaten", "Dosentomaten", "Kokosmilch",
    "Gemüsebrühe", "Honig", "Marmelade", "Erdnussbutter",
    "Senf", "Mayonnaise", "Ketchup", "Sojasauce", "Essig",
    "Olivenöl", "Pflanzenöl", "Zucker", "Schokolade",
    "Backpulver", "Hefe",
]


def get_openclip_labels():
    """Lädt OpenCLIPs eigene Zutatenliste plus optionale Nutzer-Labels."""
    custom_text = get_setting("openclip_custom_labels", "")
    custom_labels = [
        line.strip()
        for line in custom_text.splitlines()
        if line.strip()
    ]

    # Reihenfolge beibehalten und doppelte Einträge vermeiden.
    labels = []
    seen = set()
    for label in OPENCLIP_DEFAULT_LABELS + custom_labels:
        key = label.casefold()
        if key not in seen:
            labels.append(label)
            seen.add(key)

    return labels


# ============================================================

# ============================================================
# KI-MODELL: KERAS LADEN
# ============================================================

@st.cache_resource(show_spinner=False)
def load_keras_model():
    import tensorflow as tf

    model_path = MODEL / "keras_model.h5"

    if not model_path.exists():
        raise FileNotFoundError(
            "models/keras_model.h5 wurde nicht gefunden."
        )

    model = tf.keras.models.load_model(
        model_path,
        compile=False,
    )

    return model


# ============================================================
# KI-MODELL: OPENCLIP LADEN
# ============================================================

@st.cache_resource(show_spinner=False)
def load_openclip_model():
    import open_clip
    import torch

    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32",
        pretrained="laion2b_s34b_b79k",
    )

    tokenizer = open_clip.get_tokenizer("ViT-B-32")

    model.eval()

    return model, preprocess, tokenizer, torch


# ============================================================
# BILDERKENNUNG MIT KERAS
# ============================================================

def classify_keras(image):
    model_file = MODEL / "keras_model.h5"
    labels_file = MODEL / "labels.txt"

    if not model_file.exists():
        return (
            None,
            None,
            "Die Datei models/keras_model.h5 wurde nicht gefunden.",
        )

    if not labels_file.exists():
        return (
            None,
            None,
            "Die Datei models/labels.txt wurde nicht gefunden.",
        )

    try:
        labels = read_labels()
        model = load_keras_model()

        image_array = np.asarray(
            image.convert("RGB").resize(TM_SIZE),
            dtype=np.float32,
        )

        image_array = image_array / 127.5 - 1

        prediction = model.predict(
            np.expand_dims(image_array, 0),
            verbose=0,
        )[0]

        if len(prediction) != len(labels):
            return (
                None,
                None,
                (
                    f"Das Modell liefert {len(prediction)} Klassen, "
                    f"aber labels.txt enthält {len(labels)} Einträge. "
                    "Bitte überprüfe die labels.txt."
                ),
            )

        index = int(np.argmax(prediction))

        name = labels[index]
        confidence = float(prediction[index])

        return name, confidence, None

    except Exception as error:
        return (
            None,
            None,
            f"Fehler beim Keras-Modell: {error}",
        )


# ============================================================
# BILDERKENNUNG MIT OPENCLIP
# ============================================================

def classify_openclip(image):
    try:
        # OpenCLIP nutzt seine eigene Zutatenliste und ist unabhängig
        # von models/labels.txt (diese Datei bleibt nur für Keras relevant).
        labels = get_openclip_labels()

        if not labels:
            return None, None, "Keine OpenCLIP-Zutatenlabels vorhanden."

        model, preprocess, tokenizer, torch = load_openclip_model()

        prompts = [
            f"a photo of {label}, food ingredient"
            for label in labels
        ]

        with torch.no_grad():
            image_tensor = preprocess(
                image.convert("RGB")
            ).unsqueeze(0)

            text_tokens = tokenizer(prompts)

            image_features = model.encode_image(image_tensor)
            text_features = model.encode_text(text_tokens)

            image_features /= image_features.norm(
                dim=-1,
                keepdim=True,
            )

            text_features /= text_features.norm(
                dim=-1,
                keepdim=True,
            )

            similarity = (
                100.0 * image_features @ text_features.T
            )

            probabilities = similarity.softmax(dim=-1)[0]

            index = int(probabilities.argmax().item())

            name = labels[index]
            confidence = float(probabilities[index].item())

        return name, confidence, None

    except Exception as error:
        return (
            None,
            None,
            f"Fehler bei OpenCLIP: {error}",
        )


# ============================================================
# ZENTRALE BILDERKENNUNG
# ============================================================

def classify(image):
    """
    Entscheidet anhand der Profileinstellung,
    welches KI-Modell verwendet wird.
    """

    selected_model = get_setting(
        "recognition_model",
        DEFAULT_MODEL,
    )

    if selected_model == "openclip":
        return classify_openclip(image)

    return classify_keras(image)


# ============================================================
# ONLINE-REZEPT-SUCHE
# ============================================================

@st.cache_data(ttl=3600, show_spinner=False)
def online_search(ingredient):
    try:
        meals = requests.get(
            API + "/filter.php",
            params={"i": ingredient},
            timeout=5,
        ).json().get("meals") or []

        result = []

        for meal in meals[:5]:
            details = requests.get(
                API + "/lookup.php",
                params={"i": meal["idMeal"]},
                timeout=5,
            ).json().get("meals") or []

            if not details:
                continue

            item = details[0]

            items = [
                (item.get(f"strIngredient{i}") or "").strip()
                for i in range(1, 21)
            ]

            items = [value for value in items if value]

            result.append((
                item["strMeal"],
                items,
                None,
                0,
                item.get("strInstructions", ""),
                item.get("strSource") or "TheMealDB",
                item.get("strMealThumb") or DEFAULT_RECIPE_IMG,
            ))

        return result

    except requests.RequestException:
        return []


# ============================================================
# REZEPTBEWERTUNG
# ============================================================

def norm(value):
    return str(value).strip().casefold()


def score(recipe, available, staples):
    missing = [
        item
        for item in recipe["ingredients"]
        if norm(item) not in available
        and norm(item) not in staples
    ]

    return len(missing), missing


# ============================================================
# SEITENNAVIGATION
# ============================================================

try:
    page = st.query_params.get("seite", "Start")
except Exception:
    page = "Start"

if page not in ["Start", "Zutaten", "Favoriten", "Profil"]:
    page = "Start"


st.markdown(
    '<div class="brand">Resteküche</div>',
    unsafe_allow_html=True,
)


# ============================================================
# STARTSEITE
# ============================================================

if page == "Start":

    st.markdown(
        '<div class="page-title" style="text-align:center">'
        'Was ist noch da?</div>'
        '<div class="sub" style="text-align:center">'
        'Fotografiere deine Zutaten und lasse dir passende '
        'Rezepte vorschlagen.</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="hero">'
        '<div class="cam">📷</div>'
        '<div>'
        '<strong>Zutaten fotografieren</strong>'
        '<small>Ein Foto pro Zutat aufnehmen</small>'
        '</div></div>',
        unsafe_allow_html=True,
    )

    camera_image = st.camera_input(
        "Zutat fotografieren",
        label_visibility="collapsed",
    )

    uploaded_files = st.file_uploader(
        "Oder Foto auswählen",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    pictures = []

    if camera_image is not None:
        pictures.append(Image.open(camera_image))

    for uploaded_file in uploaded_files or []:
        pictures.append(Image.open(uploaded_file))

    if pictures and st.button(
        "Zutaten erkennen",
        key="detect_btn",
    ):
        st.session_state.predictions = []

        selected_model = get_setting(
            "recognition_model",
            DEFAULT_MODEL,
        )

        model_name = (
            "OpenCLIP"
            if selected_model == "openclip"
            else "Keras"
        )

        with st.spinner(
            f"Zutaten werden mit {model_name} erkannt ..."
        ):
            for picture in pictures:
                name, confidence, error = classify(picture)

                if error:
                    st.error(error)
                    break

                st.session_state.predictions.append(
                    (name, confidence)
                )

    for i, (name, confidence) in enumerate(
        st.session_state.get("predictions", [])
    ):

        with st.container(border=True):
            st.markdown(f"**{name}**")

            col1, col2 = st.columns(2)

            amount = col1.selectbox(
                "Menge",
                [
                    "Menge offen",
                    "1 Stück",
                    "2 Stück",
                    "3 Stück",
                    "4 Stück",
                    "ca. 50 g",
                    "ca. 100 g",
                    "ca. 250 g",
                    "1 Packung",
                ],
                key=f"amt{i}",
            )

            category = col2.selectbox(
                "Bereich",
                [
                    "Gemüse",
                    "Obst",
                    "Kühlregal",
                    "Vorrat",
                    "Sonstiges",
                ],
                key=f"cat{i}",
            )

            if st.button(
                "＋ Übernehmen",
                key=f"take{i}",
            ):
                add_ing(name, amount, category)
                st.success("Zutat gespeichert.")

    st.caption(
        "Eine Zutat pro Bild. Die Menge bitte bestätigen – "
        "das Modell kann sie nicht zuverlässig schätzen."
    )

    current = ingredients()

    st.markdown(
        '<div class="section-title">Erkannte Zutaten</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        "".join(
            f"<span class='chip'>{item['name']} · "
            f"{item['amount']}</span>"
            for item in current[:8]
        )
        or "<span class='sub'>Noch keine Zutaten hinzugefügt.</span>",
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="section-title">Rezeptvorschlag</div>',
        unsafe_allow_html=True,
    )

    # Bestehendes zweispaltiges Layout beibehalten: gleiche Spaltenbreite,
    # ohne zusätzliche Rahmen-Container um die Widgets.
    time_col, diet_col = st.columns(2)
    with time_col:
        time_filter = st.selectbox(
            "Zeit",
            [
                "Beliebig",
                "Unter 20 Min.",
                "Unter 30 Min.",
                "Unter 45 Min.",
            ],
        )

    with diet_col:
        vegetarian_filter = st.toggle(
            "Vegetarisch",
            value=False,
            key="start_vegetarian_filter",
        )
        vegan_filter = st.toggle(
            "Vegan",
            value=False,
            key="start_vegan_filter",
        )

    # Online-Rezepte werden automatisch anhand der vorhandenen Zutaten gesucht.
    # Die Suche ist gecacht, damit nicht bei jedem Streamlit-Neuladen erneut
    # dieselben API-Anfragen gestellt werden.
    if current:
        with st.spinner("Suche passende Rezepte aus dem Internet ..."):
            found = []
            for item in current[:3]:
                found.extend(online_search(item["name"]))

            with db() as c:
                for (
                    name,
                    recipe_ingredients,
                    minutes,
                    vegetarian,
                    instructions,
                    source,
                    image,
                ) in found:
                    c.execute(
                        """
                        INSERT OR IGNORE INTO recipes(
                            name, ingredients, minutes, vegetarian,
                            instructions, source, image
                        ) VALUES(?,?,?,?,?,?,?)
                        """,
                        (
                            name,
                            json.dumps(recipe_ingredients, ensure_ascii=False),
                            minutes,
                            vegetarian,
                            instructions,
                            source,
                            image,
                        ),
                    )

    available = {
        norm(item["name"])
        for item in current
    }

    staples = {
        norm(item)
        for item in get_staples()
    }

    time_limit = {
        "Unter 20 Min.": 20,
        "Unter 30 Min.": 30,
        "Unter 45 Min.": 45,
    }.get(time_filter, 999)

    ranked = []

    profile_diet = get_setting("diet_preference", "Alles")
    profile_intolerances = get_json_setting("intolerances", [])

    # Zutaten, anhand derer vegane Rezepte konservativ herausgefiltert werden.
    animal_products = {
        "ei", "eier", "milch", "käse", "feta", "joghurt", "butter",
        "sahne", "quark", "honig", "fleisch", "hähnchen", "rind",
        "schwein", "fisch", "thunfisch", "garnelen"
    }
    intolerance_terms = {
        "Gluten": ("gluten", "mehl", "nudel", "brot", "weizen", "gerste", "roggen"),
        "Laktose": ("milch", "käse", "feta", "joghurt", "sahne", "quark", "butter"),
        "Nüsse": ("nuss", "mandel", "haselnuss", "walnuss", "cashew", "erdnuss"),
        "Soja": ("soja", "tofu", "sojasauce"),
        "Eier": ("ei", "eier"),
    }

    for recipe in get_recipes():

        ingredient_names = [norm(item) for item in recipe["ingredients"]]

        if (vegetarian_filter or vegan_filter) and not recipe["vegetarian"]:
            continue
        if profile_diet == "Vegetarisch" and not recipe["vegetarian"]:
            continue
        if (vegan_filter or profile_diet == "Vegan") and any(
            any(term in ingredient for term in animal_products)
            for ingredient in ingredient_names
        ):
            continue
        excluded_terms = tuple(
            term
            for intolerance in profile_intolerances
            for term in intolerance_terms.get(intolerance, ())
        )
        if excluded_terms and any(
            term in ingredient
            for ingredient in ingredient_names
            for term in excluded_terms
        ):
            continue

        if recipe["minutes"] and recipe["minutes"] > time_limit:
            continue

        missing_count, missing_items = score(
            recipe,
            available,
            staples,
        )

        ranked.append((
            missing_count,
            recipe,
            missing_items,
        ))

    ranked.sort(
        key=lambda item: (
            item[0],
            item[1]["minutes"] or 999,
        )
    )

    exact = [
        item
        for item in ranked
        if item[0] == 0
    ]

    shown = exact if exact else ranked

    if not exact and shown:
        st.markdown(
            '<div class="missing">'
            'Keine vollständigen Treffer – Vorschläge mit '
            'möglichst wenigen zusätzlichen Zutaten.'
            '</div>',
            unsafe_allow_html=True,
        )

    if not shown:
        st.info(
            "Keine passenden Rezepte gefunden. "
            "Passe deine Filter an."
        )

    for missing_count, recipe, extra in shown[:5]:

        with st.container(border=True):

            col1, col2 = st.columns(
                [1.15, 1.85],
                vertical_alignment="center",
            )

            with col1:
                st.image(
                    recipe["image"] or DEFAULT_RECIPE_IMG,
                    use_container_width=True,
                )

            with col2:
                st.markdown(
                    f"<div class='recipe-name'>"
                    f"{recipe['name']}</div>",
                    unsafe_allow_html=True,
                )

                st.markdown(
                    f"<div class='meta'>◷ "
                    f"{recipe['minutes'] or '—'} Min. · "
                    f"{len(recipe['ingredients']) - missing_count}/"
                    f"{len(recipe['ingredients'])} Zutaten · "
                    f"{get_setting('servings', '2')} Portionen</div>",
                    unsafe_allow_html=True,
                )

                if extra:
                    st.markdown(
                        "<div class='missing'>Fehlt: "
                        + ", ".join(extra)
                        + "</div>",
                        unsafe_allow_html=True,
                    )
                else:
                    st.caption("✓ Alle Zutaten vorhanden")


            action1, action2 = st.columns(
                [3, 1],
                vertical_alignment="center",
            )

            with action1:
                if st.button(
                    "Rezept ansehen ›",
                    key=f"view{recipe['id']}",
                ):
                    st.session_state.open_recipe = (
                        None
                        if st.session_state.get("open_recipe")
                        == recipe["id"]
                        else recipe["id"]
                    )

            with action2:
                if st.button(
                    "♥" if recipe["fav"] else "♡",
                    key=f"heart{recipe['id']}",
                ):
                    favorite(
                        recipe["id"],
                        not bool(recipe["fav"]),
                    )
                    st.rerun()

            if (
                st.session_state.get("open_recipe")
                == recipe["id"]
            ):
                with st.expander(
                    "Zubereitung",
                    expanded=True,
                ):
                    st.write(recipe["instructions"])

                    st.write(
                        "**Zutaten:** "
                        + ", ".join(recipe["ingredients"])
                    )

                    if recipe["source"].startswith("http"):
                        st.link_button(
                            "Originalrezept öffnen",
                            recipe["source"],
                        )


# ============================================================
# ZUTATENSEITE
# ============================================================

elif page == "Zutaten":

    st.markdown(
        '<div class="page-title">Meine Zutaten</div>'
        '<div class="sub">Behalte den Überblick über deine Zutaten.</div>',
        unsafe_allow_html=True,
    )

    query = st.text_input(
        "⌕ Zutat suchen",
        placeholder="Zutat suchen",
    )

    category_filter = st.radio(
        "Bereich",
        [
            "Alle",
            "Gemüse",
            "Obst",
            "Kühlregal",
            "Vorrat",
        ],
        horizontal=True,
        label_visibility="collapsed",
    )

    for item in ingredients():

        if (
            query
            and query.casefold() not in item["name"].casefold()
        ):
            continue

        if (
            category_filter != "Alle"
            and category_filter != item["category"]
        ):
            continue

        with st.container(border=True):

            col1, col2 = st.columns(
                [2.2, 1],
                vertical_alignment="center",
            )

            with col1:
                st.markdown(f"**{item['name']}**")
                st.caption(
                    f"{item['category']} · {item['amount']}"
                )

            with col2:
                btn_left, btn_right = st.columns(2)

                if btn_left.button(
                    "✎",
                    key=f"edit{item['id']}",
                ):
                    st.session_state.edit = item["id"]

                if btn_right.button(
                    "✕",
                    key=f"delete{item['id']}",
                ):
                    with db() as d:
                        d.execute(
                            "DELETE FROM ingredients WHERE id=?",
                            (item["id"],),
                        )

                    st.rerun()

        if st.session_state.get("edit") == item["id"]:

            with st.form(f"editform{item['id']}"):

                amount = st.text_input(
                    "Menge",
                    item["amount"],
                )

                category = st.selectbox(
                    "Bereich",
                    [
                        "Gemüse",
                        "Obst",
                        "Kühlregal",
                        "Vorrat",
                        "Sonstiges",
                    ],
                )

                if st.form_submit_button("Speichern"):

                    with db() as d:
                        d.execute(
                            """
                            UPDATE ingredients
                            SET amount=?, category=?
                            WHERE id=?
                            """,
                            (
                                amount,
                                category,
                                item["id"],
                            ),
                        )

                    st.session_state.pop("edit", None)
                    st.rerun()

    with st.form(
        "new",
        clear_on_submit=True,
    ):

        name = st.text_input(
            "Zutat hinzufügen",
            placeholder="z. B. Karotte",
        )

        amount = st.text_input(
            "Menge",
            "Menge offen",
        )

        category = st.selectbox(
            "Bereich",
            [
                "Gemüse",
                "Obst",
                "Kühlregal",
                "Vorrat",
                "Sonstiges",
            ],
        )

        if st.form_submit_button("＋ Zutat hinzufügen"):

            if name.strip():
                add_ing(name, amount, category)
                st.rerun()

    st.markdown(
        '<div class="section-title">Immer vorrätig</div>',
        unsafe_allow_html=True,
    )

    st.caption(
        "Diese Zutaten gelten bei der Rezeptsuche als vorhanden."
    )

    active_staples = set(get_staples())

    for staple in [
        "Salz",
        "Öl",
        "Zucker",
        "Pfeffer",
        "Mehl",
        "Essig",
        "Gewürze",
    ]:

        enabled = st.toggle(
            staple,
            value=staple in active_staples,
            key=f"staple{staple}",
        )

        with db() as d:
            d.execute(
                """
                UPDATE staples
                SET enabled=?
                WHERE name=?
                """,
                (int(enabled), staple),
            )


# ============================================================
# FAVORITENSEITE
# ============================================================

elif page == "Favoriten":

    st.markdown(
        '<div class="page-title">Meine Favoriten</div>'
        '<div class="sub">Deine liebsten Rezepte auf einen Blick.</div>',
        unsafe_allow_html=True,
    )

    favorites = [
        recipe
        for recipe in get_recipes()
        if recipe["fav"]
    ]

    if not favorites:
        st.info(
            "Noch keine Favoriten. "
            "Speichere Rezepte mit dem Herzsymbol."
        )

    for recipe in favorites:

        with st.container(border=True):

            col1, col2 = st.columns(
                [1.15, 1.85],
                vertical_alignment="center",
            )

            with col1:
                st.image(
                    recipe["image"] or DEFAULT_RECIPE_IMG,
                    use_container_width=True,
                )

            with col2:
                st.markdown(
                    f"<div class='recipe-name'>"
                    f"{recipe['name']}</div>"
                    f"<div class='meta'>◷ "
                    f"{recipe['minutes'] or '—'} Min.</div>",
                    unsafe_allow_html=True,
                )

            action1, action2 = st.columns(
                2,
                vertical_alignment="center",
            )

            with action1:
                if st.button(
                    "Rezept ansehen",
                    key=f"fview{recipe['id']}",
                ):
                    st.session_state.favopen = (
                        None
                        if st.session_state.get("favopen")
                        == recipe["id"]
                        else recipe["id"]
                    )

            with action2:
                if st.button(
                    "♥ Entfernen",
                    key=f"fdel{recipe['id']}",
                ):
                    favorite(recipe["id"], False)
                    st.rerun()

            if (
                st.session_state.get("favopen")
                == recipe["id"]
            ):
                st.write(recipe["instructions"])

                st.write(
                    "**Zutaten:** "
                    + ", ".join(recipe["ingredients"])
                )


# ============================================================
# PROFIL UND EINSTELLUNGEN
# ============================================================

else:

    st.markdown(
        '<div class="page-title">Profil & Einstellungen</div>'
        '<div class="sub">Deine Angaben werden lokal in der App gespeichert '
        'und bei Rezeptvorschlägen berücksichtigt.</div>',
        unsafe_allow_html=True,
    )

    # --------------------------------------------------------
    # PROFILÜBERSICHT
    # --------------------------------------------------------
    with st.container(border=True):
        st.markdown("### 👤 Dein Profil")
        profile_name = st.text_input(
            "Wie möchtest du angesprochen werden?",
            value=get_setting("profile_name", ""),
            placeholder="Dein Name",
            key="profile_name_input",
        )
        if profile_name != get_setting("profile_name", ""):
            set_setting("profile_name", profile_name.strip())
        greeting_name = profile_name.strip() or "Hallo!"
        st.caption(f"Schön, dass du dabei bist, {greeting_name} 🌱")

    # --------------------------------------------------------
    # KI-MODELL AUSWÄHLEN
    # --------------------------------------------------------
    with st.container(border=True):
        st.markdown("**✧ KI-Zutaten-Erkennung**")
        st.write(
            "Wähle aus, welches Modell für die Erkennung deiner Zutaten "
            "verwendet werden soll."
        )

        model_options = {
            "Vorhandenes Keras-Modell (keras_model.h5)": "keras",
            "OpenCLIP (lokales KI-Modell)": "openclip",
        }
        current_model = get_setting("recognition_model", DEFAULT_MODEL)
        if current_model not in ["keras", "openclip"]:
            current_model = DEFAULT_MODEL

        option_labels = list(model_options.keys())
        current_label = next(
            label for label, value in model_options.items()
            if value == current_model
        )
        selected_label = st.selectbox(
            "Modell auswählen",
            option_labels,
            index=option_labels.index(current_label),
            key="profile_model_selector",
        )
        selected_model = model_options[selected_label]

        if selected_model != current_model:
            set_setting("recognition_model", selected_model)
            st.success("Deine Modellauswahl wurde gespeichert.")
            st.rerun()

        if selected_model == "keras":
            st.success("Aktiv: Vorhandenes Keras-Modell")
            st.caption("Verwendete Datei: models/keras_model.h5")
            st.caption("Die Klassen werden aus models/labels.txt gelesen.")
            if not (MODEL / "keras_model.h5").exists():
                st.error("Die Datei models/keras_model.h5 wurde nicht gefunden.")
            if not (MODEL / "labels.txt").exists():
                st.error("Die Datei models/labels.txt wurde nicht gefunden.")
        else:
            st.success("Aktiv: OpenCLIP")
            st.caption("OpenCLIP verwendet das Modell ViT-B-32.")
            st.caption(
                "OpenCLIP nutzt eine eigene umfangreiche Zutatenliste. "
                "Die Datei models/labels.txt wird hierfür nicht verwendet."
            )

            custom_openclip_labels = st.text_area(
                "Eigene zusätzliche OpenCLIP-Zutatenlabels "
                "(ein Eintrag pro Zeile)",
                value=get_setting("openclip_custom_labels", ""),
                height=130,
                placeholder="z. B. Pak Choi\\nBärlauch\\nMiso",
                key="profile_openclip_custom_labels",
            )
            if st.button(
                "Eigene OpenCLIP-Labels speichern",
                key="save_openclip_custom_labels",
            ):
                set_setting(
                    "openclip_custom_labels",
                    custom_openclip_labels.strip(),
                )
                st.success("Deine zusätzlichen OpenCLIP-Labels wurden gespeichert.")
                st.rerun()

            st.caption(
                f"Aktuell verfügbar: {len(get_openclip_labels())} Zutatenlabels "
                "(inklusive eigener Ergänzungen)."
            )
            st.info(
                "Beim ersten Einsatz lädt OpenCLIP seine Modellgewichte "
                "herunter. Danach läuft die Bilderkennung lokal."
            )

        st.caption(
            "Die Erkennung ist eine Einschätzung. Bitte kontrolliere "
            "die vorgeschlagene Zutat vor dem Speichern."
        )

    # --------------------------------------------------------
    # ERNÄHRUNGSWEISE – wirkt sich auf Rezeptvorschläge aus
    # --------------------------------------------------------
    with st.container(border=True):
        st.markdown("**♧ Ernährungsweise**")
        diet_options = ["Alles", "Vegetarisch", "Vegan"]
        current_diet = get_setting("diet_preference", "Alles")
        if current_diet not in diet_options:
            current_diet = "Alles"
        selected_diet = st.selectbox(
            "Welche Ernährungsweise bevorzugst du?",
            diet_options,
            index=diet_options.index(current_diet),
            key="profile_diet",
        )
        if selected_diet != current_diet:
            set_setting("diet_preference", selected_diet)
        st.caption(
            "Diese Einstellung filtert die Rezeptvorschläge auf der Startseite. "
            "Die vegane Prüfung erfolgt anhand der erkannten Zutaten."
        )

    # --------------------------------------------------------
    # UNVERTRÄGLICHKEITEN – schließen Rezepte mit Treffer aus
    # --------------------------------------------------------
    with st.container(border=True):
        st.markdown("**♡ Unverträglichkeiten & Ausschlüsse**")
        intolerance_options = ["Gluten", "Laktose", "Nüsse", "Soja", "Eier"]
        saved_intolerances = get_json_setting("intolerances", [])
        selected_intolerances = st.multiselect(
            "Diese Zutaten soll ich vermeiden:",
            intolerance_options,
            default=[
                item for item in saved_intolerances
                if item in intolerance_options
            ],
            key="profile_intolerances",
        )
        if selected_intolerances != saved_intolerances:
            set_setting(
                "intolerances",
                json.dumps(selected_intolerances, ensure_ascii=False),
            )
        st.caption(
            "Rezepte, deren Zutatenliste zu einer Auswahl passt, werden "
            "bei den Vorschlägen ausgeblendet. Bitte Zutatenlisten trotzdem prüfen."
        )

    # --------------------------------------------------------
    # PORTIONEN – werden in Rezeptvorschlägen angezeigt
    # --------------------------------------------------------
    with st.container(border=True):
        st.markdown("**▣ Standard-Portionen**")
        serving_options = ["1", "2", "3", "4", "5", "6"]
        current_servings = get_setting("servings", "2")
        if current_servings not in serving_options:
            current_servings = "2"
        selected_servings = st.selectbox(
            "Für wie viele Personen kochst du normalerweise?",
            serving_options,
            index=serving_options.index(current_servings),
            format_func=lambda value: f"{value} Portion" if value == "1"
            else f"{value} Portionen",
            key="profile_servings",
        )
        if selected_servings != current_servings:
            set_setting("servings", selected_servings)
        st.caption(
            "Die Portionszahl wird bei Rezeptvorschlägen angezeigt. "
            "Die angegebenen Zutatenmengen werden derzeit nicht automatisch skaliert."
        )

    # --------------------------------------------------------
    # DATENSCHUTZ
    # --------------------------------------------------------
    with st.container(border=True):
        st.markdown("**♙ Datenschutz & Kamera**")
        st.write(
            "Kamerabilder werden in dieser App nur zur Erkennung verarbeitet "
            "und nicht in der Zutaten-Datenbank gespeichert."
        )
        st.caption(
            "OpenCLIP benötigt beim ersten Einsatz eine Internetverbindung, "
            "um die Modellgewichte herunterzuladen. Die anschließende "
            "Bilderkennung läuft lokal auf dem Server."
        )

    # --------------------------------------------------------
    # STATISTIK
    # --------------------------------------------------------
    with st.container(border=True):
        st.markdown("**Dein Beitrag**")
        st.markdown(
            "<div style='font-size:25px'>🌱</div>",
            unsafe_allow_html=True,
        )
        st.markdown(f"**{len(ingredients())} Zutaten erfasst**")
        st.caption("Danke, dass du Lebensmittel rettest.")


# ============================================================
# UNTERE NAVIGATION
# ============================================================

navigation = [
    ("Start", "⌂"),
    ("Zutaten", "♜"),
    ("Favoriten", "♡"),
    ("Profil", "♙"),
]

navigation_html = "".join(
    (
        f'<a target="_self" '
        f'class="{"active" if page == name else ""}" '
        f'href="?seite={name}">'
        f'<span class="ico">{icon}</span>'
        f'<span>{name}</span>'
        f'</a>'
    )
    for name, icon in navigation
)

st.markdown(
    '<div class="bottom-nav">'
    + navigation_html
    + "</div>",
    unsafe_allow_html=True,
)
