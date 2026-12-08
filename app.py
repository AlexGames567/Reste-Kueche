
import json
import re
import sqlite3
from pathlib import Path
from contextlib import contextmanager

import numpy as np
import requests
import streamlit as st
import torch
import open_clip

from PIL import Image


# ============================================================
# GRUNDEINSTELLUNGEN
# ============================================================

ROOT = Path(__file__).parent
DB = ROOT / "data" / "restekueche.sqlite3"

API = "https://www.themealdb.com/api/json/v1/1"

DEFAULT_RECIPE_IMG = (
    "https://images.unsplash.com/photo-1546069901-ba9599a7e63c"
    "?auto=format&fit=crop&w=800&q=80"
)

RECIPE_IMAGES = {
    "Shakshuka mit Spinat":
        "https://images.unsplash.com/photo-1590412200988-a436970781fa?auto=format&fit=crop&w=800&q=80",
    "Gemüse-Pasta":
        "https://images.unsplash.com/photo-1621996346565-e3dbc646d9a9?auto=format&fit=crop&w=800&q=80",
    "Brotauflauf gegen Reste":
        "https://images.unsplash.com/photo-1509440159596-0249088772ff?auto=format&fit=crop&w=800&q=80",
    "Spinat-Feta-Omelett":
        "https://images.unsplash.com/photo-1510693206972-df098062cb71?auto=format&fit=crop&w=800&q=80",
    "Tomaten-Paprika-Suppe":
        "https://images.unsplash.com/photo-1547592166-23ac45744acd?auto=format&fit=crop&w=800&q=80",
    "Schneller Gemüse-Reis":
        "https://images.unsplash.com/photo-1603133872878-684f208fb84b?auto=format&fit=crop&w=800&q=80",
}

STAPLES = [
    "Salz", "Öl", "Zucker", "Pfeffer",
    "Mehl", "Essig", "Gewürze"
]

CATEGORIES = [
    "Gemüse", "Obst", "Kühlregal",
    "Vorrat", "Sonstiges"
]

DIETS = [
    "Alles", "Vegetarisch", "Vegan"
]

INTOLERANCES = [
    "Laktose", "Gluten", "Nüsse",
    "Erdnüsse", "Soja", "Ei",
    "Fisch", "Meeresfrüchte"
]

PORTION_OPTIONS = [1, 2, 3, 4, 5, 6, 8]


# ============================================================
# STREAMLIT
# ============================================================

st.set_page_config(
    page_title="Resteküche",
    page_icon="🥬",
    layout="centered",
    initial_sidebar_state="collapsed"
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

html, body, [data-testid="stAppViewContainer"],
[data-testid="stMain"], [data-testid="stMarkdownContainer"],
p, span, label, div {
    color: var(--ink);
    font-family: 'DM Sans', sans-serif;
}

html, body, [data-testid="stAppViewContainer"],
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
    color: white !important;
    border-radius: 17px;
    padding: 13px;
    margin: 12px 0;
    min-height: 94px;
}

.hero * {
    color: white !important;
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
    background: white !important;
    border: 1px dashed #c9d4cc !important;
    border-radius: 14px;
}

div[data-testid="stFileUploader"] section * {
    color: var(--ink) !important;
}

div.stButton > button,
div.stFormSubmitButton > button {
    background: var(--orange) !important;
    color: white !important;
    border: 0 !important;
    border-radius: 12px !important;
    font-weight: 700 !important;
    min-height: 38px !important;
    font-size: 12px !important;
    width: 100% !important;
}

div.stButton > button *,
div.stFormSubmitButton > button * {
    color: white !important;
}

div.stButton > button:hover,
div.stFormSubmitButton > button:hover {
    background: #e66a28 !important;
}

.stTextInput input,
[data-baseweb="select"] > div,
[data-baseweb="select"] span {
    color: var(--ink) !important;
}

.stTextInput input,
[data-baseweb="select"] > div {
    border-radius: 11px !important;
    background: white !important;
    font-size: 13px !important;
    border-color: #dce3dc !important;
}

[data-baseweb="popover"] div,
[data-baseweb="menu"] li {
    background: white !important;
    color: var(--ink) !important;
}

div[data-testid="stVerticalBlockBorderWrapper"] {
    background: white !important;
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
    margin: 3px;
}

.missing {
    background: #fff4e8;
    color: #8f4b14 !important;
    padding: 7px 10px;
    border-radius: 9px;
    font-size: 11px;
    margin: 6px 0;
}

div[data-testid="stExpander"] {
    border: 1px solid #e6ebe3 !important;
    border-radius: 12px !important;
    background: white !important;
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
    background: white;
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
    DB.parent.mkdir(parents=True, exist_ok=True)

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

        if not c.execute(
            "SELECT 1 FROM recipes LIMIT 1"
        ).fetchone():

            rows = [
                (
                    "Shakshuka mit Spinat",
                    ["Tomate", "Paprika", "Ei", "Spinat",
                     "Zwiebel", "Öl", "Salz", "Pfeffer"],
                    18, 1,
                    "Zwiebel und Paprika in Öl anbraten. "
                    "Tomaten und Spinat zugeben und kurz köcheln. "
                    "Mulden formen, Eier hineingeben und "
                    "zugedeckt stocken lassen. Würzen."
                ),
                (
                    "Gemüse-Pasta",
                    ["Nudeln", "Tomate", "Zucchini",
                     "Paprika", "Zwiebel", "Öl", "Salz"],
                    22, 1,
                    "Nudeln kochen. Gemüse klein schneiden "
                    "und in Öl anbraten. Mit Nudelwasser "
                    "cremig rühren und mit Nudeln mischen."
                ),
                (
                    "Brotauflauf gegen Reste",
                    ["Brot", "Ei", "Milch", "Käse",
                     "Tomate", "Salz", "Pfeffer"],
                    30, 1,
                    "Brot würfeln und in eine Auflaufform "
                    "geben. Eier mit Milch verquirlen, "
                    "darüber gießen, Käse darauf und "
                    "bei 180 °C backen."
                ),
                (
                    "Spinat-Feta-Omelett",
                    ["Ei", "Spinat", "Feta", "Öl", "Salz"],
                    12, 1,
                    "Spinat zusammenfallen lassen. Eier "
                    "verquirlen, stocken lassen und "
                    "Feta darüber bröseln."
                ),
                (
                    "Tomaten-Paprika-Suppe",
                    ["Tomate", "Paprika", "Zwiebel",
                     "Knoblauch", "Öl", "Salz"],
                    20, 1,
                    "Gemüse anschwitzen, mit Wasser "
                    "aufgießen, weich kochen, pürieren "
                    "und abschmecken."
                ),
                (
                    "Schneller Gemüse-Reis",
                    ["Reis", "Paprika", "Erbsen",
                     "Karotte", "Ei", "Öl", "Sojasauce"],
                    15, 1,
                    "Reis kochen. Gemüse anbraten, "
                    "Reis dazugeben, Ei unterrühren "
                    "und würzen."
                )
            ]

            c.executemany(
                """
                INSERT INTO recipes(
                    name, ingredients, minutes,
                    vegetarian, instructions, source, image
                )
                VALUES(?,?,?,?,?,'Resteküche',?)
                """,
                [
                    (
                        name,
                        json.dumps(
                            ing,
                            ensure_ascii=False
                        ),
                        minutes,
                        vegetarian,
                        instructions,
                        RECIPE_IMAGES.get(
                            name,
                            DEFAULT_RECIPE_IMG
                        )
                    )
                    for (
                        name, ing, minutes,
                        vegetarian, instructions
                    ) in rows
                ]
            )

        for name, img in RECIPE_IMAGES.items():
            c.execute(
                """
                UPDATE recipes SET image=?
                WHERE name=?
                AND (image IS NULL OR image='')
                """,
                (img, name)
            )

        for staple in STAPLES:
            c.execute(
                "INSERT OR IGNORE INTO staples VALUES(?,?)",
                (
                    staple,
                    int(
                        staple in [
                            "Salz", "Öl", "Zucker"
                        ]
                    )
                )
            )


init()


# ============================================================
# EINSTELLUNGEN
# ============================================================

def get_setting(key, default=None):

    with db() as c:
        result = c.execute(
            "SELECT value FROM settings WHERE key=?",
            (key,)
        ).fetchone()

    if result is None:
        return default

    try:
        return json.loads(result["value"])
    except (ValueError, TypeError):
        return result["value"]


def save_setting(key, value):

    with db() as c:
        c.execute(
            """
            INSERT INTO settings(key,value)
            VALUES(?,?)
            ON CONFLICT(key)
            DO UPDATE SET value=excluded.value
            """,
            (
                key,
                json.dumps(
                    value,
                    ensure_ascii=False
                )
            )
        )


def get_profile():

    return {
        "diet": get_setting("diet", "Alles"),
        "intolerances": get_setting(
            "intolerances", []
        ),
        "portions": get_setting("portions", 2),
        "camera_enabled": get_setting(
            "camera_enabled", True
        )
    }


# ============================================================
# ZUTATEN
# ============================================================

def ingredients():

    with db() as c:
        return [
            dict(row)
            for row in c.execute(
                "SELECT * FROM ingredients ORDER BY id DESC"
            )
        ]


def add_ing(name, amount, category):

    name = name.strip()

    if not name:
        return

    with db() as c:
        c.execute(
            """
            INSERT INTO ingredients(name,amount,category)
            VALUES(?,?,?)
            ON CONFLICT(name)
            DO UPDATE SET
                amount=excluded.amount,
                category=excluded.category
            """,
            (name, amount, category)
        )


def get_staples():

    with db() as c:
        return [
            row["name"]
            for row in c.execute(
                "SELECT name FROM staples WHERE enabled=1"
            )
        ]


# ============================================================
# REZEPTE UND FAVORITEN
# ============================================================

def get_recipes():

    with db() as c:
        rows = c.execute(
            """
            SELECT r.*,
            f.recipe_id IS NOT NULL AS fav
            FROM recipes r
            LEFT JOIN favorites f
            ON r.id=f.recipe_id
            ORDER BY r.id
            """
        ).fetchall()

    result = []

    for row in rows:

        item = dict(row)

        item["ingredients"] = json.loads(
            item["ingredients"]
        )

        item["image"] = (
            item["image"] or DEFAULT_RECIPE_IMG
        )

        result.append(item)

    return result


def favorite(recipe_id, enabled):

    with db() as c:

        if enabled:
            c.execute(
                "INSERT OR IGNORE INTO favorites VALUES(?)",
                (recipe_id,)
            )
        else:
            c.execute(
                "DELETE FROM favorites WHERE recipe_id=?",
                (recipe_id,)
            )


# ============================================================
# KI-BILDERKENNUNG MIT OPENCLIP
# ============================================================

DEVICE = (
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

INGREDIENT_LABELS = {
    "Tomate": "tomato",
    "Kartoffel": "potato",
    "Karotte": "carrot",
    "Zwiebel": "onion",
    "Knoblauch": "garlic",
    "Paprika": "bell pepper",
    "Gurke": "cucumber",
    "Zucchini": "zucchini",
    "Aubergine": "eggplant",
    "Brokkoli": "broccoli",
    "Blumenkohl": "cauliflower",
    "Spinat": "spinach",
    "Salat": "lettuce",
    "Pilze": "mushroom",
    "Mais": "corn",
    "Erbsen": "peas",
    "Bohnen": "beans",
    "Apfel": "apple",
    "Banane": "banana",
    "Orange": "orange",
    "Zitrone": "lemon",
    "Erdbeere": "strawberry",
    "Trauben": "grapes",
    "Brot": "bread",
    "Reis": "rice",
    "Nudeln": "pasta",
    "Käse": "cheese",
    "Milch": "milk",
    "Ei": "egg",
    "Butter": "butter",
    "Fleisch": "meat",
    "Fisch": "fish"
}


@st.cache_resource
def load_ai():

    model, _, preprocess = (
        open_clip.create_model_and_transforms(
            "ViT-B-32",
            pretrained="laion2b_s34b_b79k"
        )
    )

    tokenizer = open_clip.get_tokenizer(
        "ViT-B-32"
    )

    model.eval()
    model.to(DEVICE)

    return model, preprocess, tokenizer


def classify(image):

    try:

        model, preprocess, tokenizer = load_ai()

        image_tensor = preprocess(
            image.convert("RGB")
        ).unsqueeze(0).to(DEVICE)

        labels = list(INGREDIENT_LABELS.keys())

        descriptions = [
            "a photo of " + INGREDIENT_LABELS[label]
            for label in labels
        ]

        text_tensor = tokenizer(
            descriptions
        ).to(DEVICE)

        with torch.no_grad():

            image_features = model.encode_image(
                image_tensor
            )

            text_features = model.encode_text(
                text_tensor
            )

            image_features /= image_features.norm(
                dim=-1,
                keepdim=True
            )

            text_features /= text_features.norm(
                dim=-1,
                keepdim=True
            )

            similarities = (
                image_features @ text_features.T
            )[0]

            probabilities = similarities.softmax(
                dim=0
            )

            index = int(
                probabilities.argmax()
            )

            confidence = float(
                probabilities[index]
            )

        return (
            labels[index],
            confidence,
            None
        )

    except Exception as error:

        return (
            None,
            None,
            str(error)
        )


# ============================================================
# ONLINE-REZEPTSUCHE
# ============================================================

def online_search(ingredient):

    try:

        response = requests.get(
            API + "/filter.php",
            params={"i": ingredient},
            timeout=10
        )

        response.raise_for_status()

        meals = (
            response.json().get("meals") or []
        )

        result = []

        for meal in meals[:5]:

            detail_response = requests.get(
                API + "/lookup.php",
                params={
                    "i": meal["idMeal"]
                },
                timeout=10
            )

            detail_response.raise_for_status()

            details = (
                detail_response.json().get("meals") or []
            )

            if not details:
                continue

            item = details[0]

            items = [
                (
                    item.get(
                        f"strIngredient{i}"
                    ) or ""
                ).strip()
                for i in range(1, 21)
            ]

            items = [
                value for value in items if value
            ]

            result.append((
                item["strMeal"],
                items,
                None,
                0,
                item.get("strInstructions", ""),
                item.get("strSource") or "TheMealDB",
                item.get("strMealThumb") or DEFAULT_RECIPE_IMG
            ))

        return result

    except requests.RequestException:
        return []


# ============================================================
# REZEPTFILTER
# ============================================================

def norm(value):

    return str(value).strip().casefold()


def score(recipe, have, staples):

    missing = [
        item
        for item in recipe["ingredients"]
        if norm(item) not in have
        and norm(item) not in staples
    ]

    return len(missing), missing


def recipe_allowed(recipe, diet, intolerances):

    ingredients_text = [
        norm(item)
        for item in recipe["ingredients"]
    ]

    meat = [
        "fleisch", "hähnchen", "huhn",
        "rind", "schwein", "pute",
        "speck", "schinken", "wurst",
        "fisch", "lachs", "thunfisch"
    ]

    animal_products = [
        "milch", "käse", "feta", "butter",
        "sahne", "joghurt", "ei", "honig"
    ]

    if diet in ["Vegetarisch", "Vegan"]:

        forbidden = meat

        if any(
            ingredient in forbidden
            for ingredient in ingredients_text
        ):
            return False

    if diet == "Vegan":

        forbidden = animal_products + meat

        if any(
            ingredient in forbidden
            for ingredient in ingredients_text
        ):
            return False

    intolerance_words = {

        "Laktose": [
            "milch", "käse", "feta",
            "butter", "sahne", "joghurt"
        ],

        "Gluten": [
            "mehl", "brot", "nudeln",
            "weizen", "gerste", "roggen"
        ],

        "Nüsse": [
            "nuss", "mandel", "haselnuss",
            "cashew", "walnuss"
        ],

        "Erdnüsse": [
            "erdnuss"
        ],

        "Soja": [
            "soja", "tofu"
        ],

        "Ei": [
            "ei", "eier"
        ],

        "Fisch": [
            "fisch", "lachs", "thunfisch"
        ],

        "Meeresfrüchte": [
            "garnele", "krabbe",
            "muschel", "tintenfisch"
        ]
    }

    for intolerance in intolerances:

        forbidden = intolerance_words.get(
            intolerance, []
        )

        for ingredient in ingredients_text:

            if any(
                word in ingredient
                for word in forbidden
            ):
                return False

    return True


# ============================================================
# NAVIGATION
# ============================================================

try:
    page = st.query_params.get(
        "seite", "Start"
    )
except Exception:
    page = "Start"

if page not in [
    "Start",
    "Zutaten",
    "Favoriten",
    "Profil"
]:
    page = "Start"


st.markdown(
    '<div class="brand">Resteküche</div>',
    unsafe_allow_html=True
)


# ============================================================
# STARTSEITE
# ============================================================

if page == "Start":

    st.markdown(
        '<div class="page-title" style="text-align:center">'
        'Was ist noch da?</div>'
        '<div class="sub" style="text-align:center">'
        'Fotografiere deine Zutaten und lasse dir '
        'passende Rezepte vorschlagen.</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="hero">'
        '<div class="cam">📷</div>'
        '<div><strong>Zutaten fotografieren</strong>'
        '<small>Ein Foto pro Zutat aufnehmen</small></div>'
        '</div>',
        unsafe_allow_html=True
    )

    # Kamera aus Profil übernehmen

    if get_setting("camera_enabled", True):

        cam = st.camera_input(
            "Zutat fotografieren",
            label_visibility="collapsed"
        )

    else:

        cam = None

        st.info(
            "Die Kamera ist in deinem Profil deaktiviert."
        )

    files = st.file_uploader(
        "Oder Foto auswählen",
        type=["jpg", "jpeg", "png", "webp"],
        accept_multiple_files=True,
        label_visibility="collapsed"
    )

    pictures = []

    if cam is not None:

        try:
            pictures.append(
                Image.open(cam)
            )
        except Exception:
            st.error("Das Kamerabild konnte nicht gelesen werden.")

    for file in files or []:

        try:
            pictures.append(
                Image.open(file)
            )
        except Exception:
            st.warning(
                f"Bild {file.name} konnte nicht gelesen werden."
            )

    if pictures and st.button(
        "Zutaten erkennen",
        key="detect_btn"
    ):

        st.session_state.predictions = []

        with st.spinner(
            "Die KI analysiert deine Bilder ..."
        ):

            for image in pictures:

                name, confidence, error = classify(
                    image
                )

                if error:

                    st.error(
                        "Fehler bei der Bilderkennung: "
                        + error
                    )

                    break

                st.session_state.predictions.append(
                    (name, confidence)
                )

    # Erkannte Zutaten

    for i, (name, confidence) in enumerate(
        st.session_state.get("predictions", [])
    ):

        with st.container(border=True):

            st.markdown(
                f"**{name}** · "
                f"{confidence:.0%} Modellbewertung"
            )

            a, b = st.columns(2)

            amount = a.selectbox(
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
                    "1 Packung"
                ],
                key=f"amt{i}"
            )

            category = b.selectbox(
                "Bereich",
                CATEGORIES,
                key=f"cat{i}"
            )

            if st.button(
                "＋ Übernehmen",
                key=f"take{i}"
            ):

                add_ing(
                    name,
                    amount,
                    category
                )

                st.success(
                    "Zutat gespeichert."
                )

    st.caption(
        "Eine Zutat pro Bild. Bitte überprüfe die "
        "Erkennung und bestätige die Menge selbst."
    )

    # Zutatenübersicht

    current = ingredients()

    st.markdown(
        '<div class="section-title">'
        'Erkannte Zutaten</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        "".join(
            f"<span class='chip'>"
            f"{x['name']} · {x['amount']}</span>"
            for x in current[:8]
        )
        or
        "<span class='sub'>Noch keine Zutaten hinzugefügt.</span>",
        unsafe_allow_html=True
    )

    # Rezeptfilter

    st.markdown(
        '<div class="section-title">'
        'Rezeptvorschläge</div>',
        unsafe_allow_html=True
    )

    profile = get_profile()

    c1, c2 = st.columns(2)

    time_limit = c1.selectbox(
        "Zeit",
        [
            "Beliebig",
            "Unter 20 Min.",
            "Unter 30 Min.",
            "Unter 45 Min."
        ]
    )

    show_online = c2.toggle(
        "Online-Rezepte",
        False
    )

    st.caption(
        f"Ernährungsweise: {profile['diet']} · "
        f"Portionen: {profile['portions']}"
    )

    # Online-Rezepte suchen

    if show_online and current:

        with st.spinner(
            "Suche Online-Rezepte ..."
        ):

            found = []

            for ingredient in current[:3]:

                found += online_search(
                    ingredient["name"]
                )

            with db() as c:

                for (
                    name,
                    items,
                    minutes,
                    vegetarian,
                    instructions,
                    source,
                    image
                ) in found:

                    c.execute(
                        """
                        INSERT OR IGNORE INTO recipes(
                            name,ingredients,minutes,
                            vegetarian,instructions,source,image
                        )
                        VALUES(?,?,?,?,?,?,?)
                        """,
                        (
                            name,
                            json.dumps(
                                items,
                                ensure_ascii=False
                            ),
                            minutes,
                            vegetarian,
                            instructions,
                            source,
                            image
                        )
                    )

    # Rezepte bewerten

    have = {
        norm(x["name"])
        for x in current
    }

    staples = {
        norm(x)
        for x in get_staples()
    }

    limits = {
        "Unter 20 Min.": 20,
        "Unter 30 Min.": 30,
        "Unter 45 Min.": 45
    }

    limit = limits.get(
        time_limit,
        999
    )

    ranked = []

    for recipe in get_recipes():

        if (
            recipe["minutes"]
            and recipe["minutes"] > limit
        ):
            continue

        if not recipe_allowed(
            recipe,
            profile["diet"],
            profile["intolerances"]
        ):
            continue

        missing, extra = score(
            recipe,
            have,
            staples
        )

        ranked.append(
            (missing, recipe, extra)
        )

    ranked.sort(
        key=lambda item: (
            item[0],
            item[1]["minutes"] or 999
        )
    )

    exact = [
        item for item in ranked
        if item[0] == 0
    ]

    shown = exact if exact else ranked

    if not exact and shown:

        st.markdown(
            '<div class="missing">'
            'Keine vollständigen Treffer – '
            'hier sind Vorschläge mit möglichst '
            'wenigen zusätzlichen Zutaten.'
            '</div>',
            unsafe_allow_html=True
        )

    if not shown:

        st.info(
            "Keine passenden Rezepte gefunden. "
            "Passe deine Filter oder Einstellungen an."
        )

    # Rezepte anzeigen

    for missing, recipe, extra in shown[:5]:

        with st.container(border=True):

            a, b = st.columns(
                [1.15, 1.85],
                vertical_alignment="center"
            )

            with a:

                st.image(
                    recipe["image"],
                    use_container_width=True
                )

            with b:

                st.markdown(
                    f"<div class='recipe-name'>"
                    f"{recipe['name']}</div>",
                    unsafe_allow_html=True
                )

                st.markdown(
                    f"<div class='meta'>"
                    f"◷ {recipe['minutes'] or '—'} Min. · "
                    f"{len(recipe['ingredients']) - missing}"
                    f"/{len(recipe['ingredients'])} Zutaten"
                    f"</div>",
                    unsafe_allow_html=True
                )

                st.caption(
                    f"Für {profile['portions']} Personen"
                )

                if extra:

                    st.markdown(
                        "<div class='missing'>Fehlt: "
                        + ", ".join(extra)
                        + "</div>",
                        unsafe_allow_html=True
                    )

                else:

                    st.caption(
                        "✓ Alle Zutaten vorhanden"
                    )

            act1, act2 = st.columns(
                [3, 1],
                vertical_alignment="center"
            )

            with act1:

                if st.button(
                    "Rezept ansehen ›",
                    key=f"view{recipe['id']}"
                ):

                    st.session_state.open_recipe = (
                        None
                        if st.session_state.get(
                            "open_recipe"
                        ) == recipe["id"]
                        else recipe["id"]
                    )

            with act2:

                if st.button(
                    "♥" if recipe["fav"] else "♡",
                    key=f"heart{recipe['id']}"
                ):

                    favorite(
                        recipe["id"],
                        not bool(recipe["fav"])
                    )

                    st.rerun()

            if (
                st.session_state.get("open_recipe")
                == recipe["id"]
            ):

                with st.expander(
                    "Zubereitung",
                    expanded=True
                ):

                    st.write(
                        recipe["instructions"]
                    )

                    st.write(
                        "**Zutaten:** "
                        + ", ".join(
                            recipe["ingredients"]
                        )
                    )

                    if recipe["source"].startswith(
                        "http"
                    ):

                        st.link_button(
                            "Originalrezept öffnen",
                            recipe["source"]
                        )


# ============================================================
# ZUTATEN
# ============================================================

elif page == "Zutaten":

    st.markdown(
        '<div class="page-title">Meine Zutaten</div>'
        '<div class="sub">Behalte den Überblick über deine Zutaten.</div>',
        unsafe_allow_html=True
    )

    query = st.text_input(
        "⌕ Zutat suchen",
        placeholder="Zutat suchen"
    )

    category_filter = st.radio(
        "Bereich",
        [
            "Alle",
            "Gemüse",
            "Obst",
            "Kühlregal",
            "Vorrat",
            "Sonstiges"
        ],
        horizontal=True,
        label_visibility="collapsed"
    )

    for item in ingredients():

        if (
            query
            and query.casefold()
            not in item["name"].casefold()
        ):
            continue

        if (
            category_filter != "Alle"
            and category_filter != item["category"]
        ):
            continue

        with st.container(border=True):

            a, b = st.columns(
                [2.2, 1],
                vertical_alignment="center"
            )

            with a:

                st.markdown(
                    f"**{item['name']}**"
                )

                st.caption(
                    f"{item['category']} · {item['amount']}"
                )

            with b:

                btn_l, btn_r = st.columns(2)

                if btn_l.button(
                    "✎",
                    key=f"edit{item['id']}"
                ):

                    st.session_state.edit = item["id"]

                if btn_r.button(
                    "✕",
                    key=f"delete{item['id']}"
                ):

                    with db() as c:

                        c.execute(
                            "DELETE FROM ingredients WHERE id=?",
                            (item["id"],)
                        )

                    st.rerun()

        if (
            st.session_state.get("edit")
            == item["id"]
        ):

            with st.form(
                f"editform{item['id']}"
            ):

                amount = st.text_input(
                    "Menge",
                    item["amount"]
                )

                category = st.selectbox(
                    "Bereich",
                    CATEGORIES,
                    index=(
                        CATEGORIES.index(item["category"])
                        if item["category"] in CATEGORIES
                        else 0
                    )
                )

                if st.form_submit_button(
                    "Speichern"
                ):

                    with db() as c:

                        c.execute(
                            """
                            UPDATE ingredients
                            SET amount=?,category=?
                            WHERE id=?
                            """,
                            (
                                amount,
                                category,
                                item["id"]
                            )
                        )

                    st.session_state.pop(
                        "edit",
                        None
                    )

                    st.rerun()

    # Neue Zutat

    st.markdown(
        '<div class="section-title">'
        'Neue Zutat hinzufügen</div>',
        unsafe_allow_html=True
    )

    with st.form(
        "new",
        clear_on_submit=True
    ):

        name = st.text_input(
            "Zutat hinzufügen",
            placeholder="z. B. Karotte"
        )

        amount = st.text_input(
            "Menge",
            "Menge offen"
        )

        category = st.selectbox(
            "Bereich",
            CATEGORIES
        )

        if st.form_submit_button(
            "＋ Zutat hinzufügen"
        ):

            if name.strip():

                add_ing(
                    name,
                    amount,
                    category
                )

                st.success(
                    "Zutat hinzugefügt."
                )

                st.rerun()

    # Vorrat

    st.markdown(
        '<div class="section-title">'
        'Immer vorrätig</div>',
        unsafe_allow_html=True
    )

    st.caption(
        "Diese Zutaten gelten bei der Rezeptsuche als vorhanden."
    )

    active_staples = set(
        get_staples()
    )

    for staple in STAPLES:

        enabled = st.toggle(
            staple,
            value=staple in active_staples,
            key=f"staple{staple}"
        )

        with db() as c:

            c.execute(
                """
                UPDATE staples
                SET enabled=?
                WHERE name=?
                """,
                (
                    int(enabled),
                    staple
                )
            )


# ============================================================
# FAVORITEN
# ============================================================

elif page == "Favoriten":

    st.markdown(
        '<div class="page-title">Meine Favoriten</div>'
        '<div class="sub">Deine liebsten Rezepte auf einen Blick.</div>',
        unsafe_allow_html=True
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

            a, b = st.columns(
                [1.15, 1.85],
                vertical_alignment="center"
            )

            with a:

                st.image(
                    recipe["image"],
                    use_container_width=True
                )

            with b:

                st.markdown(
                    f"<div class='recipe-name'>"
                    f"{recipe['name']}</div>"
                    f"<div class='meta'>"
                    f"◷ {recipe['minutes'] or '—'} Min."
                    f"</div>",
                    unsafe_allow_html=True
                )

            act1, act2 = st.columns(2)

            with act1:

                if st.button(
                    "Rezept ansehen",
                    key=f"fview{recipe['id']}"
                ):

                    st.session_state.favopen = (
                        None
                        if st.session_state.get(
                            "favopen"
                        ) == recipe["id"]
                        else recipe["id"]
                    )

            with act2:

                if st.button(
                    "♥ Entfernen",
                    key=f"fdel{recipe['id']}"
                ):

                    favorite(
                        recipe["id"],
                        False
                    )

                    st.rerun()

            if (
                st.session_state.get("favopen")
                == recipe["id"]
            ):

                st.write(
                    recipe["instructions"]
                )

                st.write(
                    "**Zutaten:** "
                    + ", ".join(
                        recipe["ingredients"]
                    )
                )


# ============================================================
# PROFIL UND EINSTELLUNGEN
# ============================================================

elif page == "Profil":

    st.markdown(
        '<div class="page-title">Profil & Einstellungen</div>'
        '<div class="sub">Verwalte deine Einstellungen und Präferenzen.</div>',
        unsafe_allow_html=True
    )

    profile = get_profile()

    # Profilübersicht

    with st.container(border=True):

        st.markdown("### 👤 Mein Profil")

        st.write(
            "Schön, dass du Lebensmittel rettest!"
        )

        st.caption(
            f"{len(ingredients())} Zutaten bisher erfasst."
        )

    # Ernährungsweise

    with st.container(border=True):

        st.markdown(
            "### ♧ Ernährungsweise"
        )

        diet = st.selectbox(
            "Welche Ernährungsweise bevorzugst du?",
            DIETS,
            index=(
                DIETS.index(profile["diet"])
                if profile["diet"] in DIETS
                else 0
            ),
            key="profile_diet"
        )

        if diet != profile["diet"]:

            save_setting(
                "diet",
                diet
            )

            st.success(
                "Ernährungsweise gespeichert."
            )

    # Unverträglichkeiten

    with st.container(border=True):

        st.markdown(
            "### ♡ Unverträglichkeiten"
        )

        intolerances = st.multiselect(
            "Welche Zutaten möchtest du vermeiden?",
            INTOLERANCES,
            default=[
                item
                for item in profile["intolerances"]
                if item in INTOLERANCES
            ],
            key="profile_intolerances"
        )

        if intolerances != profile["intolerances"]:

            save_setting(
                "intolerances",
                intolerances
            )

            st.success(
                "Unverträglichkeiten gespeichert."
            )

        st.caption(
            "Die Auswahl wird bei den Rezeptvorschlägen berücksichtigt. "
            "Sie ersetzt keine medizinische Allergenprüfung."
        )

    # Standard-Portionen

    with st.container(border=True):

        st.markdown(
            "### ◷ Standard-Portionen"
        )

        portions = st.selectbox(
            "Für wie viele Personen kochst du normalerweise?",
            PORTION_OPTIONS,
            index=(
                PORTION_OPTIONS.index(
                    profile["portions"]
                )
                if profile["portions"] in PORTION_OPTIONS
                else 1
            ),
            key="profile_portions"
        )

        if portions != profile["portions"]:

            save_setting(
                "portions",
                portions
            )

            st.success(
                "Standard-Portionen gespeichert."
            )

    # Vorratszutaten

    with st.container(border=True):

        st.markdown(
            "### ▣ Immer vorrätige Zutaten"
        )

        st.caption(
            "Aktiviere Zutaten, die du normalerweise immer zu Hause hast."
        )

        active_staples = set(
            get_staples()
        )

        for staple in STAPLES:

            enabled = st.checkbox(
                staple,
                value=staple in active_staples,
                key=f"profile_staple_{staple}"
            )

            with db() as c:

                c.execute(
                    """
                    UPDATE staples
                    SET enabled=?
                    WHERE name=?
                    """,
                    (
                        int(enabled),
                        staple
                    )
                )

    # KI-Einstellungen

    with st.container(border=True):

        st.markdown(
            "### ✧ KI-Zutaten-Erkennung"
        )

        st.write(
            "Die App verwendet OpenCLIP für die "
            "automatische Erkennung von Lebensmitteln."
        )

        st.caption(
            "Keine Anmeldung, kein API-Key und kein "
            "kostenpflichtiger KI-Zugang erforderlich."
        )

        st.caption(
            "Beim ersten Start wird das Modell aus dem Internet "
            "heruntergeladen. Anschließend erfolgt die "
            "Bilderkennung lokal."
        )

        if st.button(
            "KI-Modell laden",
            key="load_ai_profile"
        ):

            with st.spinner(
                "KI-Modell wird geladen ..."
            ):

                try:

                    load_ai()

                    st.success(
                        "KI-Modell erfolgreich geladen."
                    )

                except Exception as error:

                    st.error(
                        f"Fehler beim Laden: {error}"
                    )

    # Datenschutz und Kamera

    with st.container(border=True):

        st.markdown(
            "### ♙ Datenschutz & Kamera"
        )

        camera_enabled = st.toggle(
            "Kamera verwenden",
            value=profile["camera_enabled"],
            key="profile_camera"
        )

        if camera_enabled != profile["camera_enabled"]:

            save_setting(
                "camera_enabled",
                camera_enabled
            )

            st.success(
                "Kameraeinstellung gespeichert."
            )

        st.caption(
            "Wenn die Kamera deaktiviert ist, kannst du weiterhin "
            "Bilder über die Dateiauswahl hochladen."
        )

        st.caption(
            "Die OpenCLIP-Bilderkennung läuft lokal. "
            "Für den erstmaligen Modell-Download wird eine "
            "Internetverbindung benötigt."
        )

    # Statistik

    with st.container(border=True):

        st.markdown(
            "### 🌱 Dein Beitrag"
        )

        st.markdown(
            f"**{len(ingredients())} Zutaten erfasst**"
        )

        st.caption(
            "Danke, dass du Lebensmittel rettest!"
        )


# ============================================================
# UNTERE NAVIGATION
# ============================================================

navigation = [
    ("Start", "⌂"),
    ("Zutaten", "♜"),
    ("Favoriten", "♡"),
    ("Profil", "♙")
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
    + '</div>',
    unsafe_allow_html=True
)
