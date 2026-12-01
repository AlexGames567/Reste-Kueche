# Resteküche – Streamlit-App

Mobile-first Streamlit-Prototyp nach dem bereitgestellten Design: Start, Zutaten, Favoriten und Profil.

## Installation (Python 3.10)

```bash
python3.10 -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

## Teachable Machine einbinden

1. In Teachable Machine ein **Image Project** öffnen.
2. **Export Model → TensorFlow → Keras** wählen.
3. `keras_model.h5` und `labels.txt` in `models/` kopieren.
4. App starten bzw. neu starten.

Festgelegte Kombination: Python **3.10**, TensorFlow **2.12.1**, Keras **2.12.0**, NumPy **1.23.5**. Damit wird bewusst Keras 3 vermieden, das bei klassischen Teachable-Machine-H5-Exports Kompatibilitätsprobleme verursachen kann. Nicht TensorFlow 2.16+/Keras 3 installieren, ohne den Export neu zu testen.

Der Standard-Image-Export erwartet üblicherweise 224×224 RGB. Die App skaliert auf 224×224 und normalisiert mit `(Pixel / 127.5) - 1`. Prüfe bei abweichendem Export `model.input_shape` und die Normalisierung.

## Enthaltene Funktionen

- Kameraaufnahme und Mehrfach-Upload; jedes Bild wird einzeln klassifiziert.
- Erkanntes Label und Modell-Konfidenz, danach manuelle Übernahme.
- Zutatenliste mit Suche, Kategorien, Mengenangabe und Löschen.
- Immer-vorrätige Zutaten wie Salz, Öl, Zucker, Pfeffer, Mehl.
- Lokale Rezeptdatenbank (`data/recipes.json`).
- Filter: Zeit, vegetarisch, wenig Abwasch.
- Rezept-Ranking: vollständige Treffer zuerst; sonst Rezepte mit möglichst wenigen fehlenden Zutaten.
- Favoriten.
- Optionale Online-Rezeptsuche über TheMealDB (Internet erforderlich).

## Wichtige Modellgrenze

Dein Modell klassifiziert nur **eine Zutat pro Bild**. Es kann damit keine zuverlässige Menge oder mehrere Zutaten im selben Bild bestimmen. Die App fragt die Menge daher bewusst beim Nutzer ab, statt eine nicht vorhandene KI-Funktion vorzutäuschen.

## Grenzen des Prototyps

- TheMealDB ist eine optionale externe Quelle; bei fehlendem Internet bleibt die lokale Datenbank nutzbar.
- „Wenig Abwasch“ ist im Demo-Datensatz nur näherungsweise über die Zutatenzahl umgesetzt.
- Zutaten und Favoriten liegen im Streamlit-Session-State; Rezepte in JSON. Für mehrere Nutzer und dauerhafte persönliche Konten wäre eine Datenbank/Authentifizierung nötig.
