# Resteküche

## Start
Python 3.10 verwenden:
```bash
python3.10 -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Teachable Machine
Export Model > TensorFlow > Keras und `keras_model.h5` sowie `labels.txt` in `models/` kopieren.

Versionen: Python 3.10, TensorFlow 2.12.1, Keras 2.12.0, NumPy 1.23.5. Keras 3 / TensorFlow 2.16+ vermeiden, solange das klassische H5-Modell verwendet wird. Standard-Image-Projekte: 224x224 RGB, `(Pixel / 127.5) - 1`.

## Datenbank und Ansichten
Beim Start wird `data/restekueche.sqlite3` automatisch angelegt. Tabellen: Zutaten, Rezepte, Favoriten, Vorratszutaten, Einstellungen. Die vier Ansichten folgen der bereitgestellten Vorlage und werden über eine feste Bottom-Navigation (Start, Zutaten, Favoriten, Profil) aufgerufen. Rezeptkarten sind mit Beispieldaten vorbelegt. Online-Rezepte können optional von TheMealDB ergänzt werden.

Die App bietet Zutatenfotografie (ein Bild je Zutat), manuelle Mengenbestätigung, Zutatenverwaltung, Immer-vorrätig-Schalter, Zeit-/Vegetarisch-Filter, Favoriten und Vorschläge mit minimal fehlenden Zutaten. Mengen werden nicht durch die KI geschätzt, da das trainierte Modell nur eine Zutatenklasse pro Bild erkennt.
