Lege hier die beiden Dateien aus dem Teachable Machine Export ab:
- keras_model.h5
- labels.txt

Wähle in Teachable Machine: Export Model > TensorFlow > Keras.
Das Modell muss ein Image Project mit 224x224 Eingabe sein (Standard bei TM).
labels.txt enthält eine Klasse pro Zeile, optional mit vorangestelltem Index.
Die App verwendet RGB und Normalisierung (Pixel / 127.5) - 1.
