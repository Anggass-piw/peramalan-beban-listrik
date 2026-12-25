# peramalan-beban-listrik

Peramalan beban listrik per jam: fitur kalender + lag, model LightGBM, evaluasi jam puncak (presisi/recall), dan grafik aktual vs prakiraan.

## Struktur Proyek

```
peramalan-beban-listrik/
├── .gitignore
├── requirements.txt
├── data/
│   ├── hourly_load.csv
├── models/
├── src/
│   ├── calendar_features.py
│   ├── peak_eval.py
│   ├── train_forecast.py
```

## Cara Menjalankan

```bash
pip install -r requirements.txt
python src/train_forecast.py
python src/peak_eval.py
```

Model tersimpan di `models/load_model.txt`; grafik di `beban_listrik.png`.

## Catatan Data

Data di folder `data/` adalah data sintetis/contoh yang dihasilkan dengan seed tetap
agar proyek dapat dijalankan langsung. Ganti dengan data asli (BMKG, BPS, OpenStreetMap,
dsb.) dengan skema kolom yang sama.

## Lisensi

MIT
