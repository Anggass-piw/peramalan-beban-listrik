# peramalan-beban-listrik

![Language](https://img.shields.io/badge/Language-Python-3776AB?style=flat-square)
![Category](https://img.shields.io/badge/Domain-Energi%20%26%20Air-F59E0B?style=flat-square)
![Portfolio](https://img.shields.io/badge/Portfolio-Indonesia%20Applied%20Math-0F172A?style=flat-square)

Peramalan beban listrik per jam: fitur kalender + lag, model LightGBM, evaluasi jam puncak (presisi/recall), dan grafik aktual vs prakiraan.

![Preview peramalan-beban-listrik](assets/preview.png)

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

---

> Bagian dari portofolio **100 Proyek Matematika Terapan & Pemodelan Data Indonesia** oleh [@Anggass-piw](https://github.com/Anggass-piw).
