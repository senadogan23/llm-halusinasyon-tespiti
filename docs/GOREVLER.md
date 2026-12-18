# Görev Dağılımı ve Durum

> Görevler rollere göre dağıtılmıştır; ancak tüm ekip üyeleri projenin her aşamasından sorumludur ve sunumda her bölüme dair sorulara cevap verebilmelidir.

## Sunumdaki bölümler

| Kişi | Sunum bölümü | Kapsam |
|---|---|---|
| Hüsna Nur Ulu | Problem ve akademik çerçeve | Halüsinasyon nedir, neden önemli, HaluEval, literatür ve bizim farkımız |
| Sena Doğan | Yöntem ve teknik | Veri hazırlama, kısayol ve uzunluk-kontrollü test, modeller, eğitim ayarları, canlı demo |
| Sukeyna Söğütçü | Sonuçlar ve analiz | Sonuç tabloları, karmaşıklık matrisleri, McNemar, hata analizi, genelleme ve Türkçe deneyleri, sınırlılıklar |

## Tamamlananlar

| # | Görev | Çıktı |
|---|---|---|
| 1 | Veri hazırlama: HaluEval QA, diyalog, özetleme; kaynak bazlı bölme; uzunluk-kontrollü test kümesi | `scripts/01_veri_hazirla.py`, `results/veri_boyutlari.csv` |
| 2 | Referans modeller: M0 uzunluk eşiği, M1a/M1b TF-IDF + LR | `scripts/02_baseline.py` |
| 3 | M2 BiLSTM, M3 SBERT bi-encoder | `scripts/05_bilstm_biencoder.py` |
| 4 | M4 BERT, M5 DeBERTa-v3 (ana model), M6 yalnız-yanıt ablasyonu, M5-MNLI | `scripts/03_transformer.py` |
| 5 | Sıfır-atış MNLI, görevler arası genelleme, öğrenme oranı karşılaştırması, 3 tohum (QA, diyalog, özetleme) | `scripts/06_*`, `scripts/07_*` |
| 6 | Türkçe çeviri deneyi | `scripts/08_turkce.py` |
| 7 | Tablolar, şekiller, McNemar testi, hata analizi örnekleri | `scripts/04_analiz.py`, `results/` |
| 8 | Özetlemede 512 belirteç kesmesinin etkisi analizi | `scripts/09_ozetleme_kesme_analizi.py` |
| 9 | Model boyutu ve tahmin hızı | `scripts/10_model_boyutu_hiz.py`, `results/model_boyutu_hiz.csv` |
| 10 | İlk geliştirme demosu | `app/demo.py` |
| 11 | Literatür notları ve literatürle karşılaştırma | `docs/literatur.md` |
| 12 | Hata analizi: 100 hatalı tahminin elle kategorize edilmesi, özet tablo ve şekil | `results/hata_analizi_100.xlsx`, `scripts/11_hata_analizi_kategori.py`, README > Hata analizi |
| 13 | Sunum demosu: M5 ve M6 yan yana, test kümesi, belirteçleme | `app_yeni/` |
| 14 | Kontrollü kümede 3 kelime eşiğinin gerekçesi | `scripts/12_kontrollu_esik_analizi.py`, `results/kontrollu_esik_analizi.csv` |

## Kalanlar

| # | Görev | Durum |
|---|---|---|
| 1 | Demonun yedek ekran kaydı ve ekran görüntüleri | Planlandı |
| 2 | Slaytlar, provalar | Devam ediyor (sunum 22 Aralık) |
