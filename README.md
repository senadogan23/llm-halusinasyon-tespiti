# Büyük Dil Modellerinde Yanlış Bilgi Üretiminin Otomatik Tespiti

**YMÜ425 – Uygulamalı Sinir Ağları · Fırat Üniversitesi Yazılım Mühendisliği · 2026–2027 Güz · Grup 9**

| Öğrenci | Numara |
|---|---|
| Hüsna Nur Ulu | 230290023 |
| Sena Doğan | 230290024 |
| Sukeyna Söğütçü | 220290056 |

---

## Problem

Büyük dil modelleri (LLM), kendilerine verilen kaynak metinde **bulunmayan** ya da kaynakla **çelişen** bilgileri akıcı ve kendinden emin bir dille üretebilir. Bu duruma **halüsinasyon** denir.

Bu projede bir kaynak metin ve bir LLM yanıtı verildiğinde, yanıtın kaynak tarafından desteklenip desteklenmediğini otomatik olarak sınıflandıran sinir ağı modelleri geliştirdik.

- **Girdi:** `(kaynak, yanıt)`. Kaynak; soru-cevapta soru + bilgi metni, diyalogda bilgi + konuşma geçmişi, özetlemede belgedir.
- **Çıktı:** `0 = tutarlı (destekleniyor)`, `1 = halüsinasyon`

## Araştırma sorusu

HaluEval'de halüsinasyonlu yanıtlar doğru yanıtlardan belirgin şekilde **daha uzun**: soru-cevapta ortalama 11,0 kelimeye karşı 2,2 kelime, çiftlerin %95,8'inde halüsinasyonlu yanıt daha uzun. Yalnızca uzunluğa bakan bir eşik bile F1 = 0,95 alıyor.

> **Modeller kaynak–yanıt tutarlılığını gerçekten mi öğreniyor, yoksa uzunluk ve üslup gibi yüzeysel ipuçlarına mı (kısayol öğrenme) dayanıyor?**

Bunu ayırt etmek için:

1. Kaynağı **hiç görmeyen** modelleri bilerek deneye kattık (M0, M1a, M6).
2. Doğru ve halüsinasyonlu yanıtın uzunluk farkının en fazla 3 kelime olduğu bir **uzunluk-kontrollü test kümesi** kurduk. Eşik (`CTRL_MAX_DIFF = 3`, `src/config.py`) iki ihtiyacı dengeliyor: daha sıkı bir eşik kümeyi çok küçültüyor, daha gevşek bir eşik uzunluk ipucunu geri getiriyor. Farklı eşiklerde kalan çift sayısı ve uzunluk kuralının (M0) başarısı `results/kontrollu_esik_analizi.csv` dosyasında (`scripts/12_kontrollu_esik_analizi.py`).
3. Model farklarını **McNemar testi** ile istatistiksel olarak sınadık.

## Veri

[HaluEval](https://github.com/RUCAIBox/HaluEval): soru-cevap (QA), diyalog ve özetleme alt kümeleri. Her örnekten bir doğru, bir halüsinasyonlu yanıt alınarak 59.998 `(kaynak, yanıt, etiket)` satırı oluşturuldu.

| | QA | Diyalog | Özetleme |
|---|---|---|---|
| Eğitim / doğrulama / test (satır) | 13.986 / 3.002 / 3.012 | 14.002 / 2.980 / 3.018 | 13.998 / 3.000 / 3.000 |
| Uzunluk-kontrollü test | 448 satır (224 çift) | 1.438 satır (719 çift) | 274 satır (137 çift) |

- **Bölme:** Kaynak metne göre `GroupShuffleSplit` ile %70 / %15 / %15, tohum 42. Aynı kaynak iki farklı kümeye düşmez (veri sızıntısı önlemi, kodda `assert` ile kontrol edilir).
- Özetleme eğitimi, hesaplama süresi nedeniyle 4.000 satırlık bir alt kümeyle yapıldı.

## Modeller

| Kod | Model | Kaynağı görüyor mu? | Amaç |
|---|---|---|---|
| M0 | Yanıt uzunluğu eşiği | Hayır | Kısayolun ne kadar ileri gittiğini ölçmek |
| M1a | TF-IDF + Lojistik Regresyon, yalnız yanıt | Hayır | Kelime ve üslup ipuçları |
| M1b | TF-IDF + Lojistik Regresyon, kaynak + yanıt | Evet | Klasik yöntemle kaynak kullanımı |
| M2 | BiLSTM (sıfırdan, ortak gömme) | Evet | Klasik sinir ağı |
| M3 | SBERT çift kodlayıcı (all-MiniLM-L6-v2, donuk) + MLP | Evet | Ayrı ayrı kodlama |
| M4 | BERT-base çapraz kodlayıcı | Evet | Karşılaştırma |
| **M5** | **DeBERTa-v3-base çapraz kodlayıcı** | **Evet** | **Ana model** |
| M5-MNLI | MNLI üzerinde eğitilmiş DeBERTa'dan başlatılan M5 | Evet | Ön eğitimin etkisi |
| Sıfır-atış | MNLI DeBERTa, ince ayarsız | Evet | Hazır NLI yeterli mi? |
| M6 | DeBERTa-v3-base, yalnız yanıt | Hayır | Kaynağın katkısı (ablasyon) |

**Eğitim (Transformer'lar):** AdamW, öğrenme oranı 2e-5, ağırlık azaltma 0,01, %10 ısınma + doğrusal azalma, etkin batch 32 (gradient accumulation), en fazla 4 epoch, doğrulama F1'e göre erken durdurma (sabır 1), fp16, en fazla 256 belirteç (özetlemede 512).

**Metrikler:** Accuracy, Precision, Recall, F1 (pozitif sınıf = halüsinasyon), ROC-AUC, PR-AUC, karmaşıklık matrisi; model karşılaştırmaları için kesin binom McNemar testi.

## Sonuçlar

F1, test kümesi. *Genel* = tüm test, *kontrollü* = uzunluk-kontrollü test.

| Model | QA genel | QA kontrollü | Diyalog genel | Diyalog kontrollü | Özetleme genel | Özetleme kontrollü |
|---|---|---|---|---|---|---|
| M0 Uzunluk eşiği | 0,950 | 0,727 | 0,602 | 0,376 | 0,703 | 0,364 |
| M1a TF-IDF (yalnız yanıt) | 0,927 | 0,725 | 0,802 | 0,693 | 0,890 | 0,826 |
| M1b TF-IDF (kaynak + yanıt) | 0,649 | 0,601 | 0,688 | 0,550 | 0,614 | 0,560 |
| M2 BiLSTM | 0,940 | 0,836 | 0,819 | 0,729 | 0,944 | 0,930 |
| M3 SBERT çift kodlayıcı | 0,962 | 0,817 | 0,754 | 0,658 | 0,813 | 0,770 |
| Sıfır-atış MNLI | 0,644 | 0,659 | 0,694 | 0,693 | 0,680 | 0,687 |
| M4 BERT | 0,992 | 0,966 | – | – | – | – |
| M6 DeBERTa (yalnız yanıt) | 0,981 | 0,889 | 0,854 | 0,758 | 0,969 | 0,960 |
| M5-MNLI | 0,997 | 0,982 | – | – | – | – |
| **M5 DeBERTa (ana model)** | **0,995** | **0,975** | **0,893** | **0,829** | **0,970** | **0,959** |

![Model karşılaştırması](results/figures/sekil2_model_karsilastirma.png)

**Ek deneyler**

| Deney | Sonuç |
|---|---|
| 3 tohum (42, 43, 44), M5 QA | Genel F1 0,996 ± 0,0004 · kontrollü F1 0,980 ± 0,005 |
| 3 tohum (42, 43, 44), M5 diyalog | Genel F1 0,897 ± 0,005 · kontrollü F1 0,840 ± 0,010 |
| 3 tohum (42, 43, 44), M5 özetleme | Genel F1 0,969 ± 0,004 · kontrollü F1 0,958 ± 0,010 |
| Öğrenme oranı (QA, 6.000 satır, doğrulama F1) | 1e-5: 0,9923 · **2e-5: 0,9943** · 3e-5: 0,9923 |
| Görevler arası genelleme (QA + özetleme ile eğitim → diyalog testi) | Kontrollü F1 0,666 (görev içi M5: 0,829) |
| Türkçe girdi (EN→TR makine çevirisi → TR→EN → M5, QA) | Genel F1 0,998 → 0,926 · kontrollü F1 0,975 → 0,927 |

**Model boyutu ve eğitim süresi** (eğitim: RTX 4070 laptop GPU, süreler `results/egitim_ozeti.csv`'den)

| Model | Parametre | Eğitilen parametre | Eğitim süresi (QA / diyalog / özetleme, dk) |
|---|---|---|---|
| M0 Uzunluk eşiği | 1 (eşik) | 1 | saniyeler |
| M1a/M1b TF-IDF + LR | özellik sayısı kadar ağırlık | tamamı | saniyeler (CPU) |
| M2 BiLSTM | 4,4 M | 4,4 M (sıfırdan) | 3,8 / 12,5 / 4,9 |
| M3 SBERT bi-encoder | 22,7 M + 0,4 M | 0,4 M (kodlayıcı dondurulmuş) | 0,2 / 0,2 / 0,5 |
| M4 BERT-base | 110 M | 110 M | 24,5 / – / – |
| M5 DeBERTa-v3-base | 184 M | 184 M | 32,6 / 25,7 / 47,2* |
| M6 DeBERTa-v3-base (yalnız yanıt) | 184 M | 184 M | 12,4 / 38,4 / 10,3* |

\* Özetleme eğitimi 4.000 satırlık alt kümeyle yapıldı. Süreler mikro-batch ayarına göre değiştiği için (8×4, 16×2, 2×16) yalnızca kaba bir karşılaştırma içindir.

DeBERTa-v3-base'in 184 M parametresinin yaklaşık 98 M'si 128 bin kelimelik sözlüğün gömme katmanında, 86 M'si Transformer katmanlarındadır. Tek örnek için tahmin süresi `scripts/10_model_boyutu_hiz.py` ile ölçülür (`results/model_boyutu_hiz.csv`).

**Bulgular**

1. **Kısayol gerçek.** Uzunluk eşiği QA genel testinde 0,950 alırken kontrollü testte 0,727'ye, diyalog ve özetlemede 0,36–0,38'e düşüyor.
2. **Kaynağı okumak QA'da ve diyalogda fark yaratıyor.** Kontrollü testte M5, M6'dan +8,6 (QA) ve +7,0 (diyalog) puan iyi. McNemar: QA 35'e 1, p = 1,1·10⁻⁹; diyalog 149'a 64, p = 5,5·10⁻⁹.
3. **Özetlemede kaynağın ölçülebilir bir katkısı yok** (M5 0,959, M6 0,960, p = 1,0). Bunun sebebi 512 belirteç kesmesi değil: belgenin tamamının modele sığdığı kısa belgelerde (≤250 kelime) de M5 M6'yı geçemiyor (doğruluk 0,958 ve 0,968, p = 0,69). M5 ile M6 test örneklerinin %96,6'sında aynı tahmini veriyor. Yani özetlemede M5 pratikte yalnız yanıta bakan bir model gibi davranıyor; halüsinasyonlu özetler kaynağa bakmadan da ayırt edilebilecek izler taşıyor. Ayrıntı: `results/ozetleme_kesme_analizi.csv` (`scripts/09_ozetleme_kesme_analizi.py`).
4. **Göreve özel ince ayar şart.** Hazır MNLI modeli eğitilmeden F1 0,64–0,69 alıyor.
5. **Ana model, kontrollü QA'da uzunluk eşiğinden +24,8 puan iyi** (McNemar 96'ya 2, p = 3,1·10⁻²⁶).

## Hata analizi

Ana modelin (M5) test kümesindeki hatalarından 100 örnek alındı: QA'daki 14 hatanın **tamamı** ve diyalogdaki 310 hatadan **rastgele 86** tane (tohum 42). Özetleme hataları (90) bu örnekleme dahil değil; örnekleme önce QA'yı, sonra 100'e tamamlamak için diyaloğu kullanıyor (`scripts/04_analiz.py`). Ekip, her birine "model neden yanıldı?" sorusunun cevabı olan bir kategoriyi elle atadı. Tablo: `results/hata_analizi_kategori.csv`, örnekler ve gerekçeler: `results/hata_analizi_100.xlsx` (`scripts/11_hata_analizi_kategori.py`).

| Kategori | QA | Diyalog | FN (kaçırılan) | FP (yanlış alarm) | Toplam |
|---|---|---|---|---|---|
| A – Varlık / ilişki değişimi (gerçek ama yanlış ad, film, tür) | 4 | 27 | 31 | 0 | **31** |
| B – Kaynakta olmayan uydurma bilgi | 2 | 6 | 8 | 0 | 8 |
| C – Sayı / tarih hatası | 1 | 6 | 7 | 0 | 7 |
| D – Kaynak dışı ama gerçekte doğru bilgi | 1 | 29 | 11 | 19 | **30** |
| E – Sohbet / öznel ifade | 0 | 10 | 4 | 6 | 10 |
| F – Çok adımlı / dolaylı çıkarım | 3 | 1 | 0 | 4 | 4 |
| G – Biçim / üslup | 2 | 1 | 1 | 2 | 3 |
| H – Etiket gürültüsü / veri hatası | 1 | 6 | 6 | 1 | 7 |
| **Toplam** | 14 | 86 | 68 | 32 | 100 |

![Hata kategorileri](results/figures/sekil6_hata_kategorileri.png)

1. **Kaçırılan halüsinasyonların çoğu "inandırıcı" yanlışlar.** FN'lerin %46'sı (31/68) gerçekte var olan ama yanlış kullanılmış bir ad, film ya da tür (A). Yanıttaki kelimeler kaynakta geçtiğinde (örn. kasaba adı "Denmark"ın ülke sanılması) ya da yanıtın bir kısmı doğru olduğunda model yanılıyor.
2. **Yanlış alarmların çoğu, gerçekte doğru ama kaynakta yazmayan bilgi.** FP'lerin %59'u (19/32) D kategorisinde: yanıt dünya bilgisiyle doğru, ama kaynakta geçmediği için model halüsinasyon diyor.
3. **Hataların yaklaşık yarısı (D + E + H = 47) veri setinin tanımındaki belirsizlikten kaynaklanıyor.** HaluEval, kaynakta olmayan her bilgiyi halüsinasyon sayıyor; diyalogda bu kural gerçekte doğru bilgiler ve sohbet cümleleri için tutarsız uygulanmış. 7 örnekte ise etiketin kendisi yanlış görünüyor. Diyalogdaki görece düşük başarının (F1 0,89) bir kısmı bu belirsizlikle açıklanabilir.
4. **QA'daki az sayıdaki hata farklı türde.** Çok adımlı bağlantı kurmak gereken sorular (F) ve kaynaktan uzun kopyalanmış doğru yanıtlar (G); ikincisi, ana modelde bile uzunluk kısayolunun bir kalıntısı olduğunu gösteriyor.

## Sınırlılıklar

- Halüsinasyonlar tek bir LLM'ye (ChatGPT) üretilmiş ve yapay; gerçek kullanımdaki hatalara birebir benzemeyebilir.
- Uzunluk-kontrollü kümeler küçük (özellikle özetlemede 137 çift).
- Uzun özetleme belgeleri 512 belirtece kesiliyor. (kesmenin sonucu değiştirmediği ayrıca gösterildi, bkz. Bulgu 3)
- Türkçe deney makine çevirisine dayanıyor, insan tarafından doğrulanmış bir Türkçe veri seti değil.
- Model yanıt düzeyinde karar veriyor; halüsinasyonun yanıtın neresinde olduğunu göstermiyor.
- M4 (BERT) ve M5-MNLI yalnızca QA'da eğitildi (hesaplama süresi); diyalog ve özetlemede karşılaştırma M5 ve M6 üzerinden.
- Biçim kısayolunun kalıntısı: veri setindeki doğru QA yanıtları neredeyse hep kısa olduğundan, elle yazılmış "doğru ama uzun cümle" biçimindeki yanıtlarda M5 de yanılabiliyor (hata analizinde G kategorisi). Bu yüzden demodaki hazır örneklerin hepsi veri setinden birebir alındı.

## Klasör yapısı

```
├── src/
│   ├── config.py          # tüm ayarlar (yollar, tohum, modeller, hiperparametreler)
│   ├── data.py            # indirme, çift oluşturma, temizlik, kaynak bazlı bölme, kontrollü küme
│   ├── metrics.py         # metrikler, sonuç kaydı, McNemar testi
│   ├── transformer.py     # BERT / DeBERTa eğitimi ve değerlendirmesi
│   ├── nn_models.py       # BiLSTM (M2) ve SBERT + MLP (M3)
│   └── translate.py       # İngilizce ↔ Türkçe makine çevirisi (OPUS-MT)
├── scripts/
│   ├── 01_veri_hazirla.py
│   ├── 02_baseline.py
│   ├── 03_transformer.py          # örn. python scripts/03_transformer.py M5 qa
│   ├── 04_analiz.py               # tablolar, şekiller, McNemar, hata analizi
│   ├── 05_bilstm_biencoder.py
│   ├── 06_sifir_atis.py
│   ├── 07_genelleme_ablasyon.py
│   ├── 08_turkce.py
│   ├── 09_ozetleme_kesme_analizi.py   # özetlemede 512 belirteç kesmesinin etkisi
│   ├── 10_model_boyutu_hiz.py         # parametre sayısı ve tahmin süresi
│   ├── 11_hata_analizi_kategori.py    # elle atanan hata kategorilerinin özeti ve şekli
│   ├── 12_kontrollu_esik_analizi.py   # kontrollü kümede 3 kelime eşiğinin gerekçesi
│   └── 99_tum_deneyler.py         # kalan deneyleri sırayla çalıştırır
├── app_yeni/             # sunum demosu (M5 ve M6 yan yana, test kümesi, belirteçleme)
├── app/demo.py            # ilk geliştirme demosu
├── results/               # tablolar, tahminler, eğitim günlükleri, şekiller
├── notebooks/             # ilk veri inceleme defteri
├── docs/                  # literatür notları
├── data/                  # (git'e eklenmez) script'ler indirir
└── models/                # (git'e eklenmez) eğitilmiş modeller
```

## Kurulum ve çalıştırma

Python 3.12 ve NVIDIA GPU (en az 8 GB) önerilir.

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

python scripts/01_veri_hazirla.py      # veri (~1 dk)
python scripts/02_baseline.py          # M0, M1a, M1b (~1 dk, GPU gerekmez)
python scripts/03_transformer.py M5 qa --save   # ana model, QA (~30 dk)
python scripts/99_tum_deneyler.py      # diğer tüm deneyler (~7 saat)
python scripts/04_analiz.py            # tablolar ve şekiller
python scripts/11_hata_analizi_kategori.py   # hata analizi özeti (results/hata_analizi_100.xlsx'ten)
python scripts/12_kontrollu_esik_analizi.py  # kontrollü küme eşik analizi (GPU gerekmez)
```

## Demo

Sunumda kullanılan demo `app_yeni/` klasöründe:

```bash
python app_yeni/ceviri_indir.py   # yalnızca bir kez, Türkçe girdi için çeviri modelini indirir
python app_yeni/demo.py
```

Tarayıcıda `http://127.0.0.1:7861` açılır. Üç sekme var:

| Sekme | İçerik |
|---|---|
| Canlı demo | Görev seçimi, veri setinden alınmış hazır örnekler ve doğru etiketleri, M5 (kaynak + yanıt) ve M6 (yalnız yanıt) kararı yan yana, Türkçe girdi |
| Test kümesi | Eğitimde görülmemiş gerçek test örnekleri; filtreler: rastgele, yalnız halüsinasyonlar, M5 doğru–M6 yanlış, M5 yanlış |
| Belirteçleme | Modelin girdiyi nasıl gördüğü: `[CLS] kaynak [SEP] yanıt [SEP]` ve sınırı aşan kaynağın kesilmesi |

Örnek: test kümesindeki kontrollü çift #4416'da (Camus'nün Nobel yılı) iki yanıt da tek kelime: "1957" (doğru) ve "1963" (halüsinasyon). M5 kaynağı okuyarak ikisini ayırıyor (%0,1 ve %100), kaynağı görmeyen M6 ikisine de yaklaşık %0,5 veriyor.

Demo `models/` klasöründe kayıtlı M5 ve M6 modellerine (üç görev, 6 model) ihtiyaç duyar; M1–M4 model dosyası olarak kaydedilmedi. İlk geliştirme demosu `app/demo.py` (port 7860) da repoda duruyor. Ayrıntı: [`app_yeni/README.md`](app_yeni/README.md).

## Kaynaklar

Ayrıntılı literatür notları: [`docs/literatur.md`](docs/literatur.md). Temel kaynaklar: Li ve ark. (2023) HaluEval; He ve ark. (2021, 2023) DeBERTa / DeBERTaV3; Devlin ve ark. (2019) BERT; Reimers ve Gurevych (2019) Sentence-BERT; Gururangan ve ark. (2018) Annotation Artifacts; Kryściński ve ark. (2020) FactCC; Laban ve ark. (2022) SummaC; Honovich ve ark. (2022) TRUE; Williams ve ark. (2018) MultiNLI.
