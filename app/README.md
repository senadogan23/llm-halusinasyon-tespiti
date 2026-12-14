# Gradio demo

Kaynak metin ve bir LLM yanıtı girildiğinde yanıtın halüsinasyon olasılığını gösteren web arayüzü.

## Çalıştırma

Repo kök klasöründe, sanal ortam açıkken:

```
python app/demo.py
```

Tarayıcıda `http://127.0.0.1:7860` açılır. İnternet gerekmez; modeller yerel GPU'da, yoksa CPU'da çalışır.

## Gerekenler

Demo, eğitilmiş modelleri `models/` klasöründe arar. Her model kendi klasöründedir ve içinde `proje_bilgisi.json` bulunur:

```
models/
├── M5_qa/  M5_dialogue/  M5_summarization/     # ana model (kaynak + yanıt)
└── M6_qa/  M6_dialogue/  M6_summarization/     # yalnız-yanıt modeli (kısayol karşılaştırması için)
```

Modeller GitHub'da değildir (her biri yaklaşık 0,7 GB). Bir modeli eğitip kaydetmek için:

```
python scripts/03_transformer.py M5 qa --save
```

"Test kümesinden örnek" sekmesi için `data/processed/` altındaki bölünmüş veri gerekir (`python scripts/01_veri_hazirla.py`). Türkçe girdi seçeneği ilk kullanımda çeviri modelini indirir (`scripts/08_turkce.py`).

## Sekmeler

1. **Halüsinasyon tespiti:** kaynak + (soru) + yanıt → yanıt düzeyinde halüsinasyon olasılığı ve cümle bazlı skorlar.
2. **Kısayol karşılaştırması:** aynı girdi, kaynağı gören M5'e ve yalnız yanıtı gören M6'ya verilir.
3. **Test kümesinden örnek:** eğitimde hiç görülmemiş HaluEval test örnekleri üzerinde canlı tahmin.
4. **Sonuçlar:** tüm modellerin karşılaştırma tablosu ve grafikler (`results/` klasöründen).

## Bilinmesi gereken

- Modeller **yanıt düzeyindeki** etiketlerle eğitildi. Cümle bazlı skorlar, her cümlenin ayrı ayrı modele verilmesiyle hesaplanan **sezgisel** bir gösterimdir ve ayrıca doğrulanmamıştır.
- Modeller İngilizce HaluEval ile eğitildi. Türkçe girdi önce makine çevirisiyle İngilizceye çevrilir; bu deneyseldir.
