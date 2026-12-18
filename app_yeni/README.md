# Canlı demo (app_yeni)

Sunumda kullanılacak demo. Slaytta anlatılan içerik (problem, veri, yöntem, sonuç tabloları, bulgular) burada yok;
yalnızca canlı kısımlar var. `app/demo.py` (Sena'nın demosu) değiştirilmedi.

## Çalıştırma (Windows, Komut İstemi)

```
cd /d C:\projeler\llm-halusinasyon-tespiti
.venv\Scripts\activate
python app_yeni\demo.py
```

Tarayıcıda `http://127.0.0.1:7861` açılır. Kapatmak için Komut İstemi'nde Ctrl+C.
Türkçe girdi için çeviri modelini bir kez, internet açıkken indirin: `python app_yeni\ceviri_indir.py`

## Sekmeler

| Sekme | İçerik |
|---|---|
| Canlı demo | Görev seçimi (soru-cevap, diyalog, özetleme), hazır örnekler ve doğru etiketleri, M5 (kaynak + yanıt) ve M6 (yalnız yanıt) kararı yan yana, Türkçe girdi, cümle bazlı skor, son denemeler tablosu |
| Test kümesi | Eğitimde görülmemiş örnek; filtre: rastgele, yalnız halüsinasyonlar, M5 doğru–M6 yanlış, M5 yanlış |
| Belirteçleme | [CLS] kaynak [SEP] yanıt [SEP] dizisi; sınırı aşan kaynağın kesilmesi |

Karar eşiği: P(halüsinasyon) ≥ 0,5 → halüsinasyon.
