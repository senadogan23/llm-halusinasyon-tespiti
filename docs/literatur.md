# Literatür Notları

> Tablodaki tüm sayılar makalelerin kendisinden (özet veya tablolarından) kontrol edildi.

## 1. Özet tablo

| # | Çalışma | Yıl | Ne yaptı? | Bizimle ilişkisi |
|---|---|---|---|---|
| [1] | Ji ve ark., NLG'de halüsinasyon taraması | 2023 | Halüsinasyonu tanımladı, *intrinsic* (kaynakla çelişen) ve *extrinsic* (kaynakta olmayan) diye ikiye ayırdı | Problem tanımımız ve iki halüsinasyon türü buradan |
| [2] | Huang ve ark., LLM halüsinasyonu taraması | 2025 | LLM'lere özgü nedenleri, tespit ve azaltma yöntemlerini sınıflandırdı | Problemin güncel ve önemli olduğunu gösteriyor |
| [3] | Maynez ve ark., özetlemede sadakat | 2020 | Özetleme modellerinin çıktılarını insanlara etiketletti, halüsinasyonun yaygın olduğunu ve ROUGE'un bunu yakalayamadığını gösterdi. Doğal dil çıkarımı (NLI) skorlarının insan yargısıyla daha uyumlu olduğunu buldu | "Neden basit kelime örtüşmesi yetmez" ve "neden NLI/çapraz kodlayıcı" sorularının cevabı |
| [4] | Kryściński ve ark., FactCC | 2020 | Doğru cümlelere kural tabanlı bozmalar (isim, sayı, olumsuzluk değişimi) uygulayıp yapay hatalı veri üretti, BERT tabanlı bir sınıflandırıcı eğitti | Bizim gibi (kaynak, metin) çiftini sınıflandıran ilk örneklerden. Onlar veriyi kendileri bozdu, biz HaluEval'i kullandık |
| [5] | Laban ve ark., SummaC | 2022 | NLI modelini belgeyi ve özeti cümle cümle karşılaştıracak şekilde uyguladı. Uzun belge sorununu cümle düzeyine inerek çözdü | Bizim özetlemedeki 512 token kesme sorunumuzun literatürdeki çözümü. Demodaki cümle bazlı skorlar da bu fikre benziyor |
| [6] | Zha ve ark., AlignScore | 2023 | Birçok görevden (NLI, QA, parafraz vb.) gelen veriyle tek bir "hizalama" modeli eğitti. Farklı görevlerde tek model ile tutarlılık ölçtü | Bizim görevler arası genelleme deneyimizle ilgili: biz QA + özetleme ile eğitilen modelin görmediği diyalog görevinde düştüğünü gördük (kontrollü F1 0,83 → 0,67) |
| [7] | Manakul ve ark., SelfCheckGPT | 2023 | Kaynak metin olmadan, LLM'e aynı soruyu birkaç kez sorup cevaplarının tutarlılığına bakarak halüsinasyon tespit etti | Farklı bir yaklaşım: kaynak gerektirmiyor ama LLM'e erişim istiyor. Biz kaynağa dayalı (grounded) senaryodayız |
| [8] | Honovich ve ark., TRUE | 2022 | Olgusal tutarlılık ölçütlerini birçok veri setinde ortak bir formatta (ROC-AUC) karşılaştırdı. NLI ve soru-cevap tabanlı yöntemlerin en iyi çalıştığını buldu | ROC-AUC raporlamamızın gerekçesi. NLI tabanlı model seçimimizi destekliyor |
| [9] | Thorne ve ark., FEVER | 2018 | Wikipedia'ya karşı iddia doğrulama veri seti: Destekleniyor / Çürütülüyor / Yeterli bilgi yok | Bizim problemin "iddia doğrulama" alanındaki karşılığı |
| [10] | Li ve ark., HaluEval | 2023 | ChatGPT'ye bilerek halüsinasyonlu yanıt ürettirip filtreleyerek 35.000 örneklik bir kıyaslama seti hazırladı. LLM'lerin halüsinasyonu tanıyıp tanıyamadığını ölçtü | Kullandığımız veri seti. Ayrıca sonuçlarımızı karşılaştırdığımız ilk referans (bkz. Bölüm 2) |
| [11] | Gururangan ve ark., Annotation Artifacts | 2018 | NLI veri setlerinde modelin sadece hipoteze bakarak SNLI'da yaklaşık %67, MultiNLI'da %53 doğruluk aldığını gösterdi (rastgele tahmin yaklaşık %33). Etiketleme sürecinden kalan yüzeysel izler (artifact) kısayol oluşturuyor | **Projemizin temel motivasyonu.** Biz HaluEval'de aynı durumu yanıt uzunluğu için gösterdik ve M6 (yalnız yanıt) ile ölçtük |
| [12] | Yang ve ark., HotpotQA | 2018 | Çok adımlı soru-cevap veri seti | HaluEval QA kısmının kaynağı |
| [13] | Hochreiter ve Schmidhuber, LSTM | 1997 | Uzun dönemli bağımlılıkları öğrenebilen tekrarlayan ağ | M2 (BiLSTM) |
| [14] | Reimers ve Gurevych, Sentence-BERT | 2019 | İki metni ayrı kodlayıp vektörlerini karşılaştıran (bi-encoder) hızlı yapı | M3. Çapraz kodlayıcıdan neden daha zayıf olduğunu açıklıyor |
| [15] | Devlin ve ark., BERT | 2019 | İki cümleyi birlikte kodlayan, önceden eğitilmiş Transformer | M4 |
| [16, 17] | He ve ark., DeBERTa / DeBERTaV3 | 2021, 2023 | Ayrık (disentangled) dikkat ve ELECTRA tarzı ön eğitimle BERT'i geçen model | M5 (ana model), M6 |
| [18] | Williams ve ark., MultiNLI | 2018 | 433 bin cümle çiftlik çıkarım veri seti | M5-MNLI ve sıfır-atış deneyi |
| [19] | Loshchilov ve Hutter, AdamW | 2019 | Ağırlık azaltmayı optimizasyondan ayıran Adam versiyonu | Eğitimde kullandığımız optimizer |

## 2. Sonuçlarımızın literatürle karşılaştırılması (HaluEval)

| Çalışma | Yöntem | Eğitim var mı? | QA | Diyalog | Özetleme | Metrik |
|---|---|---|---|---|---|---|
| Li ve ark. 2023 [10] | ChatGPT'ye "bu yanıt halüsinasyon mu?" diye sormak | Hayır | 62,6 | 72,4 | 58,5 | Doğruluk (%) |
| Li ve ark. 2023 [10] | Claude 2 | Hayır | 69,8 | 64,7 | 57,8 | Doğruluk (%) |
| Faujdar ve Kadvani 2026 (arXiv) | Benzerlik + NLI (DeBERTa) topluluğu | Hayır | 0,792 | 0,694 | ROC-AUC 0,47–0,68 | F1 |
| Goswami ve Kurra 2025, HALT-RAG (arXiv) | İki dondurulmuş NLI modeli + sözcük özellikleri + lojistik regresyon | Kısmen (sadece üstteki basit sınıflandırıcı) | 0,979 | 0,739 | 0,776 | F1 |
| **Bizim M5-zero-shot** | Hazır MNLI DeBERTa, eğitimsiz | Hayır | 0,644 | 0,694 | 0,680 | F1 (genel test) |
| **Bizim M5** | DeBERTa-v3 çapraz kodlayıcı, ince ayarlı | Evet | **0,995** | **0,893** | **0,970** | F1 (genel test) |
| **Bizim M5, uzunluk-kontrollü** | Aynı model | Evet | **0,975** | **0,829** | **0,959** | F1 |

**Nasıl yorumlanmalı (sunumda söylenecek):**

1. **Eğitimsiz yöntemler zayıf kalıyor.** ChatGPT bile özetlemede %58,5 doğrulukta, yani yazı turasına yakın. Bizim eğitimsiz NLI denememiz de (F1 0,64–0,69) Faujdar ve Kadvani'nin NLI sonuçlarıyla aynı bölgede. Bu, "göreve özel ince ayar şart" bulgumuzu bağımsız olarak destekliyor.
2. **İnce ayarlı modelimiz bu sayıların hepsinden yüksek.** Ama bu **doğrudan bir yarış değil**: veri bölmeleri, metrikler ve ayarlar farklı. "Onlardan iyiyiz" değil, "ince ayarlı çapraz kodlayıcı bu görevde çok daha güçlü" diye söylenmeli.
3. **Bizim farkımız:** Bu çalışmaların hiçbiri sonuçlarını uzunluk kısayolundan arındırılmış bir test kümesinde raporlamıyor. Biz raporluyoruz ve M5 orada da yüksek kalıyor (QA 0,975). Yüksek bir F1'in kısayoldan gelip gelmediğini ayrıca sınamak, Gururangan ve ark. [11] çizgisinde bir katkı.
4. **Özetleme herkes için zor.** Faujdar ve Kadvani'de tek geçişli yöntemler özetlemede rastgeleye yakın kalıyor, cümle parçalama ile ROC-AUC 0,68'e çıkıyor. Bizde ise ince ayarlı model özetlemede yüksek, ama kaynağı görmeyen M6 da aynı sonucu alıyor. Bu da yüksek başarının kaynağı okumaktan değil, halüsinasyonlu özetlerdeki izlerden geldiğini düşündürüyor.

**Kaynaklar (karşılaştırma tablosu):**
- J. Li, X. Cheng, W. X. Zhao, J.-Y. Nie, and J.-R. Wen, "HaluEval: A large-scale hallucination evaluation benchmark for large language models," in *Proc. EMNLP*, 2023, pp. 6449–6464. (Tablo 5) https://arxiv.org/abs/2305.11747
- S. Goswami and S. Kurra, "HALT-RAG: A task-adaptable framework for hallucination detection with calibrated NLI ensembles and abstention," arXiv:2509.07475, 2025. https://arxiv.org/abs/2509.07475
- K. Faujdar and S. Kadvani, "How far can you get without a GPU? A systematic benchmark of lightweight hallucination detection across question answering, dialogue, and summarisation," arXiv:2606.29809, 2026. https://arxiv.org/abs/2606.29809

> Not: HALT-RAG bir arXiv ön baskısıdır. Faujdar ve Kadvani, GroundLM 2026 çalıştayı bildirilerinde de yer alıyor. Sunumda ana karşılaştırma olarak HaluEval satırını kullanın.

## 3. Hocanın sorabileceği literatür soruları

- **"Sizin farkınız ne?"** Yüksek başarı raporlamakla kalmayıp başarının kısayoldan mı yoksa kaynağı okumaktan mı geldiğini ayrıştırdık: uzunluk-kontrollü test, kaynağı görmeyen M6 ve McNemar testi.
- **"Neden LLM'e sormadınız?"** HaluEval'de ChatGPT bile %58–72 doğrulukta kaldı. Küçük, ince ayarlı bir model hem daha başarılı hem daha ucuz.
- **"Neden SummaC gibi cümle düzeyinde yapmadınız?"** Etiketlerimiz yanıt düzeyinde. Demodaki cümle skorları bu fikre dayanıyor ama doğrulanmadı. Uzun belgeler için sınırlılık olarak belirttik.
- **"Intrinsic ve extrinsic halüsinasyon ne?"** Ji ve ark. [1], Maynez ve ark. [3]: kaynakla çelişen ve kaynakta olmayan bilgi. İkisi de bizde "1" etiketi alıyor.
