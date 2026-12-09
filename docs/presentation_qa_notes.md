# Sunum Soru-Cevap Hazırlık Rehberi (GRP.26 — Rice Leaf Disease)

Bu doküman, sunum sırasında hocanın sorabileceği tüm teknik sorulara **kısa, net ve kendi projemizdeki gerçek bulgulara dayalı** cevap verebilmen için hazırlanmıştır.

---

## 1. Veri Seti ve Ön İşleme Soruları

**S1: Veri setinizde kaç sınıf ve kaç görüntü var? Herhangi bir sorun tespit ettiniz mi?**
- **Cevap:** Veri setimizde **4 sınıf** (`Brownspot`: 1.600, `Bacterialblight`: 1.584, `Blast`: 1.440, `Tungro`: 1.308) ve toplam **5.932** görüntü var. EDA (`src/eda.py`) aşamasında 3 kritik bulgu yakaladık:
  1. Bozuk dosya yok (0 corrupted), ancak **156 görüntü `RGBA` (4 kanallı)** formatındaydı; hepsini `.convert("RGB")` ile 3 kanala dönüştürdük.
  2. İlk 3 sınıfın tamamı `300×300` iken `Tungro` görüntüleri çok çeşitli çözünürlüklerdeydi (`295×221`, `499×332` vb.). Hepsini **`224×224`** boyutuna standartlaştırdık.
  3. Aynı yapraktan üretilmiş augmented kopyalar tespit ettik (`BLAST1_001..9_001` gibi). Toplam 5.932 görüntü aslında **1.101 benzersiz yaprak grubundan** oluşuyor.

**S2: Neden giriş boyutunu `224×224` seçtiniz?**
- **Cevap:** Hem farklı çözünürlükteki `Tungro` görüntülerini diğer sınıflarla eşitlemek hem de Transfer Learning'de kullandığımız `MobileNetV2`, `ResNet50`, `EfficientNetB0` ve `DenseNet121` modellerinin ImageNet ön-eğitimli doğal giriş boyutu `224×224` olduğu için en uygun denge boyutu budur. (128×128 ince yaprak lekelerini kaybedebilir, 256×256 ise ek maliyet getirirdi.)

**S3: Train / Validation / Test ayrımını nasıl yaptınız? Veri sızıntısını (Data Leakage) nasıl önlediniz?**
- **Cevap:** Dokümanın 2. kuralı gereği sıradan rastgele bölme yapmadık. Önce dosya adı kökü (`group_key`) ve görsel algısal hash (`dhash`) ile aynı orijinal yaprağa ait tüm kopyaları Union-Find algoritmasıyla aynı gruba bağladık. Ardından grupları parçalamadan sınıfları koruyarak (Stratified) **%69.15 Train (4.102) / %8.87 Val (526) / %21.98 Test (1.304)** şeklinde böldük. Train, Val ve Test arasındaki ortak grup ve dHash sayısı **0**'dır.

**S4: Data Augmentation'ı neden sadece Train setine uyguladınız?**
- **Cevap:** Doğrulama ve Test setleri gerçek dünya verisini temsil etmelidir. Modeli değerlendirirken görüntülere rastgele döndürme veya yakınlaştırma uygularsak ölçüm tutarsız olur ve doküman kuralına aykırı düşer. Keras modelimizin içine koyduğumuz `RandomFlip`, `RandomRotation` ve `RandomZoom` katmanları yalnızca `training=True` iken (eğitimde) çalışır, test/tahminde otomatik devre dışı kalır.

---

## 2. Özel CNN Mimarisi ve Optuna Soruları

**S5: Tasarladığınız özel CNN mimarisinde katmanları neden o sırayla kullandınız?**
- **Cevap:** 4 bloklu bir yapı kurduk (`32 → 64 → 128 → 256` filtre):
  - `Conv2D (use_bias=False)`: Yapraktaki kenar, renk geçişi ve hastalık lekesi dokularını çıkarır.
  - `BatchNormalization`: Aktivasyonların dağılımını normalize ederek eğitimi hızlandırır ve kararlı kılar (kendi bias parametresi olduğu için Conv2D'de `use_bias=False` kullandık).
  - `ReLU`: Doğrusal olmayanlık (non-linearity) kazandırır.
  - `MaxPooling2D`: Uzamsal boyutu yarıya indirerek hesaplama maliyetini düşürür ve konum değişimlerine dayanıklılık sağlar.
  - `GlobalAveragePooling2D`: `Flatten` yerine kullandık çünkü `Flatten` çok fazla parametre üretip overfitting'e yol açar; GAP her özellik haritasının ortalamasını alarak parametre sayısını çok düşük tutar.
  - `Dense + Dropout`: Sınıflandırma öncesi özellikleri birleştirir, `Dropout` nöronların bir kısmını rastgele kapatarak ezberlemeyi önler.
  - `Dense(4, Softmax)`: 4 hastalık sınıfı için toplamı 1 olan olasılık dağılımı üretir.

**S6: Baseline CNN neden Train'de %99.68 yapıp Test'te %76.30'da kaldı?**
- **Cevap:** Model eğitim verisini ezberledi (overfitting). Bu aynı zamanda grup-duyarlı sızıntısız bölmemizin işe yaradığının kanıtıdır; çünkü Test setindeki yapraklar modelin hiç görmediği gerçek yeni örneklerdi.

**S7: Neden Grid Search değil Optuna seçtiniz? Optuna hangi hiperparametreleri buldu ve nasıl iyileşme sağladı?**
- **Cevap:** Grid Search tüm kombinasyonları körü körüne dener ve çok yavaştır. Optuna (TPE / Bayesian optimizasyonu) önceki denemelerden öğrenerek daha başarılı bölgelere odaklanır.
- 5 hiperparametre optimize ettik (**Test setine dokunmadan**, yalnızca `val_loss` üzerinden):
  - `learning_rate`: `0.001 → 0.0001`
  - `batch_size`: `32 → 16`
  - `optimizer`: `Adam → RMSprop`
  - `dropout_rate`: `0.3 → 0.5`
  - `dense_units`: `128 → 64`
- **Sonuç:** Dropout'u artırıp Dense katmanını küçültmesi overfitting'i azalttı ve Test Accuracy **%76.30 → %81.67 (+5.37 puan)**, MCC ise **0.6859 → 0.7551** seviyesine yükseldi!

---

## 3. Transfer Learning ve Değerlendirme Soruları

**S8: Hangi 4 Transfer Learning modelini seçtiniz ve farkları nelerdir?**
- **MobileNetV2:** Depthwise separable convolution kullanan çok hafif mimari (`%74.08` Test Acc — küçük kapasitesi nedeniyle karmaşık yaprak lekelerinde diğerlerinin gerisinde kaldı, hatta Optuna ile optimize edilmiş kendi CNN'imiz bile onu geçti).
- **EfficientNetB0:** Derinlik, genişlik ve çözünürlüğü dengeli ölçekleyen (*compound scaling*) mimari (`%82.67` Test Acc, `0.9683` ROC AUC).
- **DenseNet121:** Her katmanın sonraki katmanlara doğrudan bağlandığı (*feature reuse*) mimari (`%82.98` Test Acc, `0.9539` ROC AUC).
- **ResNet50 (En Başarılı):** Artık bağlantılar (*skip/residual connections*) sayesinde derin ağlarda gradyan kaybolmasını önleyen mimari — **`%84.05` Test Accuracy, `%85.10` Balanced Accuracy, `0.7924` MCC, `0.8435` F1, `0.9719` ROC AUC** ile 1. oldu.

**S9: Transfer Learning modellerini nasıl eğittiniz? Fine-tuning yaparken nelere dikkat ettiniz?**
- **Cevap:** İki aşamalı eğitim uyguladık:
  1. **Feature Extraction:** Ön-eğitimli ImageNet gövdesini dondurup (`trainable=False`) sadece yeni sınıflandırma başlığını 12 epoch (`lr=1e-3`) eğittik.
  2. **Fine-Tuning:** Gövdenin son 30 katmanını açıp çok düşük öğrenme oranıyla (`lr=1e-5`) pirinç yapraklarına ince ayar yaptık. Bu sırada `BatchNormalization` istatistikleri bozulmasın diye BN katmanlarını `training=False` (dondurulmuş) bıraktık. Ayrıca her modelin kendi `preprocess_input` ölçeklemesini modele özel katman (`BackbonePreprocess`) olarak uyguladık.

**S10: Test başarınız neden %98-99 değil de %84.05? Bu yeterli mi?**
- **Cevap:** Literatürde veya başka çalışmalarda görülen %98-99 skorların çoğu, bu veri setindeki augmented kopyaları rastgele bölmekten (data leakage) kaynaklanır. Biz veri sızıntısını sıfırladığımız için Test setindeki 1.304 görüntü tamamen görülmemiş ~230 farklı yaprak kökünden oluşmaktadır. Bu gerçekçi senaryoda **%84.05 doğruluk ve `0.9719` ROC AUC** modelin sınıfları gerçekten çok güçlü ayırt edebildiğini gösterir.

**S11: Neden sadece Accuracy değil de Balanced Accuracy ve MCC kullandınız?**
- **Cevap:** Veri setimiz tam dengeli değildir (`Brownspot` 1.600 iken `Tungro` 1.308). Dengesiz sınıflarda normal Accuracy yanıltıcı olabilir. **Balanced Accuracy** her sınıfın başarısını eşit ağırlıkla ölçerken, **MCC (Matthews Correlation Coefficient)** Confusion Matrix'in tüm hücrelerini dikkate alan en katı ve güvenilir dengesiz-veri metriğidir.

---

## 4. Kullanıcı Uygulaması ve Grad-CAM Soruları

**S12: Uygulamanızda ne yaptınız ve Grad-CAM nasıl çalışıyor?**
- **Cevap:** En iyi modelimiz **ResNet50 (TL)** ve kendi **Tuned Custom CNN** modelimizi **Streamlit** web uygulamasına dönüştürdük. Kullanıcı fotoğraf yüklediğinde model hastalık tahminini, 4 sınıfın güven skorlarını ve hastalık müdahale önerilerini verir.
- **Grad-CAM (Gradient-weighted Class Activation Mapping):** Tahmin edilen sınıfın skorunun son konvolüsyon katmanındaki (`conv5_block3_out`) özellik haritalarına göre gradyanını alır. Böylece modelin yaprağın arka planına değil, **gerçekten hastalıklı lekelere bakarak karar verdiğini** renkli ısı haritası ile doğrularız (Explainable AI).
