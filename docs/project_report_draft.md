# YAZ20411 Derin Öğrenme Dönem Projesi Rapor Taslağı

**Proje Kodu:** DATASET-3 (`Rice Leaf Disease` — Pirinç Yaprak Hastalıkları)  
**Grup:** GRP.26  
**Grup Üyeleri:**
- 5230505081 — Azo İsmail
- 5230505095 — Askat Kairatovich Adilbekov
- 5230505100 — Fazl Rahman Sabawoon

---

## 1. Projenin Amacı ve Kapsamı
Bu çalışmanın amacı, derin öğrenme tabanlı görüntü sınıflandırma tekniklerini kullanarak 4 farklı pirinç yaprağı hastalığını (`Bacterialblight`, `Blast`, `Brownspot`, `Tungro`) yüksek doğrulukla ayırt edebilen modeller geliştirmek, sıfırdan tasarlanan ve hiperparametreleri optimize edilen bir Evrişimli Sinir Ağı (CNN) ile `keras.io/api/applications/` üzerinden seçilen 4 Transfer Learning modelini karşılaştırmak ve en başarılı modeli son kullanıcıların kullanabileceği açıklanabilir (Grad-CAM destekli) bir web uygulamasına dönüştürmektir.

---

## 2. Veri Seti Analizi (EDA) ve Ön İşleme
### 2.1. Veri Seti Özeti
Veri seti toplam **5.932 adet `.jpg` görüntüden** oluşmaktadır ve bozuk/okunamayan dosya bulunmamaktadır:

| Sınıf Adı | Toplam Görüntü Sayısı | Benzersiz Yaprak Kök Grubu | Orijinal Çözünürlük |
| :--- | :---: | :---: | :--- |
| `Brownspot` | 1.600 | 200 | `300×300` |
| `Bacterialblight` | 1.584 | 264 | `300×300` |
| `Blast` | 1.440 | 160 | `300×300` |
| `Tungro` | 1.308 | 477 | Çeşitli (`295×221`, `499×332`, `521×348` vb.) |
| **Toplam** | **5.932** | **1.101** | — |

*(İlgili görseller: `outputs/figures/eda_class_distribution.png`, `eda_resolution_distribution.png`, `eda_sample_images.png`, `eda_augmentation_group_example.png`)*

### 2.2. Renk Kanalları ve Giriş Boyutu Seçimi (`224×224`)
- **Kanal Standartlaştırma:** Yapılan incelemede görüntülerin **5.776'sının `RGB`** (3 kanal), **156'sının ise `RGBA`** (4 kanal) olduğu tespit edilmiştir. Eğitim öncesi tüm görüntüler `RGB` (3 kanal) formatına dönüştürülmüştür.
- **Giriş Boyutu Tercihi:** `Tungro` sınıfındaki görüntülerin diğer 3 sınıftan (`300×300`) farklı boyutlarda olması nedeniyle tüm görüntüler **`224×224`** çözünürlüğüne standartlaştırılmıştır. `224×224` seçimi hem yapraktaki ince hastalık dokularını koruduğu hem de Transfer Learning modellerinin (`MobileNetV2`, `ResNet50`, `EfficientNetB0`, `DenseNet121`) ImageNet ön-eğitimli doğal giriş boyutu olduğu için tercih edilmiştir.

### 2.3. Veri Sızıntısız (Leak-Free) Bölme (%70 / %10 / %20)
Dosya adları (`BLAST1_001.jpg..BLAST9_001.jpg`, `brownspot_orig_001.jpg` vb.) veri setinde aynı orijinal yaprak görüntüsünden üretilmiş artırılmış (augmented) kopyalar bulunduğunu göstermiştir. Veri sızıntısını önlemek amacıyla dosya kökü (`group_key`) ve algısal görsel hash (`dhash`) Union-Find ile birleştirilerek **grup-duyarlı Stratified Split** uygulanmıştır:

| Küme | Görüntü Sayısı | Oran | Ortak Grup / dHash Sızıntısı | Kullanım Amacı |
| :--- | :---: | :---: | :---: | :--- |
| **Eğitim (Train)** | 4.102 | %69.15 | 0 | Model eğitimi & Data Augmentation |
| **Doğrulama (Validation)** | 526 | %8.87 | 0 | Erken durdurma, model ve hiperparametre seçimi |
| **Test** | 1.304 | %21.98 | 0 | Nihai performans ölçümü (hiçbir seçimde kullanılmadı) |

*(İlgili grafik: `outputs/figures/split_distribution.png`)*

- **Data Augmentation:** Yalnızca eğitim verisine rastgele yatay/dikey çevirme (`RandomFlip`), döndürme (`RandomRotation(0.15)`) ve yakınlaştırma (`RandomZoom(0.15)`) uygulanmıştır. Validation ve Test görüntülerine yalnızca boyutlandırma ve normalizasyon uygulanmıştır.

---

## 3. Özel CNN Mimarisi ve Hiperparametre Optimizasyonu
### 3.1. Tasarlanan CNN Mimarisi (Baseline)
Sıfırdan tasarlanan CNN modeli 4 ardışık evrişim bloğundan oluşmaktadır:
- **4 × [Conv2D (`3×3`, `32→64→128→256`, `use_bias=False`) → BatchNormalization → ReLU → MaxPooling2D (`2×2`)]**
- **GlobalAveragePooling2D** (Parametre patlamasını ve overfitting'i azaltmak için `Flatten` yerine tercih edilmiştir)
- **Dense (128, ReLU) → Dropout (0.3) → Dense (4, Softmax)**
- **Eğitim Kurulumu:** `Adam (lr=1e-3)`, `CategoricalCrossentropy`, `EarlyStopping (patience=8)`, `ModelCheckpoint` ve `ReduceLROnPlateau`.

### 3.2. Optuna ile Hiperparametre Optimizasyonu
Baseline CNN modelinde Train Accuracy `%99.68` iken Test Accuracy `%76.30` seviyesinde kalarak aşırı öğrenme (overfitting) gözlemlenmiştir. Genelleme başarısını artırmak için **Optuna** (12 trial, yalnızca Validation kaybı `val_loss` minimize edilerek) ile **5 hiperparametre** optimize edilmiştir:

| Hiperparametre | Arama Uzayı | Baseline Değeri | Optuna En İyi Değer |
| :--- | :--- | :---: | :---: |
| **Learning Rate** | `0.0001, 0.001, 0.01` | `0.001` | **`0.0001`** |
| **Batch Size** | `16, 32, 64` | `32` | **`16`** |
| **Optimizer** | `Adam, SGD, RMSprop` | `Adam` | **`RMSprop`** |
| **Dropout Rate** | `0.2, 0.3, 0.5` | `0.3` | **`0.5`** |
| **Dense Layer Neurons** | `64, 128, 256` | `128` | **`64`** |

Optimizasyon sonucunda Dropout oranının `0.5`'e çıkması ve Dense katmanının `64` nörona düşmesi aşırı öğrenmeyi azaltmış; Test Accuracy **%76.30 → %81.67 (+5.37 puan)**, MCC ise **0.6859 → 0.7551** seviyesine yükselmiştir.  
*(İlgili grafikler: `optuna_history.png`, `optuna_param_importances.png`, `tuned_custom_cnn_training_curves.png`)*

---

## 4. Transfer Learning Modelleri
`keras.io/api/applications/` üzerinden farklı mimari yaklaşımları temsil eden 4 model (`MobileNetV2`, `ResNet50`, `EfficientNetB0`, `DenseNet121`) seçilmiştir. Her model kendi `preprocess_input` katmanıyla donatılmış ve iki aşamada eğitilmiştir:
1. **Feature Extraction (12 Epoch, `lr=1e-3`):** Ön-eğitimli ImageNet gövdesi dondurularak yalnızca `GlobalAveragePooling2D → Dropout(0.3) → Dense(4, Softmax)` başlığı eğitilmiştir.
2. **Fine-Tuning (12 Epoch, `lr=1e-5`):** Gövdenin son 30 katmanı açılmış, `BatchNormalization` katmanları dondurulmuş (`training=False`) bırakılarak düşük öğrenme oranıyla ince ayar yapılmıştır.

---

## 5. Model Performanslarının Karşılaştırılması
Tüm 6 model aynı sızıntısız Test veri seti (**N = 1.304**) üzerinde değerlendirilmiştir:

| Model | Train Acc | Val Acc | Test Acc | Balanced Acc | MCC | Precision | Recall | F1 (Macro) | ROC AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ResNet50 (TL)** | 1.0000 | 0.9259 | **0.8405** | **0.8510** | **0.7924** | **0.8495** | **0.8510** | **0.8435** | **0.9719** |
| **DenseNet121 (TL)** | 0.9751 | 0.8802 | 0.8298 | 0.8382 | 0.7751 | 0.8334 | 0.8382 | 0.8326 | 0.9539 |
| **EfficientNetB0 (TL)** | 0.9949 | 0.9125 | 0.8267 | 0.8362 | 0.7716 | 0.8321 | 0.8362 | 0.8301 | 0.9683 |
| **Tuned Custom CNN (Optuna)** | 0.9756 | 0.9087 | 0.8167 | 0.8194 | 0.7551 | 0.8282 | 0.8194 | 0.8211 | 0.9335 |
| **Baseline Custom CNN** | 0.9968 | 0.9411 | 0.7630 | 0.7694 | 0.6859 | 0.7918 | 0.7694 | 0.7735 | 0.9172 |
| **MobileNetV2 (TL)** | 0.9927 | 0.8099 | 0.7408 | 0.7428 | 0.6538 | 0.7339 | 0.7428 | 0.7368 | 0.9423 |

### Sınıf Bazlı F1-Score Analizi
| Model | Bacterialblight | Blast | Brownspot | Tungro |
| :--- | :---: | :---: | :---: | :---: |
| **ResNet50 (TL)** | **0.8106** | 0.7676 | **0.8291** | 0.9667 |
| **DenseNet121 (TL)** | 0.8040 | 0.7516 | 0.8017 | 0.9732 |
| **EfficientNetB0 (TL)** | 0.7932 | 0.7561 | 0.7965 | 0.9748 |
| **Tuned Custom CNN (Optuna)** | 0.7747 | **0.7725** | 0.7673 | 0.9699 |
| **Baseline Custom CNN** | 0.6914 | 0.7200 | 0.6845 | **0.9983** |
| **MobileNetV2 (TL)** | 0.6366 | 0.5880 | 0.7888 | 0.9340 |

### Detaylı Classification Report Özeti (Support: Bacterialblight=342, Blast=288, Brownspot=384, Tungro=290)

**ResNet50 (TL) — En Başarılı Model (Test Acc: 0.8405):**
| Sınıf / Ortalama | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| Bacterialblight | 0.8721 | 0.7573 | 0.8106 | 342 |
| Blast | 0.6755 | 0.8889 | 0.7676 | 288 |
| Brownspot | 0.9151 | 0.7578 | 0.8291 | 384 |
| Tungro | 0.9355 | 1.0000 | 0.9667 | 290 |
| macro avg | 0.8495 | 0.8510 | 0.8435 | 1304 |
| weighted avg | 0.8554 | 0.8405 | 0.8413 | 1304 |

**Tuned Custom CNN (Optuna) (Test Acc: 0.8167):**
| Sınıf / Ortalama | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| Bacterialblight | 0.7804 | 0.7690 | 0.7747 | 342 |
| Blast | 0.8596 | 0.7014 | 0.7725 | 288 |
| Brownspot | 0.7311 | 0.8073 | 0.7673 | 384 |
| Tungro | 0.9416 | 1.0000 | 0.9699 | 290 |
| macro avg | 0.8282 | 0.8194 | 0.8211 | 1304 |
| weighted avg | 0.8192 | 0.8167 | 0.8154 | 1304 |

*(Tüm 6 modelin tam Classification Report tabloları `docs/YAZ20411_GRP26_Rice_Leaf_Disease_Raporu.pdf` içerisinde Bölüm 6.3'te yer almaktadır. Her model için `training_curves.png`, `confusion_matrix.png`, `roc_curve.png` ile toplu karşılaştırma grafikleri `model_comparison_metrics.png` ve `model_comparison_per_class_f1.png` dosyalarında sunulmuştur.)*

---

## 6. Geliştirilen Kullanıcı Uygulaması
En başarılı modelimiz **ResNet50 (TL)** (ve karşılaştırma seçeneği olarak **Tuned Custom CNN**) **Streamlit** framework'ü ile etkileşimli bir web uygulamasına (`app/streamlit_app.py`) dönüştürülmüştür. Uygulama özellikleri:
- Kullanıcı yaprak fotoğrafı yükleyebilir veya hazır test örneklerini seçebilir,
- Tahmin edilen hastalık sınıfı ile 4 sınıfın güven olasılıkları grafikle gösterilir,
- **Grad-CAM** ısı haritası ile modelin yaprağın hangi hastalıklı bölgesine odaklandığı görselleştirilir (Açıklanabilir Yapay Zeka),
- Tespit edilen hastalığın etkeni, belirtileri ve tarımsal müdahale önerileri sunulur,
- 6 modelin tüm karşılaştırma tablo ve grafikleri ikinci sekmede görüntülenebilir.

---

## 7. Sonuç ve Değerlendirme
Bu projede veri sızıntısına karşı tamamen korumalı, bilimsel olarak geçerli bir deney ortamı oluşturulmuştur. Yapılan çalışmalar, kendi tasarladığımız CNN mimarisinin Optuna hiperparametre optimizasyonu ile önemli ölçüde güçlendirilebildiğini (%76.30 → %81.67) ve hatta hafif bir Transfer Learning modeli olan `MobileNetV2`'yi (%74.08) geçebildiğini göstermiştir. Bununla birlikte, derin artık bağlantılara (residual connections) sahip ön-eğitimli **ResNet50** modeli **%84.05 Test Doğruluğu**, **0.7924 MCC** ve **0.9719 ROC AUC** ile en yüksek performansı sunarak nihai uygulama modeli olarak seçilmiştir.
