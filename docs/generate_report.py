"""Generate the formatted academic PDF term project report.

Styling rules enforced:
- Font family: Times New Roman
- Body / table / caption text: 12pt
- Section subheadings (h2): 14pt bold
- Main headings (h1): 16pt bold
- Single font color: pure black (#000000)
- Zero header/footer clutter (--no-pdf-header-footer)
- Cover page adapted directly from the KLU reference report template.
"""

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "outputs" / "figures"
METRIC_DIR = ROOT / "outputs" / "metrics"
ASSETS_DIR = ROOT / "docs" / "assets"
HTML_OUT = ROOT / "docs" / "report.html"
PDF_OUT = ROOT / "docs" / "YAZ20411_GRP26_Rice_Leaf_Disease_Raporu.pdf"
EDGE_EXE = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")

REPORT_MODELS = [
    ("tl_resnet50", "ResNet50 (Transfer Learning — En Başarılı Model)"),
    ("tl_densenet121", "DenseNet121 (Transfer Learning)"),
    ("tl_efficientnetb0", "EfficientNetB0 (Transfer Learning)"),
    ("tuned_custom_cnn", "Tuned Custom CNN (Optuna)"),
    ("baseline_custom_cnn", "Baseline Custom CNN"),
    ("tl_mobilenetv2", "MobileNetV2 (Transfer Learning)"),
]
CLASS_LABELS = ["Bacterialblight", "Blast", "Brownspot", "Tungro"]


def uri(path: Path) -> str:
    """Return file:// URI for local embedding in HTML."""
    return path.resolve().as_uri()


def build_classification_reports_html() -> str:
    """Render full per-model Classification Report tables from JSON results."""
    blocks = []
    for key, title in REPORT_MODELS:
        data = json.loads((METRIC_DIR / f"{key}_results.json").read_text(encoding="utf-8"))
        rep = data["classification_report"]
        rows = []
        for label in CLASS_LABELS + ["macro avg", "weighted avg"]:
            entry = rep[label]
            rows.append(
                f"<tr>"
                f"<td>{label}</td>"
                f"<td class='num'>{entry['precision']:.4f}</td>"
                f"<td class='num'>{entry['recall']:.4f}</td>"
                f"<td class='num'>{entry['f1-score']:.4f}</td>"
                f"<td class='num'>{int(entry['support'])}</td>"
                f"</tr>"
            )
        blocks.append(
            f"""
            <div style="page-break-inside: avoid; margin-bottom: 10pt;">
              <p style="margin-bottom: 4pt;"><strong>{title} (Test Accuracy: {rep['accuracy']:.4f})</strong></p>
              <table style="margin-top: 0;">
                <thead>
                  <tr>
                    <th>Sınıf / Ortalama</th>
                    <th class="num">Precision</th>
                    <th class="num">Recall</th>
                    <th class="num">F1-Score</th>
                    <th class="num">Support</th>
                  </tr>
                </thead>
                <tbody>
                  {''.join(rows)}
                </tbody>
              </table>
            </div>
            """
        )
    return "\n".join(blocks)


def build_html() -> str:
    """Construct complete HTML document styled strictly in Times New Roman 12/14/16pt black."""
    logo_uri = uri(ASSETS_DIR / "klu_logo.jpg")
    cls_reports_html = build_classification_reports_html()
    demo_path = ASSETS_DIR / "streamlit_demo.png"
    demo_block = ""
    if demo_path.exists():
        demo_block = f"""
        <figure>
          <img src="{uri(demo_path)}" alt="Streamlit Web Uygulaması" class="fig-wide" style="border: 1px solid #000000;">
          <figcaption>Şekil 13: Geliştirilen Streamlit Web Uygulaması — Hastalık Teşhisi, Güven Skorları ve Grad-CAM Odak Isı Haritası</figcaption>
        </figure>
        """

    return f"""<!DOCTYPE html>
<html lang="tr">
<head>
  <meta charset="UTF-8">
  <title>YAZ20411 Derin Öğrenme Dönem Projesi Raporu — GRP.26</title>
  <style>
    @page {{
      size: A4;
      margin: 2.3cm 2.2cm 2.3cm 2.2cm;
    }}

    * {{
      box-sizing: border-box;
      color: #000000;
    }}

    body {{
      font-family: "Times New Roman", Times, serif;
      font-size: 12pt;
      line-height: 1.45;
      color: #000000;
      margin: 0;
      padding: 0;
    }}

    p {{
      margin: 0 0 10pt 0;
      text-align: justify;
    }}

    ul, ol {{
      margin: 0 0 10pt 0;
      padding-left: 20pt;
    }}

    li {{
      margin-bottom: 4pt;
      text-align: justify;
    }}

    h1 {{
      font-size: 16pt;
      font-weight: bold;
      color: #000000;
      margin: 18pt 0 8pt 0;
      page-break-after: avoid;
    }}

    h2 {{
      font-size: 14pt;
      font-weight: bold;
      color: #000000;
      margin: 14pt 0 6pt 0;
      page-break-after: avoid;
    }}

    a {{
      color: #000000;
      text-decoration: underline;
    }}

    code {{
      font-family: "Times New Roman", Times, serif;
      font-size: 12pt;
    }}

    /* Cover Page */
    .cover-page {{
      page-break-after: always;
      text-align: center;
      padding-top: 8pt;
    }}

    .cover-uni {{
      font-size: 14pt;
      font-weight: bold;
      line-height: 1.4;
      margin-bottom: 16pt;
    }}

    .cover-logo {{
      width: 138px;
      height: auto;
      margin: 8pt auto 16pt auto;
      display: block;
    }}

    .cover-title {{
      font-size: 16pt;
      font-weight: bold;
      line-height: 1.35;
      margin: 0 0 8pt 0;
    }}

    .cover-subtitle {{
      font-size: 12pt;
      font-weight: normal;
      line-height: 1.4;
      margin: 0 0 18pt 0;
    }}

    table {{
      width: 100%;
      border-collapse: collapse;
      margin: 8pt 0 14pt 0;
      font-size: 12pt;
      page-break-inside: avoid;
    }}

    th, td {{
      border: 1px solid #000000;
      padding: 5pt 7pt;
      text-align: left;
      vertical-align: top;
      color: #000000;
      font-size: 12pt;
    }}

    th {{
      font-weight: bold;
      background-color: #ffffff;
    }}

    .cover-table td:first-child,
    .cover-table th:first-child {{
      width: 34%;
    }}

    .num {{
      text-align: center;
    }}

    .cover-box {{
      border: 1px solid #000000;
      padding: 9pt 11pt;
      text-align: left;
      margin-top: 14pt;
      font-size: 12pt;
      line-height: 1.45;
      page-break-inside: avoid;
    }}

    figure {{
      margin: 10pt 0 14pt 0;
      text-align: center;
      page-break-inside: avoid;
    }}

    figcaption {{
      font-size: 12pt;
      margin-top: 5pt;
      text-align: center;
    }}

    .fig-wide {{
      width: 96%;
      max-height: 290px;
      object-fit: contain;
    }}

    .fig-med {{
      width: 82%;
      max-height: 260px;
      object-fit: contain;
    }}

    .fig-row-2 {{
      display: flex;
      justify-content: space-between;
      gap: 8pt;
      align-items: flex-start;
    }}

    .fig-row-2 img {{
      width: 49%;
      height: auto;
    }}

    .fig-row-3 {{
      display: flex;
      justify-content: space-between;
      gap: 6pt;
      align-items: flex-start;
    }}

    .fig-row-3 img {{
      width: 32.5%;
      height: auto;
    }}

    .section-break {{
      page-break-before: always;
    }}
  </style>
</head>
<body>

  <!-- SAYFA 1: KAPAK SAYFASI (Örnek KLU Şablonundan Uyarlandı) -->
  <div class="cover-page">
    <div class="cover-uni">
      KIRKLARELİ ÜNİVERSİTESİ<br>
      MÜHENDİSLİK FAKÜLTESİ / YAZILIM MÜHENDİSLİĞİ BÖLÜMÜ<br>
      2026–2027 GÜZ DÖNEMİ YAZ20411 DERİN ÖĞRENME<br>
      DÖNEM PROJESİ RAPORU
    </div>

    <img src="{logo_uri}" alt="Kırklareli Üniversitesi Logosu" class="cover-logo">

    <div class="cover-title">
      PİRİNÇ YAPRAĞI HASTALIKLARININ DERİN ÖĞRENME İLE SINIFLANDIRILMASI<br>
      (RICE LEAF DISEASE — DATASET-3)
    </div>

    <div class="cover-subtitle">
      Sızıntısız Grup-Duyarlı Veri Bölme, Özel CNN Mimarisi, Optuna Hiperparametre Optimizasyonu,
      Transfer Learning Karşılaştırması ve Grad-CAM Destekli Kullanıcı Uygulaması
    </div>

    <table class="cover-table">
      <thead>
        <tr>
          <th>Alan</th>
          <th>Bilgi</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td>Proje Adı / Kodu</td>
          <td>DATASET-3 — Rice Leaf Disease (Pirinç Yaprak Hastalıkları)</td>
        </tr>
        <tr>
          <td>Grup Kodu</td>
          <td>GRP.26</td>
        </tr>
        <tr>
          <td>Öğrenciler</td>
          <td>
            Azo İsmail – 5230505081<br>
            Askat Kairatovich Adilbekov – 5230505095<br>
            Fazl Rahman Sabawoon – 5230505100
          </td>
        </tr>
        <tr>
          <td>Dönem / Ders</td>
          <td>2026–2027 Güz Dönemi / YAZ20411 Derin Öğrenme</td>
        </tr>
        <tr>
          <td>Teslim Tarihi</td>
          <td>14.12.2026</td>
        </tr>
        <tr>
          <td>Kaynak Kod Deposu</td>
          <td>https://github.com/Azo15/rice-leaf-disease-classification-dl</td>
        </tr>
      </tbody>
    </table>

    <div class="cover-box">
      <strong>Proje Kaynak Kodu ve Uygulama Çalıştırma Bilgileri</strong><br>
      GitHub Deposu: https://github.com/Azo15/rice-leaf-disease-classification-dl<br>
      Kullanıcı Uygulaması Başlatma: python -m streamlit run app/streamlit_app.py
    </div>
  </div>

  <!-- ÖZET -->
  <h1>ÖZET</h1>
  <p>
    Bu dönem projesinde, tarımsal verimliliği doğrudan etkileyen dört farklı pirinç yaprağı hastalığının
    (<em>Bacterialblight</em>, <em>Blast</em>, <em>Brownspot</em> ve <em>Tungro</em>) otomatik teşhisine yönelik
    derin öğrenme tabanlı görüntü sınıflandırma modelleri geliştirilmiştir. Toplam 5.932 görüntüden oluşan
    DATASET-3 (<em>Rice Leaf Disease</em>) veri seti üzerinde gerçekleştirilen keşifsel veri analizinde (EDA),
    156 adet RGBA formatında görüntü, sınıflar arası çözünürlük farklılıkları ve aynı orijinal yapraktan
    türetilmiş artırılmış kopya grupları tespit edilmiştir. Eğitim ve test kümeleri arasında veri sızıntısını
    (<em>data leakage</em>) tamamen ortadan kaldırmak amacıyla dosya adı kökü ve algısal görsel hash
    (<em>dhash</em>) birleştirilerek grup-duyarlı katmanlı bölme (%69,15 Eğitim / %8,87 Doğrulama / %21,98 Test)
    uygulanmış ve tüm görüntüler 224×224 RGB biçimine standartlaştırılmıştır.
  </p>
  <p>
    Çalışma kapsamında öncelikle dört evrişim bloklu özgün bir CNN mimarisi tasarlanarak eğitilmiş (%76,30 Test
    Doğruluğu), ardından <strong>Optuna</strong> kullanılarak beş hiperparametre optimize edilmiş ve test
    doğruluğu %81,67 seviyesine (+5,37 puan) yükseltilmiştir. İkinci aşamada <em>keras.io/api/applications/</em>
    üzerinden seçilen dört Transfer Learning modeli (<em>MobileNetV2</em>, <em>ResNet50</em>,
    <em>EfficientNetB0</em> ve <em>DenseNet121</em>) iki aşamalı eğitim (Feature Extraction + Fine-Tuning) ile
    karşılaştırılmıştır. Sızıntısız test kümesinde en yüksek performansı <strong>%84,05 Test Doğruluğu</strong>,
    <strong>%85,10 Dengeli Doğruluk</strong>, <strong>0,7924 MCC</strong>, <strong>0,8435 Makro F1</strong> ve
    <strong>0,9719 ROC AUC</strong> ile <strong>ResNet50</strong> modeli elde etmiştir. En başarılı model,
    <strong>Grad-CAM</strong> açıklanabilirlik haritaları ile birlikte <strong>Streamlit</strong> tabanlı
    etkileşimli bir son kullanıcı web uygulamasına dönüştürülmüştür.
  </p>

  <!-- 1. GİRİŞ -->
  <h1>1. GİRİŞ</h1>
  <p>
    Pirinç, dünya nüfusunun önemli bir bölümü için temel besin kaynağıdır ve yaprak hastalıklarının erken dönemde
    doğru biçimde teşhis edilmemesi ciddi ürün kayıplarına yol açmaktadır. Geleneksel yöntemlerde hastalık teşhisi
    uzman gözlemine dayanmakta; bu durum hem zaman kaybına hem de tarla koşullarında öznel hatalara neden
    olmaktadır. Derin öğrenme ve Evrişimli Sinir Ağları (CNN), ham yaprak görüntülerinden ayırt edici görsel
    örüntüleri otomatik olarak çıkararak hızlı, tekrarlanabilir ve nesnel bir karar destek mekanizması sunar.
  </p>
  <p>
    Bu projenin temel amacı; proje dokümanında belirtilen tüm veri bölme ve değerlendirme kurallarına sadık
    kalarak sıfırdan özel bir CNN mimarisi tasarlamak, hiperparametre optimizasyonu gerçekleştirmek, önceden
    eğitilmiş dört Transfer Learning modelini aynı koşullar altında kıyaslamak ve elde edilen en başarılı modeli
    gerçek bir son kullanıcı uygulamasına dönüştürmektir.
  </p>

  <!-- 2. VERİ SETİ ANALİZİ VE ÖN İŞLEME -->
  <h1>2. VERİ SETİ ANALİZİ (EDA) VE ÖN İŞLEME</h1>

  <h2>2.1 Veri Seti Yapısı, Renk Kanalları ve Çözünürlük Bulguları</h2>
  <p>
    Proje kapsamında atanan <strong>DATASET-3 (Rice Leaf Disease)</strong> arşivi toplam <strong>5.932 adet
    .jpg</strong> görüntü içermektedir. Yapılan bütünlük taramasında bozuk veya okunamayan dosyaya
    rastlanmamıştır (0 bozuk dosya). Bununla birlikte keşifsel analiz sırasında model eğitimini doğrudan
    etkileyen üç kritik bulgu tespit edilmiştir:
  </p>
  <ul>
    <li><strong>Renk Kanalı Farklılığı (RGBA Tespiti):</strong> Görüntülerin 5.776 adedi 3 kanallı RGB iken,
      156 adedi 4 kanallı RGBA (alfa kanallı) formatındadır. Eğitim öncesi tüm görüntüler kayıpsız biçimde 3 kanallı
      RGB formatına dönüştürülmüştür.</li>
    <li><strong>Çözünürlük Farklılıkları:</strong> <em>Bacterialblight</em>, <em>Blast</em> ve <em>Brownspot</em>
      sınıflarındaki 4.624 görüntünün tamamı 300×300 piksel boyutundayken, <em>Tungro</em> sınıfındaki 1.308
      görüntünün 295×221, 499×332 ve 521×348 gibi değişken çözünürlüklerde olduğu görülmüştür.</li>
    <li><strong>224×224 Giriş Boyutu Tercihi:</strong> Değişken çözünürlükleri standartlaştırmak ve aynı anda
      <em>keras.applications</em> Transfer Learning modellerinin (ResNet50, MobileNetV2, EfficientNetB0,
      DenseNet121) doğal ImageNet giriş boyutuyla birebir uyum sağlamak amacıyla tüm görüntüler LANCZOS
      örneklemesiyle <strong>224×224×3</strong> boyutuna dönüştürülmüştür. 128×128 boyutunun ince yaprak leke
      detaylarını kaybetme riski, 256×256 boyutunun ise ek bellek maliyeti getirmesi nedeniyle 224×224 en ideal
      denge çözünürlüğü olarak seçilmiştir.</li>
  </ul>

  <table>
    <thead>
      <tr>
        <th>Hastalık Sınıfı</th>
        <th class="num">Toplam Görüntü</th>
        <th class="num">Benzersiz Kök Grubu</th>
        <th>Orijinal Çözünürlük</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td>Brownspot</td>
        <td class="num">1.600</td>
        <td class="num">200</td>
        <td>300×300 piksel</td>
      </tr>
      <tr>
        <td>Bacterialblight</td>
        <td class="num">1.584</td>
        <td class="num">264</td>
        <td>300×300 piksel</td>
      </tr>
      <tr>
        <td>Blast</td>
        <td class="num">1.440</td>
        <td class="num">160</td>
        <td>300×300 piksel</td>
      </tr>
      <tr>
        <td>Tungro</td>
        <td class="num">1.308</td>
        <td class="num">477</td>
        <td>Değişken (209×278 – 521×348 vb.)</td>
      </tr>
      <tr>
        <td><strong>Toplam</strong></td>
        <td class="num"><strong>5.932</strong></td>
        <td class="num"><strong>1.101</strong></td>
        <td><strong>Standartlaştırılmış: 224×224 RGB</strong></td>
      </tr>
    </tbody>
  </table>

  <figure>
    <div class="fig-row-2">
      <img src="{uri(FIG_DIR / 'eda_class_distribution.png')}" alt="Sınıf Dağılımı">
      <img src="{uri(FIG_DIR / 'eda_resolution_distribution.png')}" alt="Çözünürlük Dağılımı">
    </div>
    <figcaption>Şekil 1: Sınıf Bazlı Görüntü ve Benzersiz Grup Sayıları (Sol) ile Çözünürlük Dağılımı (Sağ)</figcaption>
  </figure>

  <figure>
    <div class="fig-row-2">
      <img src="{uri(FIG_DIR / 'eda_sample_images.png')}" alt="Örnek Yaprak Görüntüleri">
      <img src="{uri(FIG_DIR / 'eda_augmentation_group_example.png')}" alt="Artırılmış Kopya Grubu">
    </div>
    <figcaption>Şekil 2: Dört Sınıftan Örnek Görüntüler (Sol) ve Aynı Orijinal Yapraktan Üretilmiş Artırılmış Kopya Örneği (Sağ)</figcaption>
  </figure>

  <h2>2.2 Veri Sızıntısız Bölme (%70 / %10 / %20) ve Ön İşleme Kuralları</h2>
  <p>
    Dosya adlarının (<em>BLAST1_001.jpg ... BLAST9_001.jpg</em>, <em>brownspot_orig_001.jpg</em> vb.) ve görsel
    içeriklerin incelenmesi sonucunda, 5.932 görüntünün gerçekte <strong>1.101 benzersiz yaprak kökünden</strong>
    çoğaltılmış artırılmış kopyalar içerdiği belirlenmiştir. Sıradan rastgele bölme yapılması hâlinde aynı yaprağın
    döndürülmüş kopyaları hem eğitim hem test kümesine düşerek veri sızıntısına ve yapay yüksek başarılara yol
    açacaktır.
  </p>
  <p>
    Proje dokümanının 3. bölümündeki beş kurala tam uyum sağlamak için dosya numarası kökü (<em>group_key</em>) ve
    algısal görsel hash (<em>dhash</em>) eşleşmeleri <strong>Union-Find</strong> algoritmasıyla birleştirilmiş;
    aynı kökten gelen tüm kopyalar aynı kümede tutulacak şekilde grup-duyarlı katmanlı bölme
    (<em>Group-Aware Stratified Split</em>) uygulanmıştır:
  </p>

  <table>
    <thead>
      <tr>
        <th>Veri Kümesi</th>
        <th class="num">Görüntü Sayısı</th>
        <th class="num">Oran (%)</th>
        <th class="num">Ortak Grup / dHash Sızıntısı</th>
        <th>Uygulanan İşlemler</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td>Eğitim (Train)</td>
        <td class="num">4.102</td>
        <td class="num">%69,15</td>
        <td class="num">0</td>
        <td>224×224 RGB + Normalizasyon + Data Augmentation</td>
      </tr>
      <tr>
        <td>Doğrulama (Validation)</td>
        <td class="num">526</td>
        <td class="num">%8,87</td>
        <td class="num">0</td>
        <td>Yalnızca 224×224 RGB + Normalizasyon</td>
      </tr>
      <tr>
        <td>Test</td>
        <td class="num">1.304</td>
        <td class="num">%21,98</td>
        <td class="num">0</td>
        <td>Yalnızca 224×224 RGB + Normalizasyon (Model seçiminde kullanılmadı)</td>
      </tr>
    </tbody>
  </table>

  <figure>
    <img src="{uri(FIG_DIR / 'split_distribution.png')}" alt="Veri Bölme Dağılımı" class="fig-med">
    <figcaption>Şekil 3: Sızıntısız Katmanlı Eğitim, Doğrulama ve Test Kümesi Dağılımı</figcaption>
  </figure>

  <p>
    Oranların tam 70/10/20 yerine %69,15 / %8,87 / %21,98 olmasının sebebi, aynı yaprak grubundaki görüntülerin
    bölünmeden bütün olarak ilgili kümeye atanmasıdır. Veri artırma (<em>RandomFlip</em>, <em>RandomRotation(0.15)</em>,
    <em>RandomZoom(0.15)</em>) yalnızca eğitim sırasında (<code>training=True</code>) devreye girecek şekilde
    tasarlanmış, doğrulama ve test kümelerine rastgele dönüşüm uygulanmamıştır.
  </p>

  <!-- 3. ÖZEL CNN MİMARİSİ -->
  <h1>3. ÖZEL CNN MİMARİSİ VE EĞİTİM SÜRECİ</h1>

  <h2>3.1 Tasarlanan CNN Mimarisi</h2>
  <p>
    Sıfırdan tasarlanan <code>CustomRiceCNN</code> mimarisi, artan filtre sayılarına sahip dört ardışık evrişim
    bloğu ve aşırı öğrenmeyi azaltan küresel ortalama havuzlama katmanından oluşmaktadır (Toplam parametre:
    423.268; Eğitilebilir: 422.308):
  </p>

  <table>
    <thead>
      <tr>
        <th>Katman / Blok</th>
        <th>Yapılandırma ve Parametreler</th>
        <th>Mimari Tercih Nedeni</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td>Ön İşleme &amp; Augmentation</td>
        <td>RandomFlip, RandomRotation(0.15), RandomZoom(0.15), Rescaling(1/255)</td>
        <td>Yalnızca eğitimde veri çeşitliliği sağlar; piksel değerlerini [0, 1] aralığına çeker.</td>
      </tr>
      <tr>
        <td>Blok 1–4 (Conv2D + BN + ReLU + MaxPool)</td>
        <td>32 → 64 → 128 → 256 filtre, 3×3 çekirdek, padding="same", use_bias=False, 2×2 MaxPooling</td>
        <td>Hiyerarşik yaprak kenar ve leke dokularını çıkarır; BatchNorm eğitimi hızlandırır ve kararlı kılar.</td>
      </tr>
      <tr>
        <td>GlobalAveragePooling2D</td>
        <td>Uzamsal haritaları 256 boyutlu vektöre indirger</td>
        <td>Flatten yerine kullanılarak parametre patlamasını ve ezberlemeyi önler.</td>
      </tr>
      <tr>
        <td>Tam Bağlı &amp; Çıkış</td>
        <td>Dense(128, ReLU) → Dropout(0.3) → Dense(4, Softmax)</td>
        <td>Özellik birleştirme, düzenlileştirme ve 4 sınıf için olasılık dağılımı üretimi.</td>
      </tr>
    </tbody>
  </table>

  <h2>3.2 Eğitim Stratejisi ve Baseline Sonuçları</h2>
  <p>
    Temel (Baseline) CNN modeli Google Colab T4 GPU üzerinde <code>Adam (lr=0.001)</code>,
    <code>CategoricalCrossentropy</code>, <code>batch_size=32</code>, <code>EarlyStopping (patience=8)</code>,
    <code>ModelCheckpoint</code> ve <code>ReduceLROnPlateau</code> ile eğitilmiştir. Model eğitim kümesinde %99,68,
    doğrulama kümesinde %94,11 doğruluğa ulaşırken, sızıntısız test kümesinde <strong>%76,30 Doğruluk</strong>,
    <strong>%76,94 Dengeli Doğruluk</strong>, <strong>0,6859 MCC</strong>, <strong>0,7735 Makro F1</strong> ve
    <strong>0,9172 ROC AUC</strong> elde etmiştir. Eğitim ile test arasındaki bu fark, sızıntısız bölme altında
    temel modelde aşırı öğrenme (overfitting) oluştuğunu göstermiştir.
  </p>

  <figure>
    <div class="fig-row-3">
      <img src="{uri(FIG_DIR / 'baseline_custom_cnn_training_curves.png')}" alt="Baseline Eğrileri">
      <img src="{uri(FIG_DIR / 'baseline_custom_cnn_confusion_matrix.png')}" alt="Baseline CM">
      <img src="{uri(FIG_DIR / 'baseline_custom_cnn_roc_curve.png')}" alt="Baseline ROC">
    </div>
    <figcaption>Şekil 4: Baseline Custom CNN — Eğitim/Doğrulama Eğrileri, Karmaşıklık Matrisi ve ROC Eğrisi</figcaption>
  </figure>

  <!-- 4. HİPERPARAMETRE OPTİMİZASYONU -->
  <h1>4. HİPERPARAMETRE OPTİMİZASYONU (OPTUNA)</h1>

  <h2>4.1 Optimizasyon Yöntemi ve Arama Uzayı</h2>
  <p>
    Baseline modelde gözlenen aşırı öğrenmeyi azaltmak ve genelleme başarısını artırmak amacıyla Bayesian/TPE
    tabanlı akıllı arama yapan <strong>Optuna</strong> kütüphanesi kullanılmıştır. Grid Search yöntemine kıyasla
    geçmiş denemelerden öğrenerek daha verimli arama yapması nedeniyle Optuna tercih edilmiştir. Proje dokümanının
    5. kuralı gereği test kümesine kesinlikle dokunulmamış, optimizasyon yalnızca <code>val_loss</code> metriği
    üzerinden 12 deneme (trial) boyunca yürütülmüştür.
  </p>

  <table>
    <thead>
      <tr>
        <th>Hiperparametre</th>
        <th>Arama Uzayı</th>
        <th class="num">Baseline Değeri</th>
        <th class="num">Optuna En İyi Değer</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td>Learning Rate</td>
        <td>0.0001, 0.001, 0.01</td>
        <td class="num">0.001</td>
        <td class="num"><strong>0.0001</strong></td>
      </tr>
      <tr>
        <td>Batch Size</td>
        <td>16, 32, 64</td>
        <td class="num">32</td>
        <td class="num"><strong>16</strong></td>
      </tr>
      <tr>
        <td>Optimizer</td>
        <td>Adam, SGD, RMSprop</td>
        <td class="num">Adam</td>
        <td class="num"><strong>RMSprop</strong></td>
      </tr>
      <tr>
        <td>Dropout Rate</td>
        <td>0.2, 0.3, 0.5</td>
        <td class="num">0.3</td>
        <td class="num"><strong>0.5</strong></td>
      </tr>
      <tr>
        <td>Dense Layer Neurons</td>
        <td>64, 128, 256</td>
        <td class="num">128</td>
        <td class="num"><strong>64</strong></td>
      </tr>
    </tbody>
  </table>

  <figure>
    <div class="fig-row-2">
      <img src="{uri(FIG_DIR / 'optuna_history.png')}" alt="Optuna Geçmişi">
      <img src="{uri(FIG_DIR / 'optuna_param_importances.png')}" alt="Optuna Parametre Önemi">
    </div>
    <figcaption>Şekil 5: Optuna Optimizasyon Geçmişi (Sol) ve Hiperparametre Önem Dereceleri (Sağ)</figcaption>
  </figure>

  <h2>4.2 Optimize Edilmiş (Tuned) CNN Sonuçları</h2>
  <p>
    Optuna'nın Dropout oranını 0,5'e çıkarması, Dense nöron sayısını 64'e indirmesi, batch boyutunu 16'ya çekmesi
    ve daha düşük öğrenme oranı (0,0001) seçmesi aşırı öğrenmeyi belirgin şekilde azaltmıştır. Eğitim doğruluğu
    %99,68'den %97,56'ya dengelenirken, Test Doğruluğu <strong>%76,30'dan %81,67'ye (+5,37 puan)</strong>,
    Dengeli Doğruluk <strong>%81,94'e</strong>, MCC değeri <strong>0,7551'e</strong>, Makro F1 skoru
    <strong>0,8211'e</strong> ve ROC AUC skoru <strong>0,9335'e</strong> yükselmiştir.
  </p>

  <figure>
    <div class="fig-row-3">
      <img src="{uri(FIG_DIR / 'tuned_custom_cnn_training_curves.png')}" alt="Tuned CNN Eğrileri">
      <img src="{uri(FIG_DIR / 'tuned_custom_cnn_confusion_matrix.png')}" alt="Tuned CNN CM">
      <img src="{uri(FIG_DIR / 'tuned_custom_cnn_roc_curve.png')}" alt="Tuned CNN ROC">
    </div>
    <figcaption>Şekil 6: Tuned Custom CNN — Eğitim/Doğrulama Eğrileri, Karmaşıklık Matrisi ve ROC Eğrisi</figcaption>
  </figure>

  <!-- 5. TRANSFER LEARNING MODELLERİ -->
  <h1>5. TRANSFER LEARNING MODELLERİ</h1>

  <h2>5.1 Seçilen Mimariler ve İki Aşamalı Eğitim Stratejisi</h2>
  <p>
    ImageNet üzerinde önceden eğitilmiş farklı mimari felsefelerini temsil etmek üzere
    <em>keras.io/api/applications/</em> kütüphanesinden dört model seçilmiştir:
  </p>
  <ul>
    <li><strong>MobileNetV2:</strong> Derinlemesine ayrılabilir evrişim (<em>depthwise separable convolution</em>)
      kullanan hafif ve düşük maliyetli mimari.</li>
    <li><strong>ResNet50:</strong> Artık bağlantılar (<em>skip/residual connections</em>) sayesinde derin ağlarda
      gradyan kaybolmasını önleyen mimari.</li>
    <li><strong>EfficientNetB0:</strong> Ağ derinliği, genişliği ve çözünürlüğü dengeli ölçekleyen
      (<em>compound scaling</em>) modern mimari.</li>
    <li><strong>DenseNet121:</strong> Her katmanın sonraki katmanlarla yoğun özellik paylaşımı yaptığı
      (<em>feature reuse</em>) mimari.</li>
  </ul>
  <p>
    Her model, kendi beklediği piksel ölçeklemesini uygulayan özel bir <code>BackbonePreprocess</code> katmanıyla
    donatılmış ve iki aşamada eğitilmiştir: İlk aşamada (<em>Feature Extraction</em>, 12 epoch, lr=1e-3) ImageNet
    gövdesi tamamen dondurularak yeni sınıflandırma başlığı eğitilmiş; ikinci aşamada (<em>Fine-Tuning</em>,
    12 epoch, lr=1e-5) gövdenin son 30 katmanı açılmış, ancak <code>BatchNormalization</code> istatistiklerinin
    bozulmaması için BN katmanları dondurulmuş (<code>training=False</code>) şekilde bırakılmıştır.
  </p>

  <h2>5.2 Transfer Learning Modellerinin Eğitim ve Değerlendirme Grafikleri</h2>

  <figure>
    <div class="fig-row-3">
      <img src="{uri(FIG_DIR / 'tl_resnet50_training_curves.png')}" alt="ResNet50 Eğrileri">
      <img src="{uri(FIG_DIR / 'tl_resnet50_confusion_matrix.png')}" alt="ResNet50 CM">
      <img src="{uri(FIG_DIR / 'tl_resnet50_roc_curve.png')}" alt="ResNet50 ROC">
    </div>
    <figcaption>Şekil 7: ResNet50 (TL) — Eğitim Eğrileri, Karmaşıklık Matrisi ve ROC Eğrisi (Test Acc: %84,05 | AUC: 0,9719)</figcaption>
  </figure>

  <figure>
    <div class="fig-row-3">
      <img src="{uri(FIG_DIR / 'tl_densenet121_training_curves.png')}" alt="DenseNet121 Eğrileri">
      <img src="{uri(FIG_DIR / 'tl_densenet121_confusion_matrix.png')}" alt="DenseNet121 CM">
      <img src="{uri(FIG_DIR / 'tl_densenet121_roc_curve.png')}" alt="DenseNet121 ROC">
    </div>
    <figcaption>Şekil 8: DenseNet121 (TL) — Eğitim Eğrileri, Karmaşıklık Matrisi ve ROC Eğrisi (Test Acc: %82,98 | AUC: 0,9539)</figcaption>
  </figure>

  <figure>
    <div class="fig-row-3">
      <img src="{uri(FIG_DIR / 'tl_efficientnetb0_training_curves.png')}" alt="EfficientNetB0 Eğrileri">
      <img src="{uri(FIG_DIR / 'tl_efficientnetb0_confusion_matrix.png')}" alt="EfficientNetB0 CM">
      <img src="{uri(FIG_DIR / 'tl_efficientnetb0_roc_curve.png')}" alt="EfficientNetB0 ROC">
    </div>
    <figcaption>Şekil 9: EfficientNetB0 (TL) — Eğitim Eğrileri, Karmaşıklık Matrisi ve ROC Eğrisi (Test Acc: %82,67 | AUC: 0,9683)</figcaption>
  </figure>

  <figure>
    <div class="fig-row-3">
      <img src="{uri(FIG_DIR / 'tl_mobilenetv2_training_curves.png')}" alt="MobileNetV2 Eğrileri">
      <img src="{uri(FIG_DIR / 'tl_mobilenetv2_confusion_matrix.png')}" alt="MobileNetV2 CM">
      <img src="{uri(FIG_DIR / 'tl_mobilenetv2_roc_curve.png')}" alt="MobileNetV2 ROC">
    </div>
    <figcaption>Şekil 10: MobileNetV2 (TL) — Eğitim Eğrileri, Karmaşıklık Matrisi ve ROC Eğrisi (Test Acc: %74,08 | AUC: 0,9423)</figcaption>
  </figure>

  <!-- 6. MODEL PERFORMANSLARININ KARŞILAŞTIRILMASI -->
  <h1>6. MODEL PERFORMANSLARININ KARŞILAŞTIRILMASI</h1>

  <h2>6.1 Tüm Modellerin Test Performansı (N = 1.304, %0 Sızıntı)</h2>
  <p>
    Geliştirilen altı modelin tamamı aynı sızıntısız test veri seti üzerinde proje dokümanında zorunlu kılınan tüm
    metriklerle değerlendirilmiştir. Sınıflar arasında hafif dengesizlik bulunduğu için yalnızca klasik doğruluk
    yerine Dengeli Doğruluk (<em>Balanced Accuracy</em>), Matthews Korelasyon Katsayısı (<em>MCC</em>) ve
    Makro F1-Score değerleri de esas alınmıştır:
  </p>

  <table>
    <thead>
      <tr>
        <th>Model</th>
        <th class="num">Train Acc</th>
        <th class="num">Val Acc</th>
        <th class="num">Test Acc</th>
        <th class="num">Balanced Acc</th>
        <th class="num">MCC</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td><strong>ResNet50 (TL)</strong></td>
        <td class="num">1.0000</td>
        <td class="num">0.9259</td>
        <td class="num"><strong>0.8405</strong></td>
        <td class="num"><strong>0.8510</strong></td>
        <td class="num"><strong>0.7924</strong></td>
      </tr>
      <tr>
        <td>DenseNet121 (TL)</td>
        <td class="num">0.9751</td>
        <td class="num">0.8802</td>
        <td class="num">0.8298</td>
        <td class="num">0.8382</td>
        <td class="num">0.7751</td>
      </tr>
      <tr>
        <td>EfficientNetB0 (TL)</td>
        <td class="num">0.9949</td>
        <td class="num">0.9125</td>
        <td class="num">0.8267</td>
        <td class="num">0.8362</td>
        <td class="num">0.7716</td>
      </tr>
      <tr>
        <td>Tuned Custom CNN (Optuna)</td>
        <td class="num">0.9756</td>
        <td class="num">0.9087</td>
        <td class="num">0.8167</td>
        <td class="num">0.8194</td>
        <td class="num">0.7551</td>
      </tr>
      <tr>
        <td>Baseline Custom CNN</td>
        <td class="num">0.9968</td>
        <td class="num">0.9411</td>
        <td class="num">0.7630</td>
        <td class="num">0.7694</td>
        <td class="num">0.6859</td>
      </tr>
      <tr>
        <td>MobileNetV2 (TL)</td>
        <td class="num">0.9927</td>
        <td class="num">0.8099</td>
        <td class="num">0.7408</td>
        <td class="num">0.7428</td>
        <td class="num">0.6538</td>
      </tr>
    </tbody>
  </table>

  <table>
    <thead>
      <tr>
        <th>Model</th>
        <th class="num">Precision (Macro)</th>
        <th class="num">Recall (Macro)</th>
        <th class="num">F1-Score (Macro)</th>
        <th class="num">ROC AUC (Macro)</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td><strong>ResNet50 (TL)</strong></td>
        <td class="num"><strong>0.8495</strong></td>
        <td class="num"><strong>0.8510</strong></td>
        <td class="num"><strong>0.8435</strong></td>
        <td class="num"><strong>0.9719</strong></td>
      </tr>
      <tr>
        <td>DenseNet121 (TL)</td>
        <td class="num">0.8334</td>
        <td class="num">0.8382</td>
        <td class="num">0.8326</td>
        <td class="num">0.9539</td>
      </tr>
      <tr>
        <td>EfficientNetB0 (TL)</td>
        <td class="num">0.8321</td>
        <td class="num">0.8362</td>
        <td class="num">0.8301</td>
        <td class="num">0.9683</td>
      </tr>
      <tr>
        <td>Tuned Custom CNN (Optuna)</td>
        <td class="num">0.8282</td>
        <td class="num">0.8194</td>
        <td class="num">0.8211</td>
        <td class="num">0.9335</td>
      </tr>
      <tr>
        <td>Baseline Custom CNN</td>
        <td class="num">0.7918</td>
        <td class="num">0.7694</td>
        <td class="num">0.7735</td>
        <td class="num">0.9172</td>
      </tr>
      <tr>
        <td>MobileNetV2 (TL)</td>
        <td class="num">0.7339</td>
        <td class="num">0.7428</td>
        <td class="num">0.7368</td>
        <td class="num">0.9423</td>
      </tr>
    </tbody>
  </table>

  <h2>6.2 Sınıf Bazlı F1-Score Analizi ve Karşılaştırma Grafikleri</h2>
  <table>
    <thead>
      <tr>
        <th>Model</th>
        <th class="num">Bacterialblight</th>
        <th class="num">Blast</th>
        <th class="num">Brownspot</th>
        <th class="num">Tungro</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td><strong>ResNet50 (TL)</strong></td>
        <td class="num"><strong>0.8106</strong></td>
        <td class="num">0.7676</td>
        <td class="num"><strong>0.8291</strong></td>
        <td class="num">0.9667</td>
      </tr>
      <tr>
        <td>DenseNet121 (TL)</td>
        <td class="num">0.8040</td>
        <td class="num">0.7516</td>
        <td class="num">0.8017</td>
        <td class="num">0.9732</td>
      </tr>
      <tr>
        <td>EfficientNetB0 (TL)</td>
        <td class="num">0.7932</td>
        <td class="num">0.7561</td>
        <td class="num">0.7965</td>
        <td class="num">0.9748</td>
      </tr>
      <tr>
        <td>Tuned Custom CNN (Optuna)</td>
        <td class="num">0.7747</td>
        <td class="num"><strong>0.7725</strong></td>
        <td class="num">0.7673</td>
        <td class="num">0.9699</td>
      </tr>
      <tr>
        <td>Baseline Custom CNN</td>
        <td class="num">0.6914</td>
        <td class="num">0.7200</td>
        <td class="num">0.6845</td>
        <td class="num"><strong>0.9983</strong></td>
      </tr>
      <tr>
        <td>MobileNetV2 (TL)</td>
        <td class="num">0.6366</td>
        <td class="num">0.5880</td>
        <td class="num">0.7888</td>
        <td class="num">0.9340</td>
      </tr>
    </tbody>
  </table>

  <figure>
    <img src="{uri(FIG_DIR / 'model_comparison_metrics.png')}" alt="6 Model Metrik Karşılaştırması" class="fig-wide">
    <figcaption>Şekil 11: Altı Modelin Test Metrikleri Bazında Karşılaştırması</figcaption>
  </figure>

  <figure>
    <img src="{uri(FIG_DIR / 'model_comparison_per_class_f1.png')}" alt="Sınıf Bazlı F1 Isı Haritası" class="fig-med">
    <figcaption>Şekil 12: Altı Modelin Hastalık Sınıflarına Göre Test F1-Score Isı Haritası</figcaption>
  </figure>

  <h2>6.3 Modellerin Detaylı Classification Report Çıktıları</h2>
  <p>
    Proje dokümanı Bölüm 4.3 gereğince her model için test kümesi (N = 1.304) üzerinde hesaplanan sınıf bazlı
    <em>Precision</em>, <em>Recall</em>, <em>F1-Score</em> ve örneklem sayısı (<em>Support</em>) değerlerini
    içeren tam Classification Report tabloları aşağıda sunulmuştur:
  </p>
  {cls_reports_html}

  <h2>6.4 Sonuçların Teknik Yorumu</h2>
  <ul>
    <li><strong>ResNet50 Liderliği:</strong> Artık bağlantılar (<em>residual connections</em>) derin katmanlarda
      ince leke özelliklerinin korunmasını sağlamış; %84,05 Test Doğruluğu, 0,7924 MCC ve 0,9719 ROC AUC ile
      tüm rakiplerini geride bırakmıştır.</li>
    <li><strong>Optuna Optimizasyonunun Başarısı:</strong> Optimize edilen özel CNN (%81,67), hafif yapılı
      Transfer Learning modeli olan MobileNetV2'yi (%74,08) net biçimde geride bırakmıştır.</li>
    <li><strong>Sınıf Bazlı Davranış:</strong> Tüm modellerde <em>Tungro</em> (%93–99 F1) yüksek doğrulukla
      ayırt edilirken, asıl zorluk görsel olarak benzer leke dokularına sahip <em>Blast</em>, <em>Brownspot</em>
      ve <em>Bacterialblight</em> arasında yaşanmıştır.</li>
    <li><strong>Sızıntısız Gerçekçi Başarı:</strong> Veri setindeki 1.101 benzersiz yaprak kökü grup bazında
      bölündüğü için test kümesi modelin hiç görmediği örneklerden oluşmuştur; bu nedenle elde edilen %84,05
      doğruluk ve 0,9719 ROC AUC skoru gerçekçi genelleme performansını yansıtmaktadır.</li>
  </ul>

  <!-- 7. KULLANICI UYGULAMASI -->
  <h1>7. GELİŞTİRİLEN KULLANICI UYGULAMASI (STREAMLIT + GRAD-CAM)</h1>
  <p>
    En başarılı modelimiz <strong>ResNet50 (TL)</strong> ve karşılaştırma seçeneği olarak <strong>Tuned Custom
    CNN</strong>, Python ve <strong>Streamlit</strong> kullanılarak son kullanıcıların doğrudan faydalanabileceği
    etkileşimli bir web uygulamasına (<code>app/streamlit_app.py</code>) dönüştürülmüştür. Uygulamanın başlıca
    yetenekleri şunlardır:
  </p>
  <ul>
    <li><strong>Gerçek Zamanlı Teşhis ve Güven Skorları:</strong> Kullanıcı kendi pirinç yaprağı fotoğrafını
      yükleyebilir veya test kümesinden hazır örnekleri seçebilir; görüntüler otomatik olarak 224×224 RGB biçimine
      dönüştürülerek dört sınıf için olasılık dağılımı sunulur.</li>
    <li><strong>Açıklanabilir Yapay Zeka (Grad-CAM):</strong> Tahmin edilen sınıfın son konvolüsyon katmanı
      (<code>conv5_block3_out</code> / <code>relu_4</code>) üzerinden gradyan ağırlıklı aktivasyon haritası
      hesaplanarak, modelin yaprağın hangi hastalıklı bölgesine odaklanarak karar verdiği renkli ısı haritasıyla
      gösterilir.</li>
    <li><strong>Tarımsal Karar Desteği ve Kıyaslama Sekmesi:</strong> Tespit edilen hastalığın etkeni, belirtileri
      ve önerilen tarımsal müdahale yöntemleri kullanıcıya aktarılır; ikinci sekmede ise altı modelin tüm
      karşılaştırma tablo ve grafikleri incelenebilir.</li>
  </ul>

  {demo_block}

  <!-- 8. SONUÇ -->
  <h1>8. SONUÇ</h1>
  <p>
    Bu projede pirinç yaprak hastalıklarının sınıflandırılması problemi veri bütünlüğü ve deney tekrarlanabilirliği
    merkezinde uçtan uca çözülmüştür. Keşifsel veri analiziyle ortaya çıkarılan 156 RGBA görüntüsü ve artırılmış
    kopya grupları temizlenip grup-duyarlı katmanlı bölmeyle sıfır veri sızıntısı garanti altına alınmıştır.
    Sıfırdan geliştirilen CNN mimarisi Optuna ile iyileştirilerek %76,30'dan %81,67 doğruluğa çıkarılmış; dört
    Transfer Learning modeli arasında ise <strong>ResNet50</strong> (%84,05 Doğruluk, %85,10 Dengeli Doğruluk,
    0,7924 MCC, 0,9719 ROC AUC) en başarılı model olarak belirlenmiştir. Nihai model, Grad-CAM görsel
    açıklamalarıyla desteklenen Streamlit web uygulamasına dönüştürülerek gerçek kullanıcıların hizmetine
    sunulmuştur.
  </p>

</body>
</html>
"""


def main() -> None:
    """Write HTML and convert cleanly to PDF using Edge headless without header/footer."""
    HTML_OUT.write_text(build_html(), encoding="utf-8")
    print(f"Wrote HTML: {HTML_OUT}")

    cmd = [
        str(EDGE_EXE),
        "--headless",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={PDF_OUT.resolve()}",
        HTML_OUT.resolve().as_uri(),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0 or not PDF_OUT.exists():
        raise RuntimeError(f"PDF export failed: {res.stderr}")
    print(f"Generated PDF: {PDF_OUT} ({PDF_OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
