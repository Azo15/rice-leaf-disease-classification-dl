"""Generate a clean, presentation-ready PowerPoint deck (16:9) for GRP.26 oral defense.

Includes:
- Concise reminder bullets on every slide (for quick visual recall during presentation)
- High-resolution project figures fitted proportionally without distortion
- Detailed Turkish Presenter Notes (Speaker Notes) on every slide for oral Q&A readiness
"""

from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "outputs" / "figures"
ASSETS_DIR = ROOT / "docs" / "assets"
PPTX_OUT = ROOT / "docs" / "YAZ20411_GRP26_Sunum.pptx"

# Clean academic palette (high contrast on projector screens)
NAVY = RGBColor(18, 43, 73)
DARK_GREEN = RGBColor(27, 94, 58)
BLACK = RGBColor(25, 25, 25)
MUTED = RGBColor(90, 95, 105)
LIGHT_BG = RGBColor(246, 248, 251)
CARD_BG = RGBColor(255, 255, 255)
BORDER = RGBColor(210, 218, 228)
WHITE = RGBColor(255, 255, 255)

FONT_NAME = "Calibri"


def set_slide_bg(slide, color: RGBColor = LIGHT_BG) -> None:
    """Apply a solid background color to a slide."""
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_header(slide, title: str, subtitle: str, step_tag: str) -> None:
    """Add consistent top bar, step badge, title, and subtitle."""
    bar = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.14)
    )
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()

    # Step badge on top right
    badge = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(10.65), Inches(0.28), Inches(2.28), Inches(0.40)
    )
    badge.fill.solid()
    badge.fill.fore_color.rgb = DARK_GREEN
    badge.line.fill.background()
    tf_b = badge.text_frame
    tf_b.word_wrap = False
    p_b = tf_b.paragraphs[0]
    p_b.text = step_tag
    p_b.alignment = PP_ALIGN.CENTER
    p_b.font.name = FONT_NAME
    p_b.font.size = Pt(12)
    p_b.font.bold = True
    p_b.font.color.rgb = WHITE

    # Main slide title
    tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.22), Inches(9.9), Inches(0.55))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title
    p.font.name = FONT_NAME
    p.font.size = Pt(24)
    p.font.bold = True
    p.font.color.rgb = NAVY

    # Subtitle
    stb = slide.shapes.add_textbox(Inches(0.55), Inches(0.74), Inches(11.5), Inches(0.32))
    stf = stb.text_frame
    sp = stf.paragraphs[0]
    sp.text = subtitle
    sp.font.name = FONT_NAME
    sp.font.size = Pt(13)
    sp.font.color.rgb = MUTED

    # Thin divider line
    line = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(1.10), Inches(12.23), Inches(0.02)
    )
    line.fill.solid()
    line.fill.fore_color.rgb = BORDER
    line.line.fill.background()


def add_card(
    slide, left: float, top: float, width: float, height: float, fill_color: RGBColor = CARD_BG
):
    """Add a clean bordered card container."""
    card = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    card.adjustments[0] = 0.03
    card.fill.solid()
    card.fill.fore_color.rgb = fill_color
    card.line.color.rgb = BORDER
    card.line.width = Pt(1)
    return card


def add_bullets(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    items: list[tuple[str, str]],
    font_size: int = 14,
    space_after: int = 10,
) -> None:
    """Add bold-lead bullet items inside a textbox."""
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.2
        r1 = p.add_run()
        r1.text = f"▸ {lead} "
        r1.font.name = FONT_NAME
        r1.font.size = Pt(font_size)
        r1.font.bold = True
        r1.font.color.rgb = NAVY

        r2 = p.add_run()
        r2.text = body
        r2.font.name = FONT_NAME
        r2.font.size = Pt(font_size)
        r2.font.bold = False
        r2.font.color.rgb = BLACK


def fit_picture(
    slide, img_path: Path, left: float, top: float, max_w: float, max_h: float, center: bool = True
) -> None:
    """Insert an image scaled proportionally inside (max_w, max_h) without distortion."""
    with Image.open(img_path) as im:
        iw, ih = im.size
    ratio = min(max_w / iw, max_h / ih)
    w = iw * ratio
    h = ih * ratio
    x = left + (max_w - w) / 2 if center else left
    y = top + (max_h - h) / 2 if center else top
    slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))


def set_notes(slide, text: str) -> None:
    """Attach Turkish oral presenter notes to a slide."""
    notes_slide = slide.notes_slide
    tf = notes_slide.notes_text_frame
    tf.text = text.strip()


def add_table(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    headers: list[str],
    rows: list[list[str]],
    highlight_row: int | None = None,
    font_size: int = 12,
) -> None:
    """Add a clean formatted table."""
    shape = slide.shapes.add_table(
        len(rows) + 1, len(headers), Inches(left), Inches(top), Inches(width), Inches(height)
    )
    table = shape.table
    for c_idx, h in enumerate(headers):
        cell = table.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.text = h
        p.alignment = PP_ALIGN.CENTER if c_idx > 0 else PP_ALIGN.LEFT
        p.font.name = FONT_NAME
        p.font.size = Pt(font_size)
        p.font.bold = True
        p.font.color.rgb = WHITE

    for r_idx, row in enumerate(rows):
        is_hl = highlight_row == r_idx
        bg = RGBColor(232, 245, 238) if is_hl else (CARD_BG if r_idx % 2 == 0 else LIGHT_BG)
        for c_idx, val in enumerate(row):
            cell = table.cell(r_idx + 1, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.text = val
            p.alignment = PP_ALIGN.CENTER if c_idx > 0 else PP_ALIGN.LEFT
            p.font.name = FONT_NAME
            p.font.size = Pt(font_size)
            p.font.bold = is_hl
            p.font.color.rgb = DARK_GREEN if is_hl else BLACK


def build_presentation() -> None:
    """Create the 12-slide GRP.26 PowerPoint presentation."""
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # ---------------------------------------------------------
    # SLIDE 1: COVER
    # ---------------------------------------------------------
    s1 = prs.slides.add_slide(blank)
    set_slide_bg(s1, WHITE)
    top_band = s1.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.28)
    )
    top_band.fill.solid()
    top_band.fill.fore_color.rgb = NAVY
    top_band.line.fill.background()

    fit_picture(s1, ASSETS_DIR / "klu_logo.jpg", 5.86, 0.55, 1.6, 1.6)

    tb_uni = s1.shapes.add_textbox(Inches(1.0), Inches(2.25), Inches(11.333), Inches(0.75))
    tf_u = tb_uni.text_frame
    p_u = tf_u.paragraphs[0]
    p_u.text = "KIRKLARELİ ÜNİVERSİTESİ • YAZILIM MÜHENDİSLİĞİ BÖLÜMÜ"
    p_u.alignment = PP_ALIGN.CENTER
    p_u.font.name = FONT_NAME
    p_u.font.size = Pt(16)
    p_u.font.bold = True
    p_u.font.color.rgb = NAVY

    p_u2 = tf_u.add_paragraph()
    p_u2.text = "YAZ20411 Derin Öğrenme Dersi Dönem Projesi Sunumu"
    p_u2.alignment = PP_ALIGN.CENTER
    p_u2.font.name = FONT_NAME
    p_u2.font.size = Pt(14)
    p_u2.font.color.rgb = DARK_GREEN

    tb_title = s1.shapes.add_textbox(Inches(0.9), Inches(3.20), Inches(11.533), Inches(1.4))
    tf_t = tb_title.text_frame
    tf_t.word_wrap = True
    pt = tf_t.paragraphs[0]
    pt.text = "Pirinç Yaprağı Hastalıklarının Derin Öğrenme ile Sınıflandırılması"
    pt.alignment = PP_ALIGN.CENTER
    pt.font.name = FONT_NAME
    pt.font.size = Pt(30)
    pt.font.bold = True
    pt.font.color.rgb = BLACK

    pt2 = tf_t.add_paragraph()
    pt2.space_before = Pt(8)
    pt2.text = "DATASET-3 (Rice Leaf Disease) • Özel CNN, Optuna Optimizasyonu, Transfer Learning & Grad-CAM"
    pt2.alignment = PP_ALIGN.CENTER
    pt2.font.name = FONT_NAME
    pt2.font.size = Pt(15)
    pt2.font.color.rgb = MUTED

    add_card(s1, 2.2, 4.85, 8.933, 1.95, LIGHT_BG)
    tb_info = s1.shapes.add_textbox(Inches(2.45), Inches(5.02), Inches(8.4), Inches(1.65))
    tf_i = tb_info.text_frame
    tf_i.word_wrap = True
    for idx, line in enumerate(
        [
            "Grup Kodu: GRP.26",
            "Öğrenciler: Azo İsmail (5230505081) • Askat K. Adilbekov (5230505095) • Fazl Rahman Sabawoon (5230505100)",
            "Veri Seti: 4 Sınıf, 5.932 Görüntü (Bacterialblight, Blast, Brownspot, Tungro)",
            "GitHub: https://github.com/Azo15/rice-leaf-disease-classification-dl",
        ]
    ):
        p = tf_i.paragraphs[0] if idx == 0 else tf_i.add_paragraph()
        p.text = line
        p.alignment = PP_ALIGN.CENTER
        p.space_after = Pt(6)
        p.font.name = FONT_NAME
        p.font.size = Pt(13.5)
        p.font.bold = idx == 0
        p.font.color.rgb = NAVY if idx == 0 else BLACK

    set_notes(
        s1,
        "GİRİŞ CÜMLESİ: Merhaba hocam, ben GRP.26 grubundan Azo İsmail. Projemiz DATASET-3 Pirinç Yaprağı Hastalıklarının "
        "Derin Öğrenme ile Sınıflandırılması. Bu sunumda sıfırdan veri analizinden başlayıp özel CNN, Optuna, "
        "4 Transfer Learning modeli ve canlı Grad-CAM uygulamamıza kadar attığımız tüm adımları özetleyeceğim.",
    )

    # ---------------------------------------------------------
    # SLIDE 2: ROADMAP
    # ---------------------------------------------------------
    s2 = prs.slides.add_slide(blank)
    set_slide_bg(s2)
    add_header(
        s2,
        "Projenin Amacı ve Uygulanan İş Akışı",
        "Proje dokümanındaki tüm kurallara uygun uçtan uca derin öğrenme boru hattı",
        "YOL HARİTASI",
    )

    steps = [
        ("1. EDA & Temizlik", "5.932 görsel tarandı.\n156 RGBA → RGB çevrildi.\n224×224 standartlaştırıldı."),
        ("2. Sızıntısız Bölme", "1.101 yaprak kökü tespit edildi.\nGroup + dHash Stratified Split.\nTrain / Val / Test = 0 sızıntı."),
        ("3. Özel CNN + Optuna", "4 bloklu özgün CNN kuruldu.\nOptuna ile 5 parametre optimize.\nTest Acc: %76.30 → %81.67."),
        ("4. Transfer Learning", "4 Keras modeli (ResNet50,\nDenseNet121, EfficientNetB0,\nMobileNetV2) kıyaslandı."),
        ("5. Uygulama (XAI)", "En iyi model ResNet50 (%84.05)\nStreamlit + Grad-CAM web\nuygulamasına dönüştürüldü."),
    ]
    card_w = 2.28
    gap = 0.21
    start_x = 0.55
    for idx, (st_title, st_body) in enumerate(steps):
        cx = start_x + idx * (card_w + gap)
        add_card(s2, cx, 1.55, card_w, 3.65, CARD_BG)
        hdr = s2.shapes.add_shape(
            MSO_SHAPE.RECTANGLE, Inches(cx), Inches(1.55), Inches(card_w), Inches(0.55)
        )
        hdr.fill.solid()
        hdr.fill.fore_color.rgb = DARK_GREEN if idx == 4 else NAVY
        hdr.line.fill.background()
        p = hdr.text_frame.paragraphs[0]
        p.text = st_title
        p.alignment = PP_ALIGN.CENTER
        p.font.name = FONT_NAME
        p.font.size = Pt(14)
        p.font.bold = True
        p.font.color.rgb = WHITE

        btb = s2.shapes.add_textbox(Inches(cx + 0.12), Inches(2.25), Inches(card_w - 0.24), Inches(2.75))
        btf = btb.text_frame
        btf.word_wrap = True
        bp = btf.paragraphs[0]
        bp.text = st_body
        bp.line_spacing = 1.35
        bp.font.name = FONT_NAME
        bp.font.size = Pt(13)
        bp.font.color.rgb = BLACK

    add_card(s2, 0.55, 5.55, 12.23, 1.35, RGBColor(236, 242, 248))
    add_bullets(
        s2,
        0.8,
        5.72,
        11.8,
        1.1,
        [
            ("Neden bu sırayla ilerledik?", "Önce veri sızıntısını önleyip temiz temel (Baseline) kurduk, sonra Optuna ile iyileştirdik ve 4 hazır mimariyle adil şekilde yarıştırdık."),
            ("Tekrarlanabilirlik:", "Tüm aşamalar modüler Python kodlarıyla yazıldı ve GitHub üzerinde aşamalı commit geçmişiyle takip edildi."),
        ],
        font_size=13.5,
        space_after=6,
    )

    set_notes(
        s2,
        "ANLATIM: Projemiz 5 ana aşamadan oluşuyor. 1) Önce veriyi inceleyip RGBA ve boyut sorunlarını çözdük. "
        "2) Veri sızıntısını önleyen grup bazlı bölme yaptık. 3) Sıfırdan CNN yazıp Optuna ile iyileştirdik. "
        "4) 4 Transfer Learning modelini iki aşamalı eğitip karşılaştırdık. 5) Kazanan ResNet50'yi Grad-CAM destekli Streamlit uygulamasına dönüştürdük.",
    )

    # ---------------------------------------------------------
    # SLIDE 3: EDA
    # ---------------------------------------------------------
    s3 = prs.slides.add_slide(blank)
    set_slide_bg(s3)
    add_header(
        s3,
        "Adım 1: Keşifsel Veri Analizi (EDA) ve Kritik Bulgular",
        "Modele veri vermeden önce yakaladığımız 3 teknik sorun ve çözümleri (src/eda.py)",
        "ADIM 1 • EDA",
    )

    add_card(s3, 0.55, 1.35, 5.45, 5.65, CARD_BG)
    add_bullets(
        s3,
        0.78,
        1.55,
        5.0,
        5.25,
        [
            ("Toplam Veri:", "4 sınıftan 5.932 .jpg görüntü (0 bozuk dosya)."),
            ("Sınıf Dağılımı:", "Brownspot (1.600), Bacterialblight (1.584), Blast (1.440), Tungro (1.308) — hafif dengesizlik var."),
            ("156 RGBA Tespiti:", "5.776 görüntü RGB (3 kanal), 156 tanesi RGBA (4 kanal) çıktı → Hepsi RGB'ye çevrildi."),
            ("Çözünürlük Farkı:", "İlk 3 sınıf 300×300 iken Tungro değişken boyutlarda (209×278 – 521×348)."),
            ("Neden 224×224?", "128 leke detayını kaybeder, 256 maliyetli; 224×224 hem netlik sağlar hem Transfer Learning modellerinin doğal giriş boyutudur."),
        ],
        font_size=13.5,
        space_after=11,
    )

    add_card(s3, 6.20, 1.35, 6.58, 2.75, CARD_BG)
    fit_picture(s3, FIG_DIR / "eda_class_distribution.png", 6.30, 1.42, 6.38, 2.60)

    add_card(s3, 6.20, 4.25, 6.58, 2.75, CARD_BG)
    fit_picture(s3, FIG_DIR / "eda_resolution_distribution.png", 6.30, 4.32, 6.38, 2.60)

    set_notes(
        s3,
        "ANLATIM: Eğitim öncesi EDA scripti yazdık. Bozuk dosya çıkmadı ama 3 kritik şey yakaladık: "
        "Birincisi, 156 görüntü 4 kanallı RGBA idi, hepsini RGB'ye çevirdik. İkincisi, Tungro görüntüleri diğerleri gibi 300x300 değil "
        "karışık boyutlardaydı; tüm görüntüleri 224x224'e sabitledik. Üçüncüsü, sınıflar hafif dengesiz olduğu için "
        "ileride sadece Accuracy değil Balanced Accuracy ve MCC de kullanmaya karar verdik.",
    )

    # ---------------------------------------------------------
    # SLIDE 4: DATA LEAKAGE & SPLIT
    # ---------------------------------------------------------
    s4 = prs.slides.add_slide(blank)
    set_slide_bg(s4)
    add_header(
        s4,
        "Adım 2: Veri Sızıntısı (Data Leakage) Keşfi ve Bölme",
        "Doküman Kural 1–5'e tam uyumlu Grup + dHash Katmanlı Bölme (src/split_data.py)",
        "ADIM 2 • BÖLME",
    )

    add_card(s4, 0.55, 1.35, 5.75, 5.65, CARD_BG)
    add_bullets(
        s4,
        0.78,
        1.55,
        5.3,
        5.25,
        [
            ("Gizli Sızıntı Tuzağı:", "5.932 görüntü aslında 1.101 benzersiz yaprak kökünün artırılmış kopyalarından oluşuyor (ör. BLAST1_001..9_001)."),
            ("Neden Rastgele Bölmedik?", "Rastgele split aynı yaprağın kopyasını hem Train hem Test'e atıp sahte %99 başarı verirdi (Kural 2 ihlali)."),
            ("Çözüm (Union-Find):", "Dosya kökü (group_key) + görsel hash (dhash) birleştirilip aynı yapraklar tek kümede tutuldu."),
            ("Sonuç Split (0 Sızıntı):", "Train: 4.102 (%69.15) • Val: 526 (%8.87) • Test: 1.304 (%21.98). Ortak grup ve dHash = 0."),
            ("Augmentation Kuralı:", "Rastgele döndürme/çevirme/zoom SADECE Train sırasında (training=True) uygulandı; Val ve Test temiz bırakıldı."),
        ],
        font_size=13.5,
        space_after=10,
    )

    add_card(s4, 6.50, 1.35, 6.28, 2.75, CARD_BG)
    fit_picture(s4, FIG_DIR / "eda_augmentation_group_example.png", 6.60, 1.42, 6.08, 2.60)

    add_card(s4, 6.50, 4.25, 6.28, 2.75, CARD_BG)
    fit_picture(s4, FIG_DIR / "split_distribution.png", 6.60, 4.32, 6.08, 2.60)

    set_notes(
        s4,
        "ANLATIM: Projemizin en önemli teknik noktası burası. Sağ üstteki görselde gördüğünüz gibi BLAST1_001 ve BLAST2_001 "
        "aynı yaprağın döndürülmüş halleri. Toplam 5.932 görüntü aslında 1.101 farklı yapraktan geliyor. "
        "Eğer rastgele split yapsaydık kopyalar test setine sızardı. Biz dosya ID'si ve algısal dHash'i Union-Find ile "
        "birleştirip grupları parçalamadan Stratified böldük. Bu yüzden oranlar tam 70/10/20 yerine %69.15 / %8.87 / %21.98 çıktı ama sızıntı sıfır.",
    )

    # ---------------------------------------------------------
    # SLIDE 5: BASELINE CUSTOM CNN
    # ---------------------------------------------------------
    s5 = prs.slides.add_slide(blank)
    set_slide_bg(s5)
    add_header(
        s5,
        "Adım 3: Sıfırdan Özel CNN Mimarisi (Baseline)",
        "4 Evrişim Bloklu CustomRiceCNN Tasarımı ve İlk Eğitim Sonuçları (src/models/custom_cnn.py)",
        "ADIM 3 • ÖZEL CNN",
    )

    add_card(s5, 0.55, 1.35, 5.75, 5.65, CARD_BG)
    add_bullets(
        s5,
        0.78,
        1.52,
        5.3,
        5.3,
        [
            ("Mimari (423.268 Parametre):", "4 × [Conv2D(32→64→128→256, 3×3) + BatchNorm + ReLU + MaxPooling2D]"),
            ("Neden GAP (Flatten Yerine)?", "GlobalAveragePooling2D parametre patlamasını ve overfitting'i azaltır."),
            ("Çıkış Başlığı:", "Dense(128, ReLU) → Dropout(0.3) → Dense(4, Softmax)."),
            ("Eğitim Kontrolü:", "Adam (lr=1e-3), CategoricalCrossentropy, EarlyStopping, ModelCheckpoint, ReduceLROnPlateau."),
            ("Baseline Sonucu:", "Train Acc: %99.68 | Val Acc: %94.11 | Test Acc: %76.30 | MCC: 0.6859 | ROC AUC: 0.9172."),
            ("Çıkarım:", "Train (%99.7) ve Test (%76.3) farkı net OVERFITTING gösteriyor → Hiperparametre ayarı şart!"),
        ],
        font_size=13,
        space_after=9,
    )

    add_card(s5, 6.50, 1.35, 6.28, 2.75, CARD_BG)
    fit_picture(s5, FIG_DIR / "baseline_custom_cnn_training_curves.png", 6.60, 1.42, 6.08, 2.60)

    add_card(s5, 6.50, 4.25, 6.28, 2.75, CARD_BG)
    fit_picture(s5, FIG_DIR / "baseline_custom_cnn_confusion_matrix.png", 6.60, 4.32, 6.08, 2.60)

    set_notes(
        s5,
        "ANLATIM: Önce sıfırdan 4 bloklu kendi CNN modelimizi kurduk. Conv2D ile leke dokularını çıkardık, "
        "BatchNorm ile eğitimi dengeledik, MaxPooling ile boyutu küçülttük. Flatten yerine parametre sayısını azaltmak için "
        "GlobalAveragePooling2D seçtik. Eğitimde %99.68 yapmasına rağmen sızıntısız Test'te %76.30'da kaldı — yani model ezberledi. "
        "Bu aynı zamanda veri sızıntısız bölmemizin gerçekçi çalıştığını da kanıtladı.",
    )

    # ---------------------------------------------------------
    # SLIDE 6: OPTUNA TUNING
    # ---------------------------------------------------------
    s6 = prs.slides.add_slide(blank)
    set_slide_bg(s6)
    add_header(
        s6,
        "Adım 4: Optuna ile Hiperparametre Optimizasyonu",
        "Overfitting'i azaltmak için 5 hiperparametrenin Validation seti üzerinde optimizasyonu (src/tune_cnn.py)",
        "ADIM 4 • OPTUNA",
    )

    add_card(s6, 0.55, 1.35, 5.75, 5.65, CARD_BG)
    add_bullets(
        s6,
        0.78,
        1.52,
        5.3,
        2.3,
        [
            ("Neden Optuna?", "Grid Search körü körüne tüm kombinasyonları denerken, Optuna (Bayesian/TPE) önceki denemelerden öğrenip daha iyi bölgeye odaklanır."),
            ("Kural 5 Uyumu:", "Optimizasyonda SADECE Train + Val (val_loss) kullanıldı; Test seti hiç görülmedi."),
        ],
        font_size=13,
        space_after=8,
    )
    add_table(
        s6,
        0.78,
        3.20,
        5.28,
        2.25,
        ["Hiperparametre", "Baseline", "Optuna En İyi"],
        [
            ["Learning Rate", "0.001", "0.0001"],
            ["Batch Size", "32", "16"],
            ["Optimizer", "Adam", "RMSprop"],
            ["Dropout Rate", "0.3", "0.5"],
            ["Dense Neurons", "128", "64"],
        ],
        font_size=12,
    )
    add_bullets(
        s6,
        0.78,
        5.65,
        5.3,
        1.2,
        [
            ("Kazanım:", "Dropout 0.5 ve Dense 64 ile ezberleme kırıldı: Test Acc %76.30 → %81.67 (+5.37 puan), MCC 0.6859 → 0.7551!"),
        ],
        font_size=13,
        space_after=4,
    )

    add_card(s6, 6.50, 1.35, 6.28, 2.75, CARD_BG)
    fit_picture(s6, FIG_DIR / "optuna_param_importances.png", 6.60, 1.42, 6.08, 2.60)

    add_card(s6, 6.50, 4.25, 6.28, 2.75, CARD_BG)
    fit_picture(s6, FIG_DIR / "tuned_custom_cnn_training_curves.png", 6.60, 4.32, 6.08, 2.60)

    set_notes(
        s6,
        "ANLATIM: Overfitting'i çözmek için 12 denemelik Optuna araması yaptık ve Test setine kesinlikle dokunmadık. "
        "Optuna en etkili parametreler olarak Dense nöron sayısını 128'den 64'e düşürdü ve Dropout'u 0.3'ten 0.5'e çıkardı. "
        "Bunun sonucunda ezberleme azaldı ve Test başarımız %76.30'dan %81.67'ye sıçradı (+5.37 puan artış).",
    )

    # ---------------------------------------------------------
    # SLIDE 7: TRANSFER LEARNING ARCHITECTURES
    # ---------------------------------------------------------
    s7 = prs.slides.add_slide(blank)
    set_slide_bg(s7)
    add_header(
        s7,
        "Adım 5: Transfer Learning Mimarileri (4 Model)",
        "ImageNet ön-eğitimli 4 farklı yaklaşımın iki aşamalı eğitimi (src/models/transfer_learning.py)",
        "ADIM 5 • TRANSFER",
    )

    add_card(s7, 0.55, 1.35, 5.95, 5.65, CARD_BG)
    add_bullets(
        s7,
        0.78,
        1.52,
        5.5,
        5.3,
        [
            ("1. ResNet50 (Kazanan):", "Skip/Residual bağlantılar sayesinde derin ağlarda gradyan kaybolmasını önler."),
            ("2. DenseNet121:", "Katmanlar arası yoğun özellik paylaşımı (feature reuse) ile ince lekelerde güçlüdür."),
            ("3. EfficientNetB0:", "Derinlik, genişlik ve çözünürlüğü dengeli ölçekler (compound scaling)."),
            ("4. MobileNetV2:", "Depthwise separable convolution ile çok hafif ve hızlı mobil mimaridir."),
            ("Özel Ön İşleme:", "Her modelin kendi beklediği aralığı uygulayan BackbonePreprocess katmanı eklendi."),
            ("2 Aşamalı Eğitim:", "Aşama A: Gövde donuk Feature Extraction (12 ep, lr=1e-3). Aşama B: Son 30 katman açık Fine-Tuning (12 ep, lr=1e-5, BatchNorm donuk)."),
        ],
        font_size=13,
        space_after=9,
    )

    add_card(s7, 6.70, 1.35, 6.08, 2.75, CARD_BG)
    fit_picture(s7, FIG_DIR / "tl_resnet50_training_curves.png", 6.80, 1.42, 5.88, 2.60)

    add_card(s7, 6.70, 4.25, 6.08, 2.75, CARD_BG)
    fit_picture(s7, FIG_DIR / "tl_densenet121_training_curves.png", 6.80, 4.32, 5.88, 2.60)

    set_notes(
        s7,
        "ANLATIM: Dokümandaki en az 4 Transfer Learning şartı için birbirinden farklı 4 mimari seçtik: ResNet50, DenseNet121, "
        "EfficientNetB0 ve MobileNetV2. Her modelin giriş ölçeklemesi farklı olduğu için BackbonePreprocess katmanı yazdık. "
        "Önce gövdeyi dondurup yeni sınıflandırıcı başlığı eğittik (Feature Extraction), sonra son 30 katmanı çok düşük "
        "öğrenme oranıyla (1e-5) açıp ince ayar yaptık. Fine-tuning sırasında istatistik bozulmasın diye BatchNorm'u dondurduk.",
    )

    # ---------------------------------------------------------
    # SLIDE 8: 6-MODEL COMPARISON
    # ---------------------------------------------------------
    s8 = prs.slides.add_slide(blank)
    set_slide_bg(s8)
    add_header(
        s8,
        "Adım 6: 6 Modelin Performans Karşılaştırması",
        "Aynı sızıntısız Test kümesinde (N = 1.304) tüm zorunlu metrikler",
        "ADIM 6 • KIYAS",
    )

    add_table(
        s8,
        0.55,
        1.32,
        12.23,
        2.55,
        ["Model", "Train Acc", "Val Acc", "Test Acc", "Balanced Acc", "MCC", "F1 (Macro)", "ROC AUC"],
        [
            ["ResNet50 (TL)", "1.0000", "0.9259", "0.8405", "0.8510", "0.7924", "0.8435", "0.9719"],
            ["DenseNet121 (TL)", "0.9751", "0.8802", "0.8298", "0.8382", "0.7751", "0.8326", "0.9539"],
            ["EfficientNetB0 (TL)", "0.9949", "0.9125", "0.8267", "0.8362", "0.7716", "0.8301", "0.9683"],
            ["Tuned Custom CNN (Optuna)", "0.9756", "0.9087", "0.8167", "0.8194", "0.7551", "0.8211", "0.9335"],
            ["Baseline Custom CNN", "0.9968", "0.9411", "0.7630", "0.7694", "0.6859", "0.7735", "0.9172"],
            ["MobileNetV2 (TL)", "0.9927", "0.8099", "0.7408", "0.7428", "0.6538", "0.7368", "0.9423"],
        ],
        highlight_row=0,
        font_size=11.5,
    )

    add_card(s8, 0.55, 4.02, 7.65, 3.05, CARD_BG)
    fit_picture(s8, FIG_DIR / "model_comparison_metrics.png", 0.65, 4.08, 7.45, 2.92)

    add_card(s8, 8.38, 4.02, 4.40, 3.05, CARD_BG)
    add_bullets(
        s8,
        8.55,
        4.18,
        4.08,
        2.75,
        [
            ("1. ResNet50 Lider:", "Tüm metriklerde (%84.05 Acc, 0.7924 MCC, 0.9719 AUC) açık ara birinci."),
            ("2. Tuned CNN Sürprizi:", "Optuna ile ayarlanan kendi CNN'imiz (%81.67) MobileNetV2'yi (%74.08) geçti."),
            ("3. Neden MCC & Bal Acc?", "Sınıflar hafif dengesiz olduğu için en güvenilir ölçütler MCC ve Balanced Accuracy'dir."),
        ],
        font_size=12.5,
        space_after=9,
    )

    set_notes(
        s8,
        "ANLATIM: Tüm 6 modeli aynı test kümesinde kıyasladık. ResNet50 %84.05 doğruluk, 0.7924 MCC ve 0.9719 ROC AUC ile 1. oldu. "
        "Çok güzel bir bulgu: Optuna ile optimize ettiğimiz kendi CNN modelimiz %81.67 ile MobileNetV2'yi (%74.08) geçti! "
        "MobileNetV2 çok hafif olduğu için benzer yaprak lekelerini ayırmada kapasite olarak geri kaldı.",
    )

    # ---------------------------------------------------------
    # SLIDE 9: PER-CLASS & RESNET50 DETAILS
    # ---------------------------------------------------------
    s9 = prs.slides.add_slide(blank)
    set_slide_bg(s9)
    add_header(
        s9,
        "Sınıf Bazlı Başarı ve 'Neden %84.05?' Analizi",
        "En başarılı model ResNet50'nin Confusion Matrix, ROC Eğrisi ve Sınıf F1 Isı Haritası",
        "SINIF ANALİZİ",
    )

    add_card(s9, 0.55, 1.35, 6.20, 3.45, CARD_BG)
    fit_picture(s9, FIG_DIR / "model_comparison_per_class_f1.png", 0.65, 1.42, 6.00, 3.30)

    add_card(s9, 6.95, 1.35, 5.83, 3.45, CARD_BG)
    fit_picture(s9, FIG_DIR / "tl_resnet50_confusion_matrix.png", 7.02, 1.42, 2.85, 3.30)
    fit_picture(s9, FIG_DIR / "tl_resnet50_roc_curve.png", 9.90, 1.42, 2.85, 3.30)

    add_card(s9, 0.55, 4.95, 12.23, 2.05, CARD_BG)
    add_bullets(
        s9,
        0.78,
        5.10,
        11.8,
        1.8,
        [
            ("Neden %98 değil de %84.05?", "İnternetteki %98-99 skorların çoğu veri sızıntısından kaynaklanır. Biz 1.101 kökü sızıntısız böldüğümüz için model Test'te hiç görmediği yapraklarla sınandı — %84.05 Acc + 0.9719 AUC gerçekçi ve dürüst skordur."),
            ("Sınıf Analizi:", "Tungro (%96.7–99.8 F1) çok net ayrılırken, hataların çoğu görsel olarak birbirine çok benzeyen Blast, Brownspot ve Bacterialblight lekeleri arasında oluştu."),
        ],
        font_size=13.5,
        space_after=8,
    )

    set_notes(
        s9,
        "HOCADAN GELECEK KRİTİK SORU: 'Neden %98 değil %84 çıktı?' CEVAP: 'Hocam bu veri setinde 5.932 görüntü aslında 1.101 "
        "farklı yaprağın döndürülmüş kopyaları. Biz veri sızıntısını sıfırladığımız için model testte hayatında hiç görmediği "
        "yeni yapraklara tahmin yaptı. Buna rağmen ROC AUC 0.9719 çıktı — yani sınıfları ayırma gücü çok yüksek.'",
    )

    # ---------------------------------------------------------
    # SLIDE 10: STREAMLIT + GRAD-CAM
    # ---------------------------------------------------------
    s10 = prs.slides.add_slide(blank)
    set_slide_bg(s10)
    add_header(
        s10,
        "Adım 7: Kullanıcı Uygulaması (Streamlit + Grad-CAM)",
        "En başarılı modelin açıklanabilir yapay zeka destekli web arayüzü (app/streamlit_app.py)",
        "ADIM 7 • UYGULAMA",
    )

    add_card(s10, 0.55, 1.35, 5.10, 5.65, CARD_BG)
    add_bullets(
        s10,
        0.78,
        1.52,
        4.65,
        5.3,
        [
            ("Çift Model Seçimi:", "ResNet50 (TL) ve Tuned Custom CNN arasında canlı geçiş."),
            ("Otomatik Ön İşleme:", "Her fotoğraf 224×224 RGB formatına dönüştürülür."),
            ("Grad-CAM (XAI):", "Son Conv katmanından (conv5_block3_out) gradyan alarak modelin yapraktaki hangi lekeye baktığını ısı haritasıyla gösterir."),
            ("Karar Desteği:", "4 sınıf olasılık grafiği + hastalığın etkeni, belirtileri ve önerilen tarımsal önlem."),
            ("Canlı Çalıştırma:", "python -m streamlit run app/streamlit_app.py"),
        ],
        font_size=13.5,
        space_after=11,
    )

    add_card(s10, 5.85, 1.35, 6.93, 5.65, CARD_BG)
    if (ASSETS_DIR / "streamlit_demo.png").exists():
        fit_picture(s10, ASSETS_DIR / "streamlit_demo.png", 5.98, 1.48, 6.68, 5.38)

    set_notes(
        s10,
        "ANLATIM: Son olarak en iyi modelimiz ResNet50'yi ve kendi Tuned CNN'imizi Streamlit web uygulamasına dönüştürdük. "
        "Burada en önemli eklememiz Grad-CAM ısı haritası: Son konvolüsyon katmanından gradyan alarak modelin arka plana değil, "
        "doğrudan yapraktaki hastalıklı bölgeye odaklanarak karar verdiğini kanıtlıyoruz. (Bu slaytta canlı demoyu da açabilirsin!)",
    )

    # ---------------------------------------------------------
    # SLIDE 11: CHALLENGES & CONCLUSIONS
    # ---------------------------------------------------------
    s11 = prs.slides.add_slide(blank)
    set_slide_bg(s11)
    add_header(
        s11,
        "Karşılaşılan Zorluklar, Çözümler ve Sonuçlar",
        "Mühendislik sürecinde çözülen gerçek problemler ve projenin özeti",
        "SONUÇLAR",
    )

    add_card(s11, 0.55, 1.40, 5.95, 5.50, CARD_BG)
    tb_l = s11.shapes.add_textbox(Inches(0.78), Inches(1.55), Inches(5.5), Inches(0.45))
    pl = tb_l.text_frame.paragraphs[0]
    pl.text = "Karşılaşılan Zorluklar & Çözümler"
    pl.font.name = FONT_NAME
    pl.font.size = Pt(16)
    pl.font.bold = True
    pl.font.color.rgb = NAVY
    add_bullets(
        s11,
        0.78,
        2.10,
        5.5,
        4.6,
        [
            ("156 RGBA & Değişken Boyut:", "Otomatik .convert('RGB') ve LANCZOS 224×224 dönüşümüyle çözüldü."),
            ("Veri Sızıntısı Riski:", "group_key + dhash Union-Find bölmesiyle %0 sızıntı sağlandı."),
            ("Baseline Overfitting:", "Optuna ile Dropout 0.5 ve Dense 64 bulunarak +5.37 puan artırıldı."),
            ("Colab Kesintileri:", "Drive üzerinde SQLite Optuna DB ve BackupAndRestore callback kullanıldı."),
        ],
        font_size=13.5,
        space_after=12,
    )

    add_card(s11, 6.75, 1.40, 6.03, 5.50, CARD_BG)
    tb_r = s11.shapes.add_textbox(Inches(6.98), Inches(1.55), Inches(5.55), Inches(0.45))
    pr = tb_r.text_frame.paragraphs[0]
    pr.text = "Ana Çıkarımlar"
    pr.font.name = FONT_NAME
    pr.font.size = Pt(16)
    pr.font.bold = True
    pr.font.color.rgb = DARK_GREEN
    add_bullets(
        s11,
        6.98,
        2.10,
        5.55,
        4.6,
        [
            ("Doğru Bölme Şart:", "Sızıntısız değerlendirme gerçek dünya performansını ortaya koyar."),
            ("Optuna Etkisi:", "İyi ayarlanmış 4 bloklu özel CNN, hafif Transfer Learning modelini geçebilir."),
            ("Transfer Learning Gücü:", "ResNet50 (%84.05 Acc / 0.9719 AUC) derin özellikleri koruyarak en iyi sonucu verdi."),
            ("Açıklanabilir Sistem:", "Grad-CAM + Streamlit ile çiftçi/uzman kullanımına hazır ürün elde edildi."),
        ],
        font_size=13.5,
        space_after=12,
    )

    set_notes(
        s11,
        "ANLATIM: Özetle proje boyunca RGBA görüntüler, veri sızıntısı, overfitting ve eğitim kesintileri gibi gerçek mühendislik "
        "sorunlarını tek tek çözdük. Bilimsel kurallara tam uyarak en yüksek başarıyı ResNet50 ile aldık ve canlı uygulamamızı teslim ettik.",
    )

    # ---------------------------------------------------------
    # SLIDE 12: Q&A
    # ---------------------------------------------------------
    s12 = prs.slides.add_slide(blank)
    set_slide_bg(s12, NAVY)

    tb_q = s1.shapes.add_textbox if False else s12.shapes.add_textbox(
        Inches(1.0), Inches(2.2), Inches(11.333), Inches(1.6)
    )
    tf_q = tb_q.text_frame
    pq = tf_q.paragraphs[0]
    pq.text = "Teşekkürler • Sorularınız?"
    pq.alignment = PP_ALIGN.CENTER
    pq.font.name = FONT_NAME
    pq.font.size = Pt(38)
    pq.font.bold = True
    pq.font.color.rgb = WHITE

    pq2 = tf_q.add_paragraph()
    pq2.space_before = Pt(14)
    pq2.text = "Grup GRP.26 — DATASET-3: Rice Leaf Disease Classification"
    pq2.alignment = PP_ALIGN.CENTER
    pq2.font.name = FONT_NAME
    pq2.font.size = Pt(18)
    pq2.font.color.rgb = RGBColor(200, 225, 210)

    add_card(s12, 2.5, 4.35, 8.333, 1.55, WHITE)
    tb_f = s12.shapes.add_textbox(Inches(2.7), Inches(4.55), Inches(7.9), Inches(1.2))
    tf_f = tb_f.text_frame
    for idx, line in enumerate(
        [
            "GitHub Deposu: https://github.com/Azo15/rice-leaf-disease-classification-dl",
            "Canlı Uygulama Komutu: python -m streamlit run app/streamlit_app.py",
        ]
    ):
        pf = tf_f.paragraphs[0] if idx == 0 else tf_f.add_paragraph()
        pf.text = line
        pf.alignment = PP_ALIGN.CENTER
        pf.space_after = Pt(8)
        pf.font.name = FONT_NAME
        pf.font.size = Pt(14)
        pf.font.bold = True
        pf.font.color.rgb = NAVY

    set_notes(
        s12,
        "KAPANIŞ: Dinlediğiniz için teşekkür ederim hocam. İsterseniz şimdi canlı Streamlit uygulamamızı açıp "
        "birkaç pirinç yaprağı üzerinde Grad-CAM tahminini gösterebilirim, ardından sorularınızı yanıtlayabilirim.",
    )

    PPTX_OUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(PPTX_OUT))
    print(f"Generated PowerPoint: {PPTX_OUT} ({PPTX_OUT.stat().st_size / (1024 * 1024):.2f} MB, {len(prs.slides)} slides)")


if __name__ == "__main__":
    build_presentation()
