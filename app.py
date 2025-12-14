"""
Ateş ve Duman Tespiti - Streamlit Uygulaması
Yazar: Muayyed Alibrahim
"""

import streamlit as st
import cv2
import numpy as np
from PIL import Image

# Sayfa yapılandırması
st.set_page_config(
    page_title="Ateş/Duman Tespiti",
    page_icon="🔥",
    layout="wide"
)

# ==================== PARAMETRELER ====================

# HSV renk uzayında ateş renkleri
FIRE_HSV_LOWER_1 = np.array([0, 100, 100])
FIRE_HSV_UPPER_1 = np.array([15, 255, 255])
FIRE_HSV_LOWER_2 = np.array([15, 80, 120])
FIRE_HSV_UPPER_2 = np.array([30, 255, 255])

# RGB kanal kuralları için threshold
FIRE_RGB_R_MIN = 130

# Duman tespiti parametreleri
SMOKE_HSV_LOWER = np.array([0, 0, 180])
SMOKE_HSV_UPPER = np.array([180, 40, 255])
SMOKE_RGB_DIFF_THRESHOLD = 20

# Morfolojik işlem parametreleri
KERNEL_SIZE_SMALL = (3, 3)
KERNEL_SIZE_MEDIUM = (7, 7)
KERNEL_SIZE_LARGE = (9, 9)

# Kontur filtreleme parametreleri
MIN_CONTOUR_AREA = 500
MAX_CONTOUR_AREA = 80000
MIN_ASPECT_RATIO = 0.3
MAX_ASPECT_RATIO = 4.0

# Karar verme parametreleri
FIRE_CONFIDENCE_THRESHOLD = 0.45
SMOKE_CONFIDENCE_THRESHOLD = 0.40

# ==================== YARDIMCI FONKSİYONLAR ====================

def convert_color_spaces(image):
    """RGB görüntüyü HSV ve HSI renk uzaylarına dönüştürür."""
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    return {'hsv': hsv}

def detect_fire_hsv(hsv_image):
    """HSV renk uzayında ateş renklerini tespit eder."""
    mask1 = cv2.inRange(hsv_image, FIRE_HSV_LOWER_1, FIRE_HSV_UPPER_1)
    mask2 = cv2.inRange(hsv_image, FIRE_HSV_LOWER_2, FIRE_HSV_UPPER_2)
    fire_mask = cv2.bitwise_or(mask1, mask2)
    
    total_pixels = fire_mask.shape[0] * fire_mask.shape[1]
    fire_pixels = np.count_nonzero(fire_mask)
    confidence = min(fire_pixels / (total_pixels * 0.05), 1.0)
    
    return fire_mask, confidence

def detect_fire_rgb_rules(image):
    """RGB kanal kuralları ile ateş tespiti yapar."""
    r, g, b = image[:,:,0], image[:,:,1], image[:,:,2]
    
    rule1 = r > FIRE_RGB_R_MIN
    rule2 = r > g
    rule3 = g > b
    
    fire_mask = np.logical_and(np.logical_and(rule1, rule2), rule3).astype(np.uint8) * 255
    
    total_pixels = fire_mask.shape[0] * fire_mask.shape[1]
    fire_pixels = np.count_nonzero(fire_mask)
    confidence = min(fire_pixels / (total_pixels * 0.05), 1.0)
    
    return fire_mask, confidence

def detect_smoke_hsv(hsv_image):
    """HSV renk uzayında duman tespiti yapar."""
    smoke_mask = cv2.inRange(hsv_image, SMOKE_HSV_LOWER, SMOKE_HSV_UPPER)
    
    total_pixels = smoke_mask.shape[0] * smoke_mask.shape[1]
    smoke_pixels = np.count_nonzero(smoke_mask)
    confidence = min(smoke_pixels / (total_pixels * 0.08), 1.0)
    
    return smoke_mask, confidence

def detect_smoke_rgb_rules(image):
    """RGB kanal kuralları ile duman tespiti yapar."""
    r, g, b = image[:,:,0], image[:,:,1], image[:,:,2]
    
    diff_rg = np.abs(r.astype(int) - g.astype(int))
    diff_rb = np.abs(r.astype(int) - b.astype(int))
    diff_gb = np.abs(g.astype(int) - b.astype(int))
    
    rule1 = diff_rg < SMOKE_RGB_DIFF_THRESHOLD
    rule2 = diff_rb < SMOKE_RGB_DIFF_THRESHOLD
    rule3 = diff_gb < SMOKE_RGB_DIFF_THRESHOLD
    rule4 = r > 100
    
    smoke_mask = np.logical_and(
        np.logical_and(np.logical_and(rule1, rule2), rule3), rule4
    ).astype(np.uint8) * 255
    
    total_pixels = smoke_mask.shape[0] * smoke_mask.shape[1]
    smoke_pixels = np.count_nonzero(smoke_mask)
    confidence = min(smoke_pixels / (total_pixels * 0.08), 1.0)
    
    return smoke_mask, confidence

def apply_morphology(mask, operation='closing', kernel_size=KERNEL_SIZE_MEDIUM):
    """Binary maske üzerinde morfolojik işlemler uygular."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, kernel_size)
    
    if operation == 'erosion':
        result = cv2.erode(mask, kernel, iterations=1)
    elif operation == 'dilation':
        result = cv2.dilate(mask, kernel, iterations=1)
    elif operation == 'opening':
        result = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    elif operation == 'closing':
        result = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    else:
        result = mask
    
    return result

def clean_mask(mask):
    """Maskeyi temizlemek için morfolojik işlemler uygular."""
    cleaned = apply_morphology(mask, 'opening', KERNEL_SIZE_SMALL)
    cleaned = apply_morphology(cleaned, 'closing', KERNEL_SIZE_MEDIUM)
    return cleaned

def find_and_filter_contours(mask):
    """Binary maskte konturları bulur ve filtreler."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    filtered_contours = []
    for contour in contours:
        area = cv2.contourArea(contour)
        
        if MIN_CONTOUR_AREA <= area <= MAX_CONTOUR_AREA:
            x, y, w, h = cv2.boundingRect(contour)
            aspect_ratio = float(w) / (h + 1e-5)
            
            if MIN_ASPECT_RATIO <= aspect_ratio <= MAX_ASPECT_RATIO:
                filtered_contours.append(contour)
    
    return filtered_contours

def draw_detections(image, contours, color=(255, 0, 0), label=''):
    """Konturları görüntü üzerine çizer ve label ekler."""
    result = image.copy()
    
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        cv2.rectangle(result, (x, y), (x + w, y + h), color, 3)
        
        if label:
            cv2.putText(result, label, (x, y - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
    
    return result

def detect_fire_smoke(image):
    """Ana tespit fonksiyonu - ensemble yaklaşımla ateş ve duman tespiti yapar."""
    # Renk uzayına dönüştür
    color_spaces = convert_color_spaces(image)
    hsv = color_spaces['hsv']
    
    # ATEŞ TESPİTİ
    fire_mask_hsv, fire_conf_hsv = detect_fire_hsv(hsv)
    fire_mask_rgb, fire_conf_rgb = detect_fire_rgb_rules(image)
    fire_mask = cv2.bitwise_or(fire_mask_hsv, fire_mask_rgb)
    fire_mask_clean = clean_mask(fire_mask)
    fire_confidence = (fire_conf_hsv * 0.6 + fire_conf_rgb * 0.4)
    
    # DUMAN TESPİTİ
    smoke_mask_hsv, smoke_conf_hsv = detect_smoke_hsv(hsv)
    smoke_mask_rgb, smoke_conf_rgb = detect_smoke_rgb_rules(image)
    smoke_mask = cv2.bitwise_or(smoke_mask_hsv, smoke_mask_rgb)
    smoke_mask_clean = clean_mask(smoke_mask)
    smoke_confidence = (smoke_conf_hsv * 0.5 + smoke_conf_rgb * 0.5)
    
    # Konturları bul
    fire_contours = find_and_filter_contours(fire_mask_clean)
    smoke_contours = find_and_filter_contours(smoke_mask_clean)
    
    # Karar verme
    result_image = image.copy()
    
    if fire_confidence >= FIRE_CONFIDENCE_THRESHOLD and len(fire_contours) > 0:
        result_label = 'Ateş Tespit Edildi 🔥'
        result_image = draw_detections(result_image, fire_contours, (255, 0, 0), 'FIRE')
        confidence = fire_confidence
        detection_type = 'fire'
    elif smoke_confidence >= SMOKE_CONFIDENCE_THRESHOLD and len(smoke_contours) > 0:
        result_label = 'Duman Tespit Edildi 💨'
        result_image = draw_detections(result_image, smoke_contours, (192, 192, 192), 'SMOKE')
        confidence = smoke_confidence
        detection_type = 'smoke'
    else:
        result_label = 'Normal ✅'
        confidence = 0.0
        detection_type = 'normal'
    
    return {
        'result_label': result_label,
        'confidence': confidence,
        'result_image': result_image,
        'detection_type': detection_type,
        'hsv_hue': hsv[:,:,0],
        'fire_mask_hsv': fire_mask_hsv,
        'fire_mask_clean': fire_mask_clean,
        'smoke_mask_hsv': smoke_mask_hsv
    }

# ==================== STREAMLIT ARAYÜZÜ ====================

st.title("🔥 Ateş ve Duman Tespit Sistemi")
st.markdown("""
Bu uygulama, klasik görüntü işleme teknikleri kullanarak yüklenen resimlerde 
**ateş** ve **duman** tespiti yapar.

**Kullanılan Teknikler:**
- HSV ve RGB renk uzayı analizi
- Morfolojik işlemler
- Kontur analizi
""")

st.divider()

# Resim yükleme
uploaded_file = st.file_uploader(
    "Bir resim yükleyin",
    type=['png', 'jpg', 'jpeg', 'webp'],
    help="Ateş veya duman içeren bir resim yükleyin"
)

if uploaded_file is not None:
    # Resmi yükle
    image = Image.open(uploaded_file)
    image_rgb = np.array(image.convert('RGB'))
    
    # Tespit yap
    with st.spinner('Analiz yapılıyor...'):
        results = detect_fire_smoke(image_rgb)
    
    # Sonuçları göster
    st.header("📊 Tespit Sonucu")
    
    # Sonuç kartı
    if results['detection_type'] == 'fire':
        st.error(f"**{results['result_label']}**")
    elif results['detection_type'] == 'smoke':
        st.warning(f"**{results['result_label']}**")
    else:
        st.success(f"**{results['result_label']}**")
    
    st.divider()
    
    # Görüntüleri göster
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📷 Orijinal Görüntü")
        st.image(image_rgb, use_container_width=True)
    
    with col2:
        st.subheader("🎯 Tespit Sonucu")
        st.image(results['result_image'], use_container_width=True)
    
    # Detaylı analiz
    with st.expander("🔍 Detaylı Analiz", expanded=False):
        col3, col4, col5 = st.columns(3)
        
        with col3:
            st.caption("HSV - Hue Kanalı")
            st.image(results['hsv_hue'], use_container_width=True)
        
        with col4:
            st.caption("Ateş Maskesi (HSV)")
            st.image(results['fire_mask_hsv'], use_container_width=True)
        
        with col5:
            st.caption("Duman Maskesi (HSV)")
            st.image(results['smoke_mask_hsv'], use_container_width=True)

else:
    st.info("👆 Lütfen analiz için bir resim yükleyin.")
    
    # Demo bilgisi
    st.markdown("""
    ### Nasıl Çalışır?
    
    1. **Resim Yükle**: Üstteki alandan bir resim seçin
    2. **Otomatik Analiz**: Sistem resmi analiz eder
    3. **Sonuç**: Ateş, duman veya normal olarak sınıflandırır
    """)
