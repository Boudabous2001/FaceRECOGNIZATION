import cv2
import numpy as np
import sys

def test_passport_quality(image_path):
    """
    Teste la qualité d'une image de passeport pour l'OCR
    """
    print(f"\n{'='*60}")
    print(f"🔍 ANALYSE DE QUALITÉ: {image_path}")
    print(f"{'='*60}\n")
    
    # Fix pour les chemins Windows avec accents
    try:
        # Méthode 1: Lecture avec numpy pour contourner le problème OpenCV
        with open(image_path, 'rb') as f:
            file_bytes = np.asarray(bytearray(f.read()), dtype=np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    except Exception as e:
        print(f"❌ Erreur lecture fichier: {e}")
        img = None
    
    if img is None:
        print("❌ Impossible de charger l'image !")
        print("💡 Essayez de copier l'image dans un dossier sans accents")
        print("   Exemple: C:\\temp\\passport.png")
        return False
    
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # 1. Taille de l'image
    print(f"📐 Dimensions: {w}x{h} pixels")
    if w < 800 or h < 600:
        print("   ⚠️  Image trop petite (min recommandé: 1200x800)")
    else:
        print("   ✅ Taille suffisante")
    
    # 2. Netteté (Laplacian variance)
    sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
    print(f"\n🎯 Netteté: {sharpness:.2f}")
    if sharpness < 100:
        print("   ❌ Image FLOUE - Prenez une nouvelle photo !")
    elif sharpness < 200:
        print("   ⚠️  Netteté faible - Améliorable")
    else:
        print("   ✅ Image nette")
    
    # 3. Luminosité
    brightness = np.mean(gray)
    print(f"\n💡 Luminosité moyenne: {brightness:.2f}")
    if brightness < 80:
        print("   ❌ Image trop SOMBRE")
    elif brightness > 200:
        print("   ❌ Image trop LUMINEUSE (surexposée)")
    elif 100 <= brightness <= 180:
        print("   ✅ Luminosité optimale")
    else:
        print("   ⚠️  Luminosité acceptable")
    
    # 4. Contraste
    contrast = gray.std()
    print(f"\n🎨 Contraste: {contrast:.2f}")
    if contrast < 30:
        print("   ❌ Contraste trop faible")
    elif contrast < 50:
        print("   ⚠️  Contraste moyen")
    else:
        print("   ✅ Bon contraste")
    
    # 5. Détection de flou directionnel
    sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=5)
    sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=5)
    edge_strength = np.mean(np.sqrt(sobelx**2 + sobely**2))
    print(f"\n🔲 Force des contours: {edge_strength:.2f}")
    if edge_strength < 10:
        print("   ❌ Contours très faibles (flou de mouvement ?)")
    else:
        print("   ✅ Contours détectables")
    
    # 6. Détection de la zone MRZ (bas du passeport)
    bottom_third = gray[int(h*0.66):, :]
    mrz_brightness = np.mean(bottom_third)
    print(f"\n📄 Luminosité zone MRZ: {mrz_brightness:.2f}")
    if abs(mrz_brightness - brightness) > 40:
        print("   ⚠️  Zone MRZ mal éclairée par rapport au reste")
    else:
        print("   ✅ Éclairage uniforme")
    
    # 7. Vérification orientation et ratio
    aspect_ratio = w / h
    print(f"\n📐 Ratio d'aspect: {aspect_ratio:.2f}")
    if 1.3 <= aspect_ratio <= 1.6:
        print("   ✅ Format paysage standard (passeport)")
    elif aspect_ratio < 1.0:
        print("   ⚠️  Format portrait - devrait être en paysage")
    else:
        print("   ⚠️  Ratio inhabituel")
    
    # 8. Test de lisibilité OCR sur zone MRZ
    print(f"\n🔍 Test lisibilité MRZ...")
    try:
        import pytesseract
        mrz_zone = gray[int(h*0.85):, :]
        _, mrz_binary = cv2.threshold(mrz_zone, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        ocr_test = pytesseract.image_to_string(mrz_binary, config='--psm 6')
        detectable_chars = len([c for c in ocr_test if c.isalnum() or c == '<'])
        print(f"   Caractères détectables: {detectable_chars}")
        if detectable_chars > 50:
            print("   ✅ Zone MRZ probablement lisible")
        elif detectable_chars > 20:
            print("   ⚠️  Zone MRZ partiellement lisible")
        else:
            print("   ❌ Zone MRZ difficile à lire")
    except ImportError:
        print("   ℹ️  Tesseract non installé - test OCR ignoré")
    except Exception as e:
        print(f"   ⚠️  Erreur test OCR: {e}")
    
    # Score global
    print(f"\n{'='*60}")
    score = 0
    score += 20 if w >= 800 and h >= 600 else 0
    score += 25 if sharpness >= 200 else (10 if sharpness >= 100 else 0)
    score += 20 if 100 <= brightness <= 180 else (10 if 80 <= brightness <= 200 else 0)
    score += 20 if contrast >= 50 else (10 if contrast >= 30 else 0)
    score += 15 if edge_strength >= 10 else 0
    
    print(f"🎯 SCORE GLOBAL: {score}/100")
    
    if score >= 80:
        print("✅ EXCELLENTE qualité - OCR devrait fonctionner parfaitement")
        return True
    elif score >= 60:
        print("⚠️  QUALITÉ ACCEPTABLE - OCR peut fonctionner mais incertain")
        return True
    else:
        print("❌ QUALITÉ INSUFFISANTE - Reprenez la photo !")
        return False


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python test_passport_quality.py <chemin_image>")
        print("Exemple: python test_passport_quality.py mon_passeport.jpg")
        sys.exit(1)
    
    test_passport_quality(sys.argv[1])