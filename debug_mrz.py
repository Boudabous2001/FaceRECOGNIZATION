"""
debug_mrz.py — Lance ce script avec ta photo de passeport pour voir exactement
ce que PassportEye + Tesseract lisent, et tester les corrections.

Usage:
    python debug_mrz.py chemin/vers/passeport.jpg
"""

import sys
import cv2
import numpy as np
import re
from pathlib import Path


def show_mrz_raw(img_path: str):
    """Affiche les lignes MRZ brutes lues par PassportEye."""
    try:
        from passporteye import read_mrz

        print("\n" + "="*60)
        print("📄 LECTURE MRZ BRUTE (PassportEye)")
        print("="*60)

        mrz = read_mrz(img_path, save_roi=False)
        if not mrz:
            print("❌ MRZ non détectée du tout")
            return None

        data = mrz.to_dict()
        print(f"✅ MRZ détectée !")
        print(f"\n--- Données brutes (avant correction) ---")
        for k, v in data.items():
            print(f"  {k:20s} = '{v}'")

        # Afficher les lignes MRZ brutes si disponibles
        if hasattr(mrz, 'mrz_lines') or hasattr(mrz, 'aux'):
            print(f"\n--- Lignes MRZ raw ---")
            try:
                print(f"  Ligne 1: {mrz.aux.get('text', 'N/A')}")
            except:
                pass

        return data

    except Exception as e:
        print(f"❌ Erreur PassportEye: {e}")
        return None


def test_preprocessings(img_path: str):
    """Teste différents prétraitements et affiche le résultat OCR de chacun."""
    try:
        import pytesseract
        from passporteye import read_mrz

        image = cv2.imread(img_path)
        if image is None:
            print(f"❌ Impossible de lire l'image : {img_path}")
            return

        h, w = image.shape[:2]
        print(f"\n📐 Taille originale: {w}x{h}")

        # Différentes stratégies de prétraitement
        strategies = {}

        # 1. Original
        strategies["1_original"] = image

        # 2. LAB + CLAHE (actuel)
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        l_enh = clahe.apply(l)
        binary = cv2.adaptiveThreshold(l_enh, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 21, 5)
        strategies["2_lab_clahe_binary"] = binary

        # 3. Grayscale simple + Otsu
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        strategies["3_grayscale_otsu"] = otsu

        # 4. Grayscale + CLAHE fort + threshold
        clahe2 = cv2.createCLAHE(clipLimit=5.0, tileGridSize=(4, 4))
        gray_enh = clahe2.apply(gray)
        _, gray_thresh = cv2.threshold(gray_enh, 140, 255, cv2.THRESH_BINARY)
        strategies["4_gray_clahe_thresh"] = gray_thresh

        # 5. Sharpen fort avant OCR
        kernel = np.array([[-1,-1,-1], [-1, 9,-1], [-1,-1,-1]])
        sharpened = cv2.filter2D(gray, -1, kernel)
        _, sharp_thresh = cv2.threshold(sharpened, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        strategies["5_sharpen_otsu"] = sharp_thresh

        # 6. Upscale 2x + Otsu (améliore OCR sur petites images)
        upscaled = cv2.resize(gray, (w*2, h*2), interpolation=cv2.INTER_CUBIC)
        _, up_thresh = cv2.threshold(upscaled, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        strategies["6_upscale2x_otsu"] = up_thresh

        print("\n" + "="*60)
        print("🔬 TEST DE CHAQUE PRÉTRAITEMENT")
        print("="*60)

        import tempfile, os

        for name, img_proc in strategies.items():
            with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
                tmp_path = tmp.name
            cv2.imwrite(tmp_path, img_proc)

            print(f"\n--- Stratégie: {name} ---")
            try:
                mrz = read_mrz(tmp_path, save_roi=False)
                if mrz:
                    d = mrz.to_dict()
                    surname  = d.get('surname', '?')
                    names    = d.get('names', '?')
                    number   = d.get('number', '?')
                    sex      = d.get('sex', '?')
                    dob      = d.get('date_of_birth', '?')
                    nation   = d.get('nationality', '?')
                    print(f"  ✅ MRZ OK")
                    print(f"  Nom:       '{names} {surname}'")
                    print(f"  N° passp:  '{number}'")
                    print(f"  Sexe:      '{sex}'")
                    print(f"  Naissance: '{dob}'")
                    print(f"  National.: '{nation}'")
                else:
                    print(f"  ❌ MRZ non détectée")
                    # Tente Tesseract brut pour voir les lignes
                    text = pytesseract.image_to_string(img_proc, config='--psm 6')
                    mrz_lines = [l for l in text.split('\n') if len(l) > 30 and ('<' in l or re.match(r'[A-Z0-9<]{30,}', l))]
                    if mrz_lines:
                        print(f"  🔍 Lignes MRZ-like (Tesseract brut):")
                        for ml in mrz_lines:
                            print(f"    {ml}")
            except Exception as e:
                print(f"  ⚠️ Erreur: {e}")
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)

        # Sauvegarde les images prétraitées pour inspection visuelle
        out_dir = Path("debug_preprocess")
        out_dir.mkdir(exist_ok=True)
        for name, img_proc in strategies.items():
            cv2.imwrite(str(out_dir / f"{name}.jpg"), img_proc)
        print(f"\n💾 Images prétraitées sauvegardées dans '{out_dir}/'")
        print("   → Ouvre-les pour voir laquelle donne le meilleur contraste sur le MRZ")

    except Exception as e:
        print(f"❌ Erreur générale: {e}")
        import traceback; traceback.print_exc()


def extract_mrz_zone(img_path: str):
    """Extrait et affiche uniquement la zone MRZ du bas du passeport."""
    image = cv2.imread(img_path)
    if image is None:
        return

    h, w = image.shape[:2]

    # La zone MRZ est toujours dans les ~20% du bas
    mrz_zone = image[int(h * 0.75):, :]
    out_path = "debug_mrz_zone.jpg"
    cv2.imwrite(out_path, mrz_zone)
    print(f"\n📍 Zone MRZ extraite sauvegardée : {out_path}")
    print(f"   → Vérifie que les 2 lignes de chiffres/lettres sont nettes et lisibles")

    # OCR direct sur la zone
    try:
        import pytesseract
        gray_zone = cv2.cvtColor(mrz_zone, cv2.COLOR_BGR2GRAY)
        # Upscale pour OCR
        zone_big = cv2.resize(gray_zone, (w*2, int(h*0.25*2)), interpolation=cv2.INTER_CUBIC)
        _, zone_bin = cv2.threshold(zone_big, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        cv2.imwrite("debug_mrz_zone_bin.jpg", zone_bin)

        text = pytesseract.image_to_string(zone_bin, config='--psm 6 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789<')
        lines = [l.strip() for l in text.split('\n') if len(l.strip()) > 20]
        print(f"\n📝 Texte OCR de la zone MRZ (Tesseract) :")
        for line in lines:
            print(f"  {line}")
    except Exception as e:
        print(f"  ⚠️ OCR zone: {e}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python debug_mrz.py <chemin_image_passeport>")
        print("Ex:    python debug_mrz.py test_passport.jpg")
        sys.exit(1)

    img_path = sys.argv[1]
    if not Path(img_path).exists():
        print(f"❌ Fichier non trouvé : {img_path}")
        sys.exit(1)

    print(f"\n🔍 Analyse de : {img_path}")

    show_mrz_raw(img_path)
    extract_mrz_zone(img_path)
    test_preprocessings(img_path)

    print("\n" + "="*60)
    print("✅ Analyse terminée")
    print("="*60)
    print("""
RÉSUMÉ DES ACTIONS :
1. Regarde quelle stratégie (1-6) donne le meilleur résultat MRZ
2. Note le numéro (ex: '4_gray_clahe_thresh')
3. Dis-moi ce numéro → j'adapte le main.py avec ce prétraitement

CAUSES FRÉQUENTES DE MRZ RATÉE :
• Reflets sur le passeport (hologramme) → stratégie 2 ou 4
• Image floue → stratégie 6 (upscale)
• Mauvais éclairage → stratégie 3 ou 5
• Photo prise en diagonale → redresse le passeport à plat
""")