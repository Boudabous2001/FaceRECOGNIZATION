"""
Module d'Extraction OCR Amélioré pour Passeports
Support : Tunisie, France, et autres formats internationaux
"""

import cv2
import numpy as np
import re
from typing import Dict, Optional, Tuple
from datetime import datetime
import logging

try:
    import pytesseract
    TESSERACT_AVAILABLE = True
except ImportError:
    TESSERACT_AVAILABLE = False
    logging.warning("Tesseract non disponible")

try:
    from passporteye import read_mrz
    PASSPORTEYE_AVAILABLE = True
except ImportError:
    PASSPORTEYE_AVAILABLE = False
    logging.warning("PassportEye non disponible")


class ImprovedPassportOCR:
    """
    Système OCR amélioré avec prétraitement adaptatif et reconnaissance multi-pays
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        
        # Patterns de validation
        self.patterns = {
            'tunisian_passport': r'^[A-Z]\d{7}$',  # Ex: A1234567
            'french_passport': r'^\d{2}[A-Z]{2}\d{5}$',  # Ex: 22AB12345
            'mrz_line1': r'^P<[A-Z]{3}[A-Z<]+<<[A-Z<]+$',
            'mrz_line2': r'^[A-Z0-9<]{9}[A-Z]{3}[0-9]{6}[0-9]{1}[MF<][0-9]{6}[0-9]{1}[A-Z0-9<]{14}[0-9]{1}$'
        }
        
        # Pays supportés avec leurs caractéristiques
        self.country_configs = {
            'TUN': {
                'name': 'Tunisie',
                'passport_format': r'[A-Z]\d{7}',
                'mrz_format': 'standard',
                'requires_preprocessing': True
            },
            'FRA': {
                'name': 'France',
                'passport_format': r'\d{2}[A-Z]{2}\d{5}',
                'mrz_format': 'standard',
                'requires_preprocessing': True,
                'special_chars': ['É', 'È', 'Ê', 'À', 'Ç', 'Ô']
            }
        }
    
    def extract_passport_data(self, image: np.ndarray, debug_path: str = None) -> Dict:
        """
        Extraction complète des données du passeport avec méthodes multiples
        
        Args:
            image: Image du passeport
            debug_path: Chemin pour sauvegarder les images de debug
        
        Returns:
            Dict avec toutes les données extraites
        """
        self.logger.info("=== DÉBUT EXTRACTION PASSEPORT ===")
        
        # Étape 1 : Détection du pays
        country = self.detect_country(image)
        self.logger.info(f"Pays détecté : {country}")
        
        # Étape 2 : Prétraitement adaptatif
        processed_images = self.adaptive_preprocessing(image, country)
        
        # Étape 3 : Tentatives d'extraction multiples
        results = []
        
        # Méthode 1 : PassportEye (MRZ standard)
        if PASSPORTEYE_AVAILABLE:
            result1 = self.extract_with_passporteye(image)
            if result1:
                results.append(('passporteye', result1))
        
        # Méthode 2 : Tesseract avec prétraitement
        if TESSERACT_AVAILABLE:
            for i, proc_img in enumerate(processed_images):
                result2 = self.extract_with_tesseract_advanced(proc_img, country)
                if result2:
                    results.append((f'tesseract_v{i}', result2))
        
        # Méthode 3 : Détection de zones spécifiques
        result3 = self.extract_by_zones(image, country)
        if result3:
            results.append(('zones', result3))
        
        # Étape 4 : Fusion et validation
        final_data = self.merge_and_validate(results, country)
        
        self.logger.info(f"Données finales : {final_data}")
        self.logger.info("=== FIN EXTRACTION PASSEPORT ===")
        
        return final_data
    
    def detect_country(self, image: np.ndarray) -> str:
        """
        Détecte le pays émetteur du passeport
        """
        # Recherche du code pays dans la MRZ ou l'en-tête
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        if TESSERACT_AVAILABLE:
            # Extraction brute pour détecter le code pays
            text = pytesseract.image_to_string(gray, config='--psm 6')
            
            # Recherche des codes pays connus
            for code in ['TUN', 'FRA', 'BEL', 'ALG', 'MAR']:
                if code in text.upper():
                    return code
        
        # Fallback : analyse visuelle
        # Les passeports tunisiens ont souvent une bordure verte
        # Les passeports français sont bordeaux avec étoiles EU
        
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        
        # Détection couleur dominante en haut
        top_region = hsv[:int(image.shape[0] * 0.2), :]
        hue_hist = cv2.calcHist([top_region], [0], None, [180], [0, 180])
        dominant_hue = np.argmax(hue_hist)
        
        if 40 < dominant_hue < 80:  # Vert
            return 'TUN'
        elif 0 < dominant_hue < 10 or 170 < dominant_hue < 180:  # Rouge/Bordeaux
            return 'FRA'
        
        return 'UNK'  # Inconnu
    
    def adaptive_preprocessing(self, image: np.ndarray, country: str) -> list:
        """
        Prétraitement adaptatif selon le pays et la qualité
        
        Returns:
            Liste d'images prétraitées avec différentes méthodes
        """
        processed = []
        
        # Version 1 : Prétraitement standard
        v1 = self.preprocess_standard(image)
        processed.append(v1)
        
        # Version 2 : Prétraitement agressif (pour images de mauvaise qualité)
        v2 = self.preprocess_aggressive(image)
        processed.append(v2)
        
        # Version 3 : Prétraitement zone MRZ uniquement
        v3 = self.preprocess_mrz_zone(image)
        processed.append(v3)
        
        # Version 4 : Spécifique au pays
        if country == 'TUN':
            v4 = self.preprocess_tunisian_specific(image)
            processed.append(v4)
        elif country == 'FRA':
            v4 = self.preprocess_french_specific(image)
            processed.append(v4)
        
        return processed
    
    def preprocess_standard(self, image: np.ndarray) -> np.ndarray:
        """Prétraitement standard"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Égalisation d'histogramme
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        
        # Débruitage
        denoised = cv2.fastNlMeansDenoising(enhanced, None, 10, 7, 21)
        
        # Binarisation adaptative
        binary = cv2.adaptiveThreshold(
            denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
        )
        
        return binary
    
    def preprocess_aggressive(self, image: np.ndarray) -> np.ndarray:
        """Prétraitement agressif pour images difficiles"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Super-échantillonnage
        scaled = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        
        # Égalisation forte
        clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(scaled)
        
        # Débruitage fort
        denoised = cv2.fastNlMeansDenoising(enhanced, None, 15, 7, 21)
        
        # Sharpening
        kernel = np.array([[-1, -1, -1],
                          [-1,  9, -1],
                          [-1, -1, -1]])
        sharpened = cv2.filter2D(denoised, -1, kernel)
        
        # Binarisation Otsu
        _, binary = cv2.threshold(sharpened, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        return binary
    
    def preprocess_mrz_zone(self, image: np.ndarray) -> np.ndarray:
        """Prétraitement optimisé pour la zone MRZ (bas du passeport)"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        
        # Extraction zone MRZ (10% bas de l'image)
        mrz_zone = gray[int(h * 0.75):, :]
        
        # Super-résolution
        mrz_scaled = cv2.resize(mrz_zone, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        
        # Contraste maximal
        clahe = cv2.createCLAHE(clipLimit=5.0, tileGridSize=(4, 4))
        mrz_enhanced = clahe.apply(mrz_scaled)
        
        # Binarisation
        _, mrz_binary = cv2.threshold(mrz_enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Morphologie pour nettoyer le bruit
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        mrz_clean = cv2.morphologyEx(mrz_binary, cv2.MORPH_CLOSE, kernel)
        
        return mrz_clean
    
    def preprocess_tunisian_specific(self, image: np.ndarray) -> np.ndarray:
        """Prétraitement spécifique aux passeports tunisiens"""
        # Les passeports tunisiens ont souvent un fond vert-bleu
        # qui peut interférer avec l'OCR
        
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        
        # Masque pour isoler le texte noir sur fond clair
        lower = np.array([0, 0, 0])
        upper = np.array([180, 100, 150])
        mask = cv2.inRange(hsv, lower, upper)
        
        # Appliquer le masque
        result = cv2.bitwise_and(image, image, mask=mask)
        
        # Conversion en niveaux de gris
        gray = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)
        
        # Inversion si nécessaire
        if np.mean(gray) < 127:
            gray = cv2.bitwise_not(gray)
        
        return gray
    
    def preprocess_french_specific(self, image: np.ndarray) -> np.ndarray:
        """Prétraitement spécifique aux passeports français"""
        # Les passeports français ont souvent un fond bordeaux
        # et des caractères dorés
        
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        # Utiliser le canal L (luminance)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        l_enhanced = clahe.apply(l)
        
        # Binarisation
        _, binary = cv2.threshold(l_enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        return binary
    
    def extract_with_passporteye(self, image: np.ndarray) -> Optional[Dict]:
        """Extraction via PassportEye"""
        try:
            import tempfile
            import os
            
            # Sauvegarde temporaire
            with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp:
                cv2.imwrite(tmp.name, image)
                tmp_path = tmp.name
            
            try:
                mrz = read_mrz(tmp_path, save_roi=False)
                if mrz:
                    data = mrz.to_dict()
                    return {
                        'method': 'passporteye',
                        'confidence': 0.9,
                        'data': data
                    }
            finally:
                os.unlink(tmp_path)
        
        except Exception as e:
            self.logger.warning(f"PassportEye échoué: {e}")
        
        return None
    
    def extract_with_tesseract_advanced(self, image: np.ndarray, country: str) -> Optional[Dict]:
        """Extraction via Tesseract avec configuration optimisée"""
        if not TESSERACT_AVAILABLE:
            return None
        
        try:
            # Configuration Tesseract selon le pays
            if country == 'FRA':
                # Français avec accents
                config = '--psm 6 -l fra --oem 3'
            else:
                # Standard sans accents
                config = '--psm 6 -l eng --oem 3 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789<'
            
            # Extraction texte
            text = pytesseract.image_to_string(image, config=config)
            
            # Parse du texte
            data = self.parse_ocr_text(text, country)
            
            if data:
                return {
                    'method': 'tesseract',
                    'confidence': 0.7,
                    'data': data
                }
        
        except Exception as e:
            self.logger.warning(f"Tesseract échoué: {e}")
        
        return None
    
    def extract_by_zones(self, image: np.ndarray, country: str) -> Optional[Dict]:
        """
        Extraction par zones spécifiques du passeport
        Utile quand la MRZ est illisible
        """
        try:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            h, w = gray.shape
            
            zones = {
                'photo': gray[int(h * 0.15):int(h * 0.55), int(w * 0.1):int(w * 0.4)],
                'info': gray[int(h * 0.15):int(h * 0.55), int(w * 0.45):int(w * 0.9)],
                'mrz': gray[int(h * 0.75):, :]
            }
            
            data = {}
            
            if TESSERACT_AVAILABLE:
                # Extraction zone info (nom, prénom, date de naissance, etc.)
                info_text = pytesseract.image_to_string(
                    zones['info'], 
                    config='--psm 6'
                )
                
                # Parse intelligent du texte
                parsed = self.smart_parse_info_zone(info_text, country)
                data.update(parsed)
                
                # Extraction MRZ
                mrz_text = pytesseract.image_to_string(
                    zones['mrz'],
                    config='--psm 6 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789<'
                )
                
                mrz_data = self.parse_mrz_text(mrz_text)
                data.update(mrz_data)
            
            if data:
                return {
                    'method': 'zones',
                    'confidence': 0.6,
                    'data': data
                }
        
        except Exception as e:
            self.logger.warning(f"Extraction par zones échouée: {e}")
        
        return None
    
    def smart_parse_info_zone(self, text: str, country: str) -> Dict:
        """
        Parse intelligent de la zone d'informations du passeport
        """
        data = {}
        lines = text.strip().upper().split('\n')
        
        for i, line in enumerate(lines):
            line_clean = line.strip()
            
            # Détection nom
            if any(keyword in line_clean for keyword in ['NOM', 'SURNAME', 'NAME', 'FAMILY']):
                # Le nom est souvent sur la ligne suivante
                if i + 1 < len(lines):
                    data['surname'] = self.clean_name(lines[i + 1])
            
            # Détection prénom
            if any(keyword in line_clean for keyword in ['PRENOM', 'GIVEN', 'FIRST']):
                if i + 1 < len(lines):
                    data['names'] = self.clean_name(lines[i + 1])
            
            # Détection date de naissance
            if any(keyword in line_clean for keyword in ['NAISSANCE', 'BIRTH', 'NE']):
                # Cherche un pattern de date
                date_match = re.search(r'\d{2}[./-]\d{2}[./-]\d{4}', line_clean)
                if date_match:
                    data['date_of_birth'] = date_match.group()
            
            # Détection sexe
            if 'SEXE' in line_clean or 'SEX' in line_clean:
                sex_match = re.search(r'[MF]', line_clean)
                if sex_match:
                    data['sex'] = sex_match.group()
            
            # Détection numéro passeport
            if country == 'TUN':
                pass_match = re.search(r'[A-Z]\d{7}', line_clean)
                if pass_match:
                    data['number'] = pass_match.group()
            elif country == 'FRA':
                pass_match = re.search(r'\d{2}[A-Z]{2}\d{5}', line_clean)
                if pass_match:
                    data['number'] = pass_match.group()
        
        return data
    
    def parse_mrz_text(self, mrz_text: str) -> Dict:
        """
        Parse du texte MRZ brut
        """
        lines = [l.strip() for l in mrz_text.split('\n') if len(l.strip()) > 40]
        
        if len(lines) < 2:
            return {}
        
        try:
            line1, line2 = lines[:2]
            
            # Nettoyage
            line1 = line1.replace(' ', '').replace('_', '<')
            line2 = line2.replace(' ', '').replace('_', '<')
            
            # Parse ligne 2 (format standard)
            # PPPPPPPPPCCCYYMMDDCSYYMMDDCXXXXXXXXXXXXXC
            # P: Passport number (9)
            # C: Country (3)
            # YYMMDD: Birth date (6)
            # C: Check digit (1)
            # S: Sex (1)
            # YYMMDD: Expiry date (6)
            # C: Check digit (1)
            # X: Optional data (14)
            # C: Check digit (1)
            
            if len(line2) >= 44:
                return {
                    'number': line2[0:9].replace('<', ''),
                    'nationality': line2[10:13],
                    'date_of_birth': self.format_mrz_date(line2[13:19]),
                    'sex': line2[20],
                    'expiration_date': self.format_mrz_date(line2[21:27])
                }
        
        except Exception as e:
            self.logger.warning(f"Parse MRZ échoué: {e}")
        
        return {}
    
    def parse_ocr_text(self, text: str, country: str) -> Dict:
        """Parse du texte OCR complet"""
        # Similaire à smart_parse_info_zone mais plus général
        return self.smart_parse_info_zone(text, country)
    
    def merge_and_validate(self, results: list, country: str) -> Dict:
        """
        Fusionne les résultats de plusieurs méthodes et valide
        
        Args:
            results: Liste de tuples (method_name, data_dict)
            country: Code pays
        
        Returns:
            Dict avec données consolidées
        """
        if not results:
            return {}
        
        # Consolidation par champ avec scoring
        fields = ['full_name', 'surname', 'names', 'date_of_birth', 'passport_number', 
                  'number', 'sex', 'nationality', 'expiration_date']
        
        consolidated = {}
        
        for field in fields:
            candidates = []
            
            for method, result in results:
                data = result.get('data', {})
                confidence = result.get('confidence', 0.5)
                
                if field in data and data[field]:
                    candidates.append((data[field], confidence, method))
            
            if candidates:
                # Trie par confiance
                candidates.sort(key=lambda x: x[1], reverse=True)
                best_value = candidates[0][0]
                
                # Validation
                if self.validate_field(field, best_value, country):
                    consolidated[field] = best_value
        
        # Post-processing
        return self.post_process_data(consolidated, country)
    
    def validate_field(self, field: str, value: str, country: str) -> bool:
        """Valide un champ selon des règles"""
        if not value:
            return False
        
        if field == 'number' or field == 'passport_number':
            if country == 'TUN':
                return bool(re.match(r'^[A-Z]\d{7}$', value))
            elif country == 'FRA':
                return bool(re.match(r'^\d{2}[A-Z]{2}\d{5}$', value))
        
        if field in ['date_of_birth', 'expiration_date']:
            # Vérifie format date
            return bool(re.match(r'^\d{2}[./-]\d{2}[./-]\d{4}$', value))
        
        if field == 'sex':
            return value in ['M', 'F', 'H']
        
        if field == 'nationality':
            return len(value) == 3 and value.isalpha()
        
        return True
    
    def post_process_data(self, data: Dict, country: str) -> Dict:
        """Post-traitement des données extraites"""
        processed = {}
        
        # Nom complet
        surname = data.get('surname', '')
        names = data.get('names', '')
        if surname or names:
            processed['full_name'] = f"{surname} {names}".strip()
        elif 'full_name' in data:
            processed['full_name'] = data['full_name']
        
        # Numéro passeport
        if 'number' in data:
            processed['passport_number'] = data['number']
        elif 'passport_number' in data:
            processed['passport_number'] = data['passport_number']
        
        # Date de naissance
        if 'date_of_birth' in data:
            processed['dob'] = self.normalize_date(data['date_of_birth'])
        
        # Sexe
        if 'sex' in data:
            sex = data['sex'].upper()
            processed['gender'] = 'H' if sex == 'M' else 'F' if sex == 'F' else sex
        
        # Nationalité
        if 'nationality' in data:
            processed['nationality'] = data['nationality'].upper()
        
        # Date d'expiration
        if 'expiration_date' in data:
            processed['expiration_date'] = self.normalize_date(data['expiration_date'])
        
        return processed
    
    def clean_name(self, name: str) -> str:
        """Nettoie un nom"""
        if not name:
            return ""
        
        # Supprime caractères parasites
        name = re.sub(r'[^A-ZÀ-ÿ\s-]', '', name.upper())
        name = re.sub(r'\s+', ' ', name).strip()
        
        return name
    
    def format_mrz_date(self, date_str: str) -> str:
        """Formate une date MRZ (YYMMDD) en DD/MM/YYYY"""
        if not date_str or len(date_str) != 6:
            return ""
        
        try:
            yy = int(date_str[0:2])
            mm = date_str[2:4]
            dd = date_str[4:6]
            
            # Année : > 30 = 1900s, <= 30 = 2000s
            year = 1900 + yy if yy > 30 else 2000 + yy
            
            return f"{dd}/{mm}/{year}"
        except:
            return ""
    
    def normalize_date(self, date_str: str) -> str:
        """Normalise une date au format DD/MM/YYYY"""
        if not date_str:
            return ""
        
        # Remplace séparateurs
        date_str = date_str.replace('.', '/').replace('-', '/')
        
        # Vérifie format
        if re.match(r'^\d{2}/\d{2}/\d{4}$', date_str):
            return date_str
        
        return ""


# ========== INTÉGRATION DANS LE SYSTÈME EXISTANT ==========

def integrate_improved_ocr(verification_system):
    """
    Remplace la méthode extract_passport_info existante
    """
    improved_ocr = ImprovedPassportOCR()
    
    def new_extract_passport_info(self, image):
        """Nouvelle méthode améliorée"""
        try:
            import tempfile
            import os
            
            # Sauvegarde temporaire
            with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp:
                cv2.imwrite(tmp.name, image)
                tmp_path = tmp.name
            
            try:
                # Utilise le système amélioré
                data = improved_ocr.extract_passport_data(image, debug_path=self.debug_dir)
                
                if not data:
                    # Fallback sur l'ancien système
                    return self.original_extract_passport_info(image)
                
                return data, "Succès"
            
            finally:
                os.unlink(tmp_path)
        
        except Exception as e:
            self.logger.exception("Erreur extraction améliorée")
            return {}, f"Erreur: {str(e)}"
    
    # Sauvegarde l'ancienne méthode
    verification_system.original_extract_passport_info = verification_system.extract_passport_info
    
    # Remplace par la nouvelle
    verification_system.extract_passport_info = new_extract_passport_info.__get__(
        verification_system, 
        verification_system.__class__
    )
    
    return verification_system