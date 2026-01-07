"""
Système OCR Passeport avec GPT-4 Vision + ML Learning
- Lecture intelligente comme un humain
- Support : TUN, FRA, DZA, MAR
- Apprentissage automatique des erreurs OCR
"""

import cv2
import numpy as np
import base64
import json
import re
from typing import Dict, Tuple, Optional
from datetime import datetime
import logging

try:
    import requests
    REQUESTS_AVAILABLE = True
except ImportError:
    REQUESTS_AVAILABLE = False

try:
    import pytesseract
    TESSERACT_AVAILABLE = True
except ImportError:
    TESSERACT_AVAILABLE = False

try:
    from passporteye import read_mrz
    PASSPORTEYE_AVAILABLE = True
except ImportError:
    PASSPORTEYE_AVAILABLE = False

# Importer système d'apprentissage
try:
    from ocr_learning_system import OCRLearningSystem
    LEARNING_AVAILABLE = True
except ImportError:
    LEARNING_AVAILABLE = False


class GPTVisionPassportOCR:
    """
    OCR Passeport avec GPT-4 Vision + ML Learning
    Lit comme un humain et APPREND de ses erreurs !
    """
    
    def __init__(self, api_key: Optional[str] = None):
        self.logger = logging.getLogger(__name__)
        self.api_key = api_key or "VOTRE_CLE_API_OPENAI"  # À configurer
        self.use_gpt = False  # Désactivé par défaut (coût API)
        
        # Système d'apprentissage ML
        if LEARNING_AVAILABLE:
            self.learning_system = OCRLearningSystem()
            self.logger.info("🧠 Système d'apprentissage ML activé")
        else:
            self.learning_system = None
            self.logger.warning("⚠️ Système d'apprentissage ML non disponible")
    
    def extract_passport_data(self, image: np.ndarray) -> Tuple[Dict, str]:
        """
        Extraction multi-couches :
        1. Validation : C'est bien un PASSEPORT
        2. OCR Tesseract sur zone VISUELLE (haut) - PRIORITÉ
        3. MRZ Tesseract (bas)
        4. PassportEye (MRZ)
        + Corrections ML intelligentes
        """
        self.logger.info("=== EXTRACTION PASSEPORT ===")
        
        # VALIDATION : Est-ce un passeport ?
        if not self._is_passport_document(image):
            self.logger.warning("⚠️ Document non valide : Ce n'est pas un passeport")
            return {}, "Document invalide : passeport requis"
        
        # PRIORITÉ : OCR sur zone visuelle (plus lisible que MRZ)
        visual_data = self.extract_with_enhanced_tesseract(image)
        if visual_data and visual_data.get('passport_number') and len(visual_data.get('passport_number', '')) >= 7:
            # Appliquer corrections ML
            visual_data = self._apply_ml_corrections(visual_data)
            self.logger.info(f"✅ OCR Visuel : {visual_data}")
            return visual_data, "Succès OCR Visuel"
        
        # Méthode 1 : GPT-4 Vision (si activé)
        if self.use_gpt and self.api_key != "VOTRE_CLE_API_OPENAI":
            gpt_data = self.extract_with_gpt_vision(image)
            if gpt_data:
                gpt_data = self._apply_ml_corrections(gpt_data)
                self.logger.info(f"✅ GPT-4 Vision : {gpt_data}")
                return gpt_data, "Succès GPT-4"
        
        # Méthode 2 : MRZ Tesseract
        mrz_tesseract = self.extract_mrz_with_tesseract(image)
        if mrz_tesseract:
            mrz_tesseract = self._apply_ml_corrections(mrz_tesseract)
            self.logger.info(f"✅ MRZ Tesseract : {mrz_tesseract}")
            return mrz_tesseract, "Succès MRZ Tesseract"
        
        # Méthode 3 : PassportEye (MRZ)
        mrz_data = self.extract_with_mrz(image)
        if mrz_data:
            mrz_data = self._apply_ml_corrections(mrz_data)
            self.logger.info(f"✅ MRZ : {mrz_data}")
            return mrz_data, "Succès MRZ"
        
        return {}, "Échec extraction"
    
    def _is_passport_document(self, image: np.ndarray) -> bool:
        """
        Vérifie si le document est bien un PASSEPORT
        Cherche les mots-clés : PASSPORT, PASSEPORT, جواز سفر
        """
        try:
            if not TESSERACT_AVAILABLE:
                return True  # Pas de validation si Tesseract indispo
            
            # Prétraitement léger
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            gray = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            
            # OCR rapide
            config = '--psm 6 -l eng+fra+ara'
            text = pytesseract.image_to_string(gray, config=config)
            text_upper = text.upper()
            
            # Mots-clés passeport
            passport_keywords = [
                'PASSPORT',
                'PASSEPORT',
                'PASSAPORT',  # Faute fréquente
                'جواز سفر',    # Arabe
                'REPUBLIC',
                'RÉPUBLIQUE',
                'الجمهورية',   # Arabe
                'TYPE P',      # Type document
                'TIPO P',
            ]
            
            # Chercher au moins 1 mot-clé
            for keyword in passport_keywords:
                if keyword in text_upper:
                    self.logger.info(f"✓ Document validé : '{keyword}' trouvé")
                    return True
            
            # Chercher MRZ (commence par P<)
            if 'P<' in text_upper or 'P«' in text_upper:
                self.logger.info("✓ Document validé : MRZ détecté")
                return True
            
            self.logger.warning("⚠️ Aucun mot-clé 'PASSPORT' trouvé")
            self.logger.info(f"Texte extrait : {text_upper[:200]}")
            
            # Mode permissif : Accepter quand même (pour ne pas bloquer)
            return True
        
        except Exception as e:
            self.logger.warning(f"⚠️ Validation document échouée : {e}")
            return True  # Permissif en cas d'erreur
    
    def _apply_ml_corrections(self, data: Dict) -> Dict:
        """Applique les corrections ML sur les données extraites"""
        if not self.learning_system or not data:
            return data
        
        country = data.get('nationality', 'UNK')
        
        # Correction numéro passeport
        if 'passport_number' in data:
            original = data['passport_number']
            corrected = self.learning_system.correct_passport_number(original, country)
            data['passport_number'] = corrected
            
            if corrected != original:
                self.logger.info(f"🤖 ML: {original} → {corrected}")
        
        # Correction nom
        if 'full_name' in data:
            original = data['full_name']
            corrected = self.learning_system.correct_name(original)
            data['full_name'] = corrected
        
        # Correction date
        if 'dob' in data:
            original = data['dob']
            corrected = self.learning_system.correct_date(original)
            data['dob'] = corrected
        
        # Correction sexe
        if 'gender' in data:
            original = data['gender']
            corrected = self.learning_system.correct_gender(original)
            data['gender'] = corrected
        
        return data
    
    def learn_from_correction(self, ocr_data: Dict, correct_data: Dict):
        """
        Apprend d'une correction manuelle
        À appeler quand l'utilisateur corrige les données
        """
        if not self.learning_system:
            return
        
        country = correct_data.get('nationality', 'UNK')
        
        # Apprendre correction du numéro
        if 'passport_number' in ocr_data and 'passport_number' in correct_data:
            self.learning_system.learn_correction(
                ocr_data['passport_number'],
                correct_data['passport_number'],
                country
            )
        
        self.logger.info("📚 Corrections apprises et sauvegardées")
    
    def extract_with_gpt_vision(self, image: np.ndarray) -> Optional[Dict]:
        """
        Utilise GPT-4 Vision pour lire le passeport
        """
        if not REQUESTS_AVAILABLE:
            return None
        
        try:
            # Encoder l'image en base64
            _, buffer = cv2.imencode('.jpg', image)
            image_base64 = base64.b64encode(buffer).decode('utf-8')
            
            # Appel API GPT-4 Vision
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}"
            }
            
            payload = {
                "model": "gpt-4o",  # Modèle vision
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": """Analyse cette image de PASSEPORT et extrais UNIQUEMENT ces données au format JSON :

{
  "full_name": "PRÉNOM NOM (en majuscules)",
  "passport_number": "Numéro exact du passeport",
  "dob": "Date de naissance au format DD/MM/YYYY",
  "gender": "H ou F",
  "nationality": "Code pays (TUN, FRA, DZA, etc.)"
}

IMPORTANT :
- Le NOM COMPLET doit être en MAJUSCULES
- Le format de date DOIT être DD/MM/YYYY
- Réponds UNIQUEMENT avec le JSON, rien d'autre
- Si tu ne vois pas clairement une donnée, mets une chaîne vide ""
"""
                            },
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{image_base64}"
                                }
                            }
                        ]
                    }
                ],
                "max_tokens": 500
            }
            
            response = requests.post(
                "https://api.openai.com/v1/chat/completions",
                headers=headers,
                json=payload,
                timeout=30
            )
            
            if response.status_code == 200:
                result = response.json()
                content = result['choices'][0]['message']['content']
                
                # Parser le JSON
                # Nettoyer le texte (enlever markdown)
                content = content.replace('```json', '').replace('```', '').strip()
                data = json.loads(content)
                
                return data
            
            else:
                self.logger.warning(f"Erreur API GPT-4 : {response.status_code}")
        
        except Exception as e:
            self.logger.warning(f"GPT-4 Vision échoué : {e}")
        
        return None
    
    def extract_mrz_with_tesseract(self, image: np.ndarray) -> Optional[Dict]:
        """
        Extraction MRZ avec Tesseract (GRATUIT - meilleur pour FR)
        """
        if not TESSERACT_AVAILABLE:
            return None
        
        try:
            h, w = image.shape[:2]
            
            # Isoler zone MRZ (30% bas)
            mrz_zone = image[int(h*0.70):, :]
            
            # CORRECTION ANGLE (deskew)
            gray = cv2.cvtColor(mrz_zone, cv2.COLOR_BGR2GRAY)
            
            # Détecter angle
            coords = np.column_stack(np.where(gray > 0))
            angle = cv2.minAreaRect(coords)[-1]
            if angle < -45:
                angle = -(90 + angle)
            else:
                angle = -angle
            
            # Rotation si nécessaire
            if abs(angle) > 0.5:
                (h_mrz, w_mrz) = gray.shape[:2]
                center = (w_mrz // 2, h_mrz // 2)
                M = cv2.getRotationMatrix2D(center, angle, 1.0)
                gray = cv2.warpAffine(gray, M, (w_mrz, h_mrz), 
                                     flags=cv2.INTER_CUBIC, 
                                     borderMode=cv2.BORDER_REPLICATE)
            
            # SUPER-RÉSOLUTION x5 (plus fort)
            gray = cv2.resize(gray, None, fx=5, fy=5, interpolation=cv2.INTER_CUBIC)
            
            # SHARPENING AGRESSIF
            kernel_sharp = np.array([[-1,-1,-1],
                                    [-1, 9,-1],
                                    [-1,-1,-1]])
            sharpened = cv2.filter2D(gray, -1, kernel_sharp)
            
            # CLAHE ultra
            clahe = cv2.createCLAHE(clipLimit=6.0, tileGridSize=(8, 8))
            enhanced = clahe.apply(sharpened)
            
            # Débruitage fort
            denoised = cv2.fastNlMeansDenoising(enhanced, None, 20, 7, 21)
            
            # Binarisation adaptative (meilleure que OTSU)
            binary = cv2.adaptiveThreshold(denoised, 255, 
                                          cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                          cv2.THRESH_BINARY, 21, 10)
            
            # Morphologie pour nettoyer
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 1))
            cleaned = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
            
            # OCR MRZ
            config = '--psm 6 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789<'
            mrz_text = pytesseract.image_to_string(cleaned, config=config)
            
            self.logger.info(f"📄 MRZ Tesseract:\n{mrz_text[:200]}")
            
            # Parser MRZ (format TD3 - 2 lignes de 44 caractères)
            lines = [l.strip() for l in mrz_text.split('\n') if len(l.strip()) > 35]
            
            if len(lines) >= 2:
                line1 = lines[0].replace(' ', '').replace('|', 'I')[:44]
                line2 = lines[1].replace(' ', '').replace('|', 'I')[:44]
                
                self.logger.info(f"MRZ Line1: {line1}")
                self.logger.info(f"MRZ Line2: {line2}")
                
                data = {}
                
                # Parse ligne 1 : P<PAYS<NOM<<<PRENOM<<<
                if line1.startswith('P<') or line1.startswith('P«'):
                    line1 = line1.replace('P«', 'P<')
                    parts = line1[2:].split('<<')
                    if len(parts) >= 2:
                        nationality = parts[0][:3]
                        surname = parts[1].replace('<', ' ').strip()
                        names = parts[2].replace('<', ' ').strip() if len(parts) > 2 else ""
                        
                        full_name = f"{names} {surname}".strip() if names else surname
                        data['full_name'] = full_name
                        data['nationality'] = nationality if len(nationality) == 3 else "FRA"
                
                # Parse ligne 2 : NUMERO<PAYS<AAMMJJ<SEX<AAMMJJ<
                if len(line2) >= 28:
                    passport_num = line2[0:9].replace('<', '').replace('O', '0').replace('I', '1').strip()
                    
                    # Correction français (##XX#####)
                    if len(passport_num) == 9:
                        passport_num = self.fix_french_passport(passport_num)
                    
                    data['passport_number'] = passport_num
                    
                    # Nationalité ligne 2 (position 10-12)
                    if 'nationality' not in data or data['nationality'] == "UNK":
                        nat2 = line2[10:13].replace('<', '')
                        if len(nat2) == 3:
                            data['nationality'] = nat2
                    
                    # Date naissance (position 13-19 : AAMMJJ)
                    dob_raw = line2[13:19].replace('<', '').replace('O', '0').replace('I', '1')
                    if len(dob_raw) == 6 and dob_raw.isdigit():
                        yy, mm, dd = dob_raw[:2], dob_raw[2:4], dob_raw[4:6]
                        yyyy = f"19{yy}" if int(yy) > 50 else f"20{yy}"
                        data['dob'] = f"{dd}/{mm}/{yyyy}"
                    else:
                        data['dob'] = ""
                    
                    # Sexe (position 20)
                    sex_char = line2[20] if len(line2) > 20 else "M"
                    data['gender'] = "H" if sex_char in ["M", "H"] else "F"
                
                # Validation
                if 'full_name' in data and 'passport_number' in data:
                    if len(data.get('full_name', '')) > 2 and len(data.get('passport_number', '')) >= 7:
                        self.logger.info(f"✅ MRZ Tesseract : {data}")
                        return data
        
        except Exception as e:
            self.logger.warning(f"MRZ Tesseract échoué : {e}")
        
        return None
    
    def extract_with_mrz(self, image: np.ndarray) -> Optional[Dict]:
        """
        Extraction via MRZ - Tesseract d'abord, puis PassportEye
        """
        # Essayer Tesseract (meilleur pour FR)
        tesseract_result = self.extract_mrz_with_tesseract(image)
        if tesseract_result:
            return tesseract_result
        
        # Fallback PassportEye
        if not PASSPORTEYE_AVAILABLE:
            return None
        
        try:
            # PRÉTRAITEMENT SPÉCIAL pour MRZ
            # Le MRZ est en BAS du passeport (derniers 20%)
            h, w = image.shape[:2]
            mrz_zone = image[int(h*0.75):, :]  # 25% bas
            
            # Augmenter contraste pour MRZ
            gray = cv2.cvtColor(mrz_zone, cv2.COLOR_BGR2GRAY)
            gray = cv2.resize(gray, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
            clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
            enhanced = clahe.apply(gray)
            
            # Binarisation pour MRZ
            _, binary = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            
            # Reconstruire image complète
            full_enhanced = image.copy()
            mrz_bgr = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
            mrz_resized = cv2.resize(mrz_bgr, (w, h - int(h*0.75)))
            full_enhanced[int(h*0.75):, :] = mrz_resized
            
            tmp_path = "tmp_passport_mrz_enhanced.jpg"
            cv2.imwrite(tmp_path, full_enhanced)
            
            mrz = read_mrz(tmp_path, save_roi=False)
            
            if mrz:
                data = mrz.to_dict()
                
                # Nettoyage NOM
                surname = re.sub(r'[^A-ZÀ-Ÿ\s]', '', data.get("surname", "").upper())
                names = re.sub(r'[^A-ZÀ-Ÿ\s]', '', data.get("names", "").upper())
                
                # Nettoyer espaces multiples
                surname = ' '.join(surname.split())
                names = ' '.join(names.split())
                
                full_name = f"{names} {surname}".strip() if names else surname.strip()
                
                # Nettoyage NUMÉRO PASSEPORT
                passport_num = data.get("number", "").replace("<", "").strip()
                
                # Correction passeports français (##XX#####)
                if len(passport_num) == 9:
                    passport_num = self.fix_french_passport(passport_num)
                
                # DATE
                dob = self.format_mrz_date(data.get("date_of_birth", ""))
                
                # SEXE
                sex = data.get("sex", "M")
                gender = "H" if sex in ["M", "H"] else "F"
                
                # NATIONALITÉ - nettoyage strict
                nationality_raw = data.get("nationality", "")
                nationality = re.sub(r'[^A-Z]', '', nationality_raw.upper())[:3]
                
                # Validation
                if not full_name or len(full_name) < 2:
                    nationality = "UNK"
                
                if not passport_num or len(passport_num) < 5:
                    import os
                    if os.path.exists(tmp_path):
                        os.remove(tmp_path)
                    return None
                
                import os
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
                
                return {
                    "full_name": full_name,
                    "passport_number": passport_num,
                    "dob": dob,
                    "gender": gender,
                    "nationality": nationality if len(nationality) == 3 else "UNK"
                }
        
        except Exception as e:
            self.logger.warning(f"MRZ échoué : {e}")
        
        return None
    
    def extract_with_enhanced_tesseract(self, image: np.ndarray) -> Optional[Dict]:
        """
        Tesseract ultra-amélioré avec corrections intelligentes
        """
        if not TESSERACT_AVAILABLE:
            return None
        
        try:
            # Prétraitement AGRESSIF
            processed = self.ultra_preprocess(image)
            
            # OCR avec config optimisée
            config = '--psm 6 -l eng+fra+ara'
            text = pytesseract.image_to_string(processed, config=config)
            
            self.logger.info(f"📄 OCR :\n{text[:400]}")
            
            # Parse intelligent
            data = self.intelligent_parse(text, image)
            
            return data if data else None
        
        except Exception as e:
            self.logger.warning(f"Tesseract échoué : {e}")
        
        return None
    
    def ultra_preprocess(self, image: np.ndarray) -> np.ndarray:
        """
        Prétraitement ultra-agressif pour OCR parfait
        """
        # Niveaux de gris
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Super-résolution x4
        gray = cv2.resize(gray, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
        
        # Égalisation CLAHE ultra
        clahe = cv2.createCLAHE(clipLimit=6.0, tileGridSize=(6, 6))
        enhanced = clahe.apply(gray)
        
        # Débruitage agressif
        denoised = cv2.fastNlMeansDenoising(enhanced, None, 20, 7, 21)
        
        # Sharpening fort
        kernel = np.array([[-1, -1, -1, -1, -1],
                          [-1,  2,  2,  2, -1],
                          [-1,  2,  8,  2, -1],
                          [-1,  2,  2,  2, -1],
                          [-1, -1, -1, -1, -1]]) / 8.0
        sharpened = cv2.filter2D(denoised, -1, kernel)
        
        # Binarisation adaptative
        binary = cv2.adaptiveThreshold(
            sharpened, 255, 
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
            cv2.THRESH_BINARY, 
            15, 5
        )
        
        # Morphologie
        kernel_morph = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 1))
        cleaned = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_morph)
        
        return cleaned
    
    def intelligent_parse(self, text: str, image: np.ndarray) -> Dict:
        """
        Parse ultra-intelligent du texte OCR
        """
        data = {}
        lines = [l.strip() for l in text.split('\n') if l.strip()]
        text_upper = text.upper()
        
        # Détection pays
        country = self.detect_country(text)
        data['nationality'] = country
        
        # Parse ligne par ligne avec contexte
        for i, line in enumerate(lines):
            line_upper = line.upper()
            
            # NOM (chercher mot "NOM" ou "SURNAME")
            if any(kw in line_upper for kw in ['SURNAME', 'NOM', 'FAMILY', 'اللقب']):
                for j in range(i + 1, min(i + 3, len(lines))):
                    candidate = self.clean_name(lines[j])
                    if len(candidate) > 2 and candidate.replace(' ', '').isalpha():
                        data['surname'] = candidate
                        break
            
            # PRÉNOM (chercher mot "PRÉNOM" ou "GIVEN")
            if any(kw in line_upper for kw in ['GIVEN', 'PRENOM', 'PRÉNOM', 'FIRST', 'الاسم']):
                for j in range(i + 1, min(i + 3, len(lines))):
                    candidate = self.clean_name(lines[j])
                    if len(candidate) > 2 and candidate.replace(' ', '').isalpha():
                        data['names'] = candidate
                        break
            
            # DATE NAISSANCE (format DD/MM/YYYY ou DD MM YYYY)
            date_patterns = [
                r'(\d{2})[./-](\d{2})[./-](\d{4})',
                r'(\d{2})\s+(\d{2})\s+(\d{4})'
            ]
            for pattern in date_patterns:
                match = re.search(pattern, line)
                if match:
                    dd, mm, yyyy = match.group(1), match.group(2), match.group(3)
                    if int(mm) <= 12 and int(dd) <= 31:
                        data['dob'] = f"{dd}/{mm}/{yyyy}"
                        break
            
            # NUMÉRO PASSEPORT - Chercher PARTOUT (pas juste après mot-clé)
            if country == "FRA":
                # Format français : ##XX##### (ex: 21EA99411)
                match = re.search(r'(\d{2})([A-Z]{2})(\d{5})', line_upper)
                if match:
                    num = f"{match.group(1)}{match.group(2)}{match.group(3)}"
                    data['passport_number'] = self.fix_french_passport(num)
                    self.logger.info(f"🔍 N° trouvé: {data['passport_number']} (ligne: {line})")
            
            elif country == "TUN":
                # Format tunisien : X####### (ex: J5839949)
                match = re.search(r'\b([A-Z])(\d{7})\b', line_upper)
                if match:
                    data['passport_number'] = f"{match.group(1)}{match.group(2)}"
                    self.logger.info(f"🔍 N° trouvé: {data['passport_number']}")
            
            elif country == "DZA":
                # Format algérien : ######### (9 chiffres)
                match = re.search(r'\b(\d{9})\b', line)
                if match:
                    data['passport_number'] = match.group(1)
            
            # SEXE
            if any(kw in line_upper for kw in ['SEX', 'SEXE']):
                # Chercher M ou F sur la même ligne ou ligne suivante
                if re.search(r'\bM\b', line_upper) and not re.search(r'\bF\b', line_upper):
                    data['gender'] = 'H'
                elif re.search(r'\bF\b', line_upper):
                    data['gender'] = 'F'
                # Chercher sur ligne suivante
                elif i + 1 < len(lines):
                    next_line = lines[i + 1].upper()
                    if 'M' in next_line and 'F' not in next_line:
                        data['gender'] = 'H'
                    elif 'F' in next_line:
                        data['gender'] = 'F'
        
        # Si pas de prénom/nom trouvé avec mots-clés, chercher MAJUSCULES
        if 'surname' not in data or 'names' not in data:
            for line in lines:
                line_clean = line.strip()
                # Chercher lignes TOUT EN MAJUSCULES (noms sur passeports)
                if line_clean.isupper() and len(line_clean) > 3:
                    words = line_clean.split()
                    for word in words:
                        if len(word) > 3 and word.isalpha():
                            if 'surname' not in data:
                                data['surname'] = word
                            elif 'names' not in data:
                                data['names'] = word
        
        # Construction nom complet
        if 'names' in data and 'surname' in data:
            data['full_name'] = f"{data['names']} {data['surname']}"
        elif 'surname' in data:
            data['full_name'] = data['surname']
        elif 'names' in data:
            data['full_name'] = data['names']
        
        # Nettoyage final
        return self.clean_data(data, country)
    
    def detect_country(self, text: str) -> str:
        """Détecte le pays du passeport"""
        text_upper = text.upper()
        
        if "TUNISIE" in text_upper or "TUNISIA" in text_upper:
            return "TUN"
        if "FRANCE" in text_upper or "RÉPUBLIQUE FRANÇAISE" in text_upper:
            return "FRA"
        if "ALGÉRIE" in text_upper or "ALGERIA" in text_upper:
            return "DZA"
        if "MAROC" in text_upper or "MOROCCO" in text_upper:
            return "MAR"
        
        return "UNK"
    
    def clean_name(self, name: str) -> str:
        """Nettoie un nom"""
        name = re.sub(r'[^A-ZÀ-Ÿ\s]', '', name.upper())
        name = re.sub(r'\s+', ' ', name).strip()
        return name
    
    def fix_french_passport(self, num: str) -> str:
        """Corrections passeports français"""
        if len(num) != 9:
            return num
        
        corrected = list(num.upper())
        
        # Positions 0-1 : chiffres
        for i in [0, 1]:
            if corrected[i] == 'O':
                corrected[i] = '0'
            elif corrected[i] == 'I':
                corrected[i] = '1'
        
        # Positions 2-3 : lettres
        for i in [2, 3]:
            if corrected[i].isdigit():
                if corrected[i] in ['4', '9']:
                    corrected[i] = 'A'
                elif corrected[i] == '1':
                    corrected[i] = 'I'
        
        # Positions 4-8 : chiffres
        for i in range(4, 9):
            if corrected[i] == 'O':
                corrected[i] = '0'
            elif corrected[i] in ['I', 'l']:
                corrected[i] = '1'
        
        return ''.join(corrected)
    
    def clean_data(self, data: Dict, country: str) -> Dict:
        """Nettoyage final"""
        cleaned = {}
        
        if 'full_name' in data:
            name = re.sub(r'[^A-ZÀ-Ÿ\s]', '', data['full_name'].upper())
            name = re.sub(r'\s+', ' ', name).strip()
            if len(name) > 2:
                cleaned['full_name'] = name
        
        if 'passport_number' in data:
            cleaned['passport_number'] = data['passport_number']
        
        if 'dob' in data:
            dob = data['dob'].replace('.', '/').replace('-', '/')
            if re.match(r'^\d{2}/\d{2}/\d{4}$', dob):
                cleaned['dob'] = dob
        
        if 'gender' in data:
            cleaned['gender'] = data['gender']
        
        if 'nationality' in data:
            cleaned['nationality'] = data['nationality'].upper()
        
        return cleaned
    
    def format_mrz_date(self, date_str: str) -> str:
        """Formate date MRZ"""
        if not date_str or len(date_str) != 6:
            return ""
        
        try:
            yy = int(date_str[0:2])
            mm = date_str[2:4]
            dd = date_str[4:6]
            
            current_year = datetime.now().year % 100
            year = 1900 + yy if yy > current_year + 10 else 2000 + yy
            
            return f"{dd}/{mm}/{year}"
        except:
            return ""


# Export
__all__ = ['GPTVisionPassportOCR']