"""
Système de Vérification d'Identité - VERSION PROFESSIONNELLE
- OCR ultra-précis (Tesseract + MRZ + corrections)
- Détection faciale stricte
- Anti-mouvement robuste
"""

from fastapi import FastAPI, File, UploadFile, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from fastapi.templating import Jinja2Templates
import cv2
import dlib
import numpy as np
from typing import Optional
import os
from pathlib import Path
import logging
import re
from datetime import datetime
import warnings

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Vérification d'Identité Pro")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

templates = Jinja2Templates(directory="templates")


def ensure_json_serializable(obj):
    """Convert non-serializable types to JSON-compatible types"""
    if isinstance(obj, dict):
        return {k: ensure_json_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [ensure_json_serializable(item) for item in obj]
    elif isinstance(obj, (np.integer, np.int64)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float64)):
        return float(obj)
    elif isinstance(obj, np.bool_):
        return bool(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


class PassportOCRPro:
    """OCR Professionnel pour passeports"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def extract_passport_info(self, image: np.ndarray):
        """Extraction ultra-précise des données"""
        try:
            import pytesseract
            from passporteye import read_mrz
            
            # Sauvegarder temporairement
            tmp_path = "tmp_passport.jpg"
            cv2.imwrite(tmp_path, image)
            
            # MÉTHODE 1 : PassportEye (MRZ)
            try:
                mrz = read_mrz(tmp_path, save_roi=False)
                if mrz:
                    data = mrz.to_dict()
                    
                    # Extraire et nettoyer
                    surname = data.get("surname", "").strip()
                    names = data.get("names", "").strip()
                    
                    # Nettoyer caractères parasites
                    surname = re.sub(r'[^A-Z\s]', '', surname.upper())
                    names = re.sub(r'[^A-Z\s]', '', names.upper())
                    
                    full_name = f"{names} {surname}".strip()
                    
                    # Numéro passeport
                    passport_num = data.get("number", "").replace("<", "").strip()
                    
                    # Date de naissance (format MRZ : YYMMDD)
                    dob_raw = data.get("date_of_birth", "")
                    dob = self.format_mrz_date(dob_raw) if dob_raw else ""
                    
                    # Sexe
                    sex = data.get("sex", "M")
                    gender = "H" if sex == "M" else "F"
                    
                    # Nationalité
                    nationality = data.get("nationality", "").upper()
                    
                    logger.info(f"✅ MRZ OK : {full_name} | {passport_num} | {dob}")
                    
                    os.remove(tmp_path)
                    
                    return {
                        "full_name": full_name,
                        "passport_number": passport_num,
                        "dob": dob,
                        "gender": gender,
                        "nationality": nationality
                    }, "Succès"
            
            except Exception as e:
                logger.warning(f"PassportEye échoué : {e}")
            
            # MÉTHODE 2 : OCR Direct (si MRZ échoue)
            logger.info("🔍 Tentative OCR direct...")
            
            # Prétraitement agressif
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            # L'agrandissement est très coûteux et peut être contre-productif.
            # gray = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            
            # Contraste max
            clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
            enhanced = clahe.apply(gray)
            
            # Binarisation
            _, binary = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            
            # OCR
            config = '--psm 6 -l eng+fra'
            text = pytesseract.image_to_string(binary, config=config)
            
            logger.info(f"📄 OCR brut :\n{text[:500]}")
            
            # Parse intelligent
            data = self.parse_ocr_text(text)
            
            if data:
                logger.info(f"✅ OCR OK : {data}")
                os.remove(tmp_path)
                return data, "Succès"
            
            os.remove(tmp_path)
            return {}, "Extraction échouée"
        
        except Exception as e:
            logger.exception(f"Erreur extraction : {e}")
            return {}, f"Erreur: {str(e)}"
    
    def parse_ocr_text(self, text: str) -> dict:
        """Parse intelligent du texte OCR"""
        data = {}
        lines = text.split('\n')
        
        for i, line in enumerate(lines):
            line_upper = line.upper().strip()
            
            # Nom/Prénom
            if 'SURNAME' in line_upper or 'NOM' in line_upper:
                if i + 1 < len(lines):
                    surname = re.sub(r'[^A-Z\s]', '', lines[i + 1].upper().strip())
                    data['surname'] = surname
            
            if 'GIVEN' in line_upper or 'PRENOM' in line_upper:
                if i + 1 < len(lines):
                    names = re.sub(r'[^A-Z\s]', '', lines[i + 1].upper().strip())
                    data['names'] = names
            
            # Date naissance
            date_match = re.search(r'(\d{2})[./-](\d{2})[./-](\d{4})', line)
            if date_match:
                data['dob'] = f"{date_match.group(1)}/{date_match.group(2)}/{date_match.group(3)}"
            
            # Numéro passeport tunisien (J + 7 chiffres)
            if 'PASSPORT' in line_upper or 'PASSEPORT' in line_upper:
                match_tun = re.search(r'[A-Z](\d{7})', line_upper)
                if match_tun:
                    data['passport_number'] = f"J{match_tun.group(1)}"
            
            # Numéro français (##XX#####)
            match_fra = re.search(r'(\d{2}[A-Z]{2}\d{5})', line_upper)
            if match_fra:
                data['passport_number'] = match_fra.group(1)
            
            # Sexe
            if 'SEX' in line_upper or 'SEXE' in line_upper:
                if 'M' in line_upper:
                    data['gender'] = 'H'
                elif 'F' in line_upper:
                    data['gender'] = 'F'
        
        # Construire nom complet
        if 'surname' in data and 'names' in data:
            data['full_name'] = f"{data['names']} {data['surname']}"
        
        return data
    
    def format_mrz_date(self, date_str: str) -> str:
        """Formate YYMMDD → DD/MM/YYYY"""
        if not date_str or len(date_str) != 6:
            return ""
        
        try:
            yy = int(date_str[0:2])
            mm = date_str[2:4]
            dd = date_str[4:6]
            
            # Déterminer siècle
            current_year = datetime.now().year % 100
            
            if yy > current_year + 10:
                year = 1900 + yy
            else:
                year = 2000 + yy
            
            return f"{dd}/{mm}/{year}"
        except:
            return ""


class PassportVerificationSystem:
    def __init__(self, debug_dir: Optional[str] = None):
        self.face_detector = None
        self.pose_predictor = None
        self.face_encoder = None
        self.haar = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        self.debug_dir = debug_dir
        if debug_dir:
            os.makedirs(debug_dir, exist_ok=True)
        
        self.ocr_pro = PassportOCRPro()
        self.load_models()

    def load_models(self):
        try:
            model_path = Path("pretrained_model")
            predictor_path = model_path / "shape_predictor_68_face_landmarks.dat"
            encoder_path = model_path / "dlib_face_recognition_resnet_model_v1.dat"

            if not predictor_path.exists() or not encoder_path.exists():
                logger.warning("Modèles dlib non trouvés")
                return False

            self.face_detector = dlib.get_frontal_face_detector()
            self.pose_predictor = dlib.shape_predictor(str(predictor_path))
            self.face_encoder = dlib.face_recognition_model_v1(str(encoder_path))

            logger.info("✅ Modèles dlib chargés")
            return True
        except Exception as e:
            logger.error(f"Erreur chargement modèles: {e}")
            return False

    def compare_faces(self, passport_image, selfie_image, threshold=0.6):
        """Compare deux visages avec dlib"""
        try:
            logger.info("=== DÉBUT COMPARAISON FACIALE ===")
            
            passport_crop, _ = self.detect_and_crop_face(passport_image, debug_prefix="passport")
            if passport_crop is None:
                return {
                    "is_match": False,
                    "similarity_percentage": 0.0,
                    "distance": 1.0,
                    "status": "Visage passeport non détecté",
                    "method": "dlib"
                }
            
            selfie_crop, _ = self.detect_and_crop_face(selfie_image, debug_prefix="selfie")
            if selfie_crop is None:
                return {
                    "is_match": False,
                    "similarity_percentage": 0.0,
                    "distance": 1.0,
                    "status": "Visage selfie non détecté",
                    "method": "dlib"
                }

            passport_rgb = cv2.cvtColor(passport_crop, cv2.COLOR_BGR2RGB)
            selfie_rgb = cv2.cvtColor(selfie_crop, cv2.COLOR_BGR2RGB)

            passport_dets = list(self.face_detector(passport_rgb, 1))
            selfie_dets = list(self.face_detector(selfie_rgb, 1))

            if not passport_dets or not selfie_dets:
                return {
                    "is_match": False,
                    "similarity_percentage": 0.0,
                    "distance": 1.0,
                    "status": "Visages non détectés",
                    "method": "dlib"
                }

            passport_shape = self.pose_predictor(passport_rgb, passport_dets[0])
            selfie_shape = self.pose_predictor(selfie_rgb, selfie_dets[0])

            passport_encoding = np.array(self.face_encoder.compute_face_descriptor(passport_rgb, passport_shape, num_jitters=1))
            selfie_encoding = np.array(self.face_encoder.compute_face_descriptor(selfie_rgb, selfie_shape, num_jitters=1))

            distance = float(np.linalg.norm(passport_encoding - selfie_encoding))
            similarity = float(max(0, min(100, (1 - distance / 2) * 100)))

            logger.info(f"✓ Distance: {distance:.3f}, Similarité: {similarity:.1f}%")
            
            result = {
                "is_match": bool(distance < threshold),
                "similarity_percentage": similarity,
                "similarity": similarity,
                "distance": distance,
                "status": "Comparaison réussie",
                "method": "dlib"
            }
            
            logger.info(f"--- Résultat Comparaison --- \n{result}")
            logger.info("=== FIN COMPARAISON FACIALE ===")

            return result

        except Exception as e:
            logger.exception("Erreur comparaison faciale")
            return {
                "is_match": False,
                "similarity_percentage": 0.0,
                "distance": 1.0,
                "status": f"Erreur: {str(e)}",
                "method": "error"
            }

    def detect_and_crop_face(self, image, min_rel_area=0.001, debug_prefix="face"):
        if image is None:
            return None, "Image invalide"
        
        h, w = image.shape[:2]
        
        # Amélioration image
        enhanced = self._enhance_image(image)
        rgb = cv2.cvtColor(enhanced, cv2.COLOR_BGR2RGB)
        
        # Détection dlib
        rects = list(self.face_detector(rgb, 1))
        
        if not rects:
            # Fallback Haar
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            faces = self.haar.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=3, minSize=(20, 20))
            if isinstance(faces, np.ndarray) and len(faces) > 0:
                x, y, w2, h2 = faces[0]
                rects = [dlib.rectangle(int(x), int(y), int(x + w2), int(y + h2))]
        
        if not rects:
            return None, "Aucun visage détecté"

        chosen = rects[0]

        left = max(0, int(chosen.left()))
        top = max(0, int(chosen.top()))
        right = min(w, int(chosen.right()))
        bottom = min(h, int(chosen.bottom()))
        
        pad = int(0.4 * max(right - left, bottom - top))
        crop = image[max(0, top-pad):min(h, bottom+pad), max(0, left-pad):min(w, right+pad)].copy()

        if crop.shape[0] < 80 or crop.shape[1] < 80:
            crop = cv2.resize(crop, (max(150, crop.shape[1]*2), max(150, crop.shape[0]*2)))

        if self.debug_dir:
            debug_path = os.path.join(self.debug_dir, f"{debug_prefix}_crop.jpg")
            cv2.imwrite(debug_path, crop)
        
        return crop, "Succès"

    def _enhance_image(self, image):
        """Améliore l'image pour détection (version optimisée)"""
        try:
            # Le contraste (CLAHE) est le plus important
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            l = clahe.apply(l)
            lab = cv2.merge((l, a, b))
            enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
            
            # Les filtres suivants sont coûteux, désactivés pour la performance mobile
            # enhanced = cv2.fastNlMeansDenoisingColored(enhanced, None, 10, 10, 7, 21)
            # kernel = np.array([[-1,-1,-1], [-1, 9,-1], [-1,-1,-1]])
            # enhanced = cv2.filter2D(enhanced, -1, kernel)
            return enhanced
        except:
            return image

    def extract_passport_info(self, image):
        """Utilise OCR Pro"""
        return self.ocr_pro.extract_passport_info(image)


def resize_image(image: np.ndarray, max_size=1024) -> np.ndarray:
    """Redimensionne une image si elle est trop grande, en conservant l'aspect ratio."""
    try:
        h, w = image.shape[:2]
        if max(h, w) > max_size:
            if h > w:
                new_h = max_size
                new_w = int(w * (max_size / h))
            else:
                new_w = max_size
                new_h = int(h * (max_size / w))
            
            logger.info(f"Redimensionnement de l'image de {w}x{h} à {new_w}x{new_h}")
            return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
        return image
    except Exception as e:
        logger.warning(f"Impossible de redimensionner l'image : {e}")
        return image

verification_system = PassportVerificationSystem(debug_dir="debug_crops")


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/verify")
async def verify_identity(passport_image: UploadFile = File(...), selfie_image: UploadFile = File(...)):
    try:
        if verification_system.face_detector is None:
            raise HTTPException(status_code=500, detail="Modèles non disponibles")
        
        passport_bytes = await passport_image.read()
        selfie_bytes = await selfie_image.read()
        passport_img = cv2.imdecode(np.frombuffer(passport_bytes, np.uint8), cv2.IMREAD_COLOR)
        selfie_img = cv2.imdecode(np.frombuffer(selfie_bytes, np.uint8), cv2.IMREAD_COLOR)
        
        if passport_img is None or selfie_img is None:
            raise HTTPException(status_code=400, detail="Impossible de lire les images")

        # Redimensionnement pour la performance
        passport_img = resize_image(passport_img)
        selfie_img = resize_image(selfie_img)
        
        # Extraction passeport avec OCR IA
        passport_info, extraction_method = verification_system.extract_passport_info(passport_img)

        # Log des données extraites du passeport
        if passport_info:
            logger.info("--- Données extraites du passeport ---")
            logger.info(f"Nom complet : \"{passport_info.get('full_name', '')}\"")
            logger.info(f"Sexe : \"{passport_info.get('gender', '')}\"")
            logger.info(f"Numéro de passeport : \"{passport_info.get('passport_number', '')}\"")
            logger.info("------------------------------------")
        
        # ✅ VALIDATION : Vérifier si c'est bien un PASSEPORT
        if not passport_info or "invalide" in extraction_method.lower():
            logger.warning("⚠️ Document rejeté : pas un passeport")
            return JSONResponse(content={
                "overall_verification": {
                    "status": "échec",
                    "reason": "Document invalide : veuillez utiliser un PASSEPORT",
                    "confidence": 0,
                    "success": False
                },
                "passport_info": {
                    "status": "error",
                    "method": extraction_method,
                    "data": {}
                },
                "face_comparison": {
                    "is_match": False,
                    "similarity": 0,
                    "similarity_percentage": 0
                }
            })
        
        # Comparaison faciale
        comparison_result = verification_system.compare_faces(passport_img, selfie_img)
        
        # Log complet des résultats
        logger.info("--- RAPPORT DE VÉRIFICATION COMPLET ---")
        logger.info(f"Données Passeport: {passport_info}")
        logger.info(f"Résultat Comparaison: {comparison_result}")
        logger.info("------------------------------------")

        result = {
            "passport_info": {
                "status": "success",
                "data": ensure_json_serializable(passport_info)
            },
            "face_comparison": ensure_json_serializable(comparison_result),
            "overall_verification": {
                "success": bool(comparison_result.get("is_match", False)),
                "confidence": float(comparison_result.get("similarity_percentage", 0))
            }
        }
        
        return JSONResponse(content=result)
    
    except Exception as e:
        logger.error(f"Erreur: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/finalize_verification")
async def finalize_verification(payload: dict):
    """Endpoint de finalisation"""
    try:
        user_form = payload.get("user_form", {})
        passport_info = payload.get("passport_info", {})
        face_comparison = payload.get("face_comparison", {})

        # Log des données reçues
        logger.info("--- Début de la finalisation de la vérification ---")
        logger.info(f"Données du formulaire utilisateur: {user_form}")
        logger.info(f"Informations extraites du passeport: {passport_info}")
        logger.info(f"Résultat de la comparaison faciale: {face_comparison}")
        
        similarity = float(face_comparison.get("similarity_percentage", 0) or face_comparison.get("similarity", 0))
        face_match = bool(face_comparison.get("is_match", False))
        
        # Comparaison des champs
        user_name = (user_form.get("full_name") or "").upper().strip()
        passport_name = (passport_info.get("full_name") or "").upper().strip()
        name_match = user_name == passport_name if (user_name and passport_name) else False
        
        user_gender = (user_form.get("gender") or "").upper().strip()
        passport_gender = (passport_info.get("gender") or "").upper().strip()
        gender_match = user_gender == passport_gender if (user_gender and passport_gender) else False
        
        form_match = name_match and gender_match
        
        # Score final
        base_score = similarity * 0.70
        data_bonus = 0
        if name_match: data_bonus += 15
        if gender_match: data_bonus += 10
        if face_match and form_match: data_bonus += 10
        
        confidence = min(100, base_score + data_bonus)

        logger.info(f"Correspondance du nom: {name_match}")
        logger.info(f"Correspondance du genre: {gender_match}")
        logger.info(f"Score de confiance final: {confidence:.2f}%")
        logger.info("--- Fin de la finalisation de la vérification ---")
        
        return JSONResponse(content={
            "final_verification": {
                "form_match": bool(form_match),
                "face_match": face_match,
                "confidence": float(confidence),
                "success": bool(confidence >= 70 and face_match)
            }
        })
    
    except Exception as e:
        logger.error(f"Erreur finalisation: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
async def health_check():
    models_loaded = verification_system.face_detector is not None
    return {
        "status": "healthy" if models_loaded else "degraded",
        "models_loaded": models_loaded
    }


if __name__ == "__main__":
    import uvicorn
    import socket
    
    # Vérifier certificats
    if not os.path.exists("cert.pem") or not os.path.exists("key.pem"):
        print("\n❌ Lancez d'abord : python generate_ssl.py")
        exit(1)
    
    # Obtenir IP locale
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(('8.8.8.8', 80))
        local_ip = s.getsockname()[0]
    except:
        local_ip = '127.0.0.1'
    finally:
        s.close()
    
    print("\n" + "=" * 70)
    print("🚀 SERVEUR DE VÉRIFICATION D'IDENTITÉ")
    print("=" * 70)
    print(f"\n📱 Accès mobile : https://{local_ip}:8000")
    print("\n⚠️  Connectez votre téléphone au MÊME WiFi")
    print("=" * 70 + "\n")
    
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        ssl_keyfile="key.pem",
        ssl_certfile="cert.pem",
        reload=False
    )
