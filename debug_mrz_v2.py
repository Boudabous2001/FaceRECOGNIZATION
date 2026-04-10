"""
Système de Vérification d'Identité - VERSION PROFESSIONNELLE v3
Fixes:
- Stratégie OCR optimisée (sharpen+otsu gagne sur les tests réels)
- clean_mrz_name() : supprime artefacts K, X, SR en fin de chaine MRZ
- fix numéro TUN : réintègre le J manquant
- fix date MRZ : validation regex avant parsing
- fix unicode path : lecture via np.frombuffer uniquement (plus de imread sur chemin)
- tempfile thread-safe pour PassportEye
- endpoint /verify unifié (score = 60% face + 30% nom + 10% genre)
- limit 5MB, workers=2 en cloud
"""

from fastapi import FastAPI, File, Form, UploadFile, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.templating import Jinja2Templates
import cv2
import dlib
import numpy as np
from typing import Optional
import os
import tempfile
from pathlib import Path
import logging
import re
from datetime import datetime
import warnings
from difflib import SequenceMatcher

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MAX_FILE_SIZE        = 5 * 1024 * 1024
FACE_THRESHOLD       = 0.6
SCORE_MIN            = 70
FACE_SIM_WEIGHT      = 0.60
NAME_BONUS           = 30
GENDER_BONUS         = 10
FACE_HIGH_BONUS      = 5
NAME_FUZZY_THRESHOLD = 0.80

app = FastAPI(title="Verification Identite Pro")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True,
                   allow_methods=["*"], allow_headers=["*"])
templates = Jinja2Templates(directory="templates")


def ensure_json_serializable(obj):
    if isinstance(obj, dict):   return {k: ensure_json_serializable(v) for k, v in obj.items()}
    if isinstance(obj, list):   return [ensure_json_serializable(i) for i in obj]
    if isinstance(obj, (np.integer, np.int64)):    return int(obj)
    if isinstance(obj, (np.floating, np.float64)): return float(obj)
    if isinstance(obj, np.bool_):                  return bool(obj)
    if isinstance(obj, np.ndarray):                return obj.tolist()
    return obj


def clean_text(text):
    if not text: return ""
    return re.sub(r'[^A-Z\s]', '', str(text).upper().strip())


def normalize_name(text):
    """Trie les mots du nom pour ignorer l ordre prenom/nom (OCR vs formulaire)."""
    cleaned = clean_text(text)
    return ' '.join(sorted(cleaned.split()))


def clean_mrz_name(raw):
    """Retire artefacts MRZ : mots de 1-2 chars, non-alpha. Garde mots 3+ chars."""
    if not raw: return ""
    s = raw.replace('<', ' ')
    words = s.split()
    real_words = [w for w in words if len(w) >= 3 and re.match(r'^[A-Z]+$', w)]
    return ' '.join(real_words).strip()


def extract_names_from_mrz_raw(raw_text):
    """
    Parse les noms directement depuis le raw_text MRZ (ligne 1).
    Robuste aux K parasites car utilise le pattern de séparateur KK+/<<+.
    Ex: 'P<FRADAMMAK<<MAJED<K<<<KKKKK' → ('MAJED', 'DAMMAK')
    Ex: 'P<TUNBOUDABOUS<<ELYES<<<<<<' → ('ELYES', 'BOUDABOUS')
    """
    if not raw_text: return "", ""
    line1 = raw_text.split('\n')[0].upper().strip()
    m = re.match(r'^[PQ][<K]([A-Z]{3})(.*)', line1)
    if not m: return "", ""
    rest = m.group(2)
    # Séparateur = 2+ chars non-lettre entre vrais mots
    sep_match = re.search(r'([A-Z]+)([<K]{2,})([A-Z].*)', rest)
    if not sep_match: return "", ""
    surname_raw = sep_match.group(1)
    given_rest  = sep_match.group(3)
    given_match = re.match(r'([A-Z]+)(?:[<K]{2,}|$)(.*)', given_rest)
    given_raw   = given_match.group(1) if given_match else given_rest
    surname = re.sub(r'[^A-Z]', '', surname_raw).strip()
    given   = re.sub(r'[^A-Z]', '', given_raw).strip()
    return given, surname


def format_mrz_date(date_str):
    if not date_str or not re.match(r'^\d{6}$', date_str): return ""
    try:
        yy, mm, dd = int(date_str[0:2]), date_str[2:4], date_str[4:6]
        year = 1900 + yy if yy > (datetime.now().year % 100) + 10 else 2000 + yy
        return f"{dd}/{mm}/{year}"
    except Exception:
        return ""


def compute_final_score(similarity, name_match, gender_match):
    score = similarity * FACE_SIM_WEIGHT
    if name_match:      score += NAME_BONUS
    if gender_match:    score += GENDER_BONUS
    if similarity > 80: score += FACE_HIGH_BONUS
    return min(100.0, score)


def read_image_bytes(raw):
    """Decode bytes->BGR. FIX: evite bug OpenCV sur chemins unicode Windows."""
    if len(raw) > MAX_FILE_SIZE:
        raise HTTPException(413, f"Image trop volumineuse (max {MAX_FILE_SIZE//(1024*1024)} MB)")
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "Impossible de decoder l'image")
    return img


def resize_image(image, max_size=1024):
    try:
        h, w = image.shape[:2]
        if max(h, w) > max_size:
            scale = max_size / max(h, w)
            return cv2.resize(image, (int(w*scale), int(h*scale)), interpolation=cv2.INTER_AREA)
        return image
    except Exception as e:
        logger.warning(f"Resize echoue: {e}")
        return image


class PassportOCRPro:

    def preprocess_sharpen_otsu(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        kernel = np.array([[-1,-1,-1],[-1,9,-1],[-1,-1,-1]])
        sharpened = cv2.filter2D(gray, -1, kernel)
        _, thresh = cv2.threshold(sharpened, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return thresh

    def preprocess_gray_otsu(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return thresh

    def preprocess_lab_clahe(self, image):
        try:
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            l_enh = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8)).apply(l)
            return cv2.adaptiveThreshold(l_enh, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 21, 5)
        except Exception:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    def try_mrz(self, img_processed, strategy_name):
        from passporteye import read_mrz
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False, dir=tempfile.gettempdir()) as tmp:
                tmp_path = tmp.name
            cv2.imwrite(tmp_path, img_processed)
            mrz = read_mrz(tmp_path, save_roi=False)
            if not mrz:
                return None, None
            data = mrz.to_dict()

            raw_surname = data.get("surname", "")
            raw_names   = data.get("names", "")
            raw_number  = data.get("number", "")
            if not raw_surname and not raw_number:
                return None, None

            # Priorité : parser raw_text (ligne 1 MRZ brute) car plus robuste aux K parasites
            raw_text  = data.get("raw_text", "")
            given_raw, surname_raw2 = extract_names_from_mrz_raw(raw_text)

            if given_raw and surname_raw2:
                given, surname = given_raw, surname_raw2
            else:
                # Fallback sur les champs parsés par PassportEye
                surname = clean_mrz_name(raw_surname)
                given   = clean_mrz_name(raw_names)

            full_name = f"{given} {surname}".strip()
            passport_num = raw_number.replace("<", "").strip()

            # FIX TUN : J + 6 derniers chiffres
            # Passeport tunisien = lettre (J) + 6 chiffres = 7 chars total
            # PassportEye lit parfois un chiffre parasite -> on prend toujours les 6 derniers
            tun_m = re.match(r'^([A-Z]?)(\d+)$', passport_num)
            if tun_m:
                prefix_l, digits = tun_m.groups()
                if len(digits) >= 6:
                    letter = prefix_l if prefix_l else "J"
                    passport_num = letter + digits[-6:]

            # FIX FR : 2 chiffres + 2 lettres + 5 chiffres
            fr_match = re.match(r'^(\d{2})([A-Z]{2})(\d{5,6})$', passport_num)
            if fr_match:
                p1, p2, p3 = fr_match.groups()
                passport_num = f"{p1}{p2}{p3[-5:]}"

            dob_raw = data.get("date_of_birth", "")
            dob     = format_mrz_date(dob_raw)

            sex    = data.get("sex", "")
            gender = "H" if sex == "M" else ("F" if sex == "F" else "")

            nationality = re.sub(r'[^A-Z]', '', data.get("nationality", "").upper())[:3]
            valid_score = int(data.get("valid_score", 0))

            logger.info(f"MRZ ({strategy_name}) valid={valid_score}: '{full_name}' / '{passport_num}' / {dob} / {gender} / {nationality}")

            return {
                "full_name":       full_name,
                "passport_number": passport_num,
                "dob":             dob,
                "gender":          gender,
                "nationality":     nationality,
                "valid_score":     valid_score,
            }, f"MRZ ({strategy_name})"

        except Exception as e:
            logger.warning(f"MRZ {strategy_name} echoue: {e}")
            return None, None
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.remove(tmp_path)

    def preprocess_bilateral_otsu(self, image):
        """Meilleure sur passeport FR photo 1 (bilateral lisse le fond guilloché)."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        bilateral = cv2.bilateralFilter(gray, 9, 75, 75)
        _, thresh = cv2.threshold(bilateral, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return thresh

    def preprocess_inverse_otsu(self, image):
        """Inverse Otsu : utile quand MRZ claire sur fond sombre."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        return thresh

    def preprocess_gamma_otsu(self, image):
        """Gamma correction (compense zones sombres hologramme) + Otsu."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        table = np.array([((i/255.0)**1.8)*255 for i in range(256)], dtype=np.uint8)
        g_gamma = cv2.LUT(gray, table)
        _, thresh = cv2.threshold(g_gamma, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return thresh

    def extract_passport_info(self, image):
        # Stratégies ordonnées : lab_clahe gagne sur TUN, bilateral/inverse sur FR
        strategies = [
            ("lab_clahe",      self.preprocess_lab_clahe(image)),
            ("bilateral_otsu", self.preprocess_bilateral_otsu(image)),
            ("inverse_otsu",   self.preprocess_inverse_otsu(image)),
            ("gamma_otsu",     self.preprocess_gamma_otsu(image)),
            ("sharpen_otsu",   self.preprocess_sharpen_otsu(image)),
            ("original",       image),
            ("gray_otsu",      self.preprocess_gray_otsu(image)),
        ]
        best_result, best_method, best_score = None, "", -1

        for name, img_proc in strategies:
            result, method = self.try_mrz(img_proc, name)
            if result:
                score    = result.get("valid_score", 0)
                name_len = len(result.get("full_name", ""))
                weighted = score * 10 + name_len  # prefere nom complet + score eleve
                if weighted > best_score:
                    best_score, best_result, best_method = weighted, result, method

        if best_result:
            best_result.pop("valid_score", None)
            return best_result, best_method

        return {}, "Echec extraction (MRZ non lisible)"


class PassportVerificationSystem:

    def __init__(self, debug_dir=None):
        self.face_detector = self.pose_predictor = self.face_encoder = None
        self.haar = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        self.debug_dir = debug_dir
        if debug_dir: os.makedirs(debug_dir, exist_ok=True)
        self.ocr_pro = PassportOCRPro()
        self.load_models()

    def load_models(self):
        try:
            mp = Path("pretrained_model")
            pp = mp / "shape_predictor_68_face_landmarks.dat"
            ep = mp / "dlib_face_recognition_resnet_model_v1.dat"
            if not pp.exists() or not ep.exists():
                logger.warning("Modeles dlib non trouves dans pretrained_model/")
                return False
            self.face_detector  = dlib.get_frontal_face_detector()
            self.pose_predictor = dlib.shape_predictor(str(pp))
            self.face_encoder   = dlib.face_recognition_model_v1(str(ep))
            logger.info("Modeles dlib charges")
            return True
        except Exception as e:
            logger.error(f"Erreur chargement modeles: {e}"); return False

    def _enhance(self, img):
        try:
            lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8)).apply(l)
            return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)
        except Exception:
            return img

    def detect_and_crop_face(self, image, prefix="face"):
        if image is None: return None, "Image invalide"
        h, w = image.shape[:2]
        rgb   = cv2.cvtColor(self._enhance(image), cv2.COLOR_BGR2RGB)
        rects = list(self.face_detector(rgb, 1))
        if not rects:
            gray  = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            faces = self.haar.detectMultiScale(gray, 1.05, 3, minSize=(20,20))
            if isinstance(faces, np.ndarray) and len(faces) > 0:
                x, y, w2, h2 = faces[0]
                rects = [dlib.rectangle(int(x), int(y), int(x+w2), int(y+h2))]
        if not rects: return None, "Aucun visage detecte"

        c = rects[0]
        l2, t2 = max(0, int(c.left())),  max(0, int(c.top()))
        r2, b2 = min(w, int(c.right())), min(h, int(c.bottom()))
        pad  = int(0.4 * max(r2-l2, b2-t2))
        crop = image[max(0,t2-pad):min(h,b2+pad), max(0,l2-pad):min(w,r2+pad)].copy()
        if crop.shape[0] < 80 or crop.shape[1] < 80:
            crop = cv2.resize(crop, (max(150,crop.shape[1]*2), max(150,crop.shape[0]*2)))
        if self.debug_dir:
            cv2.imwrite(os.path.join(self.debug_dir, f"{prefix}_crop.jpg"), crop)
        return crop, "Succes"

    def compare_faces(self, passport_img, selfie_img):
        try:
            p_crop, _ = self.detect_and_crop_face(passport_img, "passport")
            if p_crop is None:
                return {"is_match":False,"similarity_percentage":0.0,"distance":1.0,"status":"Visage passeport non detecte","method":"dlib"}
            s_crop, _ = self.detect_and_crop_face(selfie_img, "selfie")
            if s_crop is None:
                return {"is_match":False,"similarity_percentage":0.0,"distance":1.0,"status":"Visage selfie non detecte","method":"dlib"}

            p_rgb = cv2.cvtColor(p_crop, cv2.COLOR_BGR2RGB)
            s_rgb = cv2.cvtColor(s_crop, cv2.COLOR_BGR2RGB)
            p_d   = list(self.face_detector(p_rgb, 1))
            s_d   = list(self.face_detector(s_rgb, 1))
            if not p_d or not s_d:
                return {"is_match":False,"similarity_percentage":0.0,"distance":1.0,"status":"Visages non detectes (2eme passe)","method":"dlib"}

            p_enc = np.array(self.face_encoder.compute_face_descriptor(p_rgb, self.pose_predictor(p_rgb, p_d[0]), num_jitters=1))
            s_enc = np.array(self.face_encoder.compute_face_descriptor(s_rgb, self.pose_predictor(s_rgb, s_d[0]), num_jitters=1))
            dist  = float(np.linalg.norm(p_enc - s_enc))
            sim   = float(max(0, min(100, (1 - dist/2)*100)))

            logger.info(f"[FACE] Distance={dist:.3f}  Similarite={sim:.1f}%")
            return {"is_match":bool(dist < FACE_THRESHOLD),"similarity_percentage":sim,"similarity":sim,"distance":dist,"status":"Comparaison reussie","method":"dlib"}
        except Exception as e:
            logger.exception("Erreur comparaison faciale")
            return {"is_match":False,"similarity_percentage":0.0,"distance":1.0,"status":f"Erreur: {e}","method":"error"}

    def extract_passport_info(self, image):
        return self.ocr_pro.extract_passport_info(image)


verification_system = PassportVerificationSystem(debug_dir="debug_crops")


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/verify")
async def verify_identity(
    passport_image:  UploadFile = File(...),
    selfie_image:    UploadFile = File(...),
    full_name:       str = Form(""),
    gender:          str = Form(""),
    dob:             str = Form(""),
    passport_number: str = Form(""),
):
    if verification_system.face_detector is None:
        raise HTTPException(500, "Modeles dlib non disponibles")

    passport_img = read_image_bytes(await passport_image.read())
    selfie_img   = read_image_bytes(await selfie_image.read())
    passport_img = resize_image(passport_img)
    selfie_img   = resize_image(selfie_img)

    passport_info, extraction_method = verification_system.extract_passport_info(passport_img)

    logger.info("=" * 55)
    logger.info(f"OCR: {extraction_method}")
    for k, v in passport_info.items(): logger.info(f"  {k}: '{v}'")
    logger.info("=" * 55)

    if not passport_info:
        return JSONResponse(content={"success":False,"reason":"Document invalide : utilisez un PASSEPORT lisible",
                                     "final_score":0,"passport_info":{},"face_comparison":{"is_match":False,"similarity_percentage":0}})

    face_result = verification_system.compare_faces(passport_img, selfie_img)
    similarity  = float(face_result.get("similarity_percentage", 0))

    user_name     = normalize_name(full_name)
    passport_name = normalize_name(passport_info.get("full_name", ""))
    name_sim      = SequenceMatcher(None, user_name, passport_name).ratio() if (user_name and passport_name) else 0.0
    name_match    = name_sim >= NAME_FUZZY_THRESHOLD

    user_gender     = gender.upper().strip()
    passport_gender = passport_info.get("gender", "").upper().strip()
    gender_match    = (user_gender == passport_gender) if (user_gender and passport_gender) else False

    final_score = compute_final_score(similarity, name_match, gender_match)
    is_success  = final_score >= SCORE_MIN

    logger.info(f"[SCORE] Nom={name_match}({name_sim:.0%}) Genre={gender_match} Face={similarity:.1f}% Final={final_score:.1f}% OK={is_success}")

    return JSONResponse(content=ensure_json_serializable({
        "success":       is_success,
        "final_score":   round(final_score, 1),
        "passport_info": {"status":"success","method":extraction_method,"data":passport_info},
        "face_comparison": face_result,
        "details": {
            "name_match":      name_match,
            "name_similarity": round(name_sim*100, 1),
            "gender_match":    gender_match,
            "face_similarity": round(similarity, 1),
        }
    }))


@app.get("/health")
async def health_check():
    loaded = verification_system.face_detector is not None
    return {"status": "healthy" if loaded else "degraded", "models_loaded": loaded}


if __name__ == "__main__":
    import uvicorn
    port    = int(os.environ.get("PORT", 8000))
    use_ssl = os.path.exists("cert.pem") and os.path.exists("key.pem")
    if use_ssl:
        import socket
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.connect(('8.8.8.8',80))
            local_ip = s.getsockname()[0]; s.close()
        except Exception:
            local_ip = '127.0.0.1'
        print(f"\n Serveur HTTPS local : https://{local_ip}:{port}\n")
        uvicorn.run("main:app", host="0.0.0.0", port=port, ssl_keyfile="key.pem", ssl_certfile="cert.pem", workers=1, reload=False)
    else:
        print(f"\n Serveur HTTP : http://0.0.0.0:{port}\n")
        uvicorn.run("main:app", host="0.0.0.0", port=port, workers=2, reload=False)