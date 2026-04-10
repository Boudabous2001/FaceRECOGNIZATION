"""
Système de Vérification Identité - v4 FINAL
TUN + FR supportés. Fixes: OCR dual-criterion, name_quality, face Haar largest, Form().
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
FACE_THRESHOLD       = 0.55   # DURCI : 0.6 → 0.55 (distance dlib, plus petit = plus strict)
SCORE_MIN            = 75     # DURCI : 70 → 75
FACE_SIM_WEIGHT      = 0.65   # AUGMENTÉ : visage pèse plus
NAME_BONUS           = 25
GENDER_BONUS         = 10
NAME_FUZZY_THRESHOLD = 0.80

app = FastAPI(title="Verification Identite Pro")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True,
                   allow_methods=["*"], allow_headers=["*"])
templates = Jinja2Templates(directory="templates")


# ── UTILS ─────────────────────────────────────────────────────────────────────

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
    cleaned = clean_text(text)
    return ' '.join(sorted(cleaned.split()))


def name_quality(fname):
    """Score 0-100 : combien de vrais mots dans le nom extrait."""
    if not fname: return 0
    ARTEFACTS = re.compile(r'(ESE|ESES|EKE|AKE|AKES|SEA|KESES|KRKR|RKRK|RERE|IRERE)$')
    REPEAT    = re.compile(r'(.)\1{2,}')   # lettre répétée 3x+ — raw string safe
    score = 0
    for w in fname.upper().split():
        w = re.sub(r'[^A-Z]', '', w)
        if len(w) < 4:            continue
        if re.search(r'K{3,}', w): continue
        if REPEAT.search(w):       continue
        if len(set(w)) < 3:        continue
        if ARTEFACTS.search(w):    continue
        score += min(len(w), 10) * 10
    return score


def clean_name(raw):
    """Nettoie un nom MRZ brut : retire artefacts OCR, garde mots propres."""
    ARTEFACTS = re.compile(r'(ESE|ESES|EKE|AKE|AKES|SEA|KESES|KRKR|RKRK|RERE|IRERE)$')
    REPEAT    = re.compile(r'(.)\1{2,}')
    good = []
    for w in raw.upper().split():
        w = re.sub(r'[^A-Z]', '', w)
        if len(w) < 4:            continue
        if re.search(r'K{3,}', w): continue
        if REPEAT.search(w):       continue
        if len(set(w)) < 3:        continue
        if ARTEFACTS.search(w):    continue
        # Retire double K en fin (DAMMAKK → DAMMAK)
        if w.endswith('KK'):
            w = w[:-1]
        good.append(w)
    return ' '.join(good[:3]).strip()


def name_match_robust(user_input, ocr_output):
    """Match nom robuste : gère ordre inversé, K parasites, OCR dégradé, prénom manquant."""
    def norm(t):
        return re.sub(r'[^A-Z\s]', '', str(t).upper().strip())
    user = norm(user_input)
    ocr  = norm(ocr_output)
    if not user or not ocr: return False, 0.0
    # Similarité globale (ordre-insensible)
    sim = SequenceMatcher(None, ' '.join(sorted(user.split())), ' '.join(sorted(ocr.split()))).ratio()
    if sim >= NAME_FUZZY_THRESHOLD: return True, sim
    user_words = [w for w in user.split() if len(w) >= 4]
    ocr_words  = [w for w in ocr.split()  if len(w) >= 4]
    # Mot exact commun
    if set(user_words) & set(ocr_words): return True, max(0.70, sim)
    # Fuzzy mot à mot
    for uw in user_words:
        for ow in ocr_words:
            if SequenceMatcher(None, uw, ow).ratio() >= 0.75:
                return True, max(0.65, sim)
    # Sous-token : mot user ≈ sous-chaîne d'un mot OCR long (ex: DAMMAK dans RADAUMAKES)
    for uw in user_words:
        for ow in ocr_words:
            if len(ow) >= len(uw):
                for start in range(len(ow) - len(uw) + 2):
                    sub = ow[start:start+len(uw)]
                    if len(sub) == len(uw) and SequenceMatcher(None, uw, sub).ratio() >= 0.82:
                        return True, 0.62
    return False, sim


def format_mrz_date(date_str):
    if not date_str or not re.match(r'^\d{6}$', date_str): return ""
    try:
        yy, mm, dd = int(date_str[0:2]), date_str[2:4], date_str[4:6]
        year = 1900 + yy if yy > (datetime.now().year % 100) + 10 else 2000 + yy
        return f"{dd}/{mm}/{year}"
    except Exception:
        return ""


def read_image_bytes(raw):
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


# ── OCR ───────────────────────────────────────────────────────────────────────

class PassportOCRPro:

    def _gray(self, img):
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img

    def preprocess_lab_clahe(self, img):
        try:
            lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            l_enh = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8)).apply(l)
            return cv2.adaptiveThreshold(l_enh, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 21, 5)
        except Exception:
            return self._gray(img)

    def preprocess_sharpen_otsu(self, img):
        gray = self._gray(img)
        kernel = np.array([[-1,-1,-1],[-1,9,-1],[-1,-1,-1]])
        _, t = cv2.threshold(cv2.filter2D(gray, -1, kernel), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return t

    def preprocess_gray_otsu(self, img):
        _, t = cv2.threshold(self._gray(img), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return t

    def preprocess_bilateral_otsu(self, img):
        gray = self._gray(img)
        bil = cv2.bilateralFilter(gray, 9, 75, 75)
        _, t = cv2.threshold(bil, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return t

    def preprocess_inverse_otsu(self, img):
        _, t = cv2.threshold(self._gray(img), 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        return t

    def preprocess_gamma_otsu(self, img):
        gray = self._gray(img)
        table = np.array([((i/255.0)**1.8)*255 for i in range(256)], dtype=np.uint8)
        _, t = cv2.threshold(cv2.LUT(gray, table), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return t

    def try_mrz(self, img_processed, strategy_name):
        from passporteye import read_mrz
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False, dir=tempfile.gettempdir()) as tmp:
                tmp_path = tmp.name
            cv2.imwrite(tmp_path, img_processed)
            mrz = read_mrz(tmp_path, save_roi=False)
            if not mrz: return None, None
            data = mrz.to_dict()

            raw_surname = data.get("surname", "")
            raw_names   = data.get("names", "")
            raw_number  = data.get("number", "")
            if not raw_surname and not raw_number: return None, None

            # Nom depuis raw_text (plus fiable que les champs parsés)
            raw_text = data.get("raw_text", "")
            given, surname = self._parse_names_from_raw(raw_text, raw_surname, raw_names)
            full_name = f"{given} {surname}".strip()

            # Numéro passeport
            passport_num = raw_number.replace("<", "").strip()
            # TUN : J + 6 chiffres
            tun_m = re.match(r'^([A-Z]?)(\d+)$', passport_num)
            if tun_m:
                prefix_l, digits = tun_m.groups()
                if len(digits) >= 6:
                    letter = prefix_l if prefix_l else "J"
                    passport_num = letter + digits[-6:]
            # FR : 2 chiffres + 2 lettres + 5 chiffres
            fr_m = re.match(r'^(\d{2})([A-Z]{2})(\d{5,6})$', passport_num)
            if fr_m:
                p1, p2, p3 = fr_m.groups()
                passport_num = f"{p1}{p2}{p3[-5:]}"
            # Validation : rejette numéros corrompus
            if not (re.match(r'^[A-Z]\d{6}$', passport_num) or
                    re.match(r'^\d{2}[A-Z]{2}\d{5}$', passport_num)):
                passport_num = ""

            dob_raw = data.get("date_of_birth", "")
            dob = format_mrz_date(dob_raw)

            sex = data.get("sex", "")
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

    def _parse_names_from_raw(self, raw_text, fallback_surname, fallback_names):
        """Parse noms depuis raw_text MRZ. Niveau 1: séparateur <<. Niveau 2: fallback champs."""
        if raw_text:
            line1 = raw_text.upper().split('\n')[0].strip()
            # Cherche NOM<<PRENOM dans la ligne 1
            m = re.search(r'([A-Z]{3,})<<([A-Z]{2,})', line1)
            if m:
                sn_raw = m.group(1)
                gv_raw = re.split(r'[<K]{2,}', m.group(2))[0]
                # Retire code pays du début du nom
                for c in ['TUN','FRA','DEU','ESP','ITA','GBR','BEL','CHE','MAR','DZA']:
                    if sn_raw.startswith(c): sn_raw = sn_raw[3:]; break
                sn = re.sub(r'[^A-Z]', '', sn_raw).strip()
                gv = re.sub(r'[^A-Z]', '', gv_raw).strip()
                if sn and gv and len(sn) >= 3 and not re.search(r'K{3,}', sn+gv):
                    return gv, sn
        # Fallback sur champs PassportEye
        sn = clean_text(fallback_surname.replace('<', ' '))
        gv = clean_text(fallback_names.replace('<', ' '))
        return gv, sn

    def extract_passport_info(self, image):
        strategies = [
            ("lab_clahe",      self.preprocess_lab_clahe(image)),
            ("bilateral_otsu", self.preprocess_bilateral_otsu(image)),
            ("inverse_otsu",   self.preprocess_inverse_otsu(image)),
            ("gamma_otsu",     self.preprocess_gamma_otsu(image)),
            ("sharpen_otsu",   self.preprocess_sharpen_otsu(image)),
            ("original",       image),
            ("gray_otsu",      self.preprocess_gray_otsu(image)),
        ]

        all_results = []
        for name, img_proc in strategies:
            result, method = self.try_mrz(img_proc, name)
            if result:
                all_results.append((result, method))

        if not all_results:
            return {}, "Echec extraction (MRZ non lisible)"

        # Champs fiables → meilleur valid_score
        best_valid  = max(all_results, key=lambda x: x[0].get("valid_score", 0))
        final       = dict(best_valid[0])
        final_method = best_valid[1]

        # Nom → meilleur name_quality (indépendant du valid_score)
        best_name_result = max(all_results, key=lambda x: name_quality(x[0].get("full_name", "")))
        best_raw_name    = best_name_result[0].get("full_name", "")
        cleaned          = clean_name(best_raw_name)

        if cleaned and name_quality(cleaned) >= name_quality(clean_name(final.get("full_name", ""))):
            final["full_name"] = cleaned
        elif not final.get("full_name") or name_quality(final.get("full_name", "")) == 0:
            final["full_name"] = cleaned

        final.pop("valid_score", None)
        return final, final_method


# ── SYSTÈME PRINCIPAL ─────────────────────────────────────────────────────────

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
                logger.warning("Modeles dlib non trouves")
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
            return cv2.cvtColor(cv2.merge((l,a,b)), cv2.COLOR_LAB2BGR)
        except Exception:
            return img

    def detect_and_crop_face(self, image, prefix="face"):
        if image is None: return None, "Image invalide"
        h, w = image.shape[:2]
        rgb   = cv2.cvtColor(self._enhance(image), cv2.COLOR_BGR2RGB)
        rects = list(self.face_detector(rgb, 1))

        if not rects:
            gray  = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            # Essai 1 : strict
            faces = self.haar.detectMultiScale(gray, 1.05, 3, minSize=(20,20))
            if not (isinstance(faces, np.ndarray) and len(faces) > 0):
                # Essai 2 : permissif (passeports avec hologramme)
                faces = self.haar.detectMultiScale(gray, 1.03, 2, minSize=(15,15))
            if isinstance(faces, np.ndarray) and len(faces) > 0:
                # Prend le PLUS GRAND visage (évite faux positifs petits)
                best = max(faces, key=lambda f: f[2]*f[3])
                x, y, w2, h2 = best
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
                return {"is_match":False,"similarity_percentage":0.0,"distance":1.0,
                        "status":"Visage passeport non detecte","method":"dlib"}
            s_crop, _ = self.detect_and_crop_face(selfie_img, "selfie")
            if s_crop is None:
                return {"is_match":False,"similarity_percentage":0.0,"distance":1.0,
                        "status":"Visage selfie non detecte","method":"dlib"}

            p_rgb = cv2.cvtColor(p_crop, cv2.COLOR_BGR2RGB)
            s_rgb = cv2.cvtColor(s_crop, cv2.COLOR_BGR2RGB)
            p_d   = list(self.face_detector(p_rgb, 1))
            s_d   = list(self.face_detector(s_rgb, 1))
            if not p_d or not s_d:
                return {"is_match":False,"similarity_percentage":0.0,"distance":1.0,
                        "status":"Visages non detectes (2eme passe)","method":"dlib"}

            p_enc = np.array(self.face_encoder.compute_face_descriptor(
                p_rgb, self.pose_predictor(p_rgb, p_d[0]), num_jitters=1))
            s_enc = np.array(self.face_encoder.compute_face_descriptor(
                s_rgb, self.pose_predictor(s_rgb, s_d[0]), num_jitters=1))

            dist = float(np.linalg.norm(p_enc - s_enc))
            sim  = float(max(0, min(100, (1 - dist/2)*100)))

            logger.info(f"[FACE] Distance={dist:.3f}  Similarite={sim:.1f}%  Match={dist < FACE_THRESHOLD}")
            return {
                "is_match":              bool(dist < FACE_THRESHOLD),
                "similarity_percentage": sim,
                "similarity":            sim,
                "distance":              dist,
                "status":                "Comparaison reussie",
                "method":                "dlib"
            }
        except Exception as e:
            logger.exception("Erreur comparaison faciale")
            return {"is_match":False,"similarity_percentage":0.0,"distance":1.0,
                    "status":f"Erreur: {e}","method":"error"}

    def extract_passport_info(self, image):
        return self.ocr_pro.extract_passport_info(image)


# ── INIT ──────────────────────────────────────────────────────────────────────

verification_system = PassportVerificationSystem(debug_dir="debug_crops")


# ── ROUTES ────────────────────────────────────────────────────────────────────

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
        return JSONResponse(content={
            "success": False, "reason": "Document invalide : utilisez un PASSEPORT lisible",
            "final_score": 0, "passport_info": {}, "face_comparison": {"is_match": False, "similarity_percentage": 0}
        })

    # Comparaison faciale
    face_result = verification_system.compare_faces(passport_img, selfie_img)
    similarity  = float(face_result.get("similarity_percentage", 0))

    # Score final
    name_match, name_sim = name_match_robust(full_name, passport_info.get("full_name", ""))

    user_gender     = gender.upper().strip()
    passport_gender = passport_info.get("gender", "").upper().strip()
    gender_match    = (user_gender == passport_gender) if (user_gender and passport_gender) else False

    score = similarity * FACE_SIM_WEIGHT
    if name_match:    score += NAME_BONUS
    if gender_match:  score += GENDER_BONUS
    final_score = min(100.0, score)
    # Le visage DOIT matcher (distance < seuil) ET le score global doit être suffisant
    face_is_match = bool(face_result.get('is_match', False))
    is_success  = face_is_match and (final_score >= SCORE_MIN)

    logger.info(f"[SCORE] Nom={name_match}({name_sim:.0%}) Genre={gender_match} "
                f"Face={similarity:.1f}% Final={final_score:.1f}% OK={is_success}")

    return JSONResponse(content=ensure_json_serializable({
        "success":       is_success,
        "final_score":   round(final_score, 1),
        "passport_info": {"status": "success", "method": extraction_method, "data": passport_info},
        "face_comparison": face_result,
        "details": {
            "name_match":      name_match,
            "name_similarity": round(name_sim * 100, 1),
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
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect(('8.8.8.8', 80)); ip = s.getsockname()[0]; s.close()
        except Exception:
            ip = '127.0.0.1'
        print(f"\n Serveur HTTPS local : https://{ip}:{port}\n")
        uvicorn.run("main:app", host="0.0.0.0", port=port,
                    ssl_keyfile="key.pem", ssl_certfile="cert.pem", workers=1, reload=False)
    else:
        print(f"\n Serveur HTTP : http://0.0.0.0:{port}\n")
        uvicorn.run("main:app", host="0.0.0.0", port=port, workers=2, reload=False)