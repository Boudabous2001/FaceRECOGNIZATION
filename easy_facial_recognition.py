import cv2
import dlib
import PIL.Image
import numpy as np
from imutils import face_utils
import argparse
from pathlib import Path
import os
import ntpath

parser = argparse.ArgumentParser(description='Easy Facial Recognition App')
parser.add_argument('-i', '--input', type=str, required=True, help='directory of input known faces')

print('[INFO] Starting System...')
print('[INFO] Importing pretrained model..')
pose_predictor_68_point = dlib.shape_predictor("pretrained_model/shape_predictor_68_face_landmarks.dat")
pose_predictor_5_point = dlib.shape_predictor("pretrained_model/shape_predictor_5_face_landmarks.dat")
face_encoder = dlib.face_recognition_model_v1("pretrained_model/dlib_face_recognition_resnet_model_v1.dat")
face_detector = dlib.get_frontal_face_detector()
print('[INFO] Importing pretrained model done')

def load_image_properly(file_path):
    """Charge une image en s'assurant qu'elle est dans le bon format pour dlib"""
    try:
        # Method 1: Essayer avec PIL d'abord
        pil_image = PIL.Image.open(file_path)
        
        # Convertir en RGB si nécessaire
        if pil_image.mode != 'RGB':
            pil_image = pil_image.convert('RGB')
        
        # Convertir en array numpy
        image = np.array(pil_image)
        
        # Vérifier le format
        if len(image.shape) != 3 or image.shape[2] != 3:
            raise ValueError(f"Format d'image incorrect: {image.shape}")
        
        # Assurer uint8
        if image.dtype != np.uint8:
            image = image.astype(np.uint8)
            
        return image, "PIL"
        
    except Exception as e:
        print(f"[WARNING] Échec PIL pour {file_path}: {e}")
        
        # Method 2: Fallback avec OpenCV
        try:
            image = cv2.imread(str(file_path))
            if image is None:
                raise ValueError("OpenCV ne peut pas lire l'image")
            
            # Convertir BGR -> RGB
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Assurer uint8
            if image.dtype != np.uint8:
                image = image.astype(np.uint8)
                
            return image, "OpenCV"
            
        except Exception as e2:
            print(f"[ERROR] Échec OpenCV pour {file_path}: {e2}")
            return None, f"Erreur: {e2}"

def transform(image, face_locations):
    coord_faces = []
    for face in face_locations:
        rect = face.top(), face.right(), face.bottom(), face.left()
        coord_face = max(rect[0], 0), min(rect[1], image.shape[1]), min(rect[2], image.shape[0]), max(rect[3], 0)
        coord_faces.append(coord_face)
    return coord_faces

def encode_face(image):
    face_locations = face_detector(image, 1)
    face_encodings_list = []
    landmarks_list = []
    for face_location in face_locations:
        shape = pose_predictor_68_point(image, face_location)
        face_encodings_list.append(np.array(face_encoder.compute_face_descriptor(image, shape, num_jitters=1)))
        shape = face_utils.shape_to_np(shape)
        landmarks_list.append(shape)
    face_locations = transform(image, face_locations)
    return face_encodings_list, face_locations, landmarks_list

def easy_face_reco(frame, known_face_encodings, known_face_names):
    rgb_small_frame = frame[:, :, ::-1]
    face_encodings_list, face_locations_list, landmarks_list = encode_face(rgb_small_frame)
    face_names = []
    for face_encoding in face_encodings_list:
        if len(face_encoding) == 0:
            continue
        vectors = np.linalg.norm(known_face_encodings - face_encoding, axis=1)
        tolerance = 0.6
        result = [v <= tolerance for v in vectors]
        if True in result:
            first_match_index = result.index(True)
            name = known_face_names[first_match_index]
        else:
            name = "Unknown"
        face_names.append(name)

    for (top, right, bottom, left), name in zip(face_locations_list, face_names):
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
        cv2.rectangle(frame, (left, bottom - 30), (right, bottom), (0, 255, 0), cv2.FILLED)
        cv2.putText(frame, name, (left + 2, bottom - 2), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 1)

    for shape in landmarks_list:
        for (x, y) in shape:
            cv2.circle(frame, (x, y), 1, (255, 0, 255), -1)

if __name__ == '__main__':
    args = parser.parse_args()

    print('[INFO] Importing faces...')
    face_to_encode_path = Path(args.input)
    files = [file_ for file_ in face_to_encode_path.rglob('*.jpg')]
    files += [file_ for file_ in face_to_encode_path.rglob('*.png')]
    files += [file_ for file_ in face_to_encode_path.rglob('*.jpeg')]
    files += [file_ for file_ in face_to_encode_path.rglob('*.bmp')]

    if len(files) == 0:
        raise ValueError(f'No faces detected in the directory: {face_to_encode_path}')

    known_face_names = [os.path.splitext(ntpath.basename(file_))[0] for file_ in files]

    known_face_encodings = []
    for file_ in files:
        print(f"[INFO] Traitement de {file_}")
        
        image, method = load_image_properly(file_)
        if image is None:
            print(f"[ERROR] Impossible de charger {file_}: {method}")
            continue
            
        print(f"[INFO] Image chargée avec {method} - Shape: {image.shape}, Type: {image.dtype}")
        
        try:
            encodings = encode_face(image)[0]
            if len(encodings) == 0:
                print(f"[WARNING] Aucun visage trouvé dans {file_}")
                continue
            face_encoded = encodings[0]
            known_face_encodings.append(face_encoded)
            print(f"[INFO] ✓ Visage encodé avec succès pour {file_}")
            
        except Exception as e:
            print(f"[ERROR] Erreur d'encodage pour {file_}: {e}")
            continue

    if len(known_face_encodings) == 0:
        raise ValueError("[ERROR] Aucun visage valide trouvé dans les images fournies.")

    print(f'[INFO] {len(known_face_encodings)} visage(s) importé(s) avec succès')
    print('[INFO] Starting Webcam...')
    video_capture = cv2.VideoCapture(0)
    print('[INFO] Webcam well started')
    print('[INFO] Detecting... (Appuyez sur "q" pour quitter)')
    
    while True:
        ret, frame = video_capture.read()
        if not ret:
            continue
        easy_face_reco(frame, known_face_encodings, known_face_names)
        cv2.imshow('Easy Facial Recognition App', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    print('[INFO] Stopping System')
    video_capture.release()
    cv2.destroyAllWindows()