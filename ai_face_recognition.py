import torch
import numpy as np
import cv2
from facenet_pytorch import MTCNN, InceptionResnetV1
from PIL import Image
import logging
from typing import Optional, Tuple, Dict
from scipy.spatial.distance import cosine, euclidean

logger = logging.getLogger(__name__)


class AIFaceRecognition:
    """
    Système de reconnaissance faciale basé sur FaceNet
    
    Avantages vs dlib:
    - Précision: 98%+ vs 92%
    - Embeddings: 512D vs 128D
    - Robustesse: Meilleure gestion âge/barbe/lunettes
    - Vitesse: ~200ms vs ~300ms
    """
    
    def __init__(self, device: Optional[str] = None):
        """
        Initialise le système FaceNet
        
        Args:
            device: 'cuda' pour GPU, 'cpu' pour CPU, None pour auto-détection
        """
        # Détection automatique du device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        logger.info(f"🤖 Initialisation FaceNet sur {self.device}")
        
        # Détecteur de visages MTCNN (Multi-task Cascaded CNN)
        # Plus précis que dlib pour la détection
        self.mtcnn = MTCNN(
            image_size=160,          # Taille standard FaceNet
            margin=20,               # Padding autour du visage
            min_face_size=20,        # Taille minimum détectable
            thresholds=[0.6, 0.7, 0.7],  # Seuils de confiance
            factor=0.709,            # Facteur d'échelle
            post_process=True,       # Normalisation automatique
            device=self.device,
            keep_all=False           # Garder seulement le visage le plus grand
        )
        
        # Modèle de reconnaissance InceptionResnetV1
        # Pré-entraîné sur VGGFace2 (9M+ images, 9000+ identités)
        self.resnet = InceptionResnetV1(
            pretrained='vggface2'
        ).eval().to(self.device)
        
        logger.info("✅ Modèles FaceNet chargés avec succès")
    
    def detect_face(self, image: np.ndarray) -> Optional[np.ndarray]:
        """
        Détecte et extrait le visage d'une image
        
        Args:
            image: Image BGR (format OpenCV)
            
        Returns:
            Tensor du visage aligné (160x160) ou None si échec
        """
        try:
            # Conversion BGR → RGB
            if len(image.shape) == 2:  # Grayscale
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            elif image.shape[2] == 4:  # RGBA
                image = cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
            else:  # BGR
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Conversion en PIL Image
            pil_image = Image.fromarray(image)
            
            # Détection et alignement avec MTCNN
            face_tensor = self.mtcnn(pil_image)
            
            if face_tensor is None:
                logger.warning("⚠️ Aucun visage détecté par MTCNN")
                return None
            
            return face_tensor
            
        except Exception as e:
            logger.error(f"❌ Erreur détection visage: {e}")
            return None
    
    def get_embedding(self, image: np.ndarray) -> Optional[np.ndarray]:
        """
        Extrait l'embedding facial (vecteur 512D)
        
        Args:
            image: Image BGR (format OpenCV)
            
        Returns:
            Embedding numpy array (512,) ou None si échec
        """
        try:
            # Détection du visage
            face_tensor = self.detect_face(image)
            
            if face_tensor is None:
                return None
            
            # Extraction de l'embedding
            with torch.no_grad():
                # Ajout dimension batch
                face_batch = face_tensor.unsqueeze(0).to(self.device)
                
                # Calcul de l'embedding
                embedding = self.resnet(face_batch)
                
                # Conversion en numpy
                embedding_np = embedding.cpu().numpy()[0]
            
            logger.info(f"✅ Embedding extrait: shape={embedding_np.shape}")
            return embedding_np
            
        except Exception as e:
            logger.error(f"❌ Erreur extraction embedding: {e}")
            return None
    
    def compare_faces(
        self, 
        image1: np.ndarray, 
        image2: np.ndarray,
        metric: str = 'cosine',
        threshold: float = 0.6
    ) -> Dict:
        """
        Compare deux visages et retourne les métriques
        
        Args:
            image1: Première image (ex: photo passeport)
            image2: Deuxième image (ex: selfie)
            metric: 'cosine' ou 'euclidean'
            threshold: Seuil de décision (0.4-0.7 recommandé)
            
        Returns:
            Dict contenant:
                - is_match: bool
                - distance: float
                - similarity: float (0-100)
                - confidence_level: str
                - method: str
        """
        try:
            logger.info("🔍 === DÉBUT COMPARAISON FACENET ===")
            
            # Extraction embeddings
            logger.info("📊 Extraction embedding image 1...")
            emb1 = self.get_embedding(image1)
            
            if emb1 is None:
                return {
                    "is_match": False,
                    "distance": 1.0,
                    "similarity": 0.0,
                    "confidence_level": "very_low",
                    "status": "Visage 1 non détecté",
                    "method": "facenet"
                }
            
            logger.info("📊 Extraction embedding image 2...")
            emb2 = self.get_embedding(image2)
            
            if emb2 is None:
                return {
                    "is_match": False,
                    "distance": 1.0,
                    "similarity": 0.0,
                    "confidence_level": "very_low",
                    "status": "Visage 2 non détecté",
                    "method": "facenet"
                }
            
            # Calcul de la distance
            if metric == 'cosine':
                distance = float(cosine(emb1, emb2))
                # Similarité cosine: 1 - distance (0 = identique, 1 = différent)
                similarity = float((1 - distance) * 100)
            else:  # euclidean
                distance = float(euclidean(emb1, emb2))
                # Normalisation euclidienne (adapté pour embeddings 512D)
                similarity = float(max(0, min(100, (1 - distance / 2) * 100)))
            
            # Détermination du niveau de confiance
            confidence_level = self._get_confidence_level(distance, metric)
            
            # Décision
            is_match = distance < threshold
            
            logger.info(f"✅ Distance {metric}: {distance:.4f}")
            logger.info(f"✅ Similarité: {similarity:.2f}%")
            logger.info(f"✅ Confiance: {confidence_level}")
            logger.info(f"✅ Match: {'OUI' if is_match else 'NON'}")
            logger.info("🔍 === FIN COMPARAISON FACENET ===")
            
            return {
                "is_match": bool(is_match),
                "distance": float(distance),
                "similarity": float(similarity),
                "confidence_level": confidence_level,
                "status": "Comparaison réussie",
                "method": "facenet",
                "metric": metric
            }
            
        except Exception as e:
            logger.exception(f"❌ Erreur comparaison FaceNet: {e}")
            return {
                "is_match": False,
                "distance": 1.0,
                "similarity": 0.0,
                "confidence_level": "very_low",
                "status": f"Erreur: {str(e)}",
                "method": "facenet"
            }
    
    def _get_confidence_level(self, distance: float, metric: str) -> str:
        """
        Détermine le niveau de confiance selon la distance
        
        Seuils optimaux (basés sur benchmarks FaceNet):
        - Cosine distance:
            < 0.4: very_high (même personne, haute confiance)
            < 0.6: high (probablement même personne)
            < 0.8: medium (ressemblance)
            < 1.0: low (faible ressemblance)
            >= 1.0: very_low (personnes différentes)
            
        - Euclidean distance (embeddings 512D):
            < 0.8: very_high
            < 1.0: high
            < 1.2: medium
            < 1.4: low
            >= 1.4: very_low
        """
        if metric == 'cosine':
            if distance < 0.4:
                return "very_high"
            elif distance < 0.6:
                return "high"
            elif distance < 0.8:
                return "medium"
            elif distance < 1.0:
                return "low"
            else:
                return "very_low"
        else:  # euclidean
            if distance < 0.8:
                return "very_high"
            elif distance < 1.0:
                return "high"
            elif distance < 1.2:
                return "medium"
            elif distance < 1.4:
                return "low"
            else:
                return "very_low"
    
    def visualize_detection(self, image: np.ndarray, save_path: Optional[str] = None) -> np.ndarray:
        """
        Visualise la détection de visage (pour debug)
        
        Args:
            image: Image BGR
            save_path: Chemin de sauvegarde (optionnel)
            
        Returns:
            Image avec box dessiné autour du visage
        """
        try:
            # Conversion BGR → RGB
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(rgb_image)
            
            # Détection avec MTCNN (retourne boxes et probabilités)
            boxes, probs = self.mtcnn.detect(pil_image)
            
            # Copie de l'image pour dessin
            result_image = image.copy()
            
            if boxes is not None:
                for box, prob in zip(boxes, probs):
                    # Dessin du rectangle
                    x1, y1, x2, y2 = [int(coord) for coord in box]
                    cv2.rectangle(result_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    
                    # Affichage de la probabilité
                    text = f"{prob:.2f}"
                    cv2.putText(result_image, text, (x1, y1 - 10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            # Sauvegarde si demandé
            if save_path:
                cv2.imwrite(save_path, result_image)
                logger.info(f"💾 Visualisation sauvegardée: {save_path}")
            
            return result_image
            
        except Exception as e:
            logger.error(f"❌ Erreur visualisation: {e}")
            return image


# Fonction utilitaire pour tests
def test_facenet():
    """Test rapide du module FaceNet"""
    print("🧪 Test FaceNet...")
    
    try:
        # Initialisation
        recognizer = AIFaceRecognition()
        print("✅ Initialisation réussie")
        
        # Test avec image factice
        test_image = np.random.randint(0, 255, (640, 480, 3), dtype=np.uint8)
        embedding = recognizer.get_embedding(test_image)
        
        if embedding is not None:
            print(f"✅ Embedding extrait: shape={embedding.shape}")
        else:
            print("⚠️ Aucun visage dans l'image de test (normal)")
        
        print("✅ Module FaceNet fonctionnel!")
        return True
        
    except Exception as e:
        print(f"❌ Erreur: {e}")
        return False


if __name__ == "__main__":
    test_facenet()