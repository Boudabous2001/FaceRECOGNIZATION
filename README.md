# 🛂 Système de Vérification d'Identité par Passeport

Application de reconnaissance faciale et vérification d'identité basée sur la comparaison entre une photo de passeport et un selfie en direct.

## 🌟 Fonctionnalités

- ✅ Extraction automatique des données MRZ du passeport
- ✅ Reconnaissance faciale avec dlib et deep learning
- ✅ Comparaison faciale avec score de similarité
- ✅ Validation croisée des informations
- ✅ Interface web moderne et intuitive
- ✅ Capture selfie via webcam

## 🚀 Technologies utilisées

- **Backend** : FastAPI, Python 3.11+
- **Vision** : OpenCV, dlib, passporteye
- **Frontend** : HTML5, CSS3, JavaScript vanilla
- **Deep Learning** : dlib face recognition model

## 📋 Prérequis

- Python 3.11 ou supérieur
- Webcam (pour la capture selfie)
- Windows/Linux/macOS

## 🔧 Installation

### 1. Cloner le repository
```bash
git clone https://github.com/Boudabous2001/FaceRECOGNIZATION.git
cd FaceRECOGNIZATION
```

### 2. Créer un environnement virtuel
```bash
python -m venv .venv
```

**Windows :**
```bash
.venv\Scripts\activate
```

**Linux/Mac :**
```bash
source .venv/bin/activate
```

### 3. Installer les dépendances
```bash
pip install -r requirements.txt
```

### 4. Télécharger les modèles dlib

Créez un dossier `pretrained_model/` et téléchargez :

- [shape_predictor_68_face_landmarks.dat](http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2)
- [dlib_face_recognition_resnet_model_v1.dat](http://dlib.net/files/dlib_face_recognition_resnet_model_v1.dat.bz2)

Décompressez les fichiers .bz2 et placez les .dat dans `pretrained_model/`

## 🎮 Utilisation

### Lancer le serveur

```bash
uvicorn main:app --reload
```

L'application sera accessible sur : `http://127.0.0.1:8000`

### Workflow de vérification

1. **Remplir le formulaire** avec les informations personnelles
2. **Upload la photo du passeport** (format image)
3. **Prendre un selfie** via la webcam
4. **Cliquer sur "Vérifier l'Identité"**
5. **Vérifier et corriger** les données extraites si nécessaire
6. **Finaliser** pour obtenir le score final

## 📊 Métriques

- **Similarité faciale** : Score de 0 à 100%
- **Distance euclidienne** : Mesure de la différence entre les encodages faciaux
- **Seuil de correspondance** : 60% (configurable)

## 🏗️ Structure du projet

```
FaceRECOGNIZATION/
├── main.py                 # Backend FastAPI
├── templates/
│   └── index.html         # Frontend interface
├── pretrained_model/      # Modèles dlib (à télécharger)
├── debug_crops/           # Images de debug (auto-généré)
├── requirements.txt       # Dépendances Python
├── .gitignore
└── README.md
```

## 🔒 Sécurité

- Les images ne sont pas stockées de manière permanente
- Traitement en mémoire uniquement
- Pas de base de données (pour la démo)

## 🐛 Dépannage

### Erreur "Modèles non disponibles"
Assurez-vous d'avoir téléchargé et placé les modèles dlib dans `pretrained_model/`

### Erreur webcam
Vérifiez les permissions de la caméra dans votre navigateur

### Erreur de détection de visage
- Utilisez une photo de passeport de bonne qualité
- Évitez les reflets et ombres
- Assurez-vous que le visage est bien visible

## 📝 TODO / Améliorations futures

- [ ] Base de données pour stockage sécurisé
- [ ] API REST complète
- [ ] Support multi-langues
- [ ] Export PDF des résultats
- [ ] Dashboard administrateur
- [ ] Authentification utilisateur
- [ ] Support de multiple types de documents

## 👨‍💻 Auteur

**Elyes Boudabous**
- GitHub: [@Boudabous2001](https://github.com/Boudabous2001)

## 📄 Licence

MIT License - voir le fichier LICENSE pour plus de détails

## 🤝 Contribution

Les contributions sont les bienvenues ! N'hésitez pas à ouvrir une issue ou un pull request.

---

⭐ Si ce projet vous aide, n'hésitez pas à lui donner une étoile !