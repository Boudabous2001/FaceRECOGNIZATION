"""
Système d'apprentissage ML pour corrections OCR
- Apprend des erreurs fréquentes (I→1, S→5, etc.)
- S'améliore avec chaque passeport
- Base de données des patterns
"""

import json
import re
from typing import Dict, List, Tuple, Optional
from collections import defaultdict
from datetime import datetime
import logging


class OCRLearningSystem:
    """
    Système d'apprentissage pour corrections OCR
    """
    
    def __init__(self, db_path: str = "ocr_learning.json"):
        self.logger = logging.getLogger(__name__)
        self.db_path = db_path
        
        # Règles de base (patterns connus)
        self.base_rules = {
            # Chiffres confondus avec lettres
            'I': '1',    # I majuscule → 1
            'l': '1',    # l minuscule → 1
            'O': '0',    # O majuscule → 0
            'o': '0',    # o minuscule → 0
            'S': '5',    # S → 5
            'Z': '2',    # Z → 2
            'B': '8',    # B → 8
            
            # Lettres confondues avec chiffres
            '1': 'I',    # 1 → I (pour lettres)
            '0': 'O',    # 0 → O (pour lettres)
            '5': 'S',    # 5 → S (pour lettres)
            '8': 'B',    # 8 → B (pour lettres)
            '4': 'A',    # 4 → A (pour lettres)
            
            # Confusions fréquentes
            'F': 'H',    # F → H (sexe)
            'D': '0',    # D → 0
            '6': 'G',    # 6 → G
        }
        
        # Charger la base de données
        self.learned_patterns = self.load_database()
        
        # Statistiques d'utilisation
        self.correction_stats = defaultdict(int)
    
    def load_database(self) -> Dict:
        """Charge la base de données des patterns appris"""
        try:
            with open(self.db_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                self.logger.info(f"✅ Base de données chargée : {len(data.get('patterns', {}))} patterns")
                return data.get('patterns', {})
        except FileNotFoundError:
            self.logger.info("📝 Nouvelle base de données créée")
            return {}
        except Exception as e:
            self.logger.warning(f"⚠️ Erreur chargement DB : {e}")
            return {}
    
    def save_database(self):
        """Sauvegarde la base de données"""
        try:
            import builtins
            data = {
                'patterns': self.learned_patterns,
                'stats': dict(self.correction_stats),
                'last_update': datetime.now().isoformat()
            }
            with builtins.open(self.db_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            self.logger.info("💾 Base de données sauvegardée")
        except Exception as e:
            self.logger.error(f"❌ Erreur sauvegarde DB : {e}")
    
    def correct_passport_number(self, ocr_number: str, country: str) -> str:
        """
        Corrige le numéro de passeport selon le pays
        """
        if not ocr_number:
            return ocr_number
        
        corrected = ocr_number.upper()
        
        # Appliquer règles par pays
        if country == "TUN":
            # Tunisie : X####### (1 lettre + 7 chiffres)
            corrected = self._correct_tunisian(corrected)
        
        elif country == "FRA":
            # France : ##XX##### (2 chiffres + 2 lettres + 5 chiffres)
            corrected = self._correct_french(corrected)
        
        elif country == "DZA":
            # Algérie : ######### (9 chiffres)
            corrected = self._correct_algerian(corrected)
        
        elif country == "MAR":
            # Maroc : XX###### (2 lettres + 6 chiffres)
            corrected = self._correct_moroccan(corrected)
        
        # Appliquer patterns appris
        corrected = self._apply_learned_patterns(corrected, country)
        
        # Logger si correction
        if corrected != ocr_number:
            self.logger.info(f"🔧 Correction : {ocr_number} → {corrected}")
            self.correction_stats[f"{ocr_number}→{corrected}"] += 1
        
        return corrected
    
    def _correct_tunisian(self, num: str) -> str:
        """Correction passeport tunisien : X#######"""
        if len(num) < 8:
            return num
        
        corrected = list(num[:8])
        
        # Position 0 : LETTRE OBLIGATOIRE (jamais un chiffre !)
        if corrected[0].isdigit():
            # Corrections intelligentes basées sur la ressemblance
            digit_to_letter = {
                '1': 'I',  # 1 ressemble à I
                '0': 'O',  # 0 ressemble à O
                '5': 'S',  # 5 ressemble à S
                '8': 'B',  # 8 ressemble à B
                '6': 'G',  # 6 ressemble à G
                '2': 'Z',  # 2 ressemble à Z
                '7': 'T',  # 7 ressemble à T
                '3': 'E',  # 3 ressemble à E
                '4': 'A',  # 4 ressemble à A
                '9': 'P',  # 9 ressemble à P
            }
            corrected[0] = digit_to_letter.get(corrected[0], 'I')
            self.logger.info(f"🔧 TUN Position 0: {num[0]} → {corrected[0]} (doit être lettre)")
        
        # Positions 1-7 : CHIFFRES OBLIGATOIRES
        for i in range(1, 8):
            if i < len(corrected) and corrected[i].isalpha():
                letter_to_digit = {
                    'I': '1', 'i': '1', 'l': '1',
                    'O': '0', 'o': '0', 'Q': '0',
                    'S': '5', 's': '5',
                    'Z': '2', 'z': '2',
                    'B': '8', 'b': '8',
                    'G': '6', 'g': '6',
                    'T': '7', 't': '7',
                    'A': '4', 'a': '4',
                }
                if corrected[i].upper() in letter_to_digit:
                    old = corrected[i]
                    corrected[i] = letter_to_digit[corrected[i].upper()]
                    self.logger.info(f"🔧 TUN Position {i}: {old} → {corrected[i]} (doit être chiffre)")
        
        result = ''.join(corrected)
        
        # Validation finale : doit être 1 lettre + 7 chiffres
        if len(result) == 8 and result[0].isalpha() and result[1:].isdigit():
            return result
        else:
            self.logger.warning(f"⚠️ Format TUN invalide : {result}")
            return num  # Retourner original si format invalide
    
    def _correct_french(self, num: str) -> str:
        """Correction passeport français : ##XX#####"""
        if len(num) < 9:
            return num
        
        corrected = list(num[:9])
        
        # Positions 0-1 : CHIFFRES
        for i in [0, 1]:
            if i < len(corrected) and corrected[i].isalpha():
                if corrected[i] in ['O', 'o']:
                    corrected[i] = '0'
                elif corrected[i] in ['I', 'l']:
                    corrected[i] = '1'
                elif corrected[i] == 'S':
                    corrected[i] = '5'
                elif corrected[i] == 'Z':
                    corrected[i] = '2'
        
        # Positions 2-3 : LETTRES
        for i in [2, 3]:
            if i < len(corrected) and corrected[i].isdigit():
                if corrected[i] in ['0', 'O']:
                    corrected[i] = 'O'
                elif corrected[i] in ['1', 'I']:
                    corrected[i] = 'I'
                elif corrected[i] in ['4', '9']:
                    corrected[i] = 'A'
                elif corrected[i] == '5':
                    corrected[i] = 'S'
                elif corrected[i] == '8':
                    corrected[i] = 'B'
        
        # Positions 4-8 : CHIFFRES
        for i in range(4, 9):
            if i < len(corrected) and corrected[i].isalpha():
                if corrected[i] in ['O', 'o']:
                    corrected[i] = '0'
                elif corrected[i] in ['I', 'l']:
                    corrected[i] = '1'
                elif corrected[i] == 'S':
                    corrected[i] = '5'
        
        return ''.join(corrected)
    
    def _correct_algerian(self, num: str) -> str:
        """Correction passeport algérien : #########"""
        if len(num) < 9:
            return num
        
        corrected = list(num[:9])
        
        # Tout doit être chiffres
        for i in range(9):
            if i < len(corrected) and corrected[i].isalpha():
                if corrected[i] in ['O', 'o']:
                    corrected[i] = '0'
                elif corrected[i] in ['I', 'l']:
                    corrected[i] = '1'
                elif corrected[i] == 'S':
                    corrected[i] = '5'
                elif corrected[i] == 'Z':
                    corrected[i] = '2'
                elif corrected[i] == 'B':
                    corrected[i] = '8'
        
        return ''.join(corrected)
    
    def _correct_moroccan(self, num: str) -> str:
        """Correction passeport marocain : XX######"""
        if len(num) < 8:
            return num
        
        corrected = list(num[:8])
        
        # Positions 0-1 : LETTRES
        for i in [0, 1]:
            if i < len(corrected) and corrected[i].isdigit():
                if corrected[i] in ['0', 'O']:
                    corrected[i] = 'O'
                elif corrected[i] in ['1', 'I']:
                    corrected[i] = 'I'
                elif corrected[i] == '5':
                    corrected[i] = 'S'
        
        # Positions 2-7 : CHIFFRES
        for i in range(2, 8):
            if i < len(corrected) and corrected[i].isalpha():
                if corrected[i] in ['O', 'o']:
                    corrected[i] = '0'
                elif corrected[i] in ['I', 'l']:
                    corrected[i] = '1'
                elif corrected[i] == 'S':
                    corrected[i] = '5'
        
        return ''.join(corrected)
    
    def _apply_learned_patterns(self, num: str, country: str) -> str:
        """Applique les patterns appris de la base de données"""
        key = f"{country}:{num}"
        
        if key in self.learned_patterns:
            learned = self.learned_patterns[key]['corrected']
            confidence = self.learned_patterns[key]['confidence']
            
            if confidence > 0.7:  # Confiance > 70%
                self.logger.info(f"🧠 Pattern appris : {num} → {learned} ({confidence:.0%})")
                return learned
        
        return num
    
    def learn_correction(self, ocr_number: str, correct_number: str, country: str):
        """
        Apprend une correction (quand l'utilisateur corrige manuellement)
        """
        if ocr_number == correct_number:
            return  # Pas de correction
        
        key = f"{country}:{ocr_number}"
        
        if key not in self.learned_patterns:
            self.learned_patterns[key] = {
                'corrected': correct_number,
                'confidence': 0.5,
                'occurrences': 1,
                'last_seen': datetime.now().isoformat()
            }
        else:
            # Renforcer la confiance
            pattern = self.learned_patterns[key]
            pattern['occurrences'] += 1
            pattern['confidence'] = min(1.0, pattern['confidence'] + 0.1)
            pattern['last_seen'] = datetime.now().isoformat()
        
        self.logger.info(f"📚 Apprentissage : {ocr_number} → {correct_number} (confiance: {self.learned_patterns[key]['confidence']:.0%})")
        
        # Sauvegarder périodiquement
        if len(self.learned_patterns) % 10 == 0:
            self.save_database()
    
    def correct_name(self, ocr_name: str) -> str:
        """Corrige un nom (enlève chiffres parasites et patterns répétés)"""
        if not ocr_name:
            return ocr_name
        
        original = ocr_name
        
        # Enlever chiffres
        corrected = re.sub(r'\d', '', ocr_name)
        
        # Enlever caractères spéciaux sauf espaces et tirets
        corrected = re.sub(r'[^A-ZÀ-Ÿa-zà-ÿ\s\-]', '', corrected)
        
        # Nettoyer patterns répétés (ex: "KKKKKKK" ou "SSS")
        # Réduire répétitions de 3+ caractères à 1 seul
        corrected = re.sub(r'([A-Z])\1{2,}', r'\1', corrected)
        
        # Nettoyer mots courts parasites (< 3 lettres entre espaces)
        words = corrected.split()
        cleaned_words = []
        for word in words:
            # Garder si :
            # - Longueur >= 3, OU
            # - Fait partie des mots courts valides
            if len(word) >= 3 or word.upper() in ['DE', 'DU', 'EL', 'AL', 'BEN']:
                cleaned_words.append(word)
        
        corrected = ' '.join(cleaned_words)
        
        # Nettoyer espaces multiples
        corrected = ' '.join(corrected.split())
        
        result = corrected.strip()
        
        if result != original:
            self.logger.info(f"🔧 Nom: {original} → {result}")
        
        return result
    
    def correct_date(self, ocr_date: str) -> str:
        """Corrige une date (format JJ/MM/AAAA)"""
        if not ocr_date:
            return ocr_date
        
        # Remplacer lettres par chiffres
        corrected = ocr_date
        replacements = {
            'O': '0', 'o': '0',
            'I': '1', 'l': '1',
            'Z': '2',
            'S': '5',
            'G': '6',
            'B': '8'
        }
        
        for old, new in replacements.items():
            corrected = corrected.replace(old, new)
        
        return corrected
    
    def correct_gender(self, ocr_gender: str) -> str:
        """Corrige le sexe (H/F)"""
        if not ocr_gender:
            return "H"
        
        ocr_upper = ocr_gender.upper()
        
        # Corrections fréquentes
        if ocr_upper in ['M', 'H', 'MALE', 'HOMME']:
            return 'H'
        elif ocr_upper in ['F', 'FEMALE', 'FEMME', 'W']:
            return 'F'
        
        # Confusions OCR
        if ocr_upper == '1' or ocr_upper == 'I':
            return 'H'  # Plus fréquent
        
        return 'H'  # Par défaut
    
    def get_statistics(self) -> Dict:
        """Retourne les statistiques d'apprentissage"""
        return {
            'learned_patterns': len(self.learned_patterns),
            'corrections_applied': sum(self.correction_stats.values()),
            'top_corrections': sorted(
                self.correction_stats.items(),
                key=lambda x: x[1],
                reverse=True
            )[:10]
        }
    
    def __del__(self):
        """Sauvegarde à la destruction"""
        try:
            self.save_database()
        except:
            pass