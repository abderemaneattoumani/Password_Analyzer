# Password Analyzer

Combien de temps votre mot de passe tiendrait-il ? Une IA qui a appris sur 14 millions de mots de passe volés essaie de le deviner, dans votre navigateur.

Page : https://abderemaneattoumani.github.io/Password_Analyzer/

## Ce que ça fait

- Pose chaque caractère sur un rouleau et montre son rang dans l'ordre où l'IA l'aurait essayé.
- Estime le nombre d'essais nécessaires, puis le temps, selon la façon dont le site protège ses mots de passe.
- Explique ce qui le rend devinable : mot courant, date, clavier, remplacement prévisible.
- Mesure l'entropie, c'est-à-dire la part de hasard, et explique ce que c'est.
- Donne des recommandations, en calculant avec l'IA ce que chaque changement rapporterait.
- Vérifie, si vous le demandez, s'il est déjà dans une fuite connue (Have I Been Pwned).
- Crée des mots de passe au hasard, avec le générateur sûr du navigateur.

## Vie privée

Le mot de passe ne quitte jamais la page et n'est pas enregistré. Pour la recherche dans les fuites, seuls les cinq premiers caractères de son empreinte SHA-1 partent, et uniquement après un clic. Le bilan téléchargé ne contient pas le mot de passe.

## Les modèles

**Celui qui devine** : une chaîne de Markov d'ordre 3, entraînée sur 14 037 646 mots de passe de la fuite RockYou (2009). Elle a été testée sur 286 483 autres, mis de côté avant l'entraînement : 62,4 % sont trouvés en moins de dix milliards d'essais. L'estimation finale garde le plus petit nombre d'essais entre ce modèle, zxcvbn et le rang dans la fuite.

**Celui qui classe** : un Gradient Boosting sur 14 caractéristiques, entraîné sur 50 000 mots de passe. Il atteint 66,94 % sur cinq niveaux, là où le hasard ferait 20 %. La première version affichait 100 % : les réponses s'étaient glissées dans les données d'entraînement. La fuite a été trouvée et corrigée.

## Limites

Le résultat est une estimation. RockYou date de 2009 et contient surtout des mots de passe anglophones. Un mot de passe solide mais réutilisé sur plusieurs sites reste dangereux.

## Refaire les modèles

`rockyou.txt` n'est pas fourni. Placez-le dans `data/raw/`.

```bash
pip install -r requirements.txt
python src/train_web_model.py data/raw/rockyou.txt     # modèle de Markov
python src/password_features.py                        # caractéristiques
python src/model_trainer.py                            # Gradient Boosting
python src/export_classifier.py models/password_model.pkl
npm test                                               # Node 20 ou plus
```

## Fichiers

- `docs/` : la page, sans aucune ressource extérieure
- `src/` : entraînement et export des modèles, rapport PDF
- `notebooks/` : l'étude d'origine
- `tests/` : contrôle du moteur et du classement

zxcvbn est distribué par Dropbox sous licence MIT. Projet sous licence CC BY-NC 4.0. Abdérémane Attoumani.
