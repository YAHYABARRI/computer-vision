# Smart Vehicle Vision

L’application web réunit le studio vidéo, le suivi des véhicules, les événements et les statistiques du projet.
React et Vite servent l’interface. FastAPI exécute le pipeline Python existant et transmet sa progression par SSE.

## Démarrage dans VS Code sous Windows

Ouvrez le dossier du projet dans VS Code. Utilisez deux terminaux PowerShell avec `uv` et Node.js 22.13 ou une version plus récente de Node.js 22, ou Node.js 24.

Le projet utilise Python 3.12. Sous Windows, si le dossier `.venv` n’existe pas, créez-le avec l’interpréteur Python déjà installé avant d’exécuter `uv sync`.

```powershell
py -3.12 -m venv --without-pip .venv
```

Dans le premier terminal, installez les dépendances et démarrez FastAPI à la racine du projet.

```powershell
uv sync --locked
uv run --locked python -m uvicorn backend.api:app --host 127.0.0.1 --port 8000
```

Dans le second terminal, démarrez le frontend.

```powershell
cd frontend
npm ci
npm run dev -- --host 127.0.0.1
```

Ouvrez [Smart Vehicle Vision](http://127.0.0.1:5173). La [documentation interactive de l’API](http://127.0.0.1:8000/docs) est également disponible.

Si l’application s’ouvre et que le bandeau affiche **Serveur connecté**, les deux serveurs tournent déjà. Vous pouvez continuer dans le navigateur.

Si Windows bloque l’exécutable Python du virtualenv, utilisez un interpréteur Python 3.12 déjà installé avec le lanceur `py`.
Cette variante installe les mêmes versions verrouillées dans le dossier local `.runtime-web/locked`.

```powershell
$visionPython = py -3.12 -c "import sys; print(sys.executable)"
$env:UV_PROJECT_ENVIRONMENT = ".venv-web"
uv export --locked --no-dev --no-hashes --format requirements-txt --python "$visionPython" --output-file "$env:TEMP\smart-vehicle-vision-requirements.txt"
uv pip install --python "$visionPython" --target .runtime-web/locked -r "$env:TEMP\smart-vehicle-vision-requirements.txt"
$env:PYTHONPATH = (Resolve-Path .runtime-web/locked).Path
py -3.12 -m uvicorn backend.api:app --host 127.0.0.1 --port 8000
```

Si les dépendances sont déjà installées dans `.runtime-web/locked` et que vous utilisez l’Invite de commandes (`cmd.exe`), relancez le backend depuis la racine du projet avec ces commandes.

```cmd
set "PYTHONPATH=%CD%\.runtime-web\locked"
py -3.12 -m uvicorn backend.api:app --host 127.0.0.1 --port 8000
```

## Analyser une vidéo

1. Dans **Analyse vidéo**, choisissez une vidéo de `data/Videos` ou importez un fichier de 1 Go maximum.
2. Activez les modules souhaités et ajustez le seuil de confiance de YOLO. Pour un premier essai rapide, renseignez une limite d’images dans les réglages avancés.
3. Pour mesurer les franchissements, activez BoT-SORT et choisissez la polyligne préconfigurée ou tracez-en une sur l’aperçu. Les réglages avancés permettent aussi de définir les zones de chaussée et d’enregistrer le diagnostic OpenCV.
4. Après l’encodage H.264, ouvrez la comparaison synchronisée, les événements horodatés ou les exports disponibles dans **Statistiques**.

Les originaux importés et les résultats sont conservés sous `outputs/web/`. La bibliothèque du projet reste dans `data/Videos/`.
Après avoir cloné le projet, ajoutez vos vidéos dans `data/Videos/` pour les afficher dans la bibliothèque, ou importez-les directement depuis l’interface.
Si une source exige une conversion pour le navigateur, le serveur prépare et met en cache une copie de lecture à la première ouverture.
Les traitements utilisent une file locale avec un seul worker. Une analyse interrompue par un redémarrage peut être relancée depuis son historique.

Le nombre de véhicules visibles est calculé image par image. Le pic indique le maximum simultané.
La répartition par catégorie compte des observations, donc un même véhicule peut contribuer sur plusieurs images.
Les IDs BoT-SORT sont distincts à l’intérieur de chaque analyse.
Les événements de franchissement sont mesurés sur une polyligne de référence, indépendamment des marquages automatiques.

Pour vérifier le frontend, lancez `npm run build` et `npm run lint` dans `frontend`.

## V6.1 · Plaques marocaines

Les analyses vidéo peuvent activer **Plaques marocaines** en complément du suivi BoT-SORT.
Installez les poids depuis la racine du projet, puis démarrez le backend.

```powershell
uv run --locked tools/setup_plate_models.py
uv run --locked python -m uvicorn backend.api:app --host 127.0.0.1 --port 8000
```

Le module utilise un détecteur YOLO26n spécialisé dans les plaques et le modèle officiel
arabe PP-OCRv5 de PaddleOCR. OpenCV DNN exécute les deux exports ONNX sur CPU.
Les artefacts sont téléchargés par révision et vérifiés par SHA-256.
[Modèle YOLO26n et licence AGPL-3.0](https://huggingface.co/ishaqinu/yolo26n-license-plate-detection)
[Modèle PaddleOCR et licence Apache-2.0](https://huggingface.co/PaddlePaddle/arabic_PP-OCRv5_mobile_rec_onnx)

Le traitement échantillonne les véhicules suivis, extrait leurs plaques et tente un
redressement, une amélioration du contraste ou une rotation quand la première lecture
est insuffisante. Il prend en charge le format civil d’une ligne avec un groupe de chiffres,
une lettre et un code régional, par exemple `12345 | ب | 17`. Une confirmation exige au
moins deux images concordantes et une majorité d’au moins deux tiers des lectures valides
de la fenêtre récente. Les autres résultats apparaissent comme **Plaque illisible** ou
**Reconnaissance incertaine**.

Dans **Suivi & événements**, la table des plaques affiche l’instant, l’ID, le statut et
les scores YOLO et OCR séparés. Le bouton de lecture ouvre la vidéo annotée au timestamp.
Les scores correspondent respectivement à la détection et à la lecture du modèle.

Par défaut, le numéro de série est masqué dans les résultats et les plaques localisées sont
recouvertes dans la vidéo annotée. L’option **Conserver les plaques complètes** autorise leur
enregistrement dans le JSON et la vidéo de cette analyse. Les crops et les lectures intermédiaires
restent en mémoire pendant l’analyse. Les originaux restent accessibles, et le recouvrement
dépend des détections obtenues à l’écran.

### Évaluation locale

Sur les 261 images annotées du test marocain de Zenodo, YOLO26n localise 248 plaques
avec une IoU d’au moins 0,50. Au seuil de détection de 0,35, cela représente
94,66 % de précision et 95,02 % de rappel.
[Benchmark marocain de localisation](https://doi.org/10.5281/zenodo.17618637)

Sur dix plaques de ce benchmark transcrites manuellement, PaddleOCR n’a renvoyé
aucune immatriculation complète au seuil de confiance de 0,72. Le test sur 75 images
de la vidéo du projet produit quatre plaques illisibles et une lecture incertaine.
Un clip de contrôle de 14 images, construit avec une plaque synthétique, a vérifié
la confirmation sur plusieurs images et l’annotation au sein du même suivi.

Le script d’évaluation accepte des boîtes Pascal VOC ou YOLO et, facultativement,
un CSV UTF-8 avec les colonnes `image` et `plate`. Il affiche des résultats agrégés.

```powershell
uv run --locked -m tools.benchmark_plates chemin/vers/test
uv run --locked -m tools.benchmark_plates chemin/vers/test --transcriptions chemin/vers/labels.csv
```

## Pipeline Python en ligne de commande

La V4 conserve la detection de vehicules YOLO et le tracking BoT-SORT, et
ajoute la detection automatique des marquages routiers reels sur chaque frame.
Elle ne transforme pas un franchissement en infraction.

## Execution

Traitement complet sur la video par defaut :

```powershell
uv run python main.py --no-display
```

Essai court sur une autre video :

```powershell
uv run python main.py `
  --input data/Videos/TwoWayTraffic720p.mp4 `
  --output outputs/twoway_v4.mp4 `
  --markings outputs/twoway_v4_markings.csv `
  --no-display --max-frames 300
```

La detection automatique est activee par defaut. `--no-road-markings` permet
de retrouver le pipeline V3. Le franchissement par rapport a l'ancienne ligne
manuelle reste independant, desactive par defaut en V4, et peut etre reactive
avec `--line-crossing`.

Options V4 utiles :

- `--select-road-roi` : dessiner une ou plusieurs zones de chaussee sur la premiere frame ;
- `--road-roi-config <fichier.json>` : charger une ROI polygonale particuliere ;
- `--road-camera fixed|moving` : choisir le profil de stabilisation temporelle ;
- `--road-temporal-alpha 0.32` : reactivite du lissage (plus grand = plus reactif) ;
- `--road-max-missed 5` : persistance interne en cas de detection perdue ;
- `--road-debug` : afficher et enregistrer la mosaique de diagnostic ;
- `--road-debug-output <video.mp4>` : chemin de la video de diagnostic ;
- `--markings <fichier.csv>` : coordonnees, courbes, types et confiances ;
- `--max-frames N` : limite pratique pour les tests.

Pour une camera fixe inconnue, configurer une fois la chaussee :

```powershell
uv run python main.py --input data/Videos/ma_video.mp4 --select-road-roi --max-frames 1
```

Le fichier est sauvegarde dans `configs/road_roi/ma_video.json` et sera recharge
automatiquement aux executions suivantes. Plusieurs polygones sont possibles
pour une route a deux chaussees : `N` termine le polygone courant, puis `Entree`
valide l'ensemble.

Mode debug sans fenetre :

```powershell
uv run python main.py --road-debug --no-display --max-frames 300
```

## Methode OpenCV

Pour chaque frame, `RoadMarkingDetector` :

1. charge une ROI polygonale propre a la camera fixe, ou utilise un trapeze de secours ;
2. estime les grandes surfaces de chaussee peu saturees ;
3. extrait les marquages blancs et jaunes avec des seuils adaptatifs ;
4. masque les bounding boxes YOLO avec une marge proportionnelle aux vehicules ;
5. combine Canny et `HoughLinesP` ;
6. filtre orientation, position, convergence et support vertical, puis regroupe les segments ;
7. supprime les courbes en double et ajuste une courbe quadratique `x=f(y)` ;
8. analyse toute la sequence spatiale peinture/espace pour produire `continue`,
   `discontinue` ou `indeterminee` ;
9. exige plusieurs observations avant affichage, associe distance, pente et recouvrement,
   puis lisse les coefficients dans le temps.

Couleurs de la video : vert = continu, jaune = discontinu, bleu = indetermine.
Le CSV contient notamment `marking_id`, le type, la confiance, les trois
coefficients polynomiaux et les points echantillonnes en pixels.

## Limites connues

Cette premiere version fonctionne surtout quand la peinture contraste avec la
chaussee. Ombres fortes, lignes effacees, pluie, reflets, mobilier blanc,
travaux, intersections et mouvements brusques peuvent provoquer pertes ou faux
positifs. La classification continu/discontinu devient volontairement
`indeterminee` lorsque le motif visible ne suffit pas.

Sur une camera embarquee, le recalcul par frame et le lissage suivent le
mouvement, mais il n'y a pas encore de compensation geometrique explicite de
l'ego-mouvement. Si les videos difficiles confirment les limites de cette base,
la suite recommandee est un backend de segmentation de voies specialise, avec
un jeu de validation annote propre aux cameras du projet.

## Tests

```powershell
uv run python -m unittest discover -s tests -v
```
