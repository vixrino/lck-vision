# lck-vision

Analyse de games LCK (League of Legends) à partir de la vidéo du stream, avec de la computer vision (OpenCV).

Les games pro ne sont pas dispo sur l'API publique de Riot, donc si on veut des stats de position (heatmaps, pathing du jungler, teamfights...) il faut les sortir directement de la vidéo. C'est ce que fait ce projet : il lit la minimap du broadcast LCK image par image et retrouve où est chaque joueur.

Testé sur **T1 vs Gen.G, game 1, LCK 2025 (W10D3)**, VOD YouTube en 720p.

![layout](docs/img/layout.jpg)

## Comment ça marche

### 1. Le layout du broadcast

Le broadcast LCK a toujours le même overlay, donc j'ai juste noté les coordonnées de la minimap (en jaune) et des portraits des 10 joueurs (bleu / rouge) pour une vidéo en 1280x720. Pour une autre résolution les rectangles sont mis à l'échelle (`Layout.scaled`).

### 2. Les portraits = les templates

Au lieu d'entraîner un modèle pour reconnaître ~170 champions, je prends les portraits affichés sur les côtés de l'écran à un instant où tout le monde est vivant. Ça donne directement les 10 bonnes images, dans l'ordre top / jungle / mid / adc / support.

![portraits](docs/img/portraits.png)

### 3. Template matching sur la minimap

Chaque portrait est réduit à la taille d'une icône de minimap (11 à 15 px, on teste plusieurs tailles) avec un masque circulaire, puis on fait un `cv2.matchTemplate` (`TM_CCOEFF_NORMED`) sur la minimap.

Problèmes rencontrés :
- les icônes collées au bord de la minimap n'étaient pas trouvées → padding de la minimap avant le matching
- deux joueurs pouvaient être détectés au même endroit → on assigne les joueurs du meilleur score au moins bon, et une position prise n'est plus dispo pour les suivants
- des faux positifs sur des zones vides de la carte → voir étape 4


## Utilisation

```bash
pip install -r requirements.txt
python -m lckvision track data/game.mp4 --ref 600 -o output/tracks.csv
python -m lckvision frame data/game.mp4 900 --ref 600
```
