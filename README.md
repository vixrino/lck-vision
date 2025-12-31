# lck-vision

Analyse de games LCK (League of Legends) à partir de la vidéo du stream, avec de la computer vision (OpenCV).

Les games pro ne sont pas dispo sur l'API publique de Riot, donc si on veut des stats de position (heatmaps, pathing du jungler, teamfights...) il faut les sortir directement de la vidéo. C'est ce que fait ce projet : il lit la minimap du broadcast LCK image par image et retrouve où est chaque joueur.

Testé sur **T1 vs Gen.G, game 1, LCK 2025 (saison régulière)**, VOD YouTube en 720p.

![tracking](docs/img/tracking.gif)

*40 secondes autour du fight au dragon (16:45), accéléré x4. Bleu = T1, rouge = Gen.G.*

## Comment ça marche

### 1. Le layout du broadcast

Le broadcast LCK a toujours le même overlay, donc j'ai juste noté les coordonnées de la minimap (en jaune) et des portraits des 10 joueurs (bleu / rouge) pour une vidéo en 1280x720. Pour une autre résolution les rectangles sont mis à l'échelle (`Layout.scaled`), il faut juste que la vidéo soit en 16:9.

![layout](docs/img/layout.jpg)

### 2. Les portraits = les templates de départ

Au lieu d'entraîner un modèle pour reconnaître ~170 champions, je prends les portraits affichés sur les côtés de l'écran à un instant où tout le monde est vivant. Ça donne directement les 10 bonnes images, dans l'ordre top / jungle / mid / adc / support.

![portraits](docs/img/portraits.png)

(les chiffres en bas à gauche c'est le niveau, ils restent dans le template mais ça gêne pas trop)

### 3. Template matching sur la minimap

Chaque portrait est réduit à la taille d'une icône de minimap (11 à 13 px, on teste plusieurs tailles) avec un masque rond, puis on fait un `cv2.matchTemplate` (`TM_CCOEFF_NORMED`) sur la minimap.

Problèmes rencontrés :
- les icônes collées au bord de la minimap n'étaient pas trouvées → padding de la minimap avant le matching
- deux joueurs pouvaient être détectés au même endroit → on assigne les joueurs du meilleur score au moins bon, et une position prise n'est plus dispo pour les suivants
- au début mon masque rond était trop petit (rayon - 2 px), sur une icône de 11 px ça ne comparait que ~30 pixels et ça matchait n'importe quoi sur le terrain. Avec le cercle entier c'est beaucoup mieux
- des faux positifs sur des zones vides de la carte → voir étape 4
- c'était lent (~9 min pour une game), les 10 `matchTemplate` sont maintenant lancés en parallèle avec un `ThreadPoolExecutor` (OpenCV relâche le GIL)

### 4. Une minimap "propre" avec la médiane

Si on prend la médiane de la minimap sur toute la game (une image toutes les 15 s), les champions disparaissent parce qu'ils bougent tout le temps, et il reste juste la carte. À gauche une frame, à droite la médiane :

![clean minimap](docs/img/clean_minimap.jpg)

Ensuite, un champion ne peut être que là où la frame est différente de ce fond. Ça enlève une bonne partie des faux positifs.

### 5. Apprendre les vraies icônes de la minimap

Le portrait du HUD et l'icône de la minimap ne sont pas la même image (skin, flou, l'anneau de couleur autour...). Pour Keria le score tournait autour de 0.66, donc juste au dessus du seuil, et en regardant les détections une sur deux était sur du terrain vide.

Du coup il y a un premier passage rapide (1 frame toutes les 10 s) avec les portraits, je garde les 40 détections les plus sûres de chaque joueur et je fais la médiane des patchs de 15x15 px autour. Ça donne l'icône telle qu'elle est vraiment affichée sur la minimap, avec l'anneau. En haut les portraits, en bas les icônes apprises :

![icons](docs/img/icons.png)

```bash
python -m lckvision icons data/game.mp4 --ref 600   # -> output/icons.png
```

Avec ces icônes les scores sont beaucoup plus tranchés : les vraies détections sont au dessus de 0.8 et les fausses entre 0.55 et 0.7, donc j'ai pu monter le seuil à 0.72.

### 6. Le rectangle de la caméra

Le rectangle blanc de la caméra passe souvent sur les icônes et fait baisser le score. Je l'enlève avant le matching : les pixels blancs qui forment une ligne d'au moins 15 px (ouverture morphologique horizontale et verticale) sont effacés avec `cv2.inpaint`. Au début j'enlevais tous les pixels blancs mais ça effaçait aussi des morceaux des icônes.

Résultat sur deux frames (cercles bleus = T1, rouges = Gen.G) :

![detection](docs/img/detection.jpg)

Toujours pas parfait : à droite le cercle "adc" rouge au centre est sur une ward, et le mid bleu à gauche est collé à la base, je ne suis pas sûr que ce soit juste.

### 7. Tracking

- on prend 1 frame par seconde
- les frames qui ne sont pas en jeu (draft, replays, plans de la salle) sont ignorées en regardant la quantité de "lane" (beige) et de murs (noir) dans la minimap
- quand les icônes se superposent (teamfights) les joueurs s'échangeaient souvent d'une seconde à l'autre, donc on donne un petit bonus (+0.1) au score près de la position de la seconde d'avant
- un joueur qu'on suivait déjà est gardé avec un seuil plus bas (0.62 au lieu de 0.72) s'il est à moins de 12 px de sa position précédente. Ça garde les icônes à moitié cachées pendant les fights sans relâcher le seuil partout
- tout est sauvegardé dans un CSV : `t, game_time, team, role, x, y, score`
- au moment du `report`, les positions aberrantes sont enlevées avec une médiane glissante (5 détections par joueur), puis les trous de 3 s max sont remplis par interpolation linéaire

### Est-ce que ça marche ?

Avant je mesurais la qualité en regardant si un joueur était toujours au même endroit une seconde avant ou après, et j'avais 95 %. Mais ça ne voit pas un faux positif qui reste collé à un endroit vide de la carte, et c'était justement le problème de Keria. Donc cette fois j'ai vérifié à la main des détections tirées au hasard (icône apprise à côté du patch détecté) :

| version | détections / frame | correctes à l'oeil |
|---|---|---|
| portraits, seuil 0.62 | 8.8 | 27 à 33 sur 48 (~60 %) |
| icônes apprises + caméra enlevée | 7.0 | 51 à 55 sur 60 (~88 %) |

Il y a moins de détections par frame mais plus de bonnes : à peu près 6.2 vraies détections par frame contre 5.3 avant. Les erreurs qui restent c'est surtout l'icône de Doran (très sombre) qui matche sur des murs.

Sur la game de test (1720 frames en jeu) : ~40 s pour apprendre les icônes et ~50 s pour le tracking sur mon Mac.

## Résultats

### Heatmaps par joueur

Bleu = T1 (Doran, Oner, Faker, Gumayusi, Keria), rouge = Gen.G (Kiin, Canyon, Chovy, Ruler, Duro).

![heatmaps](docs/img/heatmaps_players.png)

On voit bien les rôles : Kiin en top lane, les deux mids au centre, Canyon dans sa jungle. Doran a une grosse tache en bas à droite : j'ai cru à une erreur mais en regardant la VOD vers 18 min les deux toplaners sont vraiment descendus bot (côté dragon). Keria n'est vu que 19 % du temps (souvent caché sous l'icône de Gumayusi ou d'un autre), donc sa heatmap est à prendre avec des pincettes.

### Heatmaps par équipe et par phase de jeu

![teams](docs/img/heatmaps_teams.png)

Découpé en 3 phases (0-14 min, 14-25 min, après 25 min) :

![phases](docs/img/heatmaps_phases.png)

Pendant la phase de lane c'est assez symétrique. Après 25 min, Gen.G joue surtout dans la jungle de T1 côté top, et T1 reste plutôt de son côté de la rivière.

### Pathing des junglers

Le début de la game, de 1:30 (apparition des camps) à 3:30. Oner (bleu) commence en bas de sa jungle et remonte vers le top, Canyon (rouge) fait pareil de son côté.

![jungle](docs/img/jungle_paths.png)

### Présence des junglers près des lanes

Pour chaque seconde des 14 premières minutes, je regarde si le jungler est à moins de 12 % de la carte d'une lane (hors bases) :

![jungle presence](docs/img/jungle_presence.png)

Les deux junglers sont surtout autour de la mid, mais la mid passe au milieu des deux jungles donc c'est un peu gonflé. Oner est un peu plus souvent côté bot que Canyon.

### Temps passé par zone

La carte est découpée en zones simples (bases, lanes, rivière, jungles) avec des règles sur x et y, voir `zones.py`.

![zones](docs/img/zones.png)

Les zones sont assez grossières : la "mid" c'est toute la diagonale, donc après la phase de lane beaucoup de monde finit dedans (les deux ADC ~30 %). Les junglers passent 54 % du temps dans leur propre jungle.

### Stats par joueur

Dans `output/report/players.csv` (et `summary.json`) :
- `seen` : % des frames où le joueur est détecté
- `distance` : distance parcourue en % de la largeur de la carte par minute (les sauts de plus de 6 % en 1 s comme les recall sont ignorés)
- `enemy_half` : % du temps dans la moitié de la carte de l'autre équipe
- `teammate` : distance moyenne au coéquipier le plus proche (en % de la carte)

| joueur | seen | distance | enemy_half | teammate |
|---|---|---|---|---|
| Doran (top) | 75 | 98.6 | 14 | 35.3 |
| Oner (jungle) | 69 | 110.5 | 8 | 22.8 |
| Faker (mid) | 69 | 101.6 | 8 | 27.2 |
| Gumayusi (adc) | 78 | 108.5 | 17 | 28.4 |
| Keria (support) | 19 | 103.3 | 31 | 24.8 |
| Kiin (top) | 76 | 101.0 | 58 | 38.5 |
| Canyon (jungle) | 68 | 109.6 | 23 | 19.0 |
| Chovy (mid) | 88 | 97.3 | 56 | 27.5 |
| Ruler (adc) | 83 | 111.6 | 45 | 19.6 |
| Duro (support) | 89 | 122.4 | 46 | 19.8 |

Le plus visible c'est `enemy_half` : les laners de Gen.G passent environ la moitié de la game dans la moitié de T1, ceux de T1 moins de 20 % chez Gen.G. Les toplaners sont les plus isolés (~35-40 % de la carte du coéquipier le plus proche), logique.

### Teamfights

Un fight = au moins 4 joueurs dans un rayon de 12% de la minimap, avec au moins 2 joueurs de chaque équipe. Les détections espacées de moins de 6 s sont regroupées et je garde seulement les fights d'au moins 4 s. La zone est celle du moment où il y a le plus de joueurs.

![fights](docs/img/fights.png)

| début | durée (s) | joueurs vus | zone |
|---|---|---|---|
| 05:05 | 7 | 4 | river |
| 14:08 | 6 | 4 | river |
| 16:48 | 4 | 5 | red jungle |
| 18:24 | 5 | 4 | river |
| 20:53 | 4 | 5 | blue jungle |
| 26:41 | 4 | 6 | river |

J'ai vérifié chaque fight dans la VOD : 05:05 c'est une escarmouche bot avec les junglers, 16:48 le fight au dragon (qui finit dans la jungle de Gen.G à côté de la fosse), 26:41 un fight dans la jungle de T1 côté top. Avec l'ancienne version j'avais 8 fights, mais une partie venait de faux positifs, et le fight du dragon était trouvé plus long (16 s). Les fights restent sous-estimés en durée parce que pendant les gros fights les icônes se superposent.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Il faut une VOD LCK en local (je l'ai téléchargée avec `yt-dlp`, elle n'est pas dans le repo).

## Utilisation

```bash
# 1. minimap propre (médiane), sauvegardée dans output/minimap.png
python -m lckvision background data/game.mp4

# 2. icônes de la minimap : --ref = un moment où les 10 portraits sont visibles
python -m lckvision icons data/game.mp4 --ref 600

# 3. tracking : --game-start = moment de la vidéo où le timer est à 0:00
python -m lckvision track data/game.mp4 --game-start 339

# 4. graphes, stats et summary.json dans output/report
python -m lckvision report output/raw.csv

# vérifier la détection sur une frame
python -m lckvision frame data/game.mp4 900
```

Les images du README :

```bash
PYTHONPATH=. python scripts/make_figures.py data/game.mp4 600 docs/img 900 1200
PYTHONPATH=. python scripts/make_gif.py data/game.mp4 output/raw.csv 1325 1365 docs/img/tracking.gif
```

Les graphes viennent de la commande `report`.

## Tests

```bash
pytest
```

Les tests utilisent des fausses minimaps générées (pas besoin de la vidéo).

## Limites

- ça ne marche que sur l'overlay LCK 2025, si l'overlay change il faut refaire `layout.py`
- dans les gros teamfights les icônes se superposent et il manque souvent des joueurs, surtout les supports
- les portraits changent quand un joueur est mort (gris), donc il faut bien choisir `--ref`
- les icônes sombres (Doran) matchent encore parfois sur les murs
- les icônes sont apprises pour une game, il faut relancer `icons` pour chaque vidéo
- pas de détection des kills / objectifs, il faudrait de l'OCR sur le scoreboard

## TODO

- [ ] OCR du timer pour trouver `--game-start` tout seul
- [ ] lire les kills et l'or dans le scoreboard
- [ ] comparer plusieurs games d'une même équipe
- [ ] essayer un petit CNN à la place du template matching

## Structure

```
lckvision/
  layout.py      coordonnées de l'overlay LCK
  video.py       lecture des frames
  portraits.py   extraction des portraits
  minimap.py     détection des champions sur la minimap
  icons.py       icônes apprises sur la minimap
  background.py  minimap propre (médiane)
  tracker.py     tracking sur toute la vidéo + lissage + interpolation
  zones.py       découpage de la carte
  stats.py       stats par joueur, présence des junglers
  fights.py      détection des teamfights
  report.py      graphes
  draw.py        dessin des détections
  cli.py
tests/
scripts/
docs/img/
```
