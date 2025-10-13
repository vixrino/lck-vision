# lck-vision

Analyse de games LCK (League of Legends) à partir de la vidéo du stream, avec OpenCV.

Les games pro ne sont pas sur l'API publique de Riot, donc l'idée c'est de récupérer les positions des joueurs directement depuis la minimap du broadcast.

## Avancement

- [x] lecture de la vidéo
- [x] coordonnées de la minimap et des portraits sur l'overlay LCK
- [x] détection des champions sur la minimap (template matching avec les portraits)
- [x] tracking sur une vidéo entière -> CSV
- [ ] heatmaps
- [ ] teamfights

## Utilisation

```bash
pip install -r requirements.txt
python -m lckvision track data/game.mp4 --ref 600 -o output/tracks.csv
python -m lckvision frame data/game.mp4 900 --ref 600
```
