# Synthèse vocale de Bobi.Studio

*[English version](README.en.md)*

Synthèse vocale optionnelle pour l'identification vocale de la [console audio](https://github.com/bob-integration/bobistudio-plugin-audio_console) : une tranche ou un bus annonce son nom en boucle.
Sous-module de [bobi.studio](https://github.com/bob-integration/bobistudio), monté sur `services/tts/`.

## Ce que ça fait

- **Rien n'est installé par défaut.** Le bouton « Installer » de son onglet des Réglages crée un
  environnement à part et télécharge le modèle Kokoro-82M (Apache-2.0), vérifié par empreinte : environ
  370 Mo, sur le contrôleur seulement. « Désinstaller » efface tout.
- Voix française et anglaise.
- La synthèse tourne dans un sous-processus en priorité basse, et chaque annonce est gardée en cache.

En haute disponibilité, le contrôleur de secours a besoin de sa propre installation.

## Licence

GNU GPL v3 ou ultérieure — voir `LICENSE`.
