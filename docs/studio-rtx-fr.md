# TurboSlop sur tes deux PC

## Démarrer

Sur une nouvelle installation Windows, décompresse le ZIP dans un dossier court, par exemple `D:\TurboSlop-RTX`. Lance `install.bat`, puis `run.bat`. Les fichiers des modèles se téléchargent au premier clic sur **Install**. Le ZIP de cette branche conserve son propre canal de mise à jour.

| Bouton | Carte de génération | Image vers texte | FastWan en mode Auto |
|---|---|---|---|
| Auto | Sélection automatique | Réglage automatique | Selon la carte et les fichiers présents |
| 3060 + 1080 | RTX 3060 12 Go | GTX 1080 ou 1080 Ti si disponible | Q8 en priorité |
| 2080 Ti | RTX 2080 Ti 11 Go | RTX 2080 Ti | Q6 en priorité |

Le bouton est mémorisé. Si tu déplaces le dossier sur un autre PC, l’application recherche les cartes par leur nom. Elle revient sur Auto si la RTX choisie manque. Les mémoires des deux cartes restent séparées. Fermer un rendu 3D en cours peut libérer de la mémoire avant une génération.

## Préparer une planche

1. Dans **Studio → Image**, choisis **Flux.2 Klein 4B** pour les recherches rapides. Un autre modèle déjà installé peut être proposé à l’ouverture.
2. Décris la scène dans **Art direction**. Si tu ajoutes une image, décris la modification souhaitée. Dans **Look**, choisis par exemple **Architectural photo**, **Clay render** ou **Mid-century poster**. **As written** garde ta consigne telle quelle.
3. Choisis **Draft** et **4 variations + proof sheet**. Lance **Create images**. La planche PNG regroupe quatre propositions et leurs seeds. Les originaux restent séparés dans `outputs`.
4. Clique sur une proposition. **Reuse seed** reprend sa graine aléatoire. **Edit selection** l’utilise comme référence. Pour les réglages fins du modèle, ouvre **Images**.

## Animer et monter

1. Clique sur **Animate selection** ou sur **Animate in Studio** depuis **Gallery**. Tu peux aussi partir d’un texte seul dans **Studio → Video**.
2. Dans **Movement**, indique le mouvement du sujet et les éléments qui doivent rester fixes. Les options de caméra complètent le texte. Le modèle interprète ces indications librement.
3. Commence en **Draft**, sur **2 s**. Vérifie le cadrage, surtout si tu changes d’orientation. La première image est recadrée au centre. En **Final**, les formats sont 832 × 480, 480 × 832 et 640 × 640.
4. Coche **PNG sequence for After Effects** si tu veux retravailler le plan. Lance **Render shot**. Décompresse le ZIP, importe la première image en séquence PNG et règle son interprétation à **16 images/s**. La première image est incluse, soit 33, 49 ou 81 images selon la durée. Le MP4 est muet.
5. Pour les options vidéo avancées de MiniMax H3, ouvre **Tools & 3D**. FastWan utilise toujours sd.cpp. En cas de moteur trop ancien, ferme TurboSlop et lance `update.bat --engine` depuis son dossier.

Le pack FastWan complet occupe environ 12 à 13 Go sur disque. Ses variantes Q6 et Q8 partagent l’encodeur et le décodeur. Le mode Auto réutilise un pack complet déjà vérifié. Chaque rendu enregistre ses paramètres dans un fichier JSON à côté de la vidéo.

## Comparer les réglages sur ton PC

Dans **System → Settings**, lance **Measure on my machine** avec un modèle image installé. Le test compare les temps sur le même sujet. L’application attend ton clic sur **Apply recommended profile** pour appliquer le résultat. Tu peux revenir aux réglages automatiques avec le sélecteur en haut de la fenêtre.
