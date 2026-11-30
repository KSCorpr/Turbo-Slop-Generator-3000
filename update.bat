@echo off
setlocal DisableDelayedExpansion
REM ===========================================================================
REM  LE bouton de mise a jour. Il n'y en a plus qu'un, et il fait les CINQ
REM  etapes, dans l'ordre :
REM
REM    1. le CODE de l'application, depuis GitHub ;
REM    2. le MENAGE (fichiers obsoletes & residus) : supprime le code retire,
REM       les caches/temporaires morts et les dossiers vides, puis chiffre les
REM       anciens poids remplaces, modeles/add-ons orphelins et telechargements
REM       incomplets et DEMANDE avant de les supprimer ;
REM    3. le MOTEUR sd.cpp (images et video), remis au niveau du code ;
REM    4. le MOTEUR 3D trellis.cpp — le binaire seul, et seulement s'il est
REM       deja installe (les ~16 Go de modeles 3D ne sont PAS retelecharges).
REM    5. les MODELES installes : verifie les empreintes publiees sur Hugging
REM       Face et affiche les mises a jour disponibles, sans remplacer les poids.
REM
REM  Le code ne touche pas a vos donnees ; l'etape moteur met bin\ a jour
REM  en gardant l'ancien moteur pour rollback.
REM
REM    update.bat                   tout, dans l'ordre
REM    update.bat --clean           nettoyage des fichiers obsoletes (demande avant purge)
REM    update.bat --purge           nettoyage complet des fichiers obsoletes sans demander
REM    update.bat --engine          le moteur sd.cpp seul
REM    update.bat --trellis         le moteur 3D seul
REM    update.bat --models          verifier les modeles installes seulement
REM    update.bat --code            le code seul
REM    update.bat --check           dit ce que le code changerait, n'ecrit rien
REM    update.bat --rollback        annule la derniere mise a jour du code
REM
REM  Git : met a jour la branche actuelle par fast-forward, sans changer de branche.
REM  ZIP : telecharge le canal defini dans config\update-channel.json (main par defaut).
REM  Le code local qui bloque Git est sauvegarde automatiquement avant la mise a jour.
REM
REM  FERMEZ l'application avant de lancer ce script (un fichier ouvert ne peut
REM  pas etre remplace sous Windows).
REM ===========================================================================
cd /d "%~dp0"
set "APP_CACHE=%~dp0.cache"
set "APP_TMP=%~dp0tmp"
set "UV_CACHE_DIR=%APP_CACHE%\uv"
set "UV_PYTHON_INSTALL_DIR=%~dp0runtime\uv-python"
set "PIP_CACHE_DIR=%APP_CACHE%\pip"
set "HF_HOME=%APP_CACHE%\huggingface"
set "HF_HUB_CACHE=%APP_CACHE%\huggingface\hub"
set "HUGGINGFACE_HUB_CACHE=%APP_CACHE%\huggingface\hub"
set "HF_DATASETS_CACHE=%APP_CACHE%\huggingface\datasets"
set "TORCH_HOME=%APP_CACHE%\torch"
set "TRITON_CACHE_DIR=%APP_CACHE%\triton"
set "TORCHINDUCTOR_CACHE_DIR=%APP_CACHE%\torchinductor"
set "CUDA_CACHE_PATH=%APP_CACHE%\nv"
set "XDG_CACHE_HOME=%APP_CACHE%\xdg"
set "MPLCONFIGDIR=%APP_CACHE%\matplotlib"
set "NUMBA_CACHE_DIR=%APP_CACHE%\numba"
set "GRADIO_TEMP_DIR=%APP_TMP%\gradio"
set "TEMP=%APP_CACHE%\tmp"
set "TMP=%APP_CACHE%\tmp"
set "TMPDIR=%APP_CACHE%\tmp"
for %%d in ("%APP_CACHE%" "%UV_PYTHON_INSTALL_DIR%" "%GRADIO_TEMP_DIR%" "%TEMP%") do if not exist "%%~d" mkdir "%%~d" >nul 2>&1
set "PY=%~dp0python\python.exe"
if not exist "%PY%" if exist "%~dp0.venv\Scripts\python.exe" set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" if exist "%~dp0venv\Scripts\python.exe" set "PY=%~dp0venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"

REM Le bloc est charge avant Python : la mise a jour peut remplacer ce .bat
REM pendant son execution sans casser les commandes de fin.
setlocal EnableDelayedExpansion
(
    "!PY!" scripts\update_app.py %*
    set "UPDATE_RESULT=!ERRORLEVEL!"
    echo.
    if not "!UPDATE_RESULT!"=="0" echo La mise a jour a ete interrompue. Consultez le message ci-dessus.
    pause
    exit /b !UPDATE_RESULT!
)
