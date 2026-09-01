@echo off
echo ==========================================
echo  REBUILD de l'image Docker (dependencies)
echo ==========================================
docker build -t assistant-procedures .

echo.
echo Lancement du conteneur...
docker rm -f assistant-procedures >nul 2>&1
docker run -d -p 8501:8501 -e TZ=Indian/Antananarivo --env-file .env.docker -v "./my_procedures:/app/my_procedures" -v "./procedure_index:/app/procedure_index" -v "./procedure_search:/app/procedure_search" --name assistant-procedures assistant-procedures

echo.
echo ✅ Serveur lancé sur http://localhost:8501
pause