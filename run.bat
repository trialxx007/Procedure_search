@echo off
echo Build de l'image Docker...
docker build -t assistant-procedures .

echo.
echo Lancement du conteneur...
docker rm -f assistant-procedures >nul 2>&1
docker run -d -p 8501:8501 --env-file .env -v "./my_procedures:/app/my_procedures" -v "./procedure_index:/app/procedure_index" --name assistant-procedures assistant-procedures

echo.
echo ✅ Serveur lance sur http://localhost:8501
pause