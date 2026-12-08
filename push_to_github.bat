@echo off
setlocal
cd /d "%~dp0"

echo ====================================================================
echo   STEP 1: Copying 12.6 MB Pre-Trained Serverless Bundle...
echo ====================================================================
if not exist "artifacts_lite" mkdir "artifacts_lite"
xcopy /Y /Q "e:\System_External\resume_sources\cinemind_artifacts\artifacts_lite\*" "artifacts_lite\"

if not exist "artifacts_lite\catalog_slim.json.gz" (
    echo [ERROR] Could not find artifacts_lite bundle! Running exporter...
    python -m ml.export_vercel_bundle
    xcopy /Y /Q "e:\System_External\resume_sources\cinemind_artifacts\artifacts_lite\*" "artifacts_lite\"
)

echo.
echo ====================================================================
echo   STEP 2: Initializing Git Repository ^& Committing Project...
echo ====================================================================
if not exist ".git" (
    git init
    git branch -M main
)

git add .
git status --short
git commit -m "Build CineMind full-stack hybrid AI movie recommender (Vercel ready)"

echo.
echo ====================================================================
echo   STEP 3: Creating ^& Pushing to GitHub via GitHub CLI (gh)...
echo ====================================================================
gh auth status >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo You are not logged into GitHub CLI yet. Logging in now...
    gh auth login
)

set REPO_NAME=cinemind-movie-recommender
set /p USER_REPO="Enter new GitHub repo name (press Enter for '%REPO_NAME%'): "
if not "%USER_REPO%"=="" set REPO_NAME=%USER_REPO%

git remote remove origin >nul 2>&1
gh repo create "%REPO_NAME%" --public --source=. --remote=origin --push

if %ERRORLEVEL% EQU 0 (
    echo.
    echo ====================================================================
    echo   SUCCESS! Repo pushed to GitHub!
    echo   NEXT STEP FOR VERCEL:
    echo   1. Go to https://vercel.com/new
    echo   2. Click "Import" next to "%REPO_NAME%"
    echo   3. Open "Environment Variables" and add:
    echo        Name : TMDB_API_KEY
    echo        Value: (your TMDB API key from .env)
    echo   4. Click "Deploy" — your live URL will be ready in ~45 seconds!
    echo ====================================================================
) else (
    echo.
    echo [NOTE] If the repo already exists on your GitHub, run:
    echo   git remote add origin https://github.com/BhattManav7/%REPO_NAME%.git
    echo   git push -u origin main
)

pause
