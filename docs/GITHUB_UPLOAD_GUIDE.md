# How to Upload This Project to GitHub

## Option 1: GitHub Web UI (Easiest — No Git Required)
1. Go to https://github.com and sign in.
2. Click **+** (top right) → **New repository**.
3. Name it `netflix-movie-visualization`, choose **Public**, and click **Create repository**.
4. Click **uploading an existing file**.
5. Drag and drop all folders/files from `netflix-movie-visualization/` (`data`, `notebooks`, `src`, `models`, `dashboard`, `charts`, `screenshots`, `docs`, `README.md`, `requirements.txt`, `LICENSE`, `.gitignore`).
6. Enter commit message `Initial commit: Netflix movie visualization project` and click **Commit changes**.

> Tip: For nested folders on GitHub Web, drag the whole top-level folders together or use Option 2/3 below so folder hierarchy stays intact.

## Option 2: Git CLI
Install Git from https://git-scm.com/downloads, then open PowerShell inside the project folder:

```powershell
cd C:\Users\sibiy\.gemini\antigravity\scratch\netflix-movie-visualization
git init
git branch -M main
git add .
git commit -m "Initial commit: Netflix movie visualization, analysis, ML & dashboard"
git remote add origin https://github.com/<YOUR-USERNAME>/netflix-movie-visualization.git
git push -u origin main
```

## Option 3: GitHub Desktop
1. Open GitHub Desktop and sign in.
2. Go to **File → Add local repository** and select the project folder.
3. Click **Create a repository**, commit all files, and click **Publish repository**.

## Bonus: Host the Live Dashboard on GitHub Pages
1. In your GitHub repo, open **Settings → Pages**.
2. Set Source to **Deploy from a branch** → `main` → `/ (root)` and save.
3. Your interactive dashboard will be live at:
   `https://<YOUR-USERNAME>.github.io/netflix-movie-visualization/dashboard/netflix_dashboard.html`
