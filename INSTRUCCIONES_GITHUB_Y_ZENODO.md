# Guía de Publicación en GitHub, GitHub Pages (Simulador Web) y Zenodo

Esta carpeta (`ciencia_abierta/`) está lista para publicarse directamente como repositorio independiente en GitHub y archivarse con DOI en Zenodo.

## 1. Subir a GitHub y activar el Simulador Web (GitHub Pages)
```bash
cd /Users/jorgeandrick/orquestador_ia/03_proyectos/2026_pisa_ocde_trayectorias_ds/ciencia_abierta
git init
git add .
git commit -m "Initial release: PISA-OCDE System Dynamics & LTM v4 Open Science package"
git branch -M main
# Crear repositorio en GitHub (ej. pisa-ocde-ltm-sd) y enlazar:
git remote add origin https://github.com/<TU_USUARIO>/pisa-ocde-ltm-sd.git
git push -u origin main
```
* **Activar Página Web del Simulador:** En GitHub $\rightarrow$ `Settings` $\rightarrow$ `Pages` $\rightarrow$ `Branch: main / (root)` $\rightarrow$ `Save`.
* En 1 minuto el simulador interactivo quedará público en `https://<TU_USUARIO>.github.io/pisa-ocde-ltm-sd/` (sirviendo `index.html`).

## 2. Archivar en Zenodo y obtener el DOI permanente
1. Ir a [zenodo.org](https://zenodo.org) e iniciar sesión con GitHub.
2. En `GitHub` $\rightarrow$ `Settings` (dentro de Zenodo), activar el interruptor del repositorio `pisa-ocde-ltm-sd`.
3. En GitHub, crear un **Release** (`v1.0.0`, título `PISA-OCDE System Dynamics & LTM v4 Replication Package`).
4. Zenodo leerá automáticamente `.zenodo.json` y `CITATION.cff` y generará el **DOI permanente** (ej. `10.5281/zenodo.xxxxxxx`) para pegarlo en la sección *Data and Code Availability* del manuscrito.
