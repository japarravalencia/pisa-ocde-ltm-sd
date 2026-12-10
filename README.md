# Open Science Replication Package: PISA Multi-Country System Dynamics & LTM v4

* **Project:** Cross-National PISA Learning Trajectories and Educational Policy Regimes (2012–2035)
* **Author:** Jorge Andrick Parra Valencia, Ph.D. (ORCID: `0000-0002-2060-6419`)
* **License:** CC-BY-4.0 (data & documentation) / MIT (simulation code)

## Contents
1. `simulador_pisa_ltm.html`: Zero-dependency interactive browser simulator preloaded with all 74 calibrated PISA systems and LTM v4 loop dominance diagnostics.
2. `codigo/`:
   - `generar_colab_pisa_ocde.py` (with `--auto-test` unit verification)
   - `PISA_OCDE_Trayectorias_Colab_HPC.ipynb` (Google Colab HPC v4 LTM notebook)
3. `datos/`:
   - Input panels (`insumos_colab_pisa_ocde.zip`)
   - Verified v4 LTM outputs (`tabla1`–`tabla8` and 4 figures at 300 DPI)
4. `../manuscrito/`:
   - `manuscript_full.pdf`, `manuscript_blind.pdf`, `POLICY_BRIEF_PISA_OCDE_LTM.md`, and `JOURNAL_SELECTION_AND_FIT.md`.

## Reproducibility
1. Run `python3 codigo/generar_colab_pisa_ocde.py --auto-test` to verify notebook integrity.
2. Execute `codigo/PISA_OCDE_Trayectorias_Colab_HPC.ipynb` in Google Colab with `datos/insumos_colab_pisa_ocde.zip`.
3. Open `simulador_pisa_ltm.html` in any web browser for interactive counterfactual exploration.
