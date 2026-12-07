# p3 CFRP Agent Context

Use `PROJECT_STATUS.md` for the current repository workflow. The CFRP project
status and experimental records in the research vault govern experimental
interpretation.

- Keep the numbered original camera images and Instron exports in their
  research data store. Write derived results to a separate output directory.
- Use the dedicated `.venv-pyvale` and the runner under `DIC/` for Pyvale.
  Preserve the NumPy pin in the main PhD Python environment.
- Define the measured face and reference frame, crop to the gauge section, and
  exclude holes, grips and tab edges. Record subset size, spacing, correlation
  criteria, valid coverage, strain window and strain definition. Keep pixel
  axes explicit until calibration and specimen axes are established.
- Check strain sensitivity, unloaded-frame variation, and potential out-of-plane
  motion before using a pilot map quantitatively. Use a documented timing
  relationship before attaching per-frame Instron loads. Grip/adhesive failure
  makes a run a setup diagnostic for the specimen-strength study.
- Keep run-specific settings and reports in the ignored sample folder. Do not
  stage raw images, Instron records, or derived experimental fields.

The provisional icing study was moved to `misc/Icing-Mitigation/A1_IcingModels.py`.
It uses Abaqus CAE modules, accepts positional arguments, and can write and
submit jobs. Verify paths and build-versus-submit behaviour before executing it.
