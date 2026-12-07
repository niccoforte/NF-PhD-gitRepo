# p3 CFRP Project Status

The current analysis workflow is single-camera 2D DIC for the CFRP coupon
experiments. The research vault holds the experimental protocol and sample
decisions.

- `DIC/run_dic.py` performs masked Pyvale correlation and calculates strain for
  selected frames. The pinned pilot environment is separate from the main PhD
  Python environment.
- The Oxford setup pilot is recorded in the ignored
  `samples/oxford-261111-dic/README.md` when available in the local checkout.
  It supports workflow checks. Quantitative interpretation requires imaging
  calibration, a defensible time link to force, and a qualifying test.
- The earlier icing model is parked under `misc/Icing-Mitigation/` and remains
  provisional.
