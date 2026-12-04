# T3D paper inputs

`figure11/` contains the T3D deck and GX template for each curve in the paper’s ion-temperature comparison. Run T3D from the corresponding case directory so it finds `gx_template.in` and keeps generated outputs separate.

| Case | Archived source | Required geometry |
| --- | --- | --- |
| `initial_ai_gx` | `phase0_v2_initial`, selected as the baseline NetCDF by the publication plotting script | Archived initial DESC equilibrium, named `initial.h5` |
| `optimized_ai_gx` | `pass_critical_gradient_t3d/g019_r006_final`, the archived Work-Codex prediction exported to the publication CSV | Final DESC equilibrium for `g019_r006`, named `final.h5` |
| `optimized_nonlinear_gx` | `g019_r006_full_gx_tadd800`, selected as the nonlinear NetCDF by the publication plotting script | The same `g019_r006` final DESC equilibrium, named `final.h5` |

Only site-specific paths and trailing whitespace have been changed, including paths in two commented-out restart examples. Supply the matching T3D/GX builds, companion equilibria, and (for AI-GX) the trained surrogate ensemble and any ranking CSV referenced by the deck. These prerequisites and simulation outputs are not included. In the nonlinear case, T3D replaces the GX template geometry with the DESC equilibrium from the T3D deck.

The nonlinear template specifies `ntheta=96`, `nx=ny=64`, `nhermite=8`, `nlaguerre=4`, and a periodic parallel boundary. A T3D-generated GX input in the archived run has the same settings.

## Original SHA-256

| File under `figure11/` | SHA-256 before path substitutions |
| --- | --- |
| `initial_ai_gx/ti_optimization.in` | `7c87b9d9e24cde404028c978897bc6bd72f9fa594adad7340c91e3d3e16d12b5` |
| `initial_ai_gx/gx_template.in` | `9ec93da3f50e130e5e6cac0156928552979253f3cea2cc359eb6aca75a73c936` |
| `optimized_ai_gx/ti_optimization.in` | `31e4e72d965909e49106a238086d64a998ce8f8042347a61d67468eebdddc871` |
| `optimized_ai_gx/gx_template.in` | `9ec93da3f50e130e5e6cac0156928552979253f3cea2cc359eb6aca75a73c936` |
| `optimized_nonlinear_gx/ti_optimization.in` | `8cfe15cb8a4e7ed1f74f6a9f15d43a1970f545bda4c4c64d909fb132626553b4` |
| `optimized_nonlinear_gx/gx_template.in` | `d79982b61d7a23c8800ece61b1eccf1db7bb28abc524ad7fe26b364a0629ab22` |
