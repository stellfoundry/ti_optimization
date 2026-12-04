# T3D paper inputs

`figure11/` contains the T3D deck and GX template for each curve in the paper’s ion-temperature comparison. Run T3D from the corresponding case directory so it finds `gx_template.in` and keeps generated outputs separate.

| Case | Archived source | Required geometry |
| --- | --- | --- |
| `initial_ai_gx` | `phase0_v2_initial`, selected as the baseline NetCDF by the publication plotting script | Archived initial DESC equilibrium, named `initial.h5` |
| `optimized_ai_gx` | `pass_critical_gradient_t3d/g019_r006_final`, the archived Work-Codex prediction exported to the publication CSV | Final DESC equilibrium for `g019_r006`, named `final.h5` |
| `optimized_nonlinear_gx` | `g019_r006_full_gx_tadd800`, selected as the nonlinear NetCDF by the publication plotting script | The same `g019_r006` final DESC equilibrium, named `final.h5` |

Only site-specific paths and trailing whitespace have been changed, including paths in two commented-out restart examples. Supply the matching T3D/GX builds, companion equilibria, and (for AI-GX) the trained surrogate ensemble and any ranking CSV referenced by the deck. These prerequisites and simulation outputs are not included. In the nonlinear case, T3D replaces the GX template geometry with the DESC equilibrium from the T3D deck.

The nonlinear template specifies `ntheta=96`, `nx=ny=64`, `nhermite=8`, `nlaguerre=4`, and a periodic parallel boundary. A T3D-generated GX input in the archived run has the same settings.

## Figure 11 software provenance

The table records the revisions evidenced by the archived runs, not the current tips of the branches. A commit marked **dirty** identifies the checked-out base, not the exact source that ran.

| Case | T3D repository and revision | Transport backend |
| --- | --- | --- |
| `initial_ai_gx` | [`rmc256/t3d`](https://bitbucket.org/rmc256/t3d), [`292b63e4df73847a5d8a35abd4083c6e217ae3e3`](https://bitbucket.org/rmc256/t3d/commits/292b63e4df73847a5d8a35abd4083c6e217ae3e3), **dirty**. The historical branch and exact local diff are not verified. | AI-GX v2 surrogate; the exact ensemble revision or checkpoint hash is not recorded here. |
| `optimized_ai_gx` | [`rmc256/t3d`](https://bitbucket.org/rmc256/t3d), `ml`, [`901483673995bd88ad0c3206025583a60b039533`](https://bitbucket.org/rmc256/t3d/commits/901483673995bd88ad0c3206025583a60b039533), **clean** in the archived run log. | AI-GX surrogate; the exact ensemble revision or checkpoint hash is not recorded here. |
| `optimized_nonlinear_gx` | [`rmc256/t3d`](https://bitbucket.org/rmc256/t3d), `ml` lineage, [`bb52a4ef6569e042c3d249d081f048f52439b093`](https://bitbucket.org/rmc256/t3d/commits/bb52a4ef6569e042c3d249d081f048f52439b093), **dirty**. | [`gyrokinetics/gx`](https://github.com/gyrokinetics/gx), `next`, [`01196cfcd122743b062e3879fed63f5a82986655`](https://github.com/gyrokinetics/gx/commit/01196cfcd122743b062e3879fed63f5a82986655), logged as `01196cfc-dirty`. The complete historical GX diff is not verified. |

### Geometry and reproducibility patches

- **T3D:** The archived nonlinear GX input decks contain radius-dependent `npol`; the clean `bb52a4ef6` base alone does not write those values. [T3D PR #1](https://bitbucket.org/rmc256/t3d/pull-requests/1) preserves the per-radius write and the later DESC-native AI-GX geometry and cache. It merged `repro/ti-transport-exact` into `ml` at `f0e4ab5`. This is a later reproducibility revision, not the revision recorded by any Figure 11 run.
- **DESC:** The inspected replay environments used the [`rmchurch/DESC` fork at `b6153701dd7a9077787ba7b6a3632d979bcf613b`](https://github.com/rmchurch/DESC/commit/b6153701dd7a9077787ba7b6a3632d979bcf613b). The identified arc-length endpoint fix is published on [`ti-opt` at `1cdfb95fa9d6303953365a86456f69e7e73f4901`](https://github.com/rmchurch/DESC/tree/1cdfb95fa9d6303953365a86456f69e7e73f4901). The latter pins the patch, not an independently verified DESC revision for each historical run. The matching `initial.h5` and `final.h5` equilibria are still required.
- **GX:** The base commit above does not include local changes from the nonlinear run. The inspected worktree includes a Perlmutter build adjustment and a DESC geometry-coordinate update. The complete historical patch and exact executable have not been verified or published with these inputs.

## Original SHA-256

| File under `figure11/` | SHA-256 before path substitutions |
| --- | --- |
| `initial_ai_gx/ti_optimization.in` | `7c87b9d9e24cde404028c978897bc6bd72f9fa594adad7340c91e3d3e16d12b5` |
| `initial_ai_gx/gx_template.in` | `9ec93da3f50e130e5e6cac0156928552979253f3cea2cc359eb6aca75a73c936` |
| `optimized_ai_gx/ti_optimization.in` | `31e4e72d965909e49106a238086d64a998ce8f8042347a61d67468eebdddc871` |
| `optimized_ai_gx/gx_template.in` | `9ec93da3f50e130e5e6cac0156928552979253f3cea2cc359eb6aca75a73c936` |
| `optimized_nonlinear_gx/ti_optimization.in` | `8cfe15cb8a4e7ed1f74f6a9f15d43a1970f545bda4c4c64d909fb132626553b4` |
| `optimized_nonlinear_gx/gx_template.in` | `d79982b61d7a23c8800ece61b1eccf1db7bb28abc524ad7fe26b364a0629ab22` |
