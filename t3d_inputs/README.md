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

Use the pinned commits below rather than the latest branch tips. The archived revisions identify the original run records; the reproduction pins also include changes committed after paper submission. They are not claims that those later commits were checked out for the original runs.

| Case | Archived T3D revision | Reproduction status |
| --- | --- | --- |
| `initial_ai_gx` | [`292b63e`](https://bitbucket.org/rmc256/t3d/commits/292b63e4df73847a5d8a35abd4083c6e217ae3e3) | AI-GX v2. The archived log records the base revision, but the exact local diff and surrogate ensemble hash are not verified. |
| `optimized_ai_gx` | [`901483673`](https://bitbucket.org/rmc256/t3d/commits/901483673995bd88ad0c3206025583a60b039533) (`ml`) | Matches the archived T3D checkout. The surrogate ensemble hash is not recorded here. |
| `optimized_nonlinear_gx` | [`bb52a4ef6`](https://bitbucket.org/rmc256/t3d/commits/bb52a4ef6569e042c3d249d081f048f52439b093) (`ml` lineage) | Use the merged T3D reproduction pin below for the per-radius `npol` writes. See the GX branch, base commit, and patch below. |

### T3D and DESC reproduction pins

- **T3D (merged):** [Bitbucket PR #1](https://bitbucket.org/rmc256/t3d/pull-requests/1) merged into `rmc256/t3d:ml` at [`f0e4ab5`](https://bitbucket.org/rmc256/t3d/commits/f0e4ab5f602207deaacb744bcaadbd155c02cf90). This commit includes the nonlinear GX per-radius `npol` write verified against the archived decks. It also includes the later DESC-native AI-GX field-line geometry and cache, the NetCDF integer dtype fix, and packaging changes. The final AI-GX implementation does not depend on `gx_geometry`. No further T3D PR is needed for this patch.
- **DESC (merged in fork):** Pin [`rmchurch/DESC:ti-opt` at `1cdfb95`](https://github.com/rmchurch/DESC/commit/1cdfb95fa9d6303953365a86456f69e7e73f4901) for the arc-length endpoint fix. [DESC PR #2](https://github.com/rmchurch/DESC/pull/2) merged that fix on top of [`b6153701d`](https://github.com/rmchurch/DESC/commit/b6153701dd7a9077787ba7b6a3632d979bcf613b), the base identified in the replay environment. No new DESC commit or fork is needed for this fix. The exact DESC revision for each original run was not independently verified.
### GX for the nonlinear Figure 11 run

- **Repository and branch:** [`gyrokinetics/gx`, `next`](https://bitbucket.org/gyrokinetics/gx/branch/next)
- **Base commit:** [`01196cfcd122743b062e3879fed63f5a82986655`](https://bitbucket.org/gyrokinetics/gx/commits/01196cfcd122743b062e3879fed63f5a82986655)

Check out that exact commit and apply the recovered Perlmutter checkout diff below. The DESC change replaces `compute_theta_coords` with `map_coordinates` for the `theta_PEST` to `theta` conversion, preserving the tolerance and iteration limit. The Makefile updates the recommended Perlmutter modules for CUDA 13.2 and drops the `nvToolsExt` link flag. This is the recovered two-file diff against the published base; the exact historical executable was not independently verified. The separate `heat_flux.py` plotting edit is not needed for the transport calculation.

```diff
diff --git a/Makefiles/Makefile.perlmutter b/Makefiles/Makefile.perlmutter
index 67460741..ac30f243 100644
--- a/Makefiles/Makefile.perlmutter
+++ b/Makefiles/Makefile.perlmutter
@@ -4,10 +4,10 @@
 # add and uncomment the following in your .bashrc (or equivalent, depending on preferred shell; for csh, need to use setenv instead of export, etc):
 #
 # export GK_SYSTEM=perlmutter
-# module load PrgEnv-gnu/8.5.0
-# module load nvidia-mixed/24.5
-# module load cudatoolkit/12.4
-# module load cray-mpich/8.1.28
+# module load PrgEnv-gnu/8.7.0
+# module load nvidia-mixed/26.5
+# module load cudatoolkit/13.2
+# module load cray-mpich/9.1.0
 # module load nccl
 # module load cray-hdf5-parallel
 # module load cray-netcdf-hdf5parallel
@@ -40,7 +40,7 @@ NVHPC_ROOT = ${NVIDIA_PATH}
 # NCCL_HOME is defined by nccl module
 NCCL_ROOT = ${NCCL_HOME}
 CUDA_INC = -I ${NVHPC_ROOT}/math_libs/${CUDA_VERSION}/include -I ${NCCL_ROOT}/include
-CUDA_LIB = -L ${NVHPC_ROOT}/math_libs/${CUDA_VERSION}/lib64 -lcufft_static -lcublas -lcusolver -lgomp -lcutensor -L ${NCCL_ROOT}/lib -lnccl -L ${NVHPC_ROOT}/cuda/lib64 -lcudart -lculibos -lnvToolsExt
+CUDA_LIB = -L ${NVHPC_ROOT}/math_libs/${CUDA_VERSION}/lib64 -lcufft_static -lcublas -lcusolver -lgomp -lcutensor -L ${NCCL_ROOT}/lib -lnccl -L ${NVHPC_ROOT}/cuda/lib64 -lcudart -lculibos
 
 # paths to gsl 
 # GSL_ROOT is defined by gsl module
@@ -70,4 +70,3 @@ else
 endif
 
 GS2_PATH = /global/homes/n/nmandell/gs2
-
diff --git a/geometry_modules/desc/gx_desc_geo.py b/geometry_modules/desc/gx_desc_geo.py
index 061f8489..46fa05f6 100644
--- a/geometry_modules/desc/gx_desc_geo.py
+++ b/geometry_modules/desc/gx_desc_geo.py
@@ -131,7 +131,13 @@ thetas = iotas/np.abs(iotas)*alpha*np.ones(len(zeta)) + iota*zeta
 
 rhoa = rho*np.ones(len(zeta))
 c = np.vstack([rhoa,thetas,zeta]).T
-coords = eq.compute_theta_coords(c,tol=1e-10,maxiter=50)
+coords = eq.map_coordinates(
+    c,
+    inbasis=("rho", "theta_PEST", "zeta"),
+    outbasis=("rho", "theta", "zeta"),
+    tol=1e-10,
+    maxiter=50,
+)
 grid = Grid(coords)
 
 data = eq.compute(flux_tube_keys,grid=grid)
@@ -226,4 +232,3 @@ for i in range(len(uniform_zgrid)):
 f.close()
 
 
-
```

## Original SHA-256

| File under `figure11/` | SHA-256 before path substitutions |
| --- | --- |
| `initial_ai_gx/ti_optimization.in` | `7c87b9d9e24cde404028c978897bc6bd72f9fa594adad7340c91e3d3e16d12b5` |
| `initial_ai_gx/gx_template.in` | `9ec93da3f50e130e5e6cac0156928552979253f3cea2cc359eb6aca75a73c936` |
| `optimized_ai_gx/ti_optimization.in` | `31e4e72d965909e49106a238086d64a998ce8f8042347a61d67468eebdddc871` |
| `optimized_ai_gx/gx_template.in` | `9ec93da3f50e130e5e6cac0156928552979253f3cea2cc359eb6aca75a73c936` |
| `optimized_nonlinear_gx/ti_optimization.in` | `8cfe15cb8a4e7ed1f74f6a9f15d43a1970f545bda4c4c64d909fb132626553b4` |
| `optimized_nonlinear_gx/gx_template.in` | `d79982b61d7a23c8800ece61b1eccf1db7bb28abc524ad7fe26b364a0629ab22` |
