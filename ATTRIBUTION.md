# Attribution & Upstream Software Provenance

## Upstream QUDA

All baseline Krylov solvers (`QUDA EO-CG`, `QUDA EO-BiCGStab`), classical adaptive multigrid (`QUDA-MG`), exact `FP64` gauge and pseudofermion forces, exact $\mathrm{SU}(3)$ link exponentiation/reunitarization, symplectic integration, Metropolis Hamiltonian evaluation, and Wilson-flow/spectroscopy contractions link directly against unmodified upstream **[QUDA](https://github.com/lattice/quda)** (`lattice/quda`):

- **Upstream Repository:** `https://github.com/lattice/quda`
- **Pinned Version / Commit:** `v1.1.0` — commit `c8e10c3cba5c1313d98d0f43f74f272d3d2ad412` (*"Merge pull request #1639 from lattice/hotfix/host-ghost-buffer-pinning"*)
- **License:** QUDA is copyright by its authors (M. A. Clark, R. Babich, B. Joó, *et al.*) and distributed under its MIT-style license. Please cite:
  - M. A. Clark, R. Babich, K. Barros, R. C. Brower, and C. Rebbi, *Solving Lattice QCD systems of equations using mixed precision solvers on GPUs*, Comput. Phys. Commun. **181**, 1517 (2010), arXiv:0911.3191.
  - M. A. Clark, B. Joó, A. Strelchenko, M. Cheng, A. Gambhir, and R. C. Brower, *Accelerating Lattice QCD Multigrid on GPUs Using Fine-Grained Parallelization*, SC16, pp. 795–806 (2016), arXiv:1612.07873.

See `quda_pin.env` and `scripts/build_quda.sh` for the exact checkout and CMake build configuration.

## Related Prior Art

- **Gauge-equivariant multigrid pooling:** C. Lehner and T. Wettig, *Phys. Rev. D* **110**, 034517 (2024), arXiv:2304.10438.
- **Matrix-free unsupervised neural preconditioning:** Y. Sun, S. Eswar, Y. Lin, W. Detmold, P. Shanahan, Y. Liu, X. Li, and P. Balaprakash, *ACM Trans. AI Sci.* (2026), DOI `10.1145/3841473`, arXiv:2509.10378.
- **Physical-coordinate multi-axis RoPE:** M. Gajula, K. Gonzalez, B. Lasscock, and A. Valenciano, arXiv:2609.36193 (2026); B. G. Lasscock, M. Gajula, K. Gonzalez, B. Michell, and A. Valenciano, *SEG/AAPG IMAGE 2026 Expanded Abstracts* (2026).
