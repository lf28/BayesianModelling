# Website

The website (https://lf28.github.io/BayesianModelling/) is built on our own machines, not on GitHub
Actions: `site/build_site.jl` runs and exports the notebooks with PlutoSliderServer and pushes the
result to the `gh-pages` branch, which GitHub Pages serves (branch root).

```
julia site/build_site.jl              # stage, export here (4 worker processes), write site/_site
julia site/build_site.jl --hpc        # the same, exporting on the cluster: one Slurm task per notebook
julia site/build_site.jl --assemble   # only rewrite site/_site from what is already exported
julia site/build_site.jl --deploy     # push site/_site to gh-pages (as one orphan commit)
```

- **What is published**: every Pluto notebook committed to the repository (except Pluto's `* backup N.jl`
  copies and those listed in `UNPUBLISHED` in `build_site.jl`), at the same path as its source: `lectures/lecture_turing.jl` becomes
  `lectures/lecture_turing.html`. Each page is published with its `.plutostate` and its `.jl` file.
  Commit before deploying: the site is built from the working tree.
- **Errors**: `site/build/status.tsv` lists the number of errored cells per notebook. `--deploy`
  refuses while any notebook has errored cells or was not exported (`--force` overrides).
- **Resumable**: notebook states are cached in `site/cache/` (on the cluster: `~/BM_site/cache`),
  keyed by the notebook's content, so only changed notebooks run again.
- **Cluster** (`--hpc`): uses the ssh host `hpc` and the folder `~/BM_site` there; the job script is
  `site/cluster/export.sbatch` (Julia 1.13.4 via juliaup). `sbatch --wait` blocks until all tasks
  have finished; logs are in `~/BM_site/logs/`.
- **Packages**: each notebook carries its own environment (Julia 1.13). Turing notebooks use Turing
  0.49, whose chains are FlexiChains `VNChain`s. Keep `DiffRules` at 1.17.0 or older in those
  environments: from 1.17.1 the derivative of `logistic` is not exactly 0 at θ = 1.0, and with
  ForwardDiff 1.x `Bernoulli(θ)` then rejects θ (`DomainError`), which makes NUTS fail on coin-flip
  and logistic-regression models.
