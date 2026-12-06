# Website

The website (https://lf28.github.io/BayesianModelling/) is built on our own machines, not on GitHub
Actions: `site/build_site.jl` runs and exports the notebooks with PlutoSliderServer and pushes the
result to the `gh-pages` branch, which GitHub Pages serves (branch root).

```
julia site/build_site.jl              # stage, export here (4 worker processes), write site/_site
julia site/build_site.jl --hpc        # the same, exporting on the cluster: one Slurm task per notebook
julia site/build_site.jl --assemble   # only rewrite site/_site (home page, link check) from what is exported
julia site/build_site.jl --deploy     # push site/_site to gh-pages (as one orphan commit)
```

- **What is published**: the notebooks listed on the home page, in `SECTIONS` at the top of
  `site/build_index.jl` (Notes, Lecture slides, Exercise), each at the same path as its source:
  `lectures/lecture_turing.jl` becomes `lectures/lecture_turing.html`, with its `.plutostate` and its
  `.jl` file. Only notebooks committed to git are built; `UNPUBLISHED` in `build_site.jl` lists those
  kept in the repository but not published. To add a notebook: commit it and add it to `SECTIONS`.
  Commit before deploying: the site is built from the working tree.
- **Home page and page bar**: `site/build_index.jl` writes the home page (the CS3105 layout) and adds a
  previous / all / next bar to every notebook page. Titles and descriptions come from each notebook's
  frontmatter (Pluto's "Edit frontmatter" panel, or the `#>` lines at the top of the file).
- **Banner**: `assets/banner.mp4`, `banner.webm` and `banner.png` (the still, shown when the reader asks
  for reduced motion), drawn by `assets/make_banner.jl`: four MCMC chains exploring a posterior.
- **Pluto's frontend** (JavaScript, CSS) is served from the site (`pluto_frontend/`), not from
  cdn.jsdelivr.net, which is unreliable in some countries.
- **Link check**: after writing the site, the build checks that every link on the home page and every
  relative link in a notebook reaches a page of the site, and that the home page and the published
  notebooks agree. Problems are listed in `site/build/linkcheck.txt`.
- **Errors**: `site/build/status.tsv` lists the number of errored cells per notebook. `--deploy`
  refuses while any notebook has errored cells or was not exported, or the link check reports a
  problem (`--force` overrides).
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
