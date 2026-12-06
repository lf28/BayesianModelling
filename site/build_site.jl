# Build the BayesianModelling website on our own machines (not on GitHub Actions) and publish it on
# GitHub Pages (the gh-pages branch). See site/README.md.
#
#     julia site/build_site.jl              # stage, export here (a few worker processes), assemble site/_site
#     julia site/build_site.jl --hpc        # stage, export on the cluster (one Slurm task per notebook), assemble
#     julia site/build_site.jl --assemble   # only rebuild site/_site from what is already exported
#     julia site/build_site.jl --deploy     # push site/_site to gh-pages (refused if a notebook has errored cells)
#
# 1. Stages every Pluto notebook of the repository (except Pluto's "backup" copies) into site/build/,
#    keeping its path, so the site keeps its URLs (lectures/lecture_turing.html, section4_turing.html, ...).
# 2. Exports them with PlutoSliderServer. Notebook states are cached in site/cache/ (keyed by the
#    notebook's content), so only changed notebooks run again; an interrupted build resumes.
# 3. Records, per notebook, the number of errored cells (site/build/status.tsv).
# 4. site/build_index.jl writes site/_site/: the home page, and each notebook's .jl, .html and .plutostate
#    (Pluto's frontend served from the site), then checks the links.
#
# site/build, site/cache, site/_site and site/.pluto-env are gitignored.

const SITE_DIR = @__DIR__
const REPO = dirname(SITE_DIR)
const BUILD = joinpath(SITE_DIR, "build")
const CACHE = joinpath(SITE_DIR, "cache")
const OUT = joinpath(SITE_DIR, "_site")
const ENV_DIR = joinpath(SITE_DIR, ".pluto-env")
const N_WORKERS = 4
const HPC = "hpc"                    # ssh host of the cluster
const HPC_DIR = "BM_site"            # working folder on the cluster (relative to the home folder)
const REMOTE = "git@github.com:lf28/BayesianModelling.git"

if !haskey(ENV, "SSH_AUTH_SOCK") && ispath(expanduser("~/.ssh/agent.sock"))
	ENV["SSH_AUTH_SOCK"] = expanduser("~/.ssh/agent.sock")
end

is_notebook(path) = startswith(readline(path), "### A Pluto.jl notebook ###")

# notebooks kept in the repository but not published (no longer used in the course)
# (index.jl was the home page before site/build_index.jl wrote one)
const UNPUBLISHED = ["exercise/exercise1.jl", "index.jl"]

# Only notebooks committed to git are published (an untracked draft stays private).
function find_notebooks()
	tracked = readlines(`git -C $REPO ls-files -- '*.jl'`)
	found = filter(tracked) do nb
		!startswith(nb, "site/") && !occursin("backup", nb) && !(nb in UNPUBLISHED) && is_notebook(joinpath(REPO, nb))
	end
	return sort(found)
end

const WORKER = raw"""
import PlutoSliderServer, Pluto
build, output, cache, paths... = ARGS
paths = collect(paths)
PlutoSliderServer.export_directory(build;
	notebook_paths = paths,
	Export_output_dir = output,
	Export_cache_dir = cache,
	Export_create_index = false,
	Export_baked_notebookfile = false,
	Export_baked_state = false,
)
# count the errored cells of each notebook
for p in paths
	statefile = joinpath(output, splitext(p)[1] * ".plutostate")
	n = -1
	if isfile(statefile)
		state = Pluto.unpack(read(statefile))
		n = count(r -> get(r, "errored", false) == true, values(state["cell_results"]))
	end
	mkpath(dirname(joinpath(output, p)))
	write(joinpath(output, splitext(p)[1] * ".errors"), string(n, "\n"))
	# a notebook with errors runs again on the next build (it may have failed on a download)
	if n != 0
		cached = PlutoSliderServer.cache_filename(cache, PlutoSliderServer.plutohash(read(joinpath(build, p), String)))
		rm(cached; force = true)
	end
end
"""

errors_of(nb) = (f = joinpath(BUILD, splitext(nb)[1] * ".errors"); isfile(f) ? parse(Int, strip(read(f, String))) : nothing)

function stage(notebooks)
	for nb in notebooks
		target = joinpath(BUILD, nb)
		mkpath(dirname(target))
		content = read(joinpath(REPO, nb), String)
		# write only when the content changed, so that finished exports stay in place
		(!isfile(target) || read(target, String) != content) && write(target, content)
	end
	# drop staged notebooks (and their outputs) that are no longer in the repository
	keep = Set(splitext(nb)[1] for nb in notebooks)
	for (root, _, files) in walkdir(BUILD), f in files
		rel = relpath(joinpath(root, f), BUILD)
		stem, ext = splitext(rel)
		startswith(rel, "pluto_frontend") && continue
		ext in (".jl", ".html", ".plutostate", ".errors") && rel != "worker.jl" && !(stem in keep) && rm(joinpath(root, f))
	end
	write(joinpath(BUILD, "sources.tsv"), join(notebooks .* "\t" .* notebooks, "\n") * "\n")
	write(joinpath(BUILD, "worker.jl"), WORKER)
	println("staged $(length(notebooks)) notebooks in $BUILD")
end

julia_cmd() = joinpath(Sys.BINDIR, Base.julia_exename())

function ensure_env()
	run(`$(julia_cmd()) --project=$ENV_DIR -e 'using Pkg; haskey(Pkg.project().dependencies, "PlutoSliderServer") || Pkg.add(Pkg.PackageSpec(name="PlutoSliderServer", version="1")); Pkg.instantiate()'`)
end

function export_here(notebooks)
	ensure_env()
	mkpath(CACHE)
	t0 = time()
	tasks = map(1:N_WORKERS) do w
		chunk = notebooks[w:N_WORKERS:end]
		isempty(chunk) && return nothing
		log = joinpath(BUILD, "worker$w.log")
		cmd = setenv(`$(julia_cmd()) --project=$ENV_DIR $(joinpath(BUILD, "worker.jl")) $BUILD $BUILD $CACHE $chunk`,
			merge(ENV, Dict("GKSwstype" => "100")))
		@async run(pipeline(ignorestatus(cmd); stdout = log, stderr = log))
	end
	foreach(t -> isnothing(t) || wait(t), tasks)
	println("export took $(round((time() - t0) / 60; digits = 1)) minutes")
end

# One Slurm array task per notebook (site/cluster/export.sbatch); waits for the jobs, then copies the
# exported files back into site/build.
function export_on_hpc(notebooks)
	ensure_env()
	ssh(cmd) = run(`ssh $HPC $cmd`)
	ssh("mkdir -p $HPC_DIR/logs $HPC_DIR/.pluto-env")
	run(`rsync -a $(joinpath(ENV_DIR, "Project.toml")) $(joinpath(ENV_DIR, "Manifest.toml")) $HPC:$HPC_DIR/.pluto-env/`)
	run(`rsync -a --delete --include='*/' --include='*.jl' --include=sources.tsv --exclude='*' $BUILD/ $HPC:$HPC_DIR/build/`)
	run(`rsync -a $(joinpath(SITE_DIR, "cluster")) $HPC:$HPC_DIR/`)
	ssh("cd $HPC_DIR && julia +1.13.4 --project=.pluto-env -e 'using Pkg; Pkg.instantiate()' && rm -rf out")
	t0 = time()
	println("submitting $(length(notebooks)) jobs to $HPC (sbatch --wait) ...")
	run(ignorestatus(`ssh $HPC "cd $HPC_DIR && sbatch --wait --array=1-$(length(notebooks)) cluster/export.sbatch"`))
	for i in eachindex(notebooks)
		run(ignorestatus(`rsync -a --exclude=DONE --exclude=FAILED $HPC:$HPC_DIR/out/$i/ $BUILD/`))
	end
	println("cluster export took $(round((time() - t0) / 60; digits = 1)) minutes")
end

function write_status(notebooks)
	open(joinpath(BUILD, "status.tsv"), "w") do io
		println(io, "notebook\terrored_cells")
		for nb in notebooks
			n = errors_of(nb)
			println(io, nb, "\t", isnothing(n) ? "not exported" : n)
		end
	end
	print(read(joinpath(BUILD, "status.tsv"), String))
end

# a copy of the installed Pluto's frontend, served by the site instead of cdn.jsdelivr.net (unreliable in
# some countries); the exports must come from the same Pluto version (the cluster uses the same manifest)
function copy_pluto_frontend()
	julia = julia_cmd()
	pluto_dir = readchomp(`$julia --project=$ENV_DIR -e 'import Pluto; print(pkgdir(Pluto))'`)
	pluto_version = readchomp(`$julia --project=$ENV_DIR -e 'import Pluto; print(Pluto.PLUTO_VERSION)'`)
	target = joinpath(BUILD, "pluto_frontend")
	rm(target; force = true, recursive = true)
	cp(joinpath(pluto_dir, "frontend-dist"), target)
	chmod(target, 0o755; recursive = true)          # package files are read-only
	write(joinpath(target, "PLUTO_VERSION"), pluto_version)
end

include(joinpath(SITE_DIR, "build_index.jl"))

function deploy(notebooks)
	bad = [nb for nb in notebooks if errors_of(nb) != 0]
	if !isempty(bad) && !("--force" in ARGS)
		error("not deploying: errored or missing notebooks: $(join(bad, ", ")) (see site/build/status.tsv; --force to deploy anyway)")
	end
	linkcheck = joinpath(BUILD, "linkcheck.txt")
	problems = isfile(linkcheck) ? strip(read(linkcheck, String)) : "site/_site was not built"
	if !isempty(problems) && !("--force" in ARGS)
		error("not deploying: the link check reports problems (site/build/linkcheck.txt; --force to deploy anyway):\n$problems")
	end
	dirty = readchomp(`git -C $REPO status --porcelain --untracked-files=no`)
	isempty(dirty) || println("note: the repository has uncommitted changes; the site is built from the working tree")
	commit = readchomp(`git -C $REPO rev-parse --short HEAD`)
	cd(OUT) do
		rm(".git"; force = true, recursive = true)
		run(`git init -q -b gh-pages`)
		run(`git add -A`)
		run(`git commit -q -m "Website build $(Dates.today()) from $commit"`)
		run(`git push -f $REMOTE gh-pages`)
		rm(".git"; force = true, recursive = true)
	end
	println("deployed to gh-pages: https://lf28.github.io/BayesianModelling/")
end

using Dates
notebooks = find_notebooks()
if "--deploy" in ARGS
	deploy(notebooks)
else
	if !("--assemble" in ARGS)
		stage(notebooks)
		"--hpc" in ARGS ? export_on_hpc(notebooks) : export_here(notebooks)
	end
	("--assemble" in ARGS && isdir(joinpath(BUILD, "pluto_frontend"))) || copy_pluto_frontend()
	write_status(notebooks)
	build_index(BUILD, OUT, notebooks)
end
