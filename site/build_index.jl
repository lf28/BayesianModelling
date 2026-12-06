# Build the BayesianModelling website (site/_site) from the exported notebooks in site/build; called by
# build_site.jl. The layout, CSS and script are those of the CS3105 site (lf28/CS3105, site/build_index.jl):
# a home page with a banner and the sections as tabs in the top bar, a foldable contents panel on the left (a drawer on
# phones), and a previous / all / next bar on every notebook page. Pluto's frontend is served from the site
# (pluto_frontend/, copied by build_site.jl), not from cdn.jsdelivr.net. Standard library only.
#
# The home page lists exactly the notebooks in SECTIONS below. The link check reports a notebook that
# build_site.jl publishes but SECTIONS does not list (or the other way round), a listed notebook with
# errored cells, and any link on the home page or in a notebook to a page the site does not have.
# build_site.jl --deploy refuses while it reports a problem (site/build/linkcheck.txt).
#
# Notebook titles and descriptions come from each notebook's frontmatter (the "#> " lines at the top,
# which Pluto edits in its "Edit frontmatter" panel).

using TOML

# ---- settings ----------------------------------------------------------------------------------
const COURSE = "Bayesian Modelling"
const REPO_URL = "https://github.com/lf28/BayesianModelling"
const LOGO = "https://www.st-andrews.ac.uk/assets/university/brand/logos/standard-vertical-black.png"
# (id, heading, icon, link label, name in the page bar, "all" label, line under the heading, [(notebook, number)])
const SECTIONS = [
	("notes", "Notes", "📖", "Notes", "Chapter", "All notes", "The course material in full, one chapter per topic.", [
		("section0_julia.jl", "0"),
		("section1_introduction.jl", "1"),
		("section2_modelling.jl", "2"),
		("section3_mcmc.jl", "3"),
		("section4_turing.jl", "4"),
		("section5_regressions.jl", "5"),
		("section6_logistic_regression.jl", "6"),
		("section7_glm.jl", "7"),
		("section8_nonlinear.jl", "8"),
	]),
	("lectures", "Lecture slides", "🦉", "Slides", "Lecture", "All slides", "The slides of the lectures, in the order they are given; * marks optional material.", [
		("lectures/lecture_julia.jl", "0"),
		("lectures/lecture_intro.jl", "1"),
		("lectures/lecture_bayes1.jl", "2"),
		("lectures/lecture_bayes2.jl", "3"),
		("lectures/lecture_mcmc1.jl", "4"),
		("lectures/lecture_mcmc2.jl", "5"),
		("lectures/lecture_bayes3.jl", "6"),
		("lectures/lecture_turing.jl", "7"),
		("lectures/lecture_linerreg.jl", "8"),
		("lectures/lecture_logreg1.jl", "9"),
		("lectures/lecture_logreg2.jl", "10"),
		("lectures/lecture_nonlin.jl", "11*"),
	]),
	("exercise", "Exercise", "📝", "Open", "Exercise", "Exercise", "A practical exercise, and its worked solution.", [
		("exercise/exercise.jl", "1"),
		("exercise/exercise_sol.jl", "✓"),
	]),
]
const HOME_TOPICS = [
	"The modelling principles of Bayesian inference, and directed graphical models as a modelling tool",
	"Approximate Bayesian inference: Monte Carlo and MCMC algorithms",
	"Probabilistic programming with <code>Turing.jl</code>",
	"Bayesian linear and logistic regression, generalised linear models and non-linear models",
]
# the banner (files in assets/, drawn by assets/make_banner.jl): four MCMC chains exploring a posterior;
# the still image is shown instead when the reader asks for reduced motion
const BANNER_ALT = "Four MCMC chains exploring a posterior distribution: their samples fill in its contours, and the histogram of the samples approaches the posterior's marginal density"
const BANNER = """<video class="hero-media" autoplay muted loop playsinline poster="assets/banner.png" aria-label="$BANNER_ALT">
		<source src="assets/banner.webm" type="video/webm">
		<source src="assets/banner.mp4" type="video/mp4">
		<img src="assets/banner.png" alt="$BANNER_ALT">
	</video><img class="hero-still" src="assets/banner.png" alt="$BANNER_ALT">"""
const BANNER_CAPTION = "Four MCMC chains exploring a posterior: the samples fill in its contours, and their histogram (bottom) approaches its marginal density"
const TOPICS = Dict{String, String}()      # (for sidebar_list: lectures in several parts; none here)

# ---- the notebooks -----------------------------------------------------------------------------
escape_html(s) = replace(string(s), "&" => "&amp;", "<" => "&lt;", ">" => "&gt;", "\"" => "&quot;")

function read_frontmatter(path)
	# the frontmatter is the block of '#> ' lines at the top of a Pluto notebook, in TOML
	lines = String[]
	for line in eachline(path)
		startswith(line, "#> ") && push!(lines, line[4:end])
		startswith(line, "using ") && break
	end
	isempty(lines) && return Dict{String, Any}()
	parsed = TOML.parse(join(lines, "\n"))
	return get(parsed, "frontmatter", Dict{String, Any}())
end

function notebook_title(path)
	name = basename(path)
	title = strip(get(read_frontmatter(path), "title", ""))
	title != "" && return title
	return replace(splitext(name)[1], "_" => " ")
end

function published(build, rel)
	stem = splitext(rel)[1]
	errfile = joinpath(build, stem * ".errors")
	isfile(joinpath(build, stem * ".html")) || return false
	isfile(errfile) || return false
	return strip(read(errfile, String)) == "0"
end


# the published notebooks of one section, in the order of SECTIONS
function entries(build, list)
	result = []
	for (rel, number) in list
		published(build, rel) || continue
		stem = splitext(rel)[1]
		push!(result, (
			rel = rel,
			id = replace(stem, "/" => "-"),
			number = number,
			title = notebook_title(joinpath(build, rel)),
			description = get(read_frontmatter(joinpath(build, rel)), "description", ""),
			html = "$stem.html",
			jl = rel,
			group = "",
		))
	end
	return result
end

# split a section's entries into runs with the same subheading
function by_group(items)
	runs = []
	for e in items
		isempty(runs) || runs[end][1] != e.group ? push!(runs, (e.group, [e])) : push!(runs[end][2], e)
	end
	return runs
end

# ---- the pieces of the home page ---------------------------------------------------------------
function entry_html(e, icon, label)
	description = e.description == "" ? "" : "\n\t\t<p>$(escape_html(e.description))</p>"
	return """
<li class="entry" id="$(escape_html(e.id))">
	<span class="number">$(escape_html(e.number))</span>
	<div class="body">
		<a class="title" href="$(escape_html(e.html))">$(escape_html(e.title))</a>$description
		<p class="links">$icon <a href="$(escape_html(e.html))">$label</a> · 💾 <a href="$(escape_html(e.jl))" download>Pluto notebook (.jl)</a></p>
	</div>
</li>"""
end

function section_html(id, heading, icon, label, items)
	isempty(items) && return ""
	lists = String[]
	for (group, members) in by_group(items)
		sub = group == "" ? "" : """\n\t<h3 class="group">$(escape_html(group))</h3>"""
		push!(lists, """$sub
	<ol class="entries">
$(join([entry_html(e, icon, label) for e in members], "\n"))
	</ol>""")
	end
	return """
<section id="$id">
	<h2>$icon $heading</h2>$(join(lists))
</section>"""
end

sidebar_link(e, title = e.title) = """<li><a href="#$(escape_html(e.id))"><span class="sn">$(escape_html(e.number))</span> $(escape_html(title))</a></li>"""

# a flat numbered list; the parts of one lecture (5.1, 5.2) are folded under one topic
function sidebar_html(id, heading, icon, items, first_section)
	isempty(items) && return ""
	runs = by_group(items)
	length(runs) > 1 && return """
<details class="side-section"$(first_section ? " open" : "")>
<summary class="side-head"><a href="#$id">$icon $heading</a></summary>
$(join(["<p class=\"side-group\">$(escape_html(group))</p>\n" * sidebar_list(members) for (group, members) in runs], "\n"))
</details>"""
	return """
<details class="side-section"$(first_section ? " open" : "")>
<summary class="side-head"><a href="#$id">$icon $heading</a></summary>
$(sidebar_list(items))
</details>"""
end

function sidebar_list(items)
	groups = []                                                      # consecutive items with the same lecture number
	for e in items
		key = match(r"^\d*", e.number).match
		if !isempty(groups) && groups[end][1] == key && !isempty(key)
			push!(groups[end][2], e)
		else
			push!(groups, (key, [e]))
		end
	end
	parts = String[]
	for (key, members) in groups
		if length(members) == 1
			push!(parts, sidebar_link(members[1]))
		else
			topic = get(TOPICS, key, members[1].title)
			push!(parts, """<li><details><summary><span class="sn">$(escape_html(key))</span> $(escape_html(topic))</summary>
<ul class="sub">$(join([sidebar_link(e, uppercasefirst(replace(e.title, topic * ": " => ""))) for e in members]))</ul></details></li>""")
		end
	end
	return """
<ul>
$(join(parts, "\n"))
</ul>"""
end

const NAV_STYLE = """
<style>
	.bm-nav { position: fixed; left: 16px; bottom: 16px; z-index: 1000; display: flex; gap: 4px; align-items: center;
		font: 600 14px/1.2 system-ui, sans-serif; background: rgba(255, 255, 255, 0.94); border: 1px solid #d5d9e0;
		border-radius: 999px; padding: 4px; box-shadow: 0 2px 10px rgba(0, 0, 0, 0.12); }
	.bm-nav a, .bm-nav span { padding: 6px 12px; border-radius: 999px; text-decoration: none; color: #00539b; white-space: nowrap; }
	.bm-nav a:hover { background: #e6eef7; }
	.bm-nav span { color: #b4b9c2; }
	.bm-nav .all { border-left: 1px solid #d5d9e0; border-right: 1px solid #d5d9e0; border-radius: 0; }
	@media (prefers-color-scheme: dark) {
		.bm-nav { background: rgba(24, 28, 37, 0.94); border-color: #2a2f3a; }
		.bm-nav a { color: #7fb3e8; }
		.bm-nav a:hover { background: #1c2738; }
		.bm-nav span { color: #555b66; }
		.bm-nav .all { border-color: #2a2f3a; }
	}
	@media print { .bm-nav { display: none; } }
</style>"""

# the folder of a page, for relative links ("." for a page at the top of the site)
page_dir(page) = (d = dirname(page); isempty(d) ? "." : d)

function nav_link(e, from, arrow_left, singular)
	e === nothing && return arrow_left ? "<span>← Previous</span>" : "<span>Next →</span>"
	name = isdigit(first(e.number)) ? "$singular $(e.number)" : e.title  # e.g. "Lecture 5"
	label = arrow_left ? "← $name" : "$name →"
	return """<a href="$(escape_html(relpath(e.html, page_dir(from))))" title="$(escape_html(e.number)): $(escape_html(e.title))">$label</a>"""
end

function add_navigation(site, e, previous, next, id, singular, all_label)
	path = joinpath(site, e.html)
	html = read(path, String)
	occursin("bm-nav", html) && return
	home = relpath("index.html", page_dir(e.html))
	bar = """$NAV_STYLE
<nav class="bm-nav">$(nav_link(previous, e.html, true, singular))<a class="all" href="$home#$id" title="$all_label">☰ $all_label</a>$(nav_link(next, e.html, false, singular))</nav>"""
	# just before the last </body> (the page's scripts may contain "<body" inside strings)
	k = findlast("</body>", html)
	k === nothing && return
	write(path, html[1:first(k) - 1] * bar * "\n" * html[first(k):end])
end

# Pluto's frontend (JavaScript, CSS, fonts) is served from the site itself, from pluto_frontend/
# (a copy of the installed Pluto's frontend-dist, made by build_site.jl), not from cdn.jsdelivr.net,
# which is unreliable in some countries. The link is relative to each page, so the site works
# wherever it is hosted.
const PLUTO_CDN = r"https://cdn\.jsdelivr\.net/gh/JuliaPluto/Pluto\.jl@([^/]+)/frontend-dist/"

function localise_pluto_frontend(site, build, e)
	frontend = joinpath(build, "pluto_frontend")
	isdir(frontend) || return
	version = strip(read(joinpath(frontend, "PLUTO_VERSION"), String))
	path = joinpath(site, e.html)
	html = read(path, String)
	for m in eachmatch(PLUTO_CDN, html)
		m.captures[1] == version || error("$(e.html) uses Pluto $(m.captures[1]), but pluto_frontend/ is Pluto $version")
	end
	local_root = relpath(joinpath(site, "pluto_frontend"), dirname(path)) * "/"
	write(path, replace(html, PLUTO_CDN => local_root))
end

# ---- CS5016's CSS, icons and script, as they are ------------------------------------------------
const CSS_A = raw"""
	:root {
		--bg: #ffffff; --ink: #1d2433; --muted: #5d6475; --rule: #e4e6eb; --side: #f6f7f9;
		--accent: #00539b; --accent-soft: #e6eef7; --nav: #ffffff; --card: #ffffff;
	}
	@media (prefers-color-scheme: dark) {
		:root {
			--bg: #12151c; --ink: #e8e9ec; --muted: #a2a8b6; --rule: #2a2f3a; --side: #161a22;
			--accent: #7fb3e8; --accent-soft: #1c2738; --nav: #161a22; --card: #181c25;
		}
	}
	* { box-sizing: border-box; }
	html { scroll-behavior: smooth; }
	body { margin: 0; background: var(--bg); color: var(--ink);
		font: 17px/1.6 "Source Sans 3", system-ui, sans-serif; }
	a { color: var(--accent); }
	/* top navigation bar */
	.navbar { position: sticky; top: 0; z-index: 10; background: var(--nav); color: var(--ink);
		display: flex; align-items: center; gap: 14px; padding: 8px 24px; border-bottom: 1px solid var(--rule); }
	.navbar img { height: 40px; }   /* the logo in its own colours */
	@media (prefers-color-scheme: dark) { .navbar img { background: #fff; border-radius: 6px; } }   /* a white tile keeps the crest in its own colours */
	.navbar .brand { font-weight: 600; font-size: 18px; color: var(--ink); text-decoration: none; margin-right: auto; }
	.navbar a.navlink { color: var(--muted); text-decoration: none; font-size: 15.5px; }
	.navbar a.navlink:hover { color: var(--accent); text-decoration: underline; }
	.navbar .navlinks { display: flex; gap: 14px; align-items: center; }
	/* banner */
	.hero { background: var(--side); border-bottom: 1px solid var(--rule); }
	.hero .banner { position: relative; margin: 0 0 8px; }
	.hero img { display: block; width: 100%; height: clamp(150px, 24vw, 340px); object-fit: cover; }   /* edge to edge */
	.hero canvas { position: absolute; inset: 0; width: 100%; height: 100%; visibility: hidden; }
	.hero canvas.live { visibility: visible; }   /* animated by assets/banner.js; the image stays without JavaScript */
	.hero video { display: block; width: 100%; height: clamp(150px, 24vw, 340px); object-fit: cover; }
	.hero img.hero-still { display: none; }
	@media (prefers-reduced-motion: reduce) { .hero video { display: none; } .hero img.hero-still { display: block; } }
	.hero p { text-align: center; color: var(--muted); font-size: 14.5px; margin: 0; padding: 0 16px 12px; }
	/* page layout: sidebar + content */
	.layout { display: grid; grid-template-columns: 270px minmax(0, 1fr); max-width: 1180px; margin: 0 auto; }
	.sidebar { position: sticky; top: 56px; align-self: start; max-height: calc(100vh - 56px); overflow-y: auto;
		padding: 28px 18px 28px 24px; border-right: 1px solid var(--rule); background: var(--side); font-size: 15px; }
	.sidebar .side-head { font-weight: 600; margin: 16px 0 6px; }
	.sidebar .side-head a { color: var(--ink); text-decoration: none; }
	.sidebar ul { list-style: none; margin: 0; padding: 0; }
	.sidebar li a { display: flex; gap: 8px; padding: 3px 6px; border-radius: 6px; color: var(--muted); text-decoration: none; line-height: 1.35; }
	.sidebar li a:hover { background: var(--accent-soft); color: var(--accent); }
	.sidebar .sn { flex: 0 0 30px; white-space: nowrap; font-weight: 600; color: var(--accent); }
	/* folded groups: a section (Lectures, Notes, Hands-on) and, inside it, the parts of one lecture */
	.sidebar summary { cursor: pointer; list-style: none; }
	details.principle > summary { cursor: pointer; list-style: none; }
	details.principle > summary::-webkit-details-marker { display: none; }
	details.principle .fold { color: #888; font-size: 0.85em; margin-left: 0.4em; }
	details.principle[open] .fold { display: none; }
	.sidebar summary::-webkit-details-marker { display: none; }
	.sidebar summary.side-head::after { content: "▸"; margin-left: auto; padding-left: 8px; color: var(--muted); font-size: 12px; }
	.sidebar details[open] > summary.side-head::after { content: "▾"; }
	/* a topic with several lectures: the arrow sits right after its number */
	.sidebar li > details > summary .sn::after { content: " ▸"; font-size: 11px; color: var(--muted); }
	.sidebar li > details[open] > summary .sn::after { content: " ▾"; }
	.sidebar .side-head { display: flex; align-items: center; }
	.sidebar li > details > summary { display: flex; gap: 8px; padding: 3px 6px; border-radius: 6px; color: var(--muted); line-height: 1.35; }
	.sidebar li > details > summary:hover { background: var(--accent-soft); color: var(--accent); }
	.sidebar ul.sub { padding-left: 18px; font-size: 14px; }
	/* the fold button: on a wide screen it folds the panel away (the same icon in the top bar brings it back); on a phone it closes the drawer */
	.side-top { position: sticky; top: -28px; z-index: 1; display: flex; align-items: center; justify-content: space-between;
		margin: -28px -18px 0 -24px; padding: 14px 14px 6px 24px; background: var(--side); }
	.side-top .side-head { margin: 0; }
	.sidebar button.fold { border: 0; border-radius: 6px; background: none; color: var(--muted);
		line-height: 0; padding: 5px; cursor: pointer; }
	/* as Pluto's Table of Contents: a list icon that becomes an arrow (the way the panel will move) on hover */
	button.fold .i-arrow, button.menu .i-arrow { display: none; }
	button.fold:hover .i-list, button.menu:hover .i-list { display: none; }
	button.fold:hover .i-arrow, button.menu:hover .i-arrow { display: inline; }
	.sidebar button.fold:hover { color: var(--ink); background: var(--accent-soft); }
	.sidebar button.fold:focus-visible, .navbar button.menu:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
	@media (min-width: 861px) {
		body.side-folded .layout { grid-template-columns: minmax(0, 1fr); }
		body.side-folded .sidebar { display: none; }
	}
	main { padding: 36px 40px 72px; min-width: 0; }
	h1 { font-family: "Source Serif 4", Georgia, serif; font-weight: 600; font-size: 38px; line-height: 1.15; margin: 0 0 10px; }
	.titlerow { display: flex; align-items: center; gap: 18px; margin-bottom: 14px; }
	.titlerow img { width: 72px; height: auto; flex: 0 0 auto; }
	.titlerow h1 { margin: 0; }
	@media (prefers-color-scheme: dark) { .titlerow img { background: #fff; border-radius: 8px; } }
	.meta { margin: 0 0 4px; display: flex; gap: 10px; }
	.meta b { flex: 0 0 100px; }
	.intro { border-bottom: 1px solid var(--rule); padding-bottom: 24px; margin-bottom: 32px; }
	.intro ul { margin: 10px 0 0; padding-left: 22px; }
	.intro ul + .meta { margin-top: 16px; }
	.sayings { margin: 14px 0 0; padding: 2px 0 2px 16px; border-left: 3px solid var(--rule); }
	.sayings p { margin: 8px 0; }
	.sayings span[lang="zh"] { font-size: 1.1em; }
	h2 { font-family: "Source Serif 4", Georgia, serif; font-weight: 500; font-size: 26px; margin: 0 0 16px; scroll-margin-top: 70px; }
	section + section { margin-top: 44px; }
	h3.group { font-family: "Source Serif 4", Georgia, serif; font-weight: 500; font-size: 20px; color: var(--muted); margin: 24px 0 12px; }
	h2 + h3.group { margin-top: 0; }
	.sidebar .side-group { margin: 10px 0 4px 6px; font-size: 13px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); }
	.entries { list-style: none; margin: 0; padding: 0; }
	.entry { display: flex; gap: 18px; align-items: flex-start; padding: 16px 18px; margin-bottom: 12px; scroll-margin-top: 70px;
		background: var(--card); border: 1px solid var(--rule); border-left: 4px solid var(--accent); border-radius: 8px; }
	.entry:hover { box-shadow: 0 2px 10px rgba(0, 0, 0, 0.06); }
	.number { flex: 0 0 38px; height: 38px; border-radius: 50%; background: var(--accent-soft); color: var(--accent);
		display: grid; place-items: center; font-weight: 600; font-size: 15px; margin-top: 2px; }
	.body { flex: 1; min-width: 0; }
	.title { font-family: "Source Serif 4", Georgia, serif; font-size: 20px; font-weight: 600; color: var(--ink); text-decoration: none; }
	a.title:hover { color: var(--accent); }
	.body p { margin: 4px 0 0; color: var(--muted); font-size: 15.5px; }
	.body p.links { font-size: 14.5px; }
	.pending { color: var(--muted); font-size: 14px; }
	footer { border-top: 1px solid var(--rule); color: var(--muted); font-size: 14px; text-align: center; padding: 20px; }
	@media (max-width: 860px) {
		/* phones: no sidebar (the top bar links to the sections instead), a one-line top bar, tighter cards */
		.layout { display: block; }
		/* the sidebar: a drawer from the left, opened by the panel button */
		.sidebar { position: fixed; top: 0; left: 0; bottom: 0; z-index: 30; width: min(82vw, 320px); height: 100vh; height: 100dvh; max-height: none;
			overflow-y: auto; -webkit-overflow-scrolling: touch; overscroll-behavior: contain;
			transform: translateX(-105%); transition: transform 0.2s ease; box-shadow: 2px 0 16px rgba(0, 0, 0, 0.18); }
		body.side-open .sidebar { transform: none; }
		div.scrim { display: block; position: fixed; inset: 0; z-index: 25; background: rgba(0, 0, 0, 0.35); opacity: 0; pointer-events: none; transition: opacity 0.2s; }
		body.side-open .scrim { opacity: 1; pointer-events: auto; }
		nav.navbar button.menu { display: block; }   /* more specific than the hidden defaults below */
		main { padding: 22px 14px 56px; }
		.navbar { gap: 12px; padding: 6px 14px; }
		.navbar img { height: 32px; }
		.navbar .brand { font-size: 16px; margin-right: 4px; }
		.navbar .long, .navbar a.contact { display: none; }
		.navbar .navlinks { display: flex; gap: 12px; overflow-x: auto; white-space: nowrap; margin-left: auto; }
		.navbar a.navlink { font-size: 14.5px; }
		.hero img { height: 110px; }
		.hero .banner { margin-bottom: 4px; }
		.hero p { font-size: 12.5px; padding: 0 14px 8px; }
		h1 { font-size: 26px; }
		.titlerow { gap: 12px; }
		.titlerow img { width: 46px; }
		.meta { display: block; margin-bottom: 8px; }
		.meta b { display: block; }
		h2 { font-size: 22px; margin-bottom: 12px; }
		section + section { margin-top: 32px; }
		.entry { gap: 12px; padding: 12px 12px; margin-bottom: 10px; }
		.number { flex: 0 0 30px; height: 30px; font-size: 13px; }
		.title { font-size: 18px; }
		.body p { font-size: 15px; }
		.body p.links { font-size: 14px; line-height: 1.9; }
		/* compact cards: the description opens with a tap on the card */
		.entry .body p:not(.links) { display: none; }
		.entry.open .body p:not(.links) { display: block; }
		/* the introduction: the title and the lecturer; the rest behind "About the course" */
		.intro { padding-bottom: 14px; margin-bottom: 18px; }
		.intro > *:not(.titlerow):not(.lecturer):not(.more) { display: none; }
		.intro.open > *:not(.titlerow):not(.lecturer):not(.more) { display: block; }
		.intro button.more { display: inline-block; }   /* more specific than the hidden default below */
	}
	.navbar button.menu { display: none; border: 0; border-radius: 6px; background: none; color: var(--muted); line-height: 0; padding: 5px; cursor: pointer; }
	.navbar button.menu:hover { color: var(--ink); background: var(--accent-soft); }
	@media (min-width: 861px) { body.side-folded nav.navbar button.menu { display: block; } }
	.scrim { display: none; }
	/* tabs, on every screen: the top bar's links pick one section at a time (body[data-tab]; Lectures first); the active one is underlined */
	body[data-tab] main section { display: none; }
"""
const CSS_B = raw"""
	.navbar a.navlink.active { color: var(--accent); font-weight: 600; border-bottom: 2px solid var(--accent); }
	body[data-tab] section + section { margin-top: 0; }
	.intro .more { display: none; margin-top: 4px; padding: 4px 12px; border: 1px solid var(--rule); border-radius: 999px;
		background: var(--side); color: var(--accent); font: inherit; font-size: 14.5px; cursor: pointer; }
"""
const MENU_ICONS = raw"""<svg class="i-list" width="18" height="18" viewBox="0 0 512 512" fill="none" stroke="currentColor" stroke-width="32" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><line x1="160" y1="144" x2="448" y2="144"/><line x1="160" y1="256" x2="448" y2="256"/><line x1="160" y1="368" x2="448" y2="368"/><circle cx="80" cy="144" r="16"/><circle cx="80" cy="256" r="16"/><circle cx="80" cy="368" r="16"/></svg><svg class="i-arrow" width="18" height="18" viewBox="0 0 512 512" fill="none" stroke="currentColor" stroke-width="48" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="268 112 412 256 268 400"/><line x1="392" y1="256" x2="100" y2="256"/></svg>"""
const FOLD_ICONS = raw"""<svg class="i-list" width="18" height="18" viewBox="0 0 512 512" fill="none" stroke="currentColor" stroke-width="32" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><line x1="160" y1="144" x2="448" y2="144"/><line x1="160" y1="256" x2="448" y2="256"/><line x1="160" y1="368" x2="448" y2="368"/><circle cx="80" cy="144" r="16"/><circle cx="80" cy="256" r="16"/><circle cx="80" cy="368" r="16"/></svg><svg class="i-arrow" width="18" height="18" viewBox="0 0 512 512" fill="none" stroke="currentColor" stroke-width="48" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="244 400 100 256 244 112"/><line x1="120" y1="256" x2="412" y2="256"/></svg>"""
const SCRIPT = raw"""
// the sections are tabs, picked by the top bar's links (Lectures first); a link to anything inside a section
// (e.g. a lecture's "Hands-on session") opens that section's tab first
(function () {
	const phone = window.matchMedia("(max-width: 860px)");
	const links = document.querySelectorAll(".navbar a.navlink[href^='#']");
	function show(id, target) {
		document.body.dataset.tab = id;
		links.forEach(a => a.classList.toggle("active", a.getAttribute("href") === "#" + id));
		(target || document.querySelector("main")).scrollIntoView();
		return true;
	}
	function open(hash) {
		const target = hash && hash.length > 1 ? document.getElementById(decodeURIComponent(hash.slice(1))) : null;
		const section = target ? target.closest("section") : null;
		if (section) return show(section.id, target.tagName === "SECTION" ? null : target);
		return false;
	}
	document.addEventListener("click", function (event) {
		const a = event.target.closest("a[href^='#']");
		if (a && a.getAttribute("href").length > 1 && open(a.getAttribute("href"))) {
			event.preventDefault();
			history.replaceState(null, "", a.getAttribute("href"));
			return;
		}
		const entry = event.target.closest(".entry");
		if (entry && !event.target.closest("a") && phone.matches) entry.classList.toggle("open");
	});
	// the sidebar: on phones a drawer (the panel button opens it; the fold button, the scrim or any link in it closes it); on wide screens the
	// fold button folds it away and the panel button in the top bar brings it back, remembered in this browser
	function setFolded(folded) {
		document.body.classList.toggle("side-folded", folded);
		try { localStorage.setItem("bm-side-folded", folded ? "1" : "0"); } catch (e) { }
	}
	try { if (localStorage.getItem("bm-side-folded") === "1") document.body.classList.add("side-folded"); } catch (e) { }
	document.querySelector(".navbar button.menu").addEventListener("click", function () {
		if (phone.matches) document.body.classList.toggle("side-open"); else setFolded(false);
	});
	document.querySelector(".sidebar button.fold").addEventListener("click", function () {
		if (phone.matches) document.body.classList.remove("side-open"); else setFolded(true);
	});
	document.querySelector(".scrim").addEventListener("click", () => document.body.classList.remove("side-open"));
	document.querySelector(".sidebar").addEventListener("click", function (event) {
		if (event.target.closest("a")) document.body.classList.remove("side-open");
	});
	const more = document.querySelector(".intro .more");
	more.addEventListener("click", function () {
		const intro = more.parentElement;
		intro.classList.toggle("open");
		more.setAttribute("aria-expanded", intro.classList.contains("open"));
		more.textContent = intro.classList.contains("open") ? "Less ▴" : "About the course ▾";
	});
	function init() {
		if (!open(location.hash)) {
			const first = document.querySelector("main section");
			if (first) { document.body.dataset.tab = first.id; links.forEach(a => a.classList.toggle("active", a.getAttribute("href") === "#" + first.id)); }
		}
	}
	init();
	// on wide screens the panel ends at the bottom of the window, also while the banner is in view,
	// so that scrolling inside it reaches its last link
	const side = document.querySelector(".sidebar");
	function fitSide() {
		if (phone.matches) { side.style.maxHeight = ""; return; }
		const top = Math.max(side.getBoundingClientRect().top, 0);
		side.style.maxHeight = Math.max(window.innerHeight - top, 200) + "px";
	}
	window.addEventListener("scroll", fitSide, { passive: true });
	window.addEventListener("resize", fitSide);
	phone.addEventListener("change", fitSide);
	fitSide();
})();
"""


# ---- the link check ----------------------------------------------------------------------------
const LINK_HTML = r"(?:href|src)=\\?\"([^\"#?\\]+)"
const LINK_MD = r"\]\(([^)\s#?]+)\)"
is_relative(url) = !occursin(r"^[a-z][a-z0-9+.-]*:"i, url) && !startswith(url, "//") && !startswith(url, "/")

function check_links(site, build, notebooks, listed)
	problems = String[]
	check(from, url) = is_relative(url) && !ispath(normpath(joinpath(site, dirname(from), url))) &&
		push!(problems, "$from links to $url, which the site does not have")
	for m in eachmatch(LINK_HTML, read(joinpath(site, "index.html"), String))
		check("index.html", m.captures[1])
	end
	for nb in notebooks
		isfile(joinpath(build, nb)) || continue
		text = read(joinpath(build, nb), String)
		for m in Iterators.flatten((eachmatch(LINK_MD, text), eachmatch(LINK_HTML, text)))
			url = m.captures[1]
			# links to pages, notebooks and files only (not Markdown-like text in code)
			occursin(r"\.(html|jl|png|jpe?g|gif|svg|pdf|csv)$"i, url) && check(splitext(nb)[1] * ".html", url)
		end
	end
	for nb in setdiff(notebooks, listed)
		push!(problems, "$nb is published but not on the home page: add it to SECTIONS in site/build_index.jl (or to UNPUBLISHED in build_site.jl)")
	end
	for nb in setdiff(listed, notebooks)
		push!(problems, "$nb is on the home page (SECTIONS) but is not a committed, published notebook")
	end
	for nb in intersect(listed, notebooks)
		published(build, nb) || push!(problems, "$nb is not on the site: it has errored cells or was not exported")
	end
	return problems
end

# ---- the site ----------------------------------------------------------------------------------
function build_index(build, site, notebooks)
	rm(site; force = true, recursive = true)
	mkpath(site)
	sections = [(id = id, heading = heading, icon = icon, label = label, singular = singular, all_label = all_label, blurb = blurb, items = entries(build, list))
		for (id, heading, icon, label, singular, all_label, blurb, list) in SECTIONS]
	for s in sections
		for e in s.items
			stem = splitext(e.rel)[1]
			for ext in (".html", ".plutostate", ".jl")
				mkpath(dirname(joinpath(site, stem * ext)))
				cp(joinpath(build, stem * ext), joinpath(site, stem * ext); force = true)
			end
			localise_pluto_frontend(site, build, e)
		end
		for (i, e) in enumerate(s.items)
			add_navigation(site, e, i > 1 ? s.items[i - 1] : nothing, i < length(s.items) ? s.items[i + 1] : nothing, s.id, s.singular, s.all_label)
		end
	end
	shown = [s for s in sections if !isempty(s.items)]
	isdir(joinpath(build, "pluto_frontend")) && cp(joinpath(build, "pluto_frontend"), joinpath(site, "pluto_frontend"); force = true)
	mkpath(joinpath(site, "assets"))
	for f in ("banner.png", "banner.mp4", "banner.webm")             # (not the script that draws them)
		cp(joinpath(dirname(dirname(abspath(build))), "assets", f), joinpath(site, "assets", f); force = true)
	end

	tab_rules = join(["\tbody[data-tab=\"$(s.id)\"] #$(s.id) { display: block; }" for s in shown], "\n")
	navlinks = join(["\t<a class=\"navlink\" href=\"#$(s.id)\">$(s.heading)</a>" for s in shown], "\n")
	sidebar = join([sidebar_html(s.id, s.heading, s.icon, s.items, k == 1) for (k, s) in enumerate(shown)], "\n")
	content = join([replace(section_html(s.id, s.heading, s.icon, s.label, s.items), "</h2>" => "</h2>\n\t<p class=\"blurb\">$(escape_html(s.blurb))</p>"; count = 1) for s in shown], "\n")
	home = """
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>$COURSE</title>
<meta name="description" content="A course on applied Bayesian inference with Julia and Turing.jl at the University of St Andrews: notes, lecture slides and an exercise, as interactive Pluto notebooks.">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Source+Serif+4:opsz,wght@8..60,500;8..60,600&family=Source+Sans+3:wght@400;600&display=swap" rel="stylesheet">
<style>
$CSS_A
$tab_rules
$CSS_B
	p.blurb { margin: -8px 0 18px; color: var(--muted); }
</style>
</head>
<body>
<nav class="navbar">
	<button class="menu" type="button" aria-label="Open the contents" title="Open the contents">$MENU_ICONS</button>
	<img src="$LOGO" alt="University of St Andrews">
	<a class="brand" href="#">$COURSE</a>
	<span class="navlinks">
$navlinks
	<a class="navlink contact" href="$REPO_URL">GitHub</a>
	</span>
</nav>
<div class="hero">
	<div class="banner">$BANNER</div>
	<p>$BANNER_CAPTION</p>
</div>
<div class="scrim"></div>
<div class="layout">
<aside class="sidebar">
	<div class="side-top"><p class="side-head"><a href="#">🏠 Home</a></p>
		<button class="fold" type="button" aria-label="Fold the contents" title="Fold the contents">$FOLD_ICONS</button></div>
$sidebar
</aside>
<main>
	<div class="intro">
		<div class="titlerow">
			<img src="$LOGO" alt="University of St Andrews">
			<h1>A course on Bayesian modelling</h1>
		</div>
		<p class="meta lecturer"><b>👤 Lecturer</b> <span>Dr Lei Fang, School of Computer Science, University of St Andrews</span></p>
		<p class="meta"><b>🎯 Course</b> <span>Applied Bayesian inference for common statistical problems, such as linear and non-linear regression and classification, with some Bayesian machine learning. A free course for University of St Andrews staff and research degree students, facilitated by St Leonard's Postgraduate College and CREEM.</span></p>
		<p class="meta"><b>📂 How</b> <span>Interactive notebooks written in <a href="https://julialang.org">Julia</a> with <a href="https://plutojl.org">Pluto</a>: read them in the browser, or download the <code>.jl</code> file and open it in Pluto to run the code and use the sliders. Each notebook installs its own packages.</span></p>
		<p class="meta"><b>🚀 Start</b> <span>To run the notebooks, install Julia and Pluto as in <a href="section0_julia.html">Introduction to Julia</a>.</span></p>
		<ul>
$(join(["\t\t\t<li>$t</li>" for t in HOME_TOPICS], "\n"))
		</ul>
		<button class="more" type="button" aria-expanded="false">About the course ▾</button>
	</div>
$content
</main>
</div>
<footer>
	© Lei Fang, School of Computer Science, University of St Andrews · <a href="https://creativecommons.org/licenses/by-nc-sa/4.0/">CC BY-NC-SA 4.0</a> · <a href="$REPO_URL">GitHub repository</a>
</footer>
<script>
$SCRIPT
</script>
</body>
</html>
"""
	write(joinpath(site, "index.html"), home)
	touch(joinpath(site, ".nojekyll"))
	println(join(["$(length(s.items)) $(lowercase(s.heading))" for s in sections], ", "))

	listed = [rel for s in SECTIONS for (rel, _) in s[8]]
	problems = check_links(site, build, notebooks, listed)
	write(joinpath(build, "linkcheck.txt"), join(problems, "\n") * (isempty(problems) ? "" : "\n"))
	println(isempty(problems) ? "link check: no problems" : "link check:\n  " * join(problems, "\n  "))
	println("wrote $site")
	return problems
end
