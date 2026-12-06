# Draws the home-page banner: assets/banner.mp4 and assets/banner.webm (animated) and assets/banner.png
# (the still, for readers who ask for reduced motion, and the video's poster).
#
# Four Metropolis-Hastings chains explore a posterior (a banana-shaped ridge and two modes, drawn as
# contours). Each chain leaves a fading trail; its samples stay as dots, so the dots fill in the
# contours; along the bottom, the histogram of the samples' horizontal coordinate grows towards the
# posterior's marginal density (the line). The samples then fade and the loop starts again.
#
#     julia --project=<an environment with Plots> assets/make_banner.jl
using Plots, Random, LinearAlgebra
gr()

# ---- the posterior: an unnormalised density, mostly on [-10, 10] × [-1.4, 2.4] -----------------------
const XL, YL = (-10.0, 10.0), (-2.5, 2.5)
logsumexp(v) = (m = maximum(v); m + log(sum(exp.(v .- m))))
function logp(x, y)
	banana = -0.5 * ((x + 3.2) / 3.0)^2 - 0.5 * ((y - 1.25 + 0.035 * (x + 3.2)^2) / 0.3)^2
	mode1 = -0.5 * ((x - 4.6) / 1.1)^2 - 0.5 * ((y - 0.75) / 0.5)^2 + log(0.8)
	mode2 = -0.5 * ((x - 7.6) / 0.9)^2 - 0.5 * ((y - 0.15) / 0.4)^2 + log(0.45)
	return logsumexp([banana, mode1, mode2])
end

# the marginal density of x, by summing over a fine y grid, normalised on the x grid
xs = range(XL..., length=400); ys_fine = range(-3.0, 4.0, length=500)
marg = [sum(exp(logp(x, y)) for y in ys_fine) for x in xs]
marg ./= sum(marg) * step(xs)

# ---- the chains -------------------------------------------------------------------------------------
rng = MersenneTwister(2026)
const NCHAIN, STEPS_PER_FRAME, NFRAMES = 4, 6, 130
starts = [(-9.0, 2.0), (-1.0, -1.2), (3.0, 2.1), (9.2, -1.1)]
chains = [Tuple{Float64, Float64}[s] for s in starts]
proposal = (0.9, 0.3)
function mh_step(rng, (x, y))
	x2, y2 = x + proposal[1] * randn(rng), y + proposal[2] * randn(rng)
	return log(rand(rng)) < logp(x2, y2) - logp(x, y) ? (x2, y2) : (x, y)
end
for _ in 1:NFRAMES * STEPS_PER_FRAME, c in chains
	push!(c, mh_step(rng, c[end]))
end
const BURN = 40                                        # the first steps are shown but not counted

# ---- drawing ----------------------------------------------------------------------------------------
bg = RGB(0.043, 0.114, 0.2)
cmap = cgrad(:viridis)
chain_colours = [RGB(1.0, 0.85, 0.35), RGB(0.98, 0.55, 0.45), RGB(0.55, 0.85, 0.95), RGB(0.70, 0.95, 0.55)]
gx = range(XL..., length=240); gy = range(-1.7, 2.6, length=140)
Z = [logp(x, y) for y in gy, x in gx]
levels = maximum(Z) .- [0.3, 1.0, 2.0, 3.2, 4.6]
const HIST_BASE, HIST_TOP = -2.42, -1.85                # the band of the histogram
edges = range(XL..., length=61)

function draw_frame(k; fade = 1.0, trail = true)
	plt = plot(size=(1800, 480), background_color=bg, legend=false, framestyle=:none,
		xlims=XL, ylims=YL, margin=-2Plots.mm, aspect_ratio=:none)
	for (i, ℓ) in enumerate(levels)                     # the posterior's contours
		contour!(plt, gx, gy, Z; levels=[ℓ], color=cmap[1.0 - 0.13i], linewidth=1.4, alpha=0.75, colorbar=false)
	end
	n = 1 + k * STEPS_PER_FRAME                         # steps of each chain so far
	pts = [p for c in chains for p in c[min(BURN, n):n]]
	if !isempty(pts) && fade > 0
		for (c, col) in zip(chains, chain_colours)        # the samples, coloured by chain
			q = c[min(BURN, n):n]
			scatter!(plt, first.(q), last.(q), markersize=2.0, markerstrokewidth=0, color=col, alpha=0.5fade)
		end
		# the histogram of the samples' x, scaled as a density, against the marginal
		h = zeros(length(edges) - 1)
		for (x, _) in pts
			b = searchsortedlast(edges, x); 1 <= b < length(edges) && (h[b] += 1)
		end
		h ./= length(pts) * step(edges)
		scale = (HIST_TOP - HIST_BASE) / maximum(marg)
		for b in eachindex(h)
			h[b] > 0 || continue
			x0, x1 = edges[b] + 0.02, edges[b + 1] - 0.02
			plot!(plt, [x0, x1, x1, x0], HIST_BASE .+ [0, 0, h[b], h[b]] .* scale, seriestype=:shape,
				color=cmap[0.55], alpha=0.55fade, linewidth=0)
		end
	end
	scale = (HIST_TOP - HIST_BASE) / maximum(marg)
	plot!(plt, xs, HIST_BASE .+ marg .* scale, color=RGB(0.9, 0.9, 0.9), linewidth=1.6, alpha=0.8)
	if trail                                            # each chain: a fading trail and its current state
		for (c, col) in zip(chains, chain_colours)
			seg = c[max(1, n - 24):n]
			for j in 2:length(seg)
				plot!(plt, [seg[j - 1][1], seg[j][1]], [seg[j - 1][2], seg[j][2]], color=col, linewidth=1.8, alpha=0.15 + 0.8 * j / length(seg))
			end
			scatter!(plt, [c[n][1]], [c[n][2]], markersize=7, markerstrokewidth=0, color=col)
		end
	end
	return plt
end

anim = Animation()
for k in 0:NFRAMES - 1
	frame(anim, draw_frame(k))
end
for _ in 1:24                                           # hold
	frame(anim, draw_frame(NFRAMES - 1))
end
for f in range(1, 0, length=16)                         # the samples fade, and the loop starts again
	frame(anim, draw_frame(NFRAMES - 1; fade = f))
end
mp4(anim, joinpath(@__DIR__, "banner.mp4"), fps=12)
run(`$(Plots.FFMPEG.ffmpeg()) -y -loglevel error -i $(joinpath(@__DIR__, "banner.mp4")) -c:v libvpx-vp9 -b:v 0 -crf 40 $(joinpath(@__DIR__, "banner.webm"))`)
savefig(draw_frame(NFRAMES - 1; trail = false), joinpath(@__DIR__, "banner.png"))
