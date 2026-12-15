# Note: These internal functions are here to avoid a dependency on Distributions.jl,
# which currently does not implement GPD fitting anyways. They are not methods of
# functions in Statistics/StatsBase

"""
    GeneralizedPareto{T<:Real}

The generalized Pareto distribution.

# Constructor

    GeneralizedPareto(μ, σ, k)

Construct the generalized Pareto distribution (GPD) with location parameter ``μ``, scale
parameter ``σ`` and shape parameter ``k``.

!!! note

    The shape parameter ``k`` is equivalent to the commonly used shape parameter ``ξ``.
    This is the same parameterization used by [VehtariSimpson2021](@citet) and is related to
    that used by [ZhangStephens2009](@citet) as ``k \\mapsto -k``.
"""
struct GeneralizedPareto{T}
    μ::T
    σ::T
    k::T
end
GeneralizedPareto(μ, σ, k) = GeneralizedPareto(Base.promote(μ, σ, k)...)

# logarithm of the quantile of `GeneralizedPareto(0, 1, k)` at `p`
function _log_standard_quantile(k::Real, p::Real)
    nlog1pp = -log1p(-p)
    if abs(k) < eps()
        return log(nlog1pp)
    elseif k > 0
        return LogExpFunctions.logexpm1(k * nlog1pp) - log(k)
    else
        return LogExpFunctions.log1mexp(k * nlog1pp) - log(-k)
    end
end

#
# empirical bayes
#

"""
    fit_gpd(x; μ=0, kwargs...)

Fit a [`GeneralizedPareto`](@ref) with location `μ` to the data `x`.

The fit is performed using the Empirical Bayes method of [ZhangStephens2009](@citet).

# Keywords

  - `prior_adjusted::Bool=true`, If `true`, a weakly informative Normal prior centered on
    ``\\frac{1}{2}`` is used for the shape ``k``.
  - `sorted::Bool=issorted(x)`: If `true`, `x` is assumed to be sorted. If `false`, a sorted
    copy of `x` is made.
  - `min_points::Int=30`: The minimum number of quadrature points to use when estimating the
    posterior mean of ``\\theta = \\frac{\\xi}{\\sigma}``.

# References

  - [ZhangStephens2009](@cite) Zhang & Stephens, Technometrics 51:3 (2009)
"""
function fit_gpd(x::AbstractArray; prior_adjusted::Bool=true, kwargs...)
    tail_dist = fit_gpd_empiricalbayes(x; kwargs...)
    if prior_adjusted && !_is_uniform(tail_dist)
        return prior_adjust_shape(tail_dist, length(x))
    else
        return tail_dist
    end
end

_is_uniform(d::GeneralizedPareto) = iszero(d.σ) && isone(-d.k)

# Note: our k is ZhangStephens2009's -k, and our θ is ZhangStephens2009's -θ

function fit_gpd_empiricalbayes(
    x::AbstractArray; μ=zero(eltype(x)), sorted::Bool=issorted(vec(x)), min_points::Int=30
)
    # fitting is faster when the data are sorted
    xsorted = sorted ? vec(x) : sort(vec(x))
    xmin = first(xsorted)
    xmax = last(xsorted)
    if xmin ≈ xmax
        # support is nearly a point. solution is not unique; any solution satisfying the
        # constraints σ/k ≈ 0 and k < 0 is acceptable. we choose the k = -1 solution, i.e.
        # the uniform distribution
        return GeneralizedPareto(μ, xmax - μ, -1)
    end
    xmax_μ = xmax - μ
    logr = map(xi -> log(xi - μ) - log(xmax_μ), xsorted)
    k, logσ = _fit_gpd_logratios(logr, min_points)
    return GeneralizedPareto(μ, exp(logσ) * xmax_μ, k)
end

# Fit a generalized Pareto distribution with location 0 to the exceedances given by `logr`,
# the sorted logarithms of the exceedances relative to the largest one. Return the shape `k`
# and the logarithm of the scale relative to the largest exceedance.
#
# The estimate of θ = k/σ is its posterior mean, computed with quadrature over a grid of
# `min_points + floor(sqrt(length(logr)))` points uniformly spaced on the quantiles of an
# empirical prior, and k is its MLE given θ. In units of the first quartile x₂₅ of the
# exceedances, the grid of φ = θ x₂₅ is bounded, so only the ratios ρᵢ = xᵢ / x₂₅ can
# overflow or underflow.
function _fit_gpd_logratios(logr::AbstractVector{T}, min_points::Int) where {T<:Real}
    if -expm1(first(logr)) ≤ sqrt(eps(T))
        # support is nearly a point, see `fit_gpd_empiricalbayes`
        return -one(T), zero(T)
    end
    n = length(logr)
    logr₂₅ = logr[max(fld(n + 2, 4), 1)]
    ρ = exp.(logr .- logr₂₅)
    # the empirical prior of Zhang & Stephens (2009) for φ is
    # GeneralizedPareto(-r₂₅, 1/6, 1/2), whose quantiles are z/6 - r₂₅ with
    # z = 2 expm1(-log1p(-p) / 2)
    r₂₅ = exp(logr₂₅)
    p = uniform_probabilities(T, min_points + floor(Int, sqrt(n)))
    φ = map(pⱼ -> expm1(-log1p(-pⱼ) / 2) / 3 - r₂₅, p)
    # profile log-likelihood up to a constant, with σ / x₂₅ = k/φ
    lθ = map(φ) do φⱼ
        kⱼ = _gpd_k_given_φ(ρ, logr, logr₂₅, φⱼ)
        return -n * (log(kⱼ / φⱼ) + kⱼ + 1)
    end
    # posterior mean of φ, with the weights relative to the largest one
    w = (lθ .= exp.(lθ .- maximum(lθ)))
    φ_hat = mapreduce(*, +, w, φ) / sum(w)
    k = _gpd_k_given_φ(ρ, logr, logr₂₅, φ_hat)
    return k, log(k / φ_hat) + logr₂₅
end

# MLE of the shape given φ = θ x₂₅, the mean of log1p.(φ .* ρ). A product that overflows is
# replaced by its logarithm log(φ) + log(ρᵢ).
function _gpd_k_given_φ(ρ, logr, logr₂₅, φ)
    return Statistics.mean(eachindex(ρ, logr)) do i
        t = φ * ρ[i]
        return isfinite(t) ? log1p(t) : log(φ) + (logr[i] - logr₂₅)
    end
end

function prior_adjust_shape(d::GeneralizedPareto, n, k_prior=1//2, nobs=10)
    k = (n * d.k + nobs * k_prior) / (n + nobs)
    return GeneralizedPareto(d.μ, d.σ, k)
end
