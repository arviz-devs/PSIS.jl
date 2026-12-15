using Distributions
using PSIS
using StableRNGs
using Test

@testset "Generalized Pareto distribution" begin
    @testset "fit_gpd" begin
        @testset for μ in (-1, 5), σ in (0.5, 1.0, 2.0), k in (-1.0, 0.0, 0.3, 1.0, 2.0)
            d = Distributions.GeneralizedPareto(μ, σ, k)
            rng = StableRNG(42)
            x = rand(rng, d, 100_000)
            dhat = PSIS.fit_gpd(x; μ=μ, min_points=80)
            @test dhat.μ == μ
            @test dhat.σ ≈ σ atol = 0.02
            @test dhat.k ≈ k atol = 0.02
            dhat2 = PSIS.fit_gpd(x; prior_adjusted=false, μ=μ, min_points=80)
            @test dhat ≠ dhat2
            @test dhat == PSIS.prior_adjust_shape(dhat2, length(x))
        end
        @testset "nearly uniform" begin
            x = ones(200_000)
            dhat = PSIS.fit_gpd(x; μ=1.0, min_points=80)
            @test dhat.μ == 1.0
            @test dhat.σ == 0.0
            @test dhat.k == -1
        end
        @testset "support nearly a point above μ" begin
            dhat = PSIS.fit_gpd(fill(2.0, 100); prior_adjusted=false)
            @test dhat.σ == 2.0
            @test dhat.k == -1
        end
        @testset "data that are nearly constant but not relative to μ" begin
            μ = 1e8
            x = μ .+ rand(StableRNG(1), Distributions.GeneralizedPareto(0, 0.01, 0.3), 1000)
            dhat = PSIS.fit_gpd(x; μ=μ)
            dhat_shifted = PSIS.fit_gpd(x .- μ)
            @test dhat.σ == dhat_shifted.σ
            @test dhat.k == dhat_shifted.k
        end
    end

    @testset "_log_standard_quantile" begin
        @testset for k in (-2.0, -1e-10, 0.0, 1e-10, 0.5, 3000.0), p in (0.01, 0.5, 0.99)
            L = -log1p(-big(p))
            logq = iszero(k) ? log(L) : log(expm1(k * L) / k)
            @test PSIS._log_standard_quantile(k, p) ≈ logq
        end
    end
end
