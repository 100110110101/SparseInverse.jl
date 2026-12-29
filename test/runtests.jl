using SparseInverse
using SparseArrays
using LinearAlgebra
using Test

@testset "SparseInverse.jl" begin
    @testset "sparseinv_sym" begin
        n = 50
        S = sprand(n, n, 0.1)
        M = sparse(S + S' + 10I)

        # Compute full dense inverse via LinearAlgebra as ground truth
        Z_full = inv(Matrix(M))

        # 1. Explicit L, d (unpermuted)
        F_noperm = cholesky(Symmetric(M); perm=1:n)
        L_chol = sparse(F_noperm.L)
        d = diag(L_chol) .^ 2
        L = tril(L_chol * Diagonal(1.0 ./ diag(L_chol)), -1)

        Z = sparseinv_sym(L, d)
        @test isapprox(diag(Z), diag(Z_full), rtol=1e-12, atol=1e-14)
        for (i, j, val) in zip(findnz(Z)...)
            @test isapprox(val, Z_full[i, j], rtol=1e-12, atol=1e-14)
        end

        # Must throw ArgumentError if L contains diagonal or upper-triangular entries
        @test_throws ArgumentError sparseinv_sym(L + I, d)
        @test_throws ArgumentError sparseinv_sym(L + L', d)

        # 2. LL^T factorization via cholesky (with automatic CHOLMOD AMD permutation)
        F_chol = cholesky(Symmetric(M))
        @test !issorted(F_chol.p) # Verify that CHOLMOD actually used a non-trivial permutation
        Z_chol = sparseinv_sym(F_chol)
        @test isapprox(diag(Z_chol), diag(Z_full), rtol=1e-12, atol=1e-14)
        for (i, j, val) in zip(findnz(Z_chol)...)
            @test isapprox(val, Z_full[i, j], rtol=1e-12, atol=1e-14)
        end

        # 3. LDL^T factorization via ldlt (with automatic CHOLMOD AMD permutation)
        F_ldlt = ldlt(Symmetric(M))
        @test !issorted(F_ldlt.p) # Verify that CHOLMOD actually used a non-trivial permutation
        Z_ldlt = sparseinv_sym(F_ldlt)
        @test isapprox(diag(Z_ldlt), diag(Z_full), rtol=1e-12, atol=1e-14)
        for (i, j, val) in zip(findnz(Z_ldlt)...)
            @test isapprox(val, Z_full[i, j], rtol=1e-12, atol=1e-14)
        end
    end
end
