module SparseInverse

using Artifacts
using Libdl
using SparseArrays
using LinearAlgebra

const libsparseinv = joinpath(
    artifact"SparseInverse",
    Sys.iswindows() ? "bin" : "lib",
    "libsparseinv." * Libdl.dlext,
)

export sparseinv_sym


"""
    sparseinv_sym(L::SparseMatrixCSC{<:Real, <:Integer}, d::AbstractVector{<:Real}) -> SparseMatrixCSC{Float64, Int}

Compute the symmetric sparse inverse subset ``Z`` (Takahashi equations) for
``A = (L + I) D (L + I)^T``, where `L` must be strictly lower triangular
(no diagonal or upper-triangular structural entries allowed) and `d` is the
diagonal vector of `D`.

Returns a symmetric `SparseMatrixCSC{Float64, Int}` containing the diagonal
and the nonzero pattern of `L + L'`.
"""
function sparseinv_sym(L::SparseMatrixCSC{<:Real,<:Integer}, d::AbstractVector{<:Real})
    n = size(L, 1)
    size(L, 2) == n || throw(DimensionMismatch("L must be square, got $(size(L))"))
    length(d) == n || throw(DimensionMismatch("length(d) must equal n = $n, got $(length(d))"))

    # Verify that L is strictly lower triangular (i > j for all stored entries)
    for j in 1:n
        for p in L.colptr[j]:(L.colptr[j+1]-1)
            i = L.rowval[p]
            if i == j
                throw(ArgumentError("L must be strictly lower triangular, but found a diagonal entry at ($i, $j)"))
            elseif i < j
                throw(ArgumentError("L must be strictly lower triangular, but found an upper-triangular entry at ($i, $j)"))
            end
        end
    end

    # Convert values to Float64 while keeping 1-based Julia CSC structure
    L_f64 = SparseMatrixCSC{Float64,Int}(L)

    # Convert 1-based Julia indices to 0-based C indices (Cssize_t == ptrdiff_t)
    Lp0 = Cssize_t.(L_f64.colptr .- 1)
    Li0 = Cssize_t.(L_f64.rowval .- 1)
    Lx = L_f64.nzval
    d_vec = Vector{Float64}(d)

    Zdiag = Vector{Float64}(undef, n)
    Zx = Vector{Float64}(undef, length(Lx))
    Work = Vector{Float64}(undef, 2 * n)

    ret = ccall(
        (:sparseinv_sym, libsparseinv),
        Cint,
        (Cssize_t, Ptr{Cssize_t}, Ptr{Cssize_t}, Ptr{Cdouble}, Ptr{Cdouble},
            Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}),
        n, Lp0, Li0, Lx, d_vec, Zdiag, Zx, Work
    )

    ret == 1 || throw(ArgumentError("sparseinv_sym failed (invalid input structure or zero diagonal entry in d)"))

    # Reconstruct full symmetric SparseMatrixCSC using the original 1-based colptr/rowval
    Z_lower = SparseMatrixCSC(n, n, copy(L_f64.colptr), copy(L_f64.rowval), Zx)
    return Z_lower + Z_lower' + spdiagm(0 => Zdiag)
end

"""
    sparseinv_sym(L::SparseMatrixCSC{<:Real, <:Integer}, d::AbstractVector{<:Real}, p::AbstractVector{<:Integer}) -> SparseMatrixCSC{Float64, Int}

Compute the symmetric sparse inverse subset for a permuted factorization
``M[p, p] = (L + I) D (L + I)^T`` and permute the result back to the original
ordering of ``M`` via `Z_perm[invperm(p), invperm(p)]`.
"""
function sparseinv_sym(
    L::SparseMatrixCSC{<:Real,<:Integer},
    d::AbstractVector{<:Real},
    p::AbstractVector{<:Integer},
)
    n = size(L, 1)
    isperm(p) && length(p) == n || throw(ArgumentError("p must be a valid permutation of 1:$n"))

    Z_perm = sparseinv_sym(L, d)
    pinv = invperm(p)
    return Z_perm[pinv, pinv]
end

"""
    sparseinv_sym(F::SparseArrays.CHOLMOD.Factor{<:Real}) -> SparseMatrixCSC{Float64, Int}

Compute the symmetric sparse inverse subset directly from a `CHOLMOD.Factor`
returned by `cholesky` or `ldlt`, automatically handling fill-reducing permutations.
"""
function sparseinv_sym(F::SparseArrays.CHOLMOD.Factor{<:Real})
    issuccess(F) || throw(ArgumentError("CHOLMOD factorization was not successful"))

    L, d = try
        L_raw = sparse(F.L)
        diag_L = diag(L_raw)
        tril(L_raw * Diagonal(1.0 ./ diag_L), -1), diag_L .^ 2
    catch err
        err isa SparseArrays.CHOLMOD.CHOLMODException || rethrow(err)
        LD = sparse(F.LD)
        tril(LD, -1), diag(LD)
    end

    return sparseinv_sym(L, d, F.p)
end

end # module SparseInverse
