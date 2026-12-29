using SparseInverse
using Documenter

DocMeta.setdocmeta!(SparseInverse, :DocTestSetup, :(using SparseInverse); recursive=true)

makedocs(;
    modules=[SparseInverse],
    authors="Thomas Leveringhaus",
    sitename="SparseInverse.jl",
    format=Documenter.HTML(;
        canonical="https://100110110101.github.io/SparseInverse.jl",
        edit_link="master",
        assets=String[],
    ),
    pages=[
        "Home" => "index.md",
    ],
)

deploydocs(;
    repo="github.com/100110110101/SparseInverse.jl",
    devbranch="master",
)
