using RadiativeFlow
using SparseArrays
using Test

println("RadiativeFlow.jl tests")
@testset "RadiativeFlow.jl" begin
    include("test_flow_mesh.jl")
    include("test_diffusion.jl")
end