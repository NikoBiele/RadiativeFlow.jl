using RadiativeFlow
using RayTraceHeatTransfer
using SparseArrays
using Test

println("RadiativeFlow.jl tests")
@testset "RadiativeFlow.jl" begin
    include("test_flow_mesh.jl")
    include("test_diffusion.jl")
    include("test_radiation.jl")
    include("test_convection.jl")
    include("test_newton.jl")
    include("test_energy.jl")
end