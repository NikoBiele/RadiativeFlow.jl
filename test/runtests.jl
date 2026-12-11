using RadiativeFlow
using Test

println("RadiativeFlow.jl tests")
@testset "RadiativeFlow.jl" begin
    include("test_flow_mesh.jl")
end