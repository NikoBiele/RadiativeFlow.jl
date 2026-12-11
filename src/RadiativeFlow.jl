"""
    RadiativeFlow

Flow with heat transfer by convection, conduction and radiation in two dimensions.
The energy balance is a finite-volume balance on the cells of a mesh of triangles
and quadrilaterals, which are also the cells of the radiation solver
RayTraceHeatTransfer.jl. The derivatives on scattered points come from
DiscreteTensorDerivatives.jl.
"""
module RadiativeFlow

using LinearAlgebra
using SparseArrays
using DiscreteTensorDerivatives
using RayTraceHeatTransfer

# The meshing functions of RayTraceHeatTransfer.jl are exported again, so that a
# case can be set up with this package alone
export block_mesh, refine_mesh

include("types.jl")
include("Mesh/edge_table.jl")
include("Mesh/cell_geometry.jl")
include("Mesh/flow_mesh.jl")
include("Operators/value_gradients.jl")
include("Operators/cell_balance.jl")
include("Operators/diffusion.jl")
include("Operators/mass_flow.jl")
include("Operators/convection.jl")
include("Radiation/radiation_domain.jl")
include("Radiation/radiation_coupling.jl")
include("Equations/energy.jl")
include("Solvers/newton.jl")
include("Solvers/steady.jl")

export FlowMesh, flow_mesh

end