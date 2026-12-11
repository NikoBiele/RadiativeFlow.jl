# The radiation domain on the cells of a flow mesh.

# The domain of RayTraceHeatTransfer.jl that shares its cells and walls with a flow
# mesh: one radiation element per cell, and one per wall edge in the order of
# mesh.wall_edges. The radiative properties are those of the domain constructor:
# the absorption and scattering coefficients of the cells [1/m] and the emissivity
# of the walls, each as one number, a vector with one entry per cell or per wall,
# or a function of position.
#
# The conditions of the domain are left at their defaults. The coupling takes the
# temperatures from the flow solver and does not read them. The domain comes back
# untraced: tracing and smoothing are done by the caller, who chooses the number
# of rays.
function _radiation_domain(mesh::FlowMesh; kappa = 0.0, sigma_s = 0.0, epsilon = 1.0,
                           verbose::Bool = false)
    walls = mesh.edge_points[mesh.wall_edges, :]
    return RayTracingDomain2D(mesh.points, mesh.cells; walls = walls, Ndiv = 1,
                              kappa = kappa, sigma_s = sigma_s, epsilon = epsilon,
                              verbose = verbose)
end