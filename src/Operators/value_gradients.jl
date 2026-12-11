# The gradient of a field that lives on the cells and the walls of a mesh.

# The value points of a mesh: the centroid of every cell, followed by the midpoint
# of every wall edge in the order of mesh.wall_edges. A field such as the
# temperature has one value per value point, in this order: the cells first, then
# the walls.
function _value_points(mesh::FlowMesh)
    return vcat(mesh.cell_centroids, mesh.edge_midpoints[mesh.wall_edges, :])
end

# The gradient of a field on the value points as two sparse matrices: for the
# values T, Gx * T and Gy * T are its derivatives in x and y at every value point.
# They come from second-order stencils of DiscreteTensorDerivatives.jl on the value
# points, so they are exact for a quadratic field.
function _value_gradients(mesh::FlowMesh)
    stencils = StencilSet(_value_points(mesh))
    Gx, Gy = gradient_matrix(stencils)
    return Gx, Gy
end