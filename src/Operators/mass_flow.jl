# The mass flows through the edges of a mesh, from the mass streamfunction.

# The matrix that takes the mass streamfunction psi [kg/(m s)] at the mesh points to
# the mass flow through every edge [kg/(m s)], out of the edge's owner: psi at the
# second point of the edge minus psi at its first point.
#
# The edges of a cell form a closed loop, so the differences around a cell sum to
# zero for any psi: the cell balance of these mass flows vanishes exactly, which is
# the conservation of mass. No mass crosses an edge whose two points have the same
# psi, so a wall with one value of psi along it is closed.
function _edge_difference_matrix(mesh::FlowMesh{G}) where {G}
    n_points = size(mesh.points, 1)
    n_edges = length(mesh.edge_owner)
    rows = vcat(1:n_edges, 1:n_edges)
    cols = vcat(mesh.edge_points[:, 1], mesh.edge_points[:, 2])
    vals = vcat(fill(-one(G), n_edges), fill(one(G), n_edges))
    return sparse(rows, cols, vals, n_edges, n_points)
end