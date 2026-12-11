# The diffusive flux through the edges of a mesh.

# The matrix of the normal gradient at every edge. For a field T on the value
# points (the cells, then the walls), row e of the product is the length of edge e
# times the derivative of T along the edge normal, out of the owner:
#
#     len * [ (T2 - T1) / (d . n) + g . (n - d / (d . n)) ]
#
# T1 is the value of the owner. T2 is the value of the neighbour, or of the wall at
# a wall edge. d is the line from the owner's centroid to the point of T2, n is the
# unit normal of the edge, and g is the gradient of T from Gx and Gy: the mean of
# the two cells, or the owner's gradient at a wall.
#
# The first term is the two-point difference, which is the whole derivative where
# d is along n. The second term corrects it where the mesh is not orthogonal. With
# gradients that are exact for a linear field, the row is exact for a linear field.
#
# A diffusive flow out of the owner is minus the diffusivity times this row: the
# heat flow [W/m] is -k times it, with the conductivity k [W/(m K)].
function _normal_gradient_matrix(mesh::FlowMesh{G}, Gx::SparseMatrixCSC,
                                 Gy::SparseMatrixCSC) where {G}
    n_cells = size(mesh.cells, 1)
    n_edges = length(mesh.edge_owner)
    n_walls = length(mesh.wall_edges)
    n_values = n_cells + n_walls
    if size(Gx) != (n_values, n_values) || size(Gy) != (n_values, n_values)
        error("Gx and Gy must be $n_values by $n_values, one row per value point")
    end

    # the wall number of every wall edge, which places its value after the cells
    wall_number = zeros(Int, n_edges)
    wall_number[mesh.wall_edges] .= 1:n_walls

    # the two-point part has two entries per edge
    rows = Vector{Int}(undef, 2 * n_edges)
    cols = Vector{Int}(undef, 2 * n_edges)
    vals = Vector{G}(undef, 2 * n_edges)

    # the average that takes the gradients at the value points to the edges has two
    # entries per inner edge and one per wall edge
    n_average = 2 * n_edges - n_walls
    average_rows = Vector{Int}(undef, n_average)
    average_cols = Vector{Int}(undef, n_average)
    average_vals = Vector{G}(undef, n_average)

    # the factors len * (n - d / (d . n)) on the averaged gradient
    correction_x = Vector{G}(undef, n_edges)
    correction_y = Vector{G}(undef, n_edges)

    n = 0
    for e in 1:n_edges
        owner = mesh.edge_owner[e]
        neighbour = mesh.edge_neighbour[e]
        if neighbour > 0
            second = neighbour
            x_second = mesh.cell_centroids[neighbour, 1]
            y_second = mesh.cell_centroids[neighbour, 2]
            n += 1
            average_rows[n] = e
            average_cols[n] = owner
            average_vals[n] = one(G) / 2
            n += 1
            average_rows[n] = e
            average_cols[n] = neighbour
            average_vals[n] = one(G) / 2
        else
            second = n_cells + wall_number[e]
            x_second = mesh.edge_midpoints[e, 1]
            y_second = mesh.edge_midpoints[e, 2]
            n += 1
            average_rows[n] = e
            average_cols[n] = owner
            average_vals[n] = one(G)
        end

        dx = x_second - mesh.cell_centroids[owner, 1]
        dy = y_second - mesh.cell_centroids[owner, 2]
        nx = mesh.edge_normals[e, 1]
        ny = mesh.edge_normals[e, 2]
        dn = dx * nx + dy * ny
        dn > 0 || error("edge $e: the line from its owner to its second point does " *
                        "not cross the edge outwards")
        len = mesh.edge_lengths[e]

        rows[2 * e - 1] = e
        cols[2 * e - 1] = owner
        vals[2 * e - 1] = -len / dn
        rows[2 * e] = e
        cols[2 * e] = second
        vals[2 * e] = len / dn
        correction_x[e] = len * (nx - dx / dn)
        correction_y[e] = len * (ny - dy / dn)
    end

    two_point = sparse(rows, cols, vals, n_edges, n_values)
    average = sparse(average_rows, average_cols, average_vals, n_edges, n_values)
    return two_point + Diagonal(correction_x) * (average * Gx) +
           Diagonal(correction_y) * (average * Gy)
end