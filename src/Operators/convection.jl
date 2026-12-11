# The value that a flow carries across the edges of a mesh.

# The matrix that takes the values at the value points (cell centroids first, then
# wall midpoints) to the value carried across every edge by the mass flows
# `mass_flows` [kg/(m s)], which are counted out of the owner of each edge.
#
# The carried value is that of the upstream side of the edge:
#   - flow out of the owner (or no flow): the owner cell,
#   - flow into the owner through an interior edge: the neighbour cell,
#   - flow into the owner through a wall edge: the wall value of that edge.
#
# With `scheme = :upwind` the row holds that value alone, which is first order.
# With `scheme = :reconstructed` the upstream gradient, from the stencil gradient
# matrices `Gx` and `Gy`, times the offset from the upstream value point to the edge
# midpoint is added, which is second order. A wall value sits at the edge midpoint
# already, so its offset is zero and it is carried as it is.
#
# The matrix carries no property and no flow rate: the convected heat flow out of
# the owner is cp times the mass flow times the row. It depends on the mass flows
# only through their directions.
function _face_value_matrix(
    mesh::FlowMesh{G},
    Gx::SparseMatrixCSC,
    Gy::SparseMatrixCSC,
    mass_flows::AbstractVector;
    scheme::Symbol = :upwind,
) where {G}
    n_cells = size(mesh.cells, 1)
    n_edges = length(mesh.edge_owner)
    n_walls = length(mesh.wall_edges)
    n_values = n_cells + n_walls
    if length(mass_flows) != n_edges
        throw(ArgumentError("mass_flows must hold one value per edge"))
    end
    if size(Gx) != (n_values, n_values) || size(Gy) != (n_values, n_values)
        throw(ArgumentError("Gx and Gy must be square over the value points"))
    end
    if scheme != :upwind && scheme != :reconstructed
        throw(ArgumentError("scheme must be :upwind or :reconstructed"))
    end

    wall_value = zeros(Int, n_edges)
    wall_value[mesh.wall_edges] = n_cells .+ (1:n_walls)

    upstream = Vector{Int}(undef, n_edges)
    for e in 1:n_edges
        if mass_flows[e] >= 0
            upstream[e] = mesh.edge_owner[e]
        elseif mesh.edge_neighbour[e] == 0
            upstream[e] = wall_value[e]
        else
            upstream[e] = mesh.edge_neighbour[e]
        end
    end
    select = sparse(1:n_edges, upstream, ones(G, n_edges), n_edges, n_values)
    if scheme == :upwind
        return select
    end

    offsets = mesh.edge_midpoints .- _value_points(mesh)[upstream, :]
    return select + Diagonal(offsets[:, 1]) * (select * Gx) +
           Diagonal(offsets[:, 2]) * (select * Gy)
end