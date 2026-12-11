# The balance of every cell over its edges.

# The matrix that sums the flows through the edges of every cell. Given the flow
# through every edge, counted out of the edge's owner, the product is the net flow
# out of every cell. An edge counts +1 for its owner and -1 for its neighbour, and
# a wall edge counts for its owner alone. Summed over all cells, the inner edges
# cancel and the flows through the walls remain.
function _cell_balance_matrix(mesh::FlowMesh{G}) where {G}
    n_cells = size(mesh.cells, 1)
    n_edges = length(mesh.edge_owner)
    n_entries = 2 * n_edges - length(mesh.wall_edges)
    rows = Vector{Int}(undef, n_entries)
    cols = Vector{Int}(undef, n_entries)
    vals = Vector{G}(undef, n_entries)
    n = 0
    for e in 1:n_edges
        n += 1
        rows[n] = mesh.edge_owner[e]
        cols[n] = e
        vals[n] = one(G)
        if mesh.edge_neighbour[e] > 0
            n += 1
            rows[n] = mesh.edge_neighbour[e]
            cols[n] = e
            vals[n] = -one(G)
        end
    end
    return sparse(rows, cols, vals, n_cells, n_edges)
end