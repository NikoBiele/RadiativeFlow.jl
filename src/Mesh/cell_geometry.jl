# The geometry of the cells and the edges of a mesh.

# The centroid and the area [m^2] of every cell, from the shoelace sums over its
# corners. The coordinates are taken relative to the first corner of the cell, so
# the sums do not lose digits on a mesh that lies far from the origin. The cells
# must run counter-clockwise.
function _cell_geometry(points::Matrix{G}, cells::Matrix{Int},
                        cell_corners::Vector{Int}) where {G}
    n_cells = size(cells, 1)
    cell_centroids = Matrix{G}(undef, n_cells, 2)
    cell_areas = Vector{G}(undef, n_cells)
    for c in 1:n_cells
        n = cell_corners[c]
        x_first = points[cells[c, 1], 1]
        y_first = points[cells[c, 1], 2]
        twice_area = zero(G)
        sum_x = zero(G)
        sum_y = zero(G)
        for j in 1:n
            p = cells[c, j]
            q = cells[c, mod1(j + 1, n)]
            px = points[p, 1] - x_first
            py = points[p, 2] - y_first
            qx = points[q, 1] - x_first
            qy = points[q, 2] - y_first
            term = px * qy - qx * py
            twice_area += term
            sum_x += (px + qx) * term
            sum_y += (py + qy) * term
        end
        twice_area > 0 || error("cell $c does not run counter-clockwise")
        cell_centroids[c, 1] = x_first + sum_x / (3 * twice_area)
        cell_centroids[c, 2] = y_first + sum_y / (3 * twice_area)
        cell_areas[c] = twice_area / 2
    end
    return cell_centroids, cell_areas
end

# The midpoint, the length [m] and the unit normal of every edge. The normal is the
# direction of the edge turned clockwise. It points out of the owner, because the
# edge runs counter-clockwise around its owner.
function _edge_geometry(points::Matrix{G}, edge_points::Matrix{Int}) where {G}
    n_edges = size(edge_points, 1)
    edge_midpoints = Matrix{G}(undef, n_edges, 2)
    edge_lengths = Vector{G}(undef, n_edges)
    edge_normals = Matrix{G}(undef, n_edges, 2)
    for e in 1:n_edges
        a = edge_points[e, 1]
        b = edge_points[e, 2]
        dx = points[b, 1] - points[a, 1]
        dy = points[b, 2] - points[a, 2]
        len = hypot(dx, dy)
        len > 0 || error("points $a and $b of an edge are at the same position")
        edge_midpoints[e, 1] = (points[a, 1] + points[b, 1]) / 2
        edge_midpoints[e, 2] = (points[a, 2] + points[b, 2]) / 2
        edge_lengths[e] = len
        edge_normals[e, 1] = dy / len
        edge_normals[e, 2] = -dx / len
    end
    return edge_midpoints, edge_lengths, edge_normals
end