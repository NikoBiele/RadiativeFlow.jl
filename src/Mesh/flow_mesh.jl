# The mesh of the flow solver, built from the tables of a mesh.

# The table of cells with four columns and counter-clockwise rows, and the number of
# corners of every cell. A triangle may come as a row of three points or as a row of
# four with one point repeated. It leaves with its last point repeated.
function _counter_clockwise_cells(points::Matrix{G},
                                  cells::AbstractMatrix{<:Integer}) where {G}
    n_cells = size(cells, 1)
    table = Matrix{Int}(undef, n_cells, 4)
    cell_corners = Vector{Int}(undef, n_cells)
    corners = Int[]
    for c in 1:n_cells
        empty!(corners)
        for p in view(cells, c, :)
            if !(p in corners)
                push!(corners, Int(p))
            end
        end
        n = length(corners)

        # twice the signed area, with coordinates relative to the first corner
        x_first = points[corners[1], 1]
        y_first = points[corners[1], 2]
        twice_area = zero(G)
        for j in 1:n
            p = corners[j]
            q = corners[mod1(j + 1, n)]
            twice_area += (points[p, 1] - x_first) * (points[q, 2] - y_first) -
                          (points[q, 1] - x_first) * (points[p, 2] - y_first)
        end
        if twice_area < 0
            reverse!(corners)
        end

        for j in 1:4
            table[c, j] = corners[min(j, n)]
        end
        cell_corners[c] = n
    end
    return table, cell_corners
end

"""
    flow_mesh(points, cells; parents = nothing)

Build the [`FlowMesh`](@ref) of a mesh from its tables: the edges with the cells on
both sides, and the geometry of the cells and the edges.

The tables are those of `RayTracingDomain2D` and are checked in the same way. Cells
that meet must share a whole edge, a quadrilateral must be convex, and no cell may
have zero area. Cell `c` of the mesh is row `c` of `cells`, so the cells keep the
order they have in the radiation solver. A cell given clockwise is turned.

# Arguments
- `points`: one row of two coordinates per point.
- `cells`: one row of point numbers per cell, in three or four columns. In a table
  of four columns a triangle repeats one of its points.

# Keyword arguments
- `parents`: for every cell, the row of the coarse cell it came from, as
  `refine_mesh` returns it. Without it every cell is its own parent.

# Example
    outline = [0.0 0.0; 2.0 0.0; 2.0 1.0; 1.0 2.0; 0.0 2.0]
    blocks = block_mesh(outline; cell_size = 0.1)
    fine = refine_mesh(blocks.points, blocks.cells, blocks.divisions)
    mesh = flow_mesh(fine.points, fine.cells; parents = fine.parents)
"""
function flow_mesh(points::AbstractMatrix{<:Real}, cells::AbstractMatrix{<:Integer};
                   parents = nothing)
    # this runs the table checks of the radiation solver; its result is not needed
    boundaryEdges(points, cells)

    xy = Matrix{float(eltype(points))}(points)
    table, cell_corners = _counter_clockwise_cells(xy, cells)
    n_cells = size(table, 1)
    if parents === nothing
        cell_parents = collect(1:n_cells)
    else
        length(parents) == n_cells ||
            error("parents has $(length(parents)) entries for $n_cells cells")
        cell_parents = Vector{Int}(parents)
    end

    edge_points, edge_owner, edge_neighbour, wall_edges =
        _edge_table(table, cell_corners)
    cell_centroids, cell_areas = _cell_geometry(xy, table, cell_corners)
    edge_midpoints, edge_lengths, edge_normals = _edge_geometry(xy, edge_points)

    return FlowMesh(xy, table, cell_corners, cell_parents, edge_points, edge_owner,
                    edge_neighbour, wall_edges, cell_centroids, cell_areas,
                    edge_midpoints, edge_lengths, edge_normals)
end