# The edges of a mesh, found from its table of cells.

# One entry per edge of the mesh. Edge e runs from point edge_points[e, 1] to point
# edge_points[e, 2], in the counter-clockwise direction of its owner, which is the
# first cell that has the edge. The cell on the other side is its neighbour, and an
# edge without a neighbour (0) is a wall. The cells must run counter-clockwise, with
# cell_corners[c] corners in the first columns of row c.
function _edge_table(cells::Matrix{Int}, cell_corners::Vector{Int})
    numbers = Dict{Tuple{Int, Int}, Int}()    # the edge number of every pair of points
    first_points = Int[]
    second_points = Int[]
    edge_owner = Int[]
    edge_neighbour = Int[]
    for c in axes(cells, 1)
        n = cell_corners[c]
        for j in 1:n
            p = cells[c, j]
            q = cells[c, mod1(j + 1, n)]
            key = (min(p, q), max(p, q))
            e = get(numbers, key, 0)
            if e == 0
                # the first cell at this edge is its owner
                push!(first_points, p)
                push!(second_points, q)
                push!(edge_owner, c)
                push!(edge_neighbour, 0)
                numbers[key] = length(edge_owner)
            else
                edge_neighbour[e] == 0 ||
                    error("the edge between points $p and $q belongs to more than " *
                          "two cells")
                # two counter-clockwise cells run along their shared edge in
                # opposite directions
                first_points[e] == q ||
                    error("cells $(edge_owner[e]) and $c run along the edge between " *
                          "points $p and $q in the same direction; one of them is " *
                          "not counter-clockwise")
                edge_neighbour[e] = c
            end
        end
    end
    edge_points = hcat(first_points, second_points)
    wall_edges = findall(==(0), edge_neighbour)
    return edge_points, edge_owner, edge_neighbour, wall_edges
end