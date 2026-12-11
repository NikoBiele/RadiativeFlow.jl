# All structs of the package are defined in this file.

"""
    FlowMesh{G}

A mesh of triangles and quadrilaterals with what a finite-volume balance on its
cells needs: the tables of the mesh, its edges with the cells on both sides, and
the geometry of the cells and the edges. It is built by `flow_mesh` and is not
changed afterwards.

A matrix has one row per point, cell or edge. Lengths are in metres.

# Fields
- `points`: the two coordinates of every point.
- `cells`: the four point numbers of every cell, counter-clockwise. A triangle
  repeats its last point.
- `cell_corners`: the number of corners of every cell, 3 or 4.
- `parents`: for every cell, the row of the coarse cell it came from when the mesh
  was divided, or its own row when it was not.
- `edge_points`: the two point numbers of every edge. The edge runs from the first
  to the second, in the counter-clockwise direction of its owner.
- `edge_owner`: the cell that gives every edge its direction.
- `edge_neighbour`: the cell on the other side of every edge, or 0 at a wall.
- `wall_edges`: the numbers of the edges at a wall, which belong to one cell only.
- `cell_centroids`: the two coordinates of the centroid of every cell.
- `cell_areas`: the area of every cell [m^2].
- `edge_midpoints`: the two coordinates of the midpoint of every edge.
- `edge_lengths`: the length of every edge.
- `edge_normals`: the two components of the unit normal of every edge. It points
  out of the owner and into the neighbour.
"""
struct FlowMesh{G<:AbstractFloat}
    points::Matrix{G}
    cells::Matrix{Int}
    cell_corners::Vector{Int}
    parents::Vector{Int}
    edge_points::Matrix{Int}
    edge_owner::Vector{Int}
    edge_neighbour::Vector{Int}
    wall_edges::Vector{Int}
    cell_centroids::Matrix{G}
    cell_areas::Vector{G}
    edge_midpoints::Matrix{G}
    edge_lengths::Vector{G}
    edge_normals::Matrix{G}
end