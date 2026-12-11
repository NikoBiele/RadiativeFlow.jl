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

"""
    RadiationCoupling{G}

The radiation of a traced and smoothed domain in the form the flow solver uses.
Everything is in the order of the value points of the flow mesh: the cells, then
the walls.

With the temperatures `T` of the value points [K], the radiative heat source of
every value point is

    Q = exchange * (emission .* T .^ 4)

It is the power an element emits minus the power it absorbs, in the units of the
radiation domain [W], and positive where the element loses heat by radiation. The
sources of all value points sum to zero.

# Fields
- `exchange`: the matrix that turns the emitted powers into the heat sources. It
  holds the exchange factors with the reflection at the walls and the scattering
  in the medium resolved.
- `emission`: the emitted power of every value point per `T^4` [W/K^4]: the
  emissivity times the area times the Stefan-Boltzmann constant for a wall, and
  four times the absorption coefficient times the volume times that constant for a
  cell.
- `order`: for every element of the radiation domain, in its global order, the
  value point it belongs to. A vector `v` in value-point order is `v[order]` in the
  order of the domain.
"""
struct RadiationCoupling{G<:AbstractFloat}
    exchange::Matrix{G}
    emission::Vector{G}
    order::Vector{Int}
end

"""
    EnergyEquation{G}

The energy equation of a flow mesh for given mass flows and constant properties, in
the form the solvers use. The unknowns are the temperatures `T` of the value points
[K]: the cells, then the walls.

The residual has one row per value point,

    R = constant - linear * T - radiating .* Q

where `Q` is the radiative heat source of every value point at `T`, from
`radiation`, and is left out without radiation. The rows are:

- a cell: its heat source, minus the heat that leaves it by conduction and
  convection, minus its radiative source [W/m]. It is the net heat gain of the
  cell, so it is zero in a steady state.
- a wall with a set temperature: the set temperature minus the wall temperature
  [K].
- a wall with a set heat flow: the heat supplied to the wall from outside, plus the
  heat conducted to it from its cell, minus its radiative source [W/m].

# Fields
- `linear`: the part of the residual that is linear in the temperatures, with the
  sign of a loss.
- `constant`: the part that does not depend on the temperatures: the heat source of
  every cell [W/m], then the set temperature [K] or the supplied heat [W/m] of
  every wall.
- `radiating`: whether the row of a value point carries its radiative source. It is
  true for the cells and for the walls with a set heat flow.
- `radiation`: the radiation coupling, or `nothing` without radiation.
- `edge_flows`: the matrix that turns the temperatures into the heat flow by
  conduction and convection through every edge, out of its owner [W/m].
"""
struct EnergyEquation{G<:AbstractFloat}
    linear::SparseMatrixCSC{G, Int}
    constant::Vector{G}
    radiating::Vector{Bool}
    radiation::Union{Nothing, RadiationCoupling{G}}
    edge_flows::SparseMatrixCSC{G, Int}
end