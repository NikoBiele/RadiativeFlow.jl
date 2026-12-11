# The energy equation: its assembly for a mesh, its residual and its Jacobian.

# Assembles the energy equation of a mesh for constant properties and given mass
# flows.
#
#   - `conductivity`: the thermal conductivity [W/(m K)].
#   - `wall_values`: for every wall, in the order of `mesh.wall_edges`, the set
#     temperature [K] or the set heat flux [W/m^2], according to `wall_kinds`. The
#     heat flux is the heat supplied to the wall from outside, so it is positive
#     where it heats the domain and zero for an adiabatic wall.
#   - `wall_kinds`: `:temperature` or `:heat_flux` for every wall.
#   - `sources`: the heat source of every cell [W/m].
#   - `mass_flows`: the mass flow through every edge, out of its owner [kg/(m s)],
#     or `nothing` without convection. `heat_capacity` [J/(kg K)] is then required,
#     and `scheme` chooses the face values, `:upwind` or `:reconstructed`.
#   - `radiation`: the radiation coupling of the mesh, or `nothing`.
#
# A wall with a set heat flux must be closed: no mass may flow through it.
function _energy_equation(
    mesh::FlowMesh{G};
    conductivity::Real,
    wall_values::AbstractVector,
    wall_kinds::AbstractVector{Symbol} = fill(:temperature, length(mesh.wall_edges)),
    sources::AbstractVector = zeros(G, size(mesh.cells, 1)),
    mass_flows::Union{Nothing, AbstractVector} = nothing,
    heat_capacity::Real = 0,
    scheme::Symbol = :reconstructed,
    radiation::Union{Nothing, RadiationCoupling{G}} = nothing,
) where {G}
    n_cells = size(mesh.cells, 1)
    n_edges = length(mesh.edge_owner)
    n_walls = length(mesh.wall_edges)
    n_values = n_cells + n_walls
    if conductivity < 0
        throw(ArgumentError("conductivity must not be negative"))
    end
    if length(sources) != n_cells
        throw(ArgumentError("sources must hold one value per cell"))
    end
    if length(wall_kinds) != n_walls || length(wall_values) != n_walls
        throw(ArgumentError("wall_kinds and wall_values must hold one entry per wall"))
    end
    flux_walls = wall_kinds .== :heat_flux
    if !all(flux_walls .| (wall_kinds .== :temperature))
        throw(ArgumentError("every wall kind must be :temperature or :heat_flux"))
    end
    if radiation !== nothing && length(radiation.emission) != n_values
        throw(ArgumentError("the radiation coupling does not belong to this mesh"))
    end

    # the heat flow through every edge, out of its owner: conduction, then convection
    Gx, Gy = _value_gradients(mesh)
    edge_flows = -G(conductivity) * _normal_gradient_matrix(mesh, Gx, Gy)
    if mass_flows !== nothing
        if heat_capacity <= 0
            throw(ArgumentError("heat_capacity must be positive with mass flows"))
        end
        face = _face_value_matrix(mesh, Gx, Gy, mass_flows; scheme = scheme)
        if any(!iszero, mass_flows[mesh.wall_edges[flux_walls]])
            throw(ArgumentError("a wall with a set heat flux must be closed"))
        end
        edge_flows = edge_flows + Diagonal(G.(heat_capacity .* mass_flows)) * face
    end

    # wall rows: the wall temperature itself where it is set, and minus the heat
    # that arrives from the cell where the heat flux is set
    temperature_walls = findall(.!flux_walls)
    heat_walls = findall(flux_walls)
    set_rows = sparse(temperature_walls, n_cells .+ temperature_walls,
                      ones(G, length(temperature_walls)), n_walls, n_values)
    arriving = sparse(heat_walls, mesh.wall_edges[heat_walls],
                      ones(G, length(heat_walls)), n_walls, n_edges)
    wall_rows = set_rows - arriving * edge_flows
    linear = vcat(_cell_balance_matrix(mesh) * edge_flows, wall_rows)

    wall_lengths = mesh.edge_lengths[mesh.wall_edges]
    wall_constant = ifelse.(flux_walls, wall_values .* wall_lengths, wall_values)
    constant = vcat(G.(sources), G.(wall_constant))
    radiating = Vector{Bool}(vcat(fill(true, n_cells), flux_walls))
    return EnergyEquation{G}(SparseMatrixCSC{G, Int}(linear), constant, radiating,
                             radiation, SparseMatrixCSC{G, Int}(edge_flows))
end

# The residual of the energy equation at the temperatures `T` of the value points:
# zero in every row at a steady state.
function _energy_residual(equation::EnergyEquation, T::AbstractVector)
    R = equation.constant - equation.linear * T
    if equation.radiation !== nothing
        R .-= equation.radiating .* _radiation_source(equation.radiation, T)
    end
    return R
end

# The Jacobian of the residual of the energy equation at the temperatures `T`:
# sparse and constant without radiation, dense with it.
function _energy_jacobian(equation::EnergyEquation, T::AbstractVector)
    if equation.radiation === nothing
        return -equation.linear
    end
    J = Matrix(-equation.linear)
    J .-= equation.radiating .* _radiation_jacobian(equation.radiation, T)
    return J
end

# The heat that enters the domain at every wall [W/m], in the order of
# `mesh.wall_edges`, at the temperatures `T`: the radiative source of the wall
# minus the heat that flows to it from its cell by conduction and convection.
#
# At a steady state it is the supplied heat of a wall with a set heat flux, and the
# heat needed to hold a wall with a set temperature. Summed over all walls it then
# balances the heat sources of the cells: the two sums add to zero.
function _wall_heat_flows(mesh::FlowMesh, equation::EnergyEquation, T::AbstractVector)
    n_cells = size(mesh.cells, 1)
    heat = -(equation.edge_flows * T)[mesh.wall_edges]
    if equation.radiation !== nothing
        heat .+= _radiation_source(equation.radiation, T)[n_cells+1:end]
    end
    return heat
end