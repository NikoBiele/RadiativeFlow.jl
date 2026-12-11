# The coupling of a radiation domain to the flow solver.

# The coupling of a traced and smoothed grey domain, built on the cells of `mesh`
# by _radiation_domain, in the order of the value points of the mesh.
#
# In the order of the domain, with all temperatures given, the power leaving the
# elements is j = M \ E with M = I - Diagonal(b) * F', and the heat source of every
# element is what leaves it minus what arrives, Q = (I - F') * j. F is the smoothed
# exchange factor matrix and b the fraction of the incident power that an element
# reflects (a wall) or scatters (a cell). The emitted power is
# E = (1 - b) * w * sigma * T^4, with the weight w of get_w: the area of a wall,
# or four times the extinction coefficient times the volume of a cell.
function _radiation_coupling(mesh::FlowMesh{G}, domain::RayTracingDomain2D) where {G}
    n_cells = size(mesh.cells, 1)
    n_walls = length(mesh.wall_edges)
    n_values = n_cells + n_walls
    domain.n_spectral_bins == 1 ||
        error("the radiation coupling takes a grey domain; this one has " *
              "$(domain.n_spectral_bins) spectral bins")
    domain.directional_model === nothing ||
        error("the radiation coupling takes a domain without a directional model")
    if domain.n_volume_elements != n_cells || domain.n_wall_elements != n_walls
        error("the domain has $(domain.n_volume_elements) cells and " *
              "$(domain.n_wall_elements) walls, the mesh $n_cells and $n_walls")
    end
    F = domain.F_smooth
    if !(F isa AbstractMatrix) || size(F) != (n_values, n_values)
        error("the domain has no smoothed exchange factors yet: trace it and call " *
              "smooth! before building the coupling")
    end

    # the value point of every element of the domain: its walls come first, and
    # elementParents gives the wall or the cell each element came from
    parents = elementParents(domain)
    order = vcat(n_cells .+ parents[1:n_walls], parents[n_walls+1:end])
    sort(order) == 1:n_values ||
        error("the elements of the domain do not match the cells and walls of the " *
              "mesh one to one")

    sigma = RayTraceHeatTransfer.STEFAN_BOLTZMANN
    b = RayTraceHeatTransfer.get_b(domain)[:, 1]
    w = get_w(domain)

    # (I - F') * inv(M), in the order of the domain
    F_transposed = Matrix{G}(transpose(F))
    M = I - Diagonal(G.(b)) * F_transposed
    resolved = (I - F_transposed) / M

    # the same in the order of the value points
    exchange = Matrix{G}(undef, n_values, n_values)
    exchange[order, order] = resolved
    emission = Vector{G}(undef, n_values)
    emission[order] = (1 .- b) .* w .* sigma
    return RadiationCoupling{G}(exchange, emission, order)
end

# The radiative heat source of every value point [W] for the temperatures T [K] of
# the value points: emission minus absorption
function _radiation_source(coupling::RadiationCoupling, T::AbstractVector{<:Real})
    return coupling.exchange * (coupling.emission .* T .^ 4)
end

# The derivative of the radiative heat sources with respect to the temperatures:
# entry [i, j] is the change of the source of value point i per kelvin at value
# point j [W/K]
function _radiation_jacobian(coupling::RadiationCoupling, T::AbstractVector{<:Real})
    return coupling.exchange .* transpose(4 .* coupling.emission .* T .^ 3)
end