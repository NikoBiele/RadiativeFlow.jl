# The steady solution of an assembled equation, by Newton's method.

# Solves the energy equation for the steady temperatures of the value points [K].
#
# Without `start`, the iteration starts from a uniform field at the mean of the set
# wall temperatures. A case in which no wall has a set temperature needs a `start`.
# The other keywords and the returned named tuple are those of `_newton`.
function _solve_steady(
    equation::EnergyEquation{G};
    start::Union{Nothing, AbstractVector} = nothing,
    tolerance::Real = 1e-8,
    max_iterations::Integer = 30,
    verbose::Bool = false,
) where {G}
    n_values = length(equation.constant)
    if start === nothing
        # the rows that carry no radiative source are the walls with a set temperature
        set_temperatures = equation.constant[.!equation.radiating]
        if isempty(set_temperatures)
            throw(ArgumentError("a case without a set wall temperature needs a start"))
        end
        first_guess = fill(sum(set_temperatures) / length(set_temperatures), n_values)
    else
        if length(start) != n_values
            throw(ArgumentError("start must hold one temperature per value point"))
        end
        first_guess = Vector{G}(start)
    end

    residual(T) = _energy_residual(equation, T)
    jacobian(T) = _energy_jacobian(equation, T)
    return _newton(residual, jacobian, first_guess; tolerance = tolerance,
                   max_iterations = max_iterations, verbose = verbose)
end