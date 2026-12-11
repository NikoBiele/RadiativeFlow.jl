# Newton's method for a system of equations R(u) = 0.

# Solves R(u) = 0 from the start `start`. `residual(u)` returns the vector R and
# `jacobian(u)` the matrix dR/du, dense or sparse. Each iteration solves J du = R
# and takes the full step u - du, without damping.
#
# The iteration has converged when the largest step is below `tolerance`, which has
# the unit of the unknowns, and it stops unconverged after `max_iterations` steps or
# at a step that is not finite. With `verbose = true` it prints one line per
# iteration.
#
# Returns a named tuple:
#   - `solution`: the last iterate,
#   - `converged`: whether the last step was below the tolerance,
#   - `iterations`: the number of steps taken,
#   - `residuals`: the largest residual at the start and after every step,
#   - `steps`: the largest change of an unknown in every step.
function _newton(
    residual,
    jacobian,
    start::AbstractVector;
    tolerance::Real = 1e-8,
    max_iterations::Integer = 30,
    verbose::Bool = false,
)
    if tolerance <= 0
        throw(ArgumentError("tolerance must be positive"))
    end
    if max_iterations < 1
        throw(ArgumentError("max_iterations must be at least one"))
    end

    u = Vector{float(eltype(start))}(start)
    R = residual(u)
    residuals = [maximum(abs, R)]
    steps = similar(residuals, 0)
    converged = false
    if verbose
        println("  iteration   largest residual before   largest step")
    end
    for iteration in 1:max_iterations
        du = jacobian(u) \ R
        if !all(isfinite, du)
            break
        end
        u .-= du
        R = residual(u)
        push!(steps, maximum(abs, du))
        push!(residuals, maximum(abs, R))
        if verbose
            println("  ", iteration, "   ", residuals[end - 1], "   ", steps[end])
        end
        if steps[end] < tolerance
            converged = true
            break
        end
    end
    return (; solution = u, converged, iterations = length(steps), residuals, steps)
end