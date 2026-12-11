# Tests of Newton's method on small systems with known solutions.

# the circle x^2 + y^2 = 4 and the hyperbola x y = 1
function circle_residual(u)
    return [u[1]^2 + u[2]^2 - 4, u[1] * u[2] - 1]
end

function circle_jacobian(u)
    return [2*u[1] 2*u[2]; u[2] u[1]]
end

# two straight lines that cross at (1, 1)
function line_residual(u)
    return [2 * u[1] + u[2] - 3, u[1] - u[2]]
end

function line_jacobian(u)
    return [2.0 1.0; 1.0 -1.0]
end

function sparse_line_jacobian(u)
    return sparse(line_jacobian(u))
end

# a residual that is not a number
function broken_residual(u)
    return [NaN, 1.0]
end

@testset "newton" begin
    println("  newton: two nonlinear equations")
    @testset "nonlinear" begin
        exact = [(sqrt(6) + sqrt(2)) / 2, (sqrt(6) - sqrt(2)) / 2]
        result = RadiativeFlow._newton(circle_residual, circle_jacobian, [2.0, 0.3])
        println("    iterations: ", result.iterations, ", steps: ", result.steps)
        println("    error: ", maximum(abs, result.solution .- exact),
                ", last residual: ", result.residuals[end])

        @test result.converged
        @test result.iterations == length(result.steps)
        @test length(result.residuals) == result.iterations + 1
        @test result.steps[end] < 1e-8
        @test maximum(abs, result.solution .- exact) < 1e-12
        @test result.residuals[end] < 1e-12
        # quadratic convergence: every step is below twice the square of the last
        @test all(result.steps[i+1] < 2 * result.steps[i]^2
                  for i in 1:result.iterations-1)

        short = RadiativeFlow._newton(circle_residual, circle_jacobian, [2.0, 0.3];
                                      max_iterations = 2)
        @test !short.converged
        @test short.iterations == 2

        loose = RadiativeFlow._newton(circle_residual, circle_jacobian, [2.0, 0.3];
                                      tolerance = 1e-1)
        @test loose.converged
        @test loose.iterations < result.iterations
    end

    println("  newton: two linear equations")
    @testset "linear" begin
        dense = RadiativeFlow._newton(line_residual, line_jacobian, [10, -7])
        thin = RadiativeFlow._newton(line_residual, sparse_line_jacobian, [10, -7])
        println("    iterations: ", dense.iterations, ", steps: ", dense.steps)

        @test dense.converged
        @test dense.iterations == 2
        @test dense.steps[2] < 1e-12
        @test maximum(abs, dense.solution .- 1) < 1e-12
        @test eltype(dense.solution) == Float64
        @test thin.converged
        @test thin.iterations == 2
        @test maximum(abs, thin.solution .- 1) < 1e-12
    end

    println("  newton: refused input and a broken residual")
    @testset "refused input" begin
        @test_throws ArgumentError RadiativeFlow._newton(line_residual, line_jacobian,
                                                         [10, -7]; tolerance = 0.0)
        @test_throws ArgumentError RadiativeFlow._newton(line_residual, line_jacobian,
                                                         [10, -7]; max_iterations = 0)
        broken = RadiativeFlow._newton(broken_residual, line_jacobian, [10, -7])
        @test !broken.converged
        @test broken.iterations == 0
    end
end