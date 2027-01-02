using SHA: sha256

depot_digest(package, sandbox) = bytes2hex(sha256(package * sandbox))

# Pkg.test removes the sandbox (including the resolved test extras) on exit.
if haskey(ENV, "ASTDIFF_DEPOT_DIGEST")
    write(
        ENV["ASTDIFF_DEPOT_DIGEST"], depot_digest(
            read(joinpath(@__DIR__, "..", "Manifest.toml"), String),
            read(joinpath(dirname(Base.active_project()), "Manifest.toml"), String)
        )
    )
end

@testset "Depot digest tracks test-only dependency updates" begin
    package = "[[deps.EarthSciAST]]\nversion = \"0.21.1\"\n"
    sandbox = "[[deps.ForwardDiff]]\nversion = \"1.0.0\"\n"
    updated = replace(sandbox, "1.0.0" => "1.0.1")
    @test depot_digest(package, sandbox) != depot_digest(package, updated)
end
