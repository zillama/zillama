const std = @import("std");
const shader_config = @import("src/ggml/backends/vulkan/pipeline/shaders/shader_config_minimal.zig");

// Although this function looks imperative, it does not perform the build
// directly and instead it mutates the build graph (`b`) that will be then
// executed by an external runner. The functions in `std.Build` implement a DSL
// for defining build steps and express dependencies between them, allowing the
// build runner to parallelize the build automatically (and the cache system to
// know when a step doesn't need to be re-run).
pub fn build(b: *std.Build) void {
    // Standard target options allow the person running `zig build` to choose
    // what target to build for. Here we do not override the defaults, which
    // means any target is allowed, and the default is native. Other options
    // for restricting supported target set are available.
    const target = b.standardTargetOptions(.{});
    // Standard optimization options allow the person running `zig build` to select
    // between Debug, ReleaseSafe, ReleaseFast, and ReleaseSmall. Here we do not
    // set a preferred release mode, allowing the user to decide how to optimize.
    const optimize = b.standardOptimizeOption(.{});

    const simple_test_runner: std.Build.Step.Compile.TestRunner = .{
        .path = b.path("src/test_runner_simple.zig"),
        .mode = .simple,
    };
    // It's also possible to define more custom flags to toggle optional features
    // of this build script using `b.option()`. All defined flags (including
    // target and optimize options) will be listed when running `zig build --help`
    // in this directory.

    // VS Code's Zig test runner may invoke `zig build test -Dtest-filter=...`.
    // Plumb this build option through to Zig's test runner flag `--test-filter`.
    const test_filter = b.option([]const u8, "test-filter", "Run only tests matching this substring");

    // =========================================================================
    // Vulkan Shader Compilation (Using comptime shader catalog)
    // =========================================================================
    const compile_shaders_step = b.step("shaders", "Compile Vulkan compute shaders to SPIR-V");
    const shader_dir = "src/ggml/backends/vulkan/pipeline/shaders";

    // Iterate through shader catalog
    for (shader_config.shader_catalog) |config| {
        const src_path = b.fmt("{s}/src/{s}.comp", .{ shader_dir, config.name });
        const out_path = b.fmt("{s}/generated/{s}.spv", .{ shader_dir, config.name });
        const include_arg = b.fmt("-I{s}/src", .{shader_dir});

        // Some entries in the minimal catalog are shipped only as precompiled SPIR-V.
        // Skip compilation if the corresponding GLSL source isn't present.
        std.fs.cwd().access(src_path, .{}) catch continue;

        // Compile GLSL to SPIR-V using glslc (supports #include directives natively)
        const compile_cmd = b.addSystemCommand(&[_][]const u8{
            "glslc",
            "-fshader-stage=compute", // Specify compute shader
            "--target-env=vulkan1.2", // Vulkan 1.2 target
            include_arg, // Include directory for .glsl headers
            "-o",
            out_path,
            src_path,
        });

        compile_shaders_step.dependOn(&compile_cmd.step);
    }

    // Get the Vulkan registry from vulkan-headers dependency
    const vulkan_headers = b.dependency("vulkan_headers", .{});
    const registry = vulkan_headers.path("registry/vk.xml");

    // Get vulkan-zig module with the registry path
    const vulkan = b.dependency("vulkan_zig", .{
        .registry = registry,
    }).module("vulkan-zig");

    // Expose ggml as a separate module backed by the Zig bindings in `src/ggml/ggml.zig`.
    const ggml_mod = b.addModule("ggml", .{
        .root_source_file = b.path("src/ggml/ggml.zig"),
        .target = target,
        .imports = &.{
            .{ .name = "vulkan", .module = vulkan },
        },
    });

    // Expose the main `zillama` library module implemented in `src/llama.zig`.
    const mod = b.addModule("zillama", .{
        .root_source_file = b.path("src/llama.zig"),
        .target = target,
        // `src/llama.zig` (and files it imports by path) expects the Vulkan
        // bindings to be available as a module import named "vulkan".
        .imports = &.{
            .{ .name = "ggml", .module = ggml_mod },
            .{ .name = "vulkan", .module = vulkan },
        },
    });

    // Here we define an executable. An executable needs to have a root module
    // which needs to expose a `main` function. While we could add a main function
    // to the module defined above, it's sometimes preferable to split business
    // logic and the CLI into two separate modules.
    //
    // If your goal is to create a Zig library for others to use, consider if
    // it might benefit from also exposing a CLI tool. A parser library for a
    // data serialization format could also bundle a CLI syntax checker, for example.
    //
    // If instead your goal is to create an executable, consider if users might
    // be interested in also being able to embed the core functionality of your
    // program in their own executable in order to avoid the overhead involved in
    // subprocessing your CLI tool.
    //
    // If neither case applies to you, feel free to delete the declaration you
    // don't need and to put everything under a single module.
    const exe = b.addExecutable(.{
        .name = "zillama",
        .root_module = b.createModule(.{
            // b.createModule defines a new module just like b.addModule but,
            // unlike b.addModule, it does not expose the module to consumers of
            // this package, which is why in this case we don't have to give it a name.
            .root_source_file = b.path("src/main.zig"),
            // Target and optimization levels must be explicitly wired in when
            // defining an executable or library (in the root module), and you
            // can also hardcode a specific target for an executable or library
            // definition if desireable (e.g. firmware for embedded devices).
            .target = target,
            .optimize = optimize,
            // List of modules available for import in source files part of the
            // root module.
            .imports = &.{
                .{ .name = "zillama", .module = mod },
                .{ .name = "ggml", .module = ggml_mod },
                .{ .name = "vulkan", .module = vulkan },
            },
        }),
    });
    exe.root_module.link_libc = true; // Required for std.c.dlopen/dlsym

    // This declares intent for the executable to be installed into the
    // install prefix when running `zig build` (i.e. when executing the default
    // step). By default the install prefix is `zig-out/` but can be overridden
    // by passing `--prefix` or `-p`.
    b.installArtifact(exe);

    // This creates a top level step. Top level steps have a name and can be
    // invoked by name when running `zig build` (e.g. `zig build run`).
    // This will evaluate the `run` step rather than the default step.
    // For a top level step to actually do something, it must depend on other
    // steps (e.g. a Run step, as we will see in a moment).
    const run_step = b.step("run", "Run the app");

    // This creates a RunArtifact step in the build graph. A RunArtifact step
    // invokes an executable compiled by Zig. Steps will only be executed by the
    // runner if invoked directly by the user (in the case of top level steps)
    // or if another step depends on it, so it's up to you to define when and
    // how this Run step will be executed. In our case we want to run it when
    // the user runs `zig build run`, so we create a dependency link.
    const run_cmd = b.addRunArtifact(exe);
    run_step.dependOn(&run_cmd.step);

    // By making the run step depend on the default step, it will be run from the
    // installation directory rather than directly from within the cache directory.
    run_cmd.step.dependOn(b.getInstallStep());

    // This allows the user to pass arguments to the application in the build
    // command itself, like this: `zig build run -- arg1 arg2 etc`
    if (b.args) |args| {
        run_cmd.addArgs(args);
    }

    // Model porting status tool (Zig-only replacement for ad-hoc scripts).
    const model_port_status_exe = b.addExecutable(.{
        .name = "model_port_status",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tools/model_port_status.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    model_port_status_exe.root_module.link_libc = true;
    b.installArtifact(model_port_status_exe);

    const model_port_status_step = b.step("model-port-status", "Report missing vendor model builders and dispatch coverage");
    const run_model_port_status = b.addRunArtifact(model_port_status_exe);
    model_port_status_step.dependOn(&run_model_port_status.step);
    run_model_port_status.step.dependOn(b.getInstallStep());

    // Creates an executable that will run `test` blocks from the provided module.
    // Here `mod` needs to define a target, which is why earlier we made sure to
    // set the releative field.
    const mod_tests = b.addTest(.{
        .root_module = mod,
        .test_runner = simple_test_runner,
    });
    mod_tests.root_module.link_libc = true; // Required for std.c.dlopen/dlsym

    // A run step that will run the test executable.
    const run_mod_tests = b.addRunArtifact(mod_tests);
    if (test_filter) |filter| {
        run_mod_tests.addArgs(&.{ "--test-filter", filter });
    }

    // Creates an executable that will run `test` blocks from the executable's
    // root module. Note that test executables only test one module at a time,
    // hence why we have to create two separate ones.
    const exe_tests = b.addTest(.{
        .root_module = exe.root_module,
        .test_runner = simple_test_runner,
    });
    exe_tests.root_module.link_libc = true; // Required for std.c.dlopen/dlsym

    // A run step that will run the second test executable.
    const run_exe_tests = b.addRunArtifact(exe_tests);
    if (test_filter) |filter| {
        run_exe_tests.addArgs(&.{ "--test-filter", filter });
    }

    // Multi-GPU fusion tests
    const fusion_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/fusion_test.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "ggml", .module = ggml_mod },
            },
        }),
        .test_runner = simple_test_runner,
    });
    fusion_tests.root_module.link_libc = true; // Required for std.c.dlopen/dlsym
    const run_fusion_tests = b.addRunArtifact(fusion_tests);
    if (test_filter) |filter| {
        run_fusion_tests.addArgs(&.{ "--test-filter", filter });
    }

    // Multi-GPU backend tests
    const multi_gpu_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/multi_gpu_test.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "ggml", .module = ggml_mod },
                .{ .name = "vulkan", .module = vulkan },
            },
        }),
        .test_runner = simple_test_runner,
    });
    multi_gpu_tests.root_module.link_libc = true; // Required for std.c.dlopen/dlsym
    const run_multi_gpu_tests = b.addRunArtifact(multi_gpu_tests);
    if (test_filter) |filter| {
        run_multi_gpu_tests.addArgs(&.{ "--test-filter", filter });
    }

    // Fusion benchmark tests (large tensors, performance)
    const fusion_bench = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/fusion_bench.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "ggml", .module = ggml_mod },
            },
        }),
        .test_runner = simple_test_runner,
    });
    fusion_bench.root_module.link_libc = true; // Required for std.c.dlopen/dlsym
    const run_fusion_bench = b.addRunArtifact(fusion_bench);
    if (test_filter) |filter| {
        run_fusion_bench.addArgs(&.{ "--test-filter", filter });
    }

    // Vulkan backend unit/integration tests (aggregated entrypoint)
    const vulkan_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/ggml/vulkan_test_suite.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "vulkan", .module = vulkan },
                .{ .name = "ggml", .module = ggml_mod },
            },
        }),
        .test_runner = simple_test_runner,
    });
    vulkan_tests.root_module.link_libc = true;
    const run_vulkan_tests = b.addRunArtifact(vulkan_tests);
    if (test_filter) |filter| {
        run_vulkan_tests.addArgs(&.{ "--test-filter", filter });
    }

    // Vulkan backend end-to-end tests (separate lane)
    const vulkan_e2e_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/ggml/vulkan_e2e_suite.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "vulkan", .module = vulkan },
                .{ .name = "ggml", .module = ggml_mod },
            },
        }),
        .test_runner = simple_test_runner,
    });
    vulkan_e2e_tests.root_module.link_libc = true;
    const run_vulkan_e2e_tests = b.addRunArtifact(vulkan_e2e_tests);
    if (test_filter) |filter| {
        run_vulkan_e2e_tests.addArgs(&.{ "--test-filter", filter });
    }

    // A top level step for running all tests. dependOn can be called multiple
    // times and since the two run steps do not depend on one another, this will
    // make the two of them run in parallel.
    const test_step = b.step("test", "Run tests");
    test_step.dependOn(&run_mod_tests.step);
    test_step.dependOn(&run_exe_tests.step);
    test_step.dependOn(&run_fusion_tests.step);
    test_step.dependOn(&run_multi_gpu_tests.step);
    test_step.dependOn(&run_vulkan_tests.step);

    const e2e_step = b.step("test-e2e", "Run end-to-end tests (may require GPU/model files)");
    e2e_step.dependOn(test_step);
    e2e_step.dependOn(&run_vulkan_e2e_tests.step);

    // GPU vs CPU benchmark executable
    const gpu_bench_exe = b.addExecutable(.{
        .name = "gpu_bench",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/gpu_bench.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "ggml", .module = ggml_mod },
            },
        }),
    });
    gpu_bench_exe.root_module.link_libc = true; // Required for Vulkan
    b.installArtifact(gpu_bench_exe); // Install to zig-out/bin
    const run_gpu_bench = b.addRunArtifact(gpu_bench_exe);
    // Bench runs should show multi-device activity by default (opt-out in environment).
    run_gpu_bench.setEnvironmentVariable("ZILLAMA_VK_MULTI_DEVICE_STATS", "1");

    // Performance benchmark tests (large tensors, slow)
    const bench_step = b.step("bench", "Run performance benchmarks");
    bench_step.dependOn(&run_fusion_bench.step);
    bench_step.dependOn(&run_gpu_bench.step);

    // Just like flags, top level steps are also listed in the `--help` menu.
    //
    // The Zig build system is entirely implemented in userland, which means
    // that it cannot hook into private compiler APIs. All compilation work
    // orchestrated by the build system will result in other Zig compiler
    // subcommands being invoked with the right flags defined. You can observe
    // these invocations when one fails (or you pass a flag to increase
    // verbosity) to validate assumptions and diagnose problems.
    //
    // Lastly, the Zig build system is relatively simple and self-contained,
    // and reading its source code will allow you to master it.
}
