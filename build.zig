const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    // What a Zig consumer imports: `@import("sva")`.
    const mod = b.addModule("sva", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
    });

    // What a C consumer links. Its root is `src/c.zig` rather than the Zig
    // module, because Zig analyses lazily: behind a `pub const` the `export`
    // declarations are never reached and the archive comes out empty.
    // `include/sva.h` declares them, and the smoke test below is what holds the
    // two together.
    const lib = b.addLibrary(.{
        .linkage = .static,
        .name = "sva",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/c.zig"),
            .target = target,
            .optimize = optimize,
            // A C consumer's own build is very likely position-independent (a PIE
            // executable is the default on most toolchains), and a non-PIC archive
            // cannot be linked into one.
            .pic = true,
        }),
    });
    // A static library handed to a C or C++ consumer must be self-contained: it is
    // linked by that project's linker, not Zig's, so nothing supplies Zig's
    // compiler-rt for it. Without this, `__zig_probe_stack` (and any wide-integer
    // helper the code happens to need) comes out undefined at the consumer's link
    // step -- which no `zig build test` can catch, because those link with Zig.
    lib.bundle_compiler_rt = true;
    lib.installHeader(b.path("include/sva.h"), "sva.h");

    // What a consumer links. compiler-rt also defines the C library functions
    // below, as weak symbols, for programs that have no C library. A consumer has
    // one, but a definition in an object it links beats one in a shared library
    // even when weak, so every `memset` in the consumer's whole program became
    // compiler-rt's byte loop (measured in clotho: over half the instructions of a
    // run that zeroes large objects). On ELF the names are made local to
    // compiler-rt's object: its own calls still reach its own copies, and
    // everything else, this library's code included, gets the C library's. The
    // list is every C library name `lib/compiler_rt.zig` exports in the Zig this
    // builds with.
    //
    // The step needs `objcopy` (GNU binutils) or `llvm-objcopy`, either. Zig
    // names the archive's members by their paths, absolute for compiler-rt's, and
    // GNU objcopy refuses such a name, so the archive first goes through
    // `tools/archive_basenames.zig`, a host tool built here, which shortens the
    // names to the file name. Nothing else about the archive changes.
    //
    // TODO: Mach-O and COFF archives are installed as built. Whether compiler-rt
    // replaces the C library's functions there is not measured.
    const archive: std.Build.LazyPath = if (target.result.ofmt == .elf) localized: {
        const objcopy = b.findProgram(&.{ "llvm-objcopy", "objcopy" }, &.{}) catch
            @panic("libsva needs llvm-objcopy or objcopy to build for an ELF target");
        const basenames = b.addExecutable(.{
            .name = "archive_basenames",
            .root_module = b.createModule(.{
                .root_source_file = b.path("tools/archive_basenames.zig"),
                .target = b.graph.host,
            }),
        });
        const rename = b.addRunArtifact(basenames);
        rename.setName("name archive members by file name");
        rename.addArtifactArg(lib);
        const renamed = rename.addOutputFileArg(lib.out_filename);

        const localize = b.addSystemCommand(&.{objcopy});
        localize.setName("localize C library names in compiler-rt");
        for ([_][]const u8{ "memcpy", "memmove", "memset", "memcmp", "bcmp", "strlen" }) |name| {
            localize.addArg(b.fmt("--localize-symbol={s}", .{name}));
        }
        localize.addFileArg(renamed);
        const out = localize.addOutputFileArg(lib.out_filename);
        b.getInstallStep().dependOn(&b.addInstallLibFile(out, lib.out_filename).step);
        b.getInstallStep().dependOn(&b.addInstallHeaderFile(b.path("include/sva.h"), "sva.h").step);
        break :localized out;
    } else as_built: {
        b.installArtifact(lib);
        break :as_built lib.getEmittedBin();
    };

    // `zig build test` — the unit tests, plus the C smoke test.
    const lib_tests = b.addTest(.{ .root_module = mod });
    const run_lib_tests = b.addRunArtifact(lib_tests);

    // Compiles the public header as C and drives the whole API against the
    // library. This is the only thing that proves the header and the exports
    // agree, so it is part of `test` rather than a separate step.
    const smoke = b.addExecutable(.{
        .name = "sva-c-smoke",
        .root_module = b.createModule(.{
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        }),
    });
    smoke.root_module.addCSourceFile(.{
        .file = b.path("test/smoke.c"),
        .flags = &.{ "-std=c11", "-Wall", "-Wextra", "-Wconversion", "-Werror" },
    });
    smoke.root_module.addIncludePath(b.path("include"));
    // The archive a consumer gets, not the artifact it was made from, here and in
    // the two tests below.
    smoke.root_module.addObjectFile(archive);
    const run_smoke = b.addRunArtifact(smoke);

    // Proves the tables an `sva_monitor` exposes are enough to *compile* the
    // per-cycle protocol, not just interpret it: it reimplements the protocol the
    // way a code generator must - constants baked in, the state vector one machine
    // integer, the bit iteration in `advance` transposed into a fold over
    // statically-known states - and differential-tests that against `Monitor.State`
    // over random traces.
    const backend = b.addExecutable(.{
        .name = "sva-c-backend",
        .root_module = b.createModule(.{
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        }),
    });
    backend.root_module.addCSourceFile(.{
        .file = b.path("test/backend.c"),
        .flags = &.{ "-std=c11", "-Wall", "-Wextra", "-Wconversion", "-Werror" },
    });
    backend.root_module.addIncludePath(b.path("include"));
    backend.root_module.addObjectFile(archive);
    const run_backend = b.addRunArtifact(backend);

    // Compiles the public header as C++ and drives the API from it. The C tests
    // above cannot catch a header that is not *includable* from C++ — `alignas`
    // versus `_Alignas` was one such break, found by a real consumer — and C++ is
    // the expected consumer, not an exotic one.
    const header = b.addExecutable(.{
        .name = "sva-cpp-header",
        .root_module = b.createModule(.{
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        }),
    });
    header.root_module.addCSourceFile(.{
        .file = b.path("test/header.cpp"),
        .flags = &.{ "-std=c++17", "-Wall", "-Wextra", "-Wconversion", "-Werror" },
    });
    header.root_module.addIncludePath(b.path("include"));
    header.root_module.addObjectFile(archive);
    header.root_module.link_libcpp = true;
    const run_header = b.addRunArtifact(header);

    // `zig build merge` — the P0 measurement behind the property layer's phase
    // 3: whether one merged state vector tracks an unbounded obligation as
    // soundly as a vector per attempt, and whether determinising it changes the
    // answer. Prints a table rather than asserting: it exists to be read once
    // and decide a design, so it is its own step and not part of `test`.
    const merge = b.addExecutable(.{
        .name = "sva-merge",
        .root_module = b.createModule(.{
            .root_source_file = b.path("test/merge.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{.{ .name = "sva", .module = mod }},
        }),
    });
    const run_merge = b.addRunArtifact(merge);
    const merge_step = b.step("merge", "Measure merged-vector soundness (design experiment)");
    merge_step.dependOn(&run_merge.step);

    const test_step = b.step("test", "Run unit tests and the C / C++ tests");
    test_step.dependOn(&run_lib_tests.step);
    test_step.dependOn(&run_smoke.step);
    test_step.dependOn(&run_backend.step);
    test_step.dependOn(&run_header.step);
}
