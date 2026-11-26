//! `archive_basenames IN OUT`: copies the GNU-format archive IN to OUT with every
//! member named by its base name instead of the path it was archived from.
//!
//! Zig's archiver names each member by the path of its object file --
//! `.zig-cache/o/<hash>/libsva_zcu.o`, and an absolute path into the global cache
//! for the bundled compiler-rt. GNU objcopy refuses an absolute member name
//! ("illegal pathname found in archive member") and fails to write one with
//! directories in it, so it cannot rewrite the archive as Zig wrote it;
//! llvm-objcopy can. With base names both can.
//!
//! The long names live in the `//` member, each ending in "/\n" and referred to
//! by its offset. Each is rewritten in place, its base name moved to where the
//! path started and the bytes left over filled with newlines, so no offset
//! changes: neither the members' references into the table nor the symbol
//! table's offsets of the members themselves.

const std = @import("std");

pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len != 3) std.process.fatal("usage: {s} IN OUT", .{args[0]});
    const io = init.io;
    const cwd = std.Io.Dir.cwd();
    const archive = try cwd.readFileAlloc(io, args[1], init.gpa, .unlimited);
    defer init.gpa.free(archive);
    basenameMembers(archive) catch |err|
        std.process.fatal("{s}: {s}", .{ args[1], @errorName(err) });
    try cwd.writeFile(io, .{ .sub_path = args[2], .data = archive });
}

const magic = "!<arch>\n";
const header_len = 60;

fn basenameMembers(archive: []u8) error{ NotAnArchive, BadHeader, Truncated }!void {
    if (!std.mem.startsWith(u8, archive, magic)) return error.NotAnArchive;
    var off: usize = magic.len;
    while (off < archive.len) {
        if (archive.len - off < header_len) return error.Truncated;
        const header = archive[off..][0..header_len];
        if (!std.mem.eql(u8, header[58..60], "`\n")) return error.BadHeader;
        const size = std.fmt.parseInt(usize, std.mem.trimEnd(u8, header[48..58], " "), 10) catch
            return error.BadHeader;
        const body = off + header_len;
        if (size > archive.len - body) return error.Truncated;
        // A name short enough for the header cannot hold a path: a GNU reader
        // ends it at the first '/'. Only the long-name table needs rewriting,
        // and there is at most one.
        if (std.mem.eql(u8, std.mem.trimEnd(u8, header[0..16], " "), "//")) {
            basenameEntries(archive[body..][0..size]);
            return;
        }
        off = body + size + (size & 1);
    }
}

fn basenameEntries(table: []u8) void {
    var start: usize = 0;
    while (start < table.len) {
        const end = std.mem.findScalarPos(u8, table, start, '\n') orelse table.len;
        const entry = table[start..end];
        const name_len = if (std.mem.endsWith(u8, entry, "/")) entry.len - 1 else entry.len;
        if (std.mem.findLastAny(u8, entry[0..name_len], "/\\")) |sep| {
            const base_len = name_len - (sep + 1);
            if (base_len != 0) {
                std.mem.copyForwards(u8, entry, entry[sep + 1 ..]);
                // The terminator came along with the base name; the rest of
                // the old entry becomes empty lines nothing refers to.
                @memset(entry[base_len + (entry.len - name_len) ..], '\n');
            }
        }
        start = end + 1;
    }
}
