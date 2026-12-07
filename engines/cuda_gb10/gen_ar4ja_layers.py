#!/usr/bin/env python3
"""
engines/cuda_gb10/gen_ar4ja_layers.py

Generates and verifies the 12 conflict-free Z=128 circulant layers for the
CCSDS AR4JA Rate-1/2 (K=1024, N=2560, M=1536, P=512) LDPC parity-check matrix
directly from matrices/makeH_AR4JA.m, ordered identically to the QuietBox 2
Circulant DMA schedule (8 deg-6 layers first, 4 deg-3 layers last).
Zero external Python dependencies (stdlib only).
"""

import math
import os


def parse_makeH_tables(matlab_file):
    with open(matlab_file, "r") as f:
        lines = f.readlines()

    tables = {2: [], 3: [], 4: []}
    cur = None
    for line in lines:
        s = line.strip()
        if "table2=[" in s:
            cur = 2
            continue
        elif "table3=[" in s:
            cur = 3
            continue
        elif "table4=[" in s:
            cur = 4
            continue
        if cur is not None:
            cleaned = s.replace("];", "").strip()
            if cleaned:
                tables[cur].append([int(x) for x in cleaned.split()])
            if "];" in s:
                cur = None

    return tables[2], tables[3], tables[4]


def build_makeH_edges(matlab_file, K=1024):
    table2, table3, table4 = parse_makeH_tables(matlab_file)
    theta = [row[1] for row in table3]

    # phi[k][quarter][phitbl_idx]
    # quarter 0 -> table3[k][2..8], quarter 1 -> table3[k][9..15]
    # quarter 2 -> table4[k][2..8], quarter 3 -> table4[k][9..15]
    phi = []
    for k in range(26):
        phi.append([
            table3[k][2:9],
            table3[k][9:16],
            table4[k][2:9],
            table4[k][9:16],
        ])

    row_idx = int(math.log2(K) / 2 - 4) - 1  # 0 for K=1024
    col_idx = 0  # rate 1/2
    M = table2[row_idx][col_idx]  # 512
    Z = M // 4  # 128
    phitbl_idx = int(math.log2(M) - 6) - 1  # 2

    Pi = {}
    for k in range(26):
        pairs = []
        for r in range(M):
            q = r // Z
            c = Z * ((theta[k] + q) % 4) + ((phi[k][q][phitbl_idx] + r) % Z)
            pairs.append((r, c))
        Pi[k + 1] = pairs

    I_list = [(r, r) for r in range(M)]

    # H = [Z Z I Z I+Pi1; I I Z I Pi2+Pi3+Pi4; I Pi5+Pi6 Z Pi7+Pi8 I]
    block_specs = [
        [(0, 2, I_list), (0, 4, I_list), (0, 4, Pi[1])],
        [
            (1, 0, I_list),
            (1, 1, I_list),
            (1, 3, I_list),
            (1, 4, Pi[2]),
            (1, 4, Pi[3]),
            (1, 4, Pi[4]),
        ],
        [
            (2, 0, I_list),
            (2, 1, Pi[5]),
            (2, 1, Pi[6]),
            (2, 3, Pi[7]),
            (2, 3, Pi[8]),
            (2, 4, I_list),
        ],
    ]

    row_edges = [[] for _ in range(3 * M)]
    edge_set = set()
    for block_row in block_specs:
        for br, bc, pairs in block_row:
            for r, c in pairs:
                gr = br * M + r
                gc = bc * M + c
                assert (gr, gc) not in edge_set, f"Duplicate edge ({gr}, {gc})"
                edge_set.add((gr, gc))
                row_edges[gr].append(gc)

    for r in range(3 * M):
        row_edges[r].sort()

    return M, Z, row_edges, edge_set


def verify_chinn_invariants(chinn_path):
    row_deg = {}
    edges = 0
    with open(chinn_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 3:
                continue
            r, c, v = int(parts[0]), int(parts[1]), float(parts[2])
            if v == 0.0:
                continue
            edges += 1
            row_deg[r] = row_deg.get(r, 0) + 1
    deg6 = sum(1 for d in row_deg.values() if d == 6)
    deg3 = sum(1 for d in row_deg.values() if d == 3)
    assert edges == 7680, f"Expected 7680 edges in chinn.out, got {edges}"
    assert deg6 == 1024 and deg3 == 512, f"Unexpected degree dist in chinn.out: {deg6}, {deg3}"
    print(f"[PASS] chinn.out invariants: {edges} edges, {deg6} deg-6 checks, {deg3} deg-3 checks")


def main():
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    matlab_file = os.path.join(repo_root, "matrices", "makeH_AR4JA.m")
    chinn_file = os.path.join(repo_root, "matrices", "AR4JA_r45_4c_128c_r12.chinn.out")
    out_header = os.path.join(os.path.dirname(__file__), "ar4ja_circulant_table.h")

    verify_chinn_invariants(chinn_file)
    M, Z, row_edges, orig_edge_set = build_makeH_edges(matlab_file, K=1024)
    assert M == 512 and Z == 128
    assert len(orig_edge_set) == 7680

    # Layer ordering matches QB2 Circulant DMA:
    # Layers 0..7: Checks 512..1535 (8 deg-6 layers)
    # Layers 8..11: Checks 0..511 (4 deg-3 layers)
    layer_starts = [512 + 128 * k for k in range(8)] + [128 * k for k in range(4)]

    deg6_layers = []
    deg3_layers = []
    reconstructed = set()

    for l_idx, r0 in enumerate(layer_starts):
        deg = len(row_edges[r0])
        expected_deg = 6 if l_idx < 8 else 3
        assert deg == expected_deg, f"Layer {l_idx} (row {r0}) has deg {deg}, expected {expected_deg}"

        entries = []
        col_blocks = set()
        for col in row_edges[r0]:
            cb = col // Z
            sh = col % Z
            assert cb not in col_blocks, f"Layer {l_idx} conflict on col_block {cb}!"
            col_blocks.add(cb)
            entries.append((cb, sh))

        for c in range(Z):
            r = r0 + c
            expected_cols = sorted(cb * Z + ((c + sh) & (Z - 1)) for cb, sh in entries)
            assert row_edges[r] == expected_cols, (
                f"Circulant mismatch at layer {l_idx} row {r}: {row_edges[r]} vs {expected_cols}"
            )
            for gc in expected_cols:
                reconstructed.add((r, gc))

        if expected_deg == 6:
            deg6_layers.append((r0, entries))
        else:
            deg3_layers.append((r0, entries))

    assert reconstructed == orig_edge_set, (
        f"Reconstructed edge set mismatch! {len(reconstructed)} vs {len(orig_edge_set)}"
    )
    print(f"[PASS] 12 conflict-free Z=128 circulant layers verified (8 deg-6 + 4 deg-3 = 7,680 edges, 0 conflicts)")

    with open(out_header, "w") as f:
        f.write("// Auto-generated by engines/cuda_gb10/gen_ar4ja_layers.py\n")
        f.write("// CCSDS AR4JA Rate-1/2 (K=1024, N=2560, M=1536, P=512, Z=128)\n")
        f.write("// Verified 100% edge-for-edge against matrices/makeH_AR4JA.m (7,680 edges, 0 intra-layer conflicts)\n")
        f.write("#pragma once\n\n")
        f.write("#include <cstdint>\n\n")
        f.write("namespace ar4ja_r12 {\n\n")
        f.write("constexpr int N_VNODES        = 2560;\n")
        f.write("constexpr int N_TX            = 2048;\n")
        f.write("constexpr int K_INFO          = 1024;\n")
        f.write("constexpr int M_CHECKS        = 1536;\n")
        f.write("constexpr int Z_CIRC          = 128;\n")
        f.write("constexpr int NUM_DEG6_LAYERS = 8;\n")
        f.write("constexpr int NUM_DEG3_LAYERS = 4;\n")
        f.write("constexpr int NUM_LAYERS      = 12;\n\n")
        f.write("struct CirculantEdge {\n")
        f.write("    uint16_t col_base; // col_block * 128\n")
        f.write("    uint16_t shift;    // cyclic shift in [0..127]\n")
        f.write("};\n\n")
        f.write("// 8 Degree-6 layers (Checks 512..1535), matching QB2 schedule order\n")
        f.write("#ifdef __CUDA_ARCH__\n__device__ __constant__\n#endif\nconstexpr CirculantEdge DEG6_LAYERS[NUM_DEG6_LAYERS][6] = {\n")
        for idx, (r0, entries) in enumerate(deg6_layers):
            items = ", ".join(f"{{{cb * Z:4d}u, {sh:3d}u}}" for cb, sh in entries)
            f.write(f"    {{ {items} }}, // Layer {idx} (checks {r0}..{r0 + Z - 1})\n")
        f.write("};\n\n")
        f.write("// 4 Degree-3 layers (Checks 0..511), matching QB2 schedule order\n")
        f.write("#ifdef __CUDA_ARCH__\n__device__ __constant__\n#endif\nconstexpr CirculantEdge DEG3_LAYERS[NUM_DEG3_LAYERS][3] = {\n")
        for idx, (r0, entries) in enumerate(deg3_layers):
            items = ", ".join(f"{{{cb * Z:4d}u, {sh:3d}u}}" for cb, sh in entries)
            f.write(f"    {{ {items} }}, // Layer {8 + idx} (checks {r0}..{r0 + Z - 1})\n")
        f.write("};\n\n")
        f.write("} // namespace ar4ja_r12\n")

    print(f"[PASS] Wrote {out_header}")


if __name__ == "__main__":
    main()